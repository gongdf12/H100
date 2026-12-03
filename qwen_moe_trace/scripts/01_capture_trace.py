#!/usr/bin/env python3
"""在真实 Qwen1.5-MoE-A2.7B-Chat 上抓一份带 ground-truth 锚点的 profiler trace。

为什么需要这份 trace：
  * 真实 MoE 负载 -> grouped GEMM / scatter / index 类 kernel，验证不是玩具数据
  * `record_function("GT::...")` 埋点 -> user_annotation 事件，作为**独立真值**
    检验我们的 Python 栈推断是否正确（验收 L1 用）

用法:
    CUDA_VISIBLE_DEVICES=1 python scripts/01_capture_trace.py \\
        --model /home/gdf/models/Qwen1.5-MoE-A2.7B-Chat \\
        --out out/traces/qwen15moe_a27b_step.json --steps 5 --batch 4 --seq 1024

显存现实（H100 80GB，bf16，SGD，不开 checkpointing，实测）：
    14.32B 参数 = 26.7GiB 权重 + 26.7GiB 梯度（bf16），激活约 3.3MB/token
    => batch*seq ≈ 2048 token 时峰值 55.4GiB（安全）
    => batch*seq = 8192 token 时 backward 需要 ~79GiB，**OOM**（b8x2048 / b4x2048 都试过）
    需要更大 token 数时：加 --grad-checkpointing（激活可降到零头），或开
    PYTORCH_ALLOC_CONF=expandable_segments:True 降低碎片（脚本已默认设置）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _pregpu() -> str:
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--gpu="):
            return a.split("=", 1)[1]
    return "1"


os.environ.setdefault("CUDA_VISIBLE_DEVICES", _pregpu())
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# 大块激活/梯度反复分配，关掉 expandable_segments 容易碎片化 OOM
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function, schedule  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/gdf/models/Qwen1.5-MoE-A2.7B-Chat")
    ap.add_argument("--out", default="out/traces/qwen15moe_a27b_step.json")
    ap.add_argument("--gpu", default="1", help="CUDA_VISIBLE_DEVICES 值")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=1024,
                    help="默认 1024：batch*seq<=2048 token 时峰值 ~55GiB，80GB 卡安全；"
                         "batch*seq>=8192 token 的 backward 会 OOM（需 --grad-checkpointing）")
    ap.add_argument("--opt", default="sgd", choices=["sgd", "adamw"],
                    help="adamw 需要 2x fp32 状态（14.3B -> 114GB），80GB 卡必 OOM，默认 sgd")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--no-hooks", action="store_true", help="不加模块级 GT 锚点")
    return ap.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 把配置写进日志：trace 本身不带这些信息，事后对不上是最常见的复现坑
    print(f"[cfg] model={args.model} batch={args.batch} seq={args.seq} "
          f"steps={args.steps} opt={args.opt} dtype={args.dtype} "
          f"ckpt={args.grad_checkpointing} out={out}", flush=True)
    if args.batch * args.seq > 4096 and not args.grad_checkpointing:
        print(f"[warn] batch*seq={args.batch * args.seq} token，"
              f"不做 checkpointing 时 80GB 卡大概率 OOM", flush=True)
    print(f"[env] torch={torch.__version__} cuda={torch.version.cuda} "
          f"visible={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    assert torch.cuda.is_available(), "no CUDA"
    print(f"[gpu] {torch.cuda.get_device_name(0)} "
          f"free={torch.cuda.mem_get_info()[0] / 2**30:.1f}GiB", flush=True)

    dtype = getattr(torch, args.dtype)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = None
    for impl in ("sdpa", "eager"):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=dtype, device_map={"": "cuda:0"},
                attn_implementation=impl, trust_remote_code=False)
            print(f"[load] attn_implementation={impl}", flush=True)
            break
        except Exception as e:  # noqa: BLE001
            print(f"[load] {impl} 失败: {type(e).__name__}: {e}", flush=True)
    assert model is not None, "模型加载失败"
    model.train()
    print(f"[load] {time.time() - t0:.1f}s  params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B "
          f"mem={torch.cuda.memory_allocated() / 2**30:.1f}GiB", flush=True)

    vocab = int(model.config.vocab_size)
    g = torch.Generator(device="cpu").manual_seed(0)
    ids = torch.randint(0, vocab, (args.batch, args.seq), generator=g).cuda()
    labels = ids.clone()
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        print("[cfg] gradient_checkpointing=on", flush=True)
    if args.opt == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, foreach=True)
    print(f"[opt] {type(opt).__name__}", flush=True)

    # 模块级 GT 锚点：只看第 0 层，避免事件爆炸，但足以做真值核对
    anchors = []
    if not args.no_hooks:
        layer0 = model.model.layers[0]
        live = {}

        def _pre(_m, _inp, tag):
            rf = record_function(tag)
            rf.__enter__()
            live[tag] = rf

        def _post(_m, _inp, _outp, tag):
            rf = live.pop(tag, None)
            if rf is not None:
                rf.__exit__(None, None, None)

        for mod, tag in ((layer0.self_attn, "GT::attn"), (layer0.mlp, "GT::moe")):
            mod.register_forward_pre_hook(lambda m, i, tag=tag: _pre(m, i, tag))
            mod.register_forward_hook(lambda m, i, o, tag=tag: _post(m, i, o, tag))
            anchors.append(tag)
        print(f"[hook] GT 锚点: {anchors}", flush=True)

    wait, warmup, active = 1, 1, max(1, args.steps - 2)
    total_steps = wait + warmup + active
    print(f"[prof] schedule(wait={wait}, warmup={warmup}, active={active}) total_steps={total_steps}", flush=True)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=1),
                 with_stack=True, record_shapes=False, profile_memory=False,
                 on_trace_ready=lambda p: p.export_chrome_trace(str(out))) as prof:
        for step in range(total_steps):
            with record_function(f"GT::step{step}"):
                opt.zero_grad(set_to_none=True)
                with record_function(f"GT::fwd{step}"):
                    out_ = model(input_ids=ids, labels=labels)
                    loss = out_.loss
                with record_function(f"GT::bwd{step}"):
                    loss.backward()
                with record_function(f"GT::opt{step}"):
                    opt.step()
                del out_
            prof.step()
            print(f"[step {step}] loss={loss.item():.4f} "
                  f"peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)

    print(f"[trace] {out} size={out.stat().st_size / 2**20:.1f}MB", flush=True)
    ka = prof.key_averages(group_by_stack_n=8)
    top = ka.table(sort_by="self_cuda_time_total", row_limit=25)
    print(top, flush=True)
    # 按 trace 名拆开：同一台机器上多次采集不会互相覆盖
    rep = Path("out/reports")
    rep.mkdir(parents=True, exist_ok=True)
    stem = out.stem
    (rep / f"{stem}.key_averages.txt").write_text(top)
    json.dump([{"key": e.key, "count": e.count,
                "self_cuda_us": e.self_device_time_total,
                "cuda_us": e.device_time_total,
                "self_cpu_us": e.self_cpu_time_total} for e in ka],
              open(rep / f"{stem}.key_averages.json", "w"), indent=1)


if __name__ == "__main__":
    main()
