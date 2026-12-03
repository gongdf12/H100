"""02 —— 标准 MoE 端到端：HF 逐专家（60 专家 × 3 小 GEMM/层）vs grouped GEMM。

用法（两个进程分别跑，避免一份模型两份专家权重）：
    CUDA_VISIBLE_DEVICES=1 python scripts/02_e2e_standard_moe.py --impl hf
    CUDA_VISIBLE_DEVICES=1 python scripts/02_e2e_standard_moe.py --impl grouped

记录：前 3 步 loss（跨实现对齐，容差 1e-3）、warmup 3 + 20 iter 的每步时间中位数、
tokens/s、峰值显存、单步 kernel 数与 <5us kernel 数、可选的最大 batch 扫描。
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from moeopt.bench import cuda_time, env_info, tokens_per_s, write_json  # noqa: E402
from moeopt.models.qwen_moe_grouped import patch_model  # noqa: E402

DEFAULT_MODEL = "/home/gdf/models/Qwen1.5-MoE-A2.7B-Chat"


def load_model(path: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=None, low_cpu_mem_usage=True
    )
    return model.cuda().train()


def make_batch(batch: int, seq: int, vocab: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, seq), generator=g).cuda()
    return ids, ids.clone()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--impl", choices=["hf", "grouped"], default="grouped")
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4, help="SGD lr：太大(1e-2)会让 14B 模型 3 步内发散，"
                                                              "跨实现 loss 轨迹就没法比了")
    parser.add_argument("--scan-max", type=int, default=0, help=">0 时扫描可行最大 batch 到该值")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = args.out or str(ROOT / "results" / f"e2e_standard_{args.impl}.json")
    info = env_info()
    torch.manual_seed(0)
    model = load_model(args.model)
    patched = 0
    if args.impl == "grouped":
        patched = patch_model(model, impl="grouped")
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.SGD(params, lr=args.lr)
    vocab = model.config.vocab_size

    ids, labels = make_batch(args.batch, args.seq, vocab)

    def step():
        out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return out.loss.detach()

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    losses = []
    for _ in range(3):
        losses.append(round(float(step()), 6))
    torch.cuda.synchronize()
    peak_after_steps = torch.cuda.max_memory_allocated() / 2**30

    stats = cuda_time(step, warmup=args.warmup, iters=args.iters)
    tokens = args.batch * args.seq
    result = {
        "env": info,
        "impl": args.impl,
        "patched_layers": patched,
        "batch": args.batch,
        "seq": args.seq,
        "tokens_per_iter": tokens,
        "trainable_params": n_params,
        "ms_per_iter_median": stats["ms_median"],
        "ms_per_iter_p10": stats["ms_p10"],
        "ms_per_iter_p90": stats["ms_p90"],
        "tokens_per_s": tokens_per_s(tokens, stats["ms_median"]),
        "peak_mem_gib": peak_after_steps,
        "first3_losses": losses,
        "warmup": args.warmup,
        "iters": args.iters,
    }

    # 单步 kernel 统计：HF 路径每层 180 个小 GEMM，是「kernel 数爆炸」的直接证据
    from torch.profiler import ProfilerActivity, profile

    step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    rows = [e for e in prof.key_averages() if e.device_time_total > 0]
    result["kernel_stats"] = {
        "total_kernels": sum(e.count for e in rows),
        "kernels_under_5us": sum(e.count for e in rows if e.device_time_total / max(e.count, 1) < 5.0),
        "cuda_total_us": sum(e.device_time_total for e in rows),
        "top": [
            {"kernel": e.key[:80], "calls": e.count, "cuda_us": round(e.device_time_total, 1)}
            for e in sorted(rows, key=lambda e: -e.device_time_total)[:10]
        ],
    }

    if args.scan_max > 0:
        scan = []
        for batch in [1, 2, 3, 4, 5, 6, 7, 8][: args.scan_max]:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                ids, labels = make_batch(batch, args.seq, vocab)
                step()
                torch.cuda.synchronize()
                scan.append(
                    {"batch": batch, "ok": True, "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                scan.append({"batch": batch, "ok": False, "peak_mem_gib": None})
                break
        result["batch_scan"] = scan
        result["max_batch_ok"] = max((r["batch"] for r in scan if r["ok"]), default=0)

    write_json(out_path, result)
    print(f"[{args.impl}] batch={args.batch} seq={args.seq} "
          f"{stats['ms_median']:.1f} ms/iter  {result['tokens_per_s']:.1f} tok/s  "
          f"peak={peak_after_steps:.1f} GiB  kernels={result['kernel_stats']['total_kernels']} "
          f"(<5us {result['kernel_stats']['kernels_under_5us']})  losses={losses}")
    if args.scan_max:
        print(f"[{args.impl}] max_batch_ok={result.get('max_batch_ok')}")
    print(f"[out] {out_path}")


if __name__ == "__main__":
    main()
