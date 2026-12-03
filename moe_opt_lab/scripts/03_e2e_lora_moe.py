"""03 —— LoRAMoE 端到端：真实 Qwen1.5-MoE 的注意力/shared expert 保留，
稀疏专家换成「小 rank、少专家」低秩专家（E=4, r=16），对比三种实现的 tok/s。

同一进程内切换实现（参数完全一致，先快照再恢复），因此三个数字是同权重、同数据、
同 warmup/iters 的可比值；前 3 步 loss 用于验证三条路径数值一致。
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from moeopt.bench import cuda_time, env_info, peak_mem, tokens_per_s, write_json  # noqa: E402
from moeopt.kernels.lora_experts import LowRankMoE  # noqa: E402
from moeopt.models.qwen_lora_moe import freeze_all, lora_moeify, trainable_parameters  # noqa: E402

DEFAULT_MODEL = "/home/gdf/models/Qwen1.5-MoE-A2.7B-Chat"


def load_model(path: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=None, low_cpu_mem_usage=True
    )
    return model.cuda().train()


def set_impl(model, impl: str) -> None:
    for m in model.modules():
        if isinstance(m, LowRankMoE):
            m.impl = impl


def make_batch(batch: int, seq: int, vocab: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, seq), generator=g).cuda()
    return ids, ids.clone()



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--impls", default="loop,grouped,pad")
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--r-pad", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--capacity-factor", type=float, default=None,
                        help="pad 路径的静态 capacity 系数（默认 None = 精确 capacity）")
    parser.add_argument("--scan-batches", default="1,2,4,8")
    parser.add_argument("--out", default=str(ROOT / "results" / "e2e_lora_moe.json"))
    args = parser.parse_args()

    info = env_info()
    torch.manual_seed(0)
    model = load_model(args.model)

    torch.manual_seed(1234)  # LoRAMoE 初始化固定，保证三种实现同权重
    stats = lora_moeify(
        model, num_experts=args.experts, rank=args.rank, top_k=args.topk,
        r_pad=args.r_pad, impl="loop",
    )
    freeze_all(model)
    params = trainable_parameters(model, "lora")
    for p in params:
        p.requires_grad_(True)
    for m in model.modules():
        if isinstance(m, LowRankMoE):
            m.capacity_factor = args.capacity_factor
            m.track_drop = args.capacity_factor is not None
    # 快照「所有可训练参数」：按 requires_grad 精确取，避免漏掉 base_gate 这类名字
    # 不匹配过滤器的参数（曾因此导致三种实现不是从同一权重出发）。
    snapshot = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    named = dict(model.named_parameters())

    def restore():
        """把可训练参数恢复到同一初始点，并断言恢复成功（否则三种实现不可比）。"""
        with torch.no_grad():
            for k, v in snapshot.items():
                named[k].data.copy_(v)
        for k, v in snapshot.items():
            assert torch.equal(named[k].data, v), f"restore 失败: {k}"

    opt = torch.optim.SGD(params, lr=args.lr)
    vocab = model.config.vocab_size
    ids, labels = make_batch(args.batch, args.seq, vocab)

    results = []
    for impl in args.impls.split(","):
        restore()
        set_impl(model, impl)
        opt.zero_grad(set_to_none=True)

        def step():
            out = model(input_ids=ids, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return out.loss.detach()

        losses = [round(float(step()), 6) for _ in range(3)]
        torch.cuda.synchronize()

        mem = peak_mem(step, reset=True)
        timing = cuda_time(step, warmup=args.warmup, iters=args.iters)
        drop = 0.0
        if impl == "pad":
            drops = [m.last_drop_fraction for m in model.modules() if isinstance(m, LowRankMoE)]
            drop = float(sum(drops) / max(len(drops), 1))

        results.append(
            {
                "impl": impl, "batch": args.batch, "seq": args.seq,
                "tokens_per_iter": args.batch * args.seq,
                "ms_per_iter_median": timing["ms_median"],
                "ms_per_iter_p10": timing["ms_p10"], "ms_per_iter_p90": timing["ms_p90"],
                "tokens_per_s": tokens_per_s(args.batch * args.seq, timing["ms_median"]),
                "peak_mem_gib": round(mem["peak_gib"], 2),
                "first3_losses": losses, "drop_fraction": round(drop, 4),
                "warmup": args.warmup, "iters": args.iters,
            }
        )
        print(f"[{impl:8s}] {timing['ms_median']:.1f} ms/iter  "
              f"{results[-1]['tokens_per_s']:.1f} tok/s  peak={mem['peak_gib']:.1f} GiB  "
              f"losses={losses}  drop={drop:.3f}", flush=True)

    scans = []
    for batch in [int(b) for b in args.scan_batches.split(",") if b]:
        for impl in args.impls.split(","):
            set_impl(model, impl)
            ids, labels = make_batch(batch, args.seq, vocab)
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                out = model(input_ids=ids, labels=labels)
                out.loss.backward()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                scans.append({"batch": batch, "impl": impl, "ok": True,
                              "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                scans.append({"batch": batch, "impl": impl, "ok": False, "peak_mem_gib": None})

    write_json(
        args.out,
        {
            "env": info, "config": vars(args), "model_stats": stats,
            "trainable_params": sum(p.numel() for p in params),
            "impls": results, "batch_scan": scans,
        },
    )
    base = next(r for r in results if r["impl"] == "loop")["ms_per_iter_median"]
    for r in results:
        print(f"[ratio vs loop] {r['impl']:8s} {base / r['ms_per_iter_median']:.2f}x")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
