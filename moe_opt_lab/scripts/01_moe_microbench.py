"""01 —— E×r 扫描：同一份低秩专家权重，三种实现（loop / grouped / pad）的交叉点。

这张矩阵是「非标（小 rank、少专家）用 Weight Pad、标准（多专家、大 GEMM）用 Grouped」
这条结论的硬证据：每个 (E, r) 单元格给出两种实现的延迟比，交叉点一眼可见。

口径：
  * tokens = 2048（= batch 4 × seq 512），top_k = 2 → 专家矩阵乘的行数 M = 4096；
  * 路由**故意不均衡**（专家 logit 加偏置），因为真实 router 从不均衡；
  * 三种实现用**同一条路由**，且每个配置都校验三者输出一致（否则比例没意义）；
  * CUDA event，warmup 3 + 20 次取中位数。
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from moeopt.bench import cuda_time, env_info, md_table, tokens_per_s, write_json  # noqa: E402
from moeopt.kernels.lora_experts import LowRankMoE  # noqa: E402

EXPERTS = [2, 4, 8, 16, 60]
RANKS = [8, 16, 32, 64, 128]
IMPLS = ["loop", "grouped", "pad"]


def make_routing(tokens: int, num_experts: int, top_k: int, mode: str = "imbalanced", seed: int = 0):
    """两种路由分布：

    * ``imbalanced``：给每个专家加线性偏置（真实 router 的倾斜分布，max/mean≈1.9）；
      pad 只能用「精确 capacity = max(counts)」，因此必须付一次 host 同步（.item()）。
    * ``balanced``：均匀路由（训练里加了 load-balancing loss 后的常见形态）；
      pad 可以用 **静态 capacity = ceil(M/E)**，完全不碰 host 同步、也不丢 token。
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(tokens, num_experts, device="cuda", generator=g)
    if mode == "imbalanced":
        logits = logits + torch.linspace(1.8, -1.8, num_experts, device="cuda")
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    w, idx = torch.topk(probs, top_k, dim=-1)
    w = (w / w.sum(-1, keepdim=True)).to(torch.bfloat16)
    return idx, w




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=2048, help="Qwen1.5-MoE 的 hidden_size")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "results" / "moe_microbench.json"))
    args = parser.parse_args()

    info = env_info()
    torch.manual_seed(0)
    x = torch.randn(args.tokens, args.hidden, device="cuda", dtype=torch.bfloat16) * 0.02

    rows: List[Dict] = []
    for routing in ("imbalanced", "balanced"):
        for num_experts in EXPERTS:
            idx, w = make_routing(args.tokens, num_experts, args.topk, mode=routing)
            counts = torch.bincount(idx.reshape(-1), minlength=num_experts)
            skew = float(counts.max().item() / counts.float().mean().item())
            # 均衡路由时用静态 capacity（不付 host 同步）；倾斜路由用精确 capacity（不丢 token）
            cap_factor = 1.0 if routing == "balanced" else None
            for rank in RANKS:
                r_pad = max(64, rank)
                model = LowRankMoE(
                    args.hidden, num_experts=num_experts, rank=rank, top_k=args.topk,
                    r_pad=r_pad, impl="loop", capacity_factor=cap_factor, dtype=torch.bfloat16,
                )
                with torch.no_grad():
                    model.pad_experts.a[:, :, :rank].normal_(0, 0.02)
                    model.pad_experts.b[:, :rank, :].normal_(0, 0.02)
                outs = {}
                for impl in IMPLS:
                    fn = getattr(model, f"_{impl}")
                    with torch.no_grad():
                        outs[impl] = fn(x, idx, w)
                    drop = getattr(model, "last_drop_fraction", 0.0) if impl == "pad" else 0.0
                    stats = cuda_time(lambda f=fn: f(x, idx, w), warmup=args.warmup, iters=args.iters)
                    rows.append(
                        {
                            "routing": routing, "num_experts": num_experts, "rank": rank,
                            "r_pad": r_pad, "impl": impl, "m_rows": int(idx.numel()),
                            "ms_median": stats["ms_median"], "ms_p10": stats["ms_p10"],
                            "ms_p90": stats["ms_p90"], "drop_fraction": round(drop, 4),
                            "tokens_per_s": tokens_per_s(args.tokens, stats["ms_median"]),
                            "count_skew": round(skew, 2),
                        }
                    )
                ref = outs["loop"]
                maxdiff = {impl: float((outs[impl].float() - ref.float()).abs().max().item()) for impl in IMPLS}
                for row in rows[-len(IMPLS) :]:
                    row["maxdiff_vs_loop"] = round(maxdiff[row["impl"]], 6)
                summary = " ".join(f"{i}={rows[-len(IMPLS) + j]['ms_median']:.3f}ms" for j, i in enumerate(IMPLS))
                print(f"[{routing:10s}] E={num_experts:3d} r={rank:3d} skew={skew:.2f} {summary} "
                      f"maxdiff(pad)={maxdiff['pad']:.4f}", flush=True)

    matrix = build_matrix(rows)
    write_json(args.out, {"env": info, "config": vars(args), "rows": rows, "matrix": matrix})
    write_markdown(matrix)
    for routing in ("imbalanced", "balanced"):
        single = next(m for m in matrix if m["E"] == 4 and m["r"] == 16 and m["routing"] == routing)
        print(f"[单点 E=4 r=16 {routing:10s}] loop={single['loop_ms']:.3f}ms "
              f"pad={1 / single['pad_x']:.2f}x grouped={1 / single['grouped_x']:.2f}x "
              f"winner={single['winner']} drop={single['pad_drop']:.3f}")
    print(f"[out] {args.out}")


def build_matrix(rows: List[Dict]) -> List[Dict]:
    table: Dict[str, Dict[str, float]] = {}
    for row in rows:
        key = f"{row['routing']}_E{row['num_experts']}_r{row['rank']}"
        table.setdefault(key, {})[row["impl"]] = row
    matrix = []
    for routing in ("imbalanced", "balanced"):
        for num_experts in EXPERTS:
            for rank in RANKS:
                cell = table[f"{routing}_E{num_experts}_r{rank}"]
                loop_ms = cell["loop"]["ms_median"]
                matrix.append(
                    {
                        "routing": routing, "E": num_experts, "r": rank, "loop_ms": loop_ms,
                        "grouped_x": cell["grouped"]["ms_median"] / loop_ms,
                        "pad_x": cell["pad"]["ms_median"] / loop_ms,
                        "pad_drop": cell["pad"]["drop_fraction"],
                        "winner": "pad" if cell["pad"]["ms_median"] < cell["grouped"]["ms_median"] else "grouped",
                    }
                )
    return matrix


def write_markdown(matrix: List[Dict]) -> None:
    md = ["# E×r 交叉点（相对逐专家 loop 的加速比；>1 即更快）"]
    heads = ["E \\ r"] + [f"r={r}" for r in RANKS]
    for routing, label in (("imbalanced", "倾斜路由（pad 用精确 capacity）"),
                           ("balanced", "均衡路由（pad 用静态 capacity）")):
        md.append(f"\n## {label}\n")
        for name, key in (("Weight Pad", "pad_x"), ("Grouped GEMM", "grouped_x")):
            md.append(f"\n**{name}**\n")
            body = []
            for num_experts in EXPERTS:
                line = {"E \\ r": num_experts}
                for rank in RANKS:
                    row = next(m for m in matrix if m["routing"] == routing and m["E"] == num_experts and m["r"] == rank)
                    line[f"r={rank}"] = f"{1 / row[key]:.2f}x"
                body.append(line)
            md.append(md_table(body, heads))
        md.append("\n**赢家**\n")
        body = []
        for num_experts in EXPERTS:
            line = {"E \\ r": num_experts}
            for rank in RANKS:
                row = next(m for m in matrix if m["routing"] == routing and m["E"] == num_experts and m["r"] == rank)
                line[f"r={rank}"] = row["winner"]
            body.append(line)
        md.append(md_table(body, heads))
    (ROOT / "results" / "moe_microbench.md").write_text("\n".join(md) + "\n")



if __name__ == "__main__":
    main()
