"""FFN 维度的零填充（数学等价变换）。

问题：diff-pruning 剪枝后 FFN 隐藏维是 3379（奇数）。
     ORT 4bit 权重-only 量化（MatMulNBits）要求 `block_size` 是 **>=16 的 2 的幂**，
     3379 无法整除 16/32/64/128/256，会导致最后一个 block 只有半块、kernel 走低效路径。
方案：把 FFN 的 in/out 维一起零填充到 3392 = 53*64。
      - 第一层 Linear 追加零行（多输出零通道，gelu(0)=0）
      - 第二层 Linear 追加零列（对应通道权重为 0）
      => y = W2 @ gelu(W1 @ x) 前后逐位相等，零精度损失。
"""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F  # noqa: F401  (保留以便调试时手算等价性)

from .utils import LOG


def _next_multiple(value: int, block: int) -> int:
    return (value + block - 1) // block * block


def pad_ffn_to_alignment(
    module: torch.nn.Module,
    block_size: int = 64,
    verify: bool = True,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """把每个 block 的 FFN 隐藏维零填充到 block_size 的整数倍（就地修改）。"""
    if block_size < 16 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size 必须是 >=16 的 2 的幂，收到 {block_size}")

    report: Dict[str, Any] = {"block_size": block_size, "padded_blocks": [], "max_abs_diff": 0.0}

    for idx, blk in enumerate(module.transformer_blocks):
        first = blk.ff.net[0].proj  # GELU/GEGLU 的投影层：Linear(hidden -> ff_inner)
        last = blk.ff.net[2]  # 输出投影：Linear(ff_inner -> hidden)

        ff_inner = int(first.weight.shape[0])
        if ff_inner % block_size == 0:
            continue
        new_inner = _next_multiple(ff_inner, block_size)
        pad = new_inner - ff_inner

        w1, b1 = first.weight.detach(), first.bias.detach() if first.bias is not None else None
        w2, b2 = last.weight.detach(), last.bias.detach() if last.bias is not None else None
        if w2.shape[1] != ff_inner:
            raise RuntimeError(
                f"block {idx}: ff.net[0].proj 输出维 {ff_inner} 与 ff.net[2] 输入维 {w2.shape[1]} 不一致，"
                "说明不是标准的 FeedForward 结构"
            )

        if verify and b1 is not None:
            x = torch.randn(2, first.weight.shape[1], dtype=dtype)
            with torch.no_grad():
                ref = torch.nn.functional.linear(
                    torch.nn.functional.gelu(
                        torch.nn.functional.linear(x, w1.to(dtype), b1.to(dtype))
                    ),
                    w2.to(dtype),
                    b2.to(dtype) if b2 is not None else None,
                )

        # W1: 追加零行（输出维度变长）；bias 追加零；W2: 追加零列（输入维度变长）
        new_w1 = torch.cat([w1, w1.new_zeros((pad, w1.shape[1]))], dim=0).contiguous()
        new_b1 = torch.cat([b1, b1.new_zeros(pad)], dim=0).contiguous() if b1 is not None else None
        new_w2 = torch.cat([w2, w2.new_zeros((w2.shape[0], pad))], dim=1).contiguous()

        first.weight = torch.nn.Parameter(new_w1, requires_grad=False)
        if new_b1 is not None:
            first.bias = torch.nn.Parameter(new_b1, requires_grad=False)
        first.out_features = new_inner
        first.in_features = int(new_w1.shape[1])

        last.weight = torch.nn.Parameter(new_w2, requires_grad=False)
        if b2 is not None:
            last.bias = torch.nn.Parameter(b2.contiguous(), requires_grad=False)
        last.in_features = new_inner
        last.out_features = int(new_w2.shape[0])

        if verify and b1 is not None:
            with torch.no_grad():
                out = torch.nn.functional.linear(
                    torch.nn.functional.gelu(
                        torch.nn.functional.linear(x, first.weight.to(dtype), first.bias.to(dtype))
                    ),
                    last.weight.to(dtype),
                    last.bias.to(dtype) if last.bias is not None else None,
                )
            diff = float((out - ref).abs().max())
            report["max_abs_diff"] = max(report["max_abs_diff"], diff)
            if diff > 1e-5:
                raise RuntimeError(f"block {idx} 填充后数值不等价（max|diff|={diff}）")

        report["padded_blocks"].append(
            {"index": idx, "from": ff_inner, "to": new_inner, "pad": pad}
        )

    if report["padded_blocks"]:
        LOG.info(
            "padded %d blocks -> multiple of %d (max|diff|=%.3e)",
            len(report["padded_blocks"]),
            block_size,
            report["max_abs_diff"],
        )
    else:
        LOG.info("all FFN dims already aligned to %d, nothing to pad", block_size)
    return report


def describe_alignment(module: torch.nn.Module, block_size: int = 64) -> List[Dict[str, Any]]:
    rows = []
    for idx, blk in enumerate(module.transformer_blocks):
        dim = int(blk.ff.net[0].proj.weight.shape[0])
        rows.append(
            {
                "index": idx,
                "ff_inner": dim,
                "aligned": dim % block_size == 0,
                "blocks": dim / block_size,
            }
        )
    return rows
