"""把 Qwen1.5-MoE 改造成 LoRAMoE：真实的 attention / embedding / shared expert 全部保留，
只把稀疏专家换成「小 rank、少专家」的低秩专家，从而在同一台真机上复现
loop（逐专家）/ grouped（变长分组）/ weight-pad 三种实现的口径差异。

    y = shared_expert(x)·σ(gate_s(x))  +  Σ_{i∈topk} w_i · B_i·silu(A_i·x)

shared expert 保留真实权重并**冻结**（LoRAMoE 微调只训练低秩专家 + 路由），
这样端到端 tok/s 里仍然包含真实模型的注意力与 shared FFN 开销。
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ..kernels.lora_experts import LowRankMoE


def lora_moeify(
    model,
    num_experts: int = 4,
    rank: int = 16,
    top_k: int = 2,
    r_pad: int = 64,
    impl: str = "pad",
    keep_shared: bool = True,
) -> Dict[str, int]:
    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device
    hidden = model.config.hidden_size
    replaced = 0
    for layer in model.model.layers:
        block = layer.mlp
        if block.__class__.__name__ != "Qwen2MoeSparseMoeBlock":
            continue
        base = block.shared_expert if keep_shared else None
        layer.mlp = LowRankMoE(
            hidden,
            num_experts=num_experts,
            rank=rank,
            top_k=top_k,
            r_pad=r_pad,
            impl=impl,
            base=base,
            base_gate=keep_shared,
            dtype=dtype,
            device=device,
        )
        replaced += 1
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in trainable_parameters(model, "lora"))
    return {
        "replaced_layers": replaced,
        "total_params": total,
        "lora_trainable_params": trainable,
    }


def trainable_parameters(model, mode: str = "lora") -> List[nn.Parameter]:
    if mode == "all":
        return [p for p in model.parameters() if p.requires_grad]
    params: List[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, LowRankMoE):
            params.extend(m.expert_params())
    return params


def freeze_all(model) -> None:
    for p in model.parameters():
        p.requires_grad_(False)
