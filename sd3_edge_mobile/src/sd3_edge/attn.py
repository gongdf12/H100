"""ONNX 友好型 attention 实现（SD3 的 **joint attention**）。

⚠ 关键事实（diffusers 0.36 源码核实）：
    SD3Transformer2DModel 的每个 block 用 `JointAttnProcessor2_0`，不是 `AttnProcessor2_0`。
    区别很大：
        * query/key/value 来自 **hidden_states**（image 流），
          context 流另外走 `attn.add_q_proj/add_k_proj/add_v_proj`；
        * 两流在 **seq 维拼接** 后做一次完整注意力，再按 `residual.shape[1]` 拆回两条流；
        * context 那条流还要过 `attn.to_add_out`（最后一块 context_pre_only=True 时为 None）；
        * 返回 **两个张量** `(hidden_states, encoder_hidden_states)`。
    如果按 cross-attention 去理解（把 encoder_hidden_states 当 k/v），形状能对上但数学完全错。

这里把注意力核心显式展开成 matmul / softmax / matmul（等价于 SDPA 的 math backend），
好处是导出后没有不透明算子、QKV 与输出投影都是纯 `MatMul`，可被 4bit 量化覆盖。
"""
from __future__ import annotations

import math
from typing import Any, Optional

import torch

from .utils import LOG


class OnnxAttentionProcessor:
    """`JointAttnProcessor2_0` 的等价实现（纯 matmul/softmax，可被 ONNX 与 4bit 覆盖）。"""

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if getattr(attn, "spatial_norm", None) is not None:
            raise NotImplementedError("SD3 不使用 spatial_norm，遇到即说明模型结构不符预期")
        if getattr(attn, "group_norm", None) is not None:
            raise NotImplementedError("SD3 不使用 attention 内 group_norm")

        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]  # JointAttnProcessor2_0 用 residual.shape[1]，等价
        heads = int(attn.heads)

        # ---- image 流投影 ----
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        inner_dim = key.shape[-1]
        head_dim = inner_dim // heads

        query = query.view(batch_size, -1, heads, head_dim)
        key = key.view(batch_size, -1, heads, head_dim)
        value = value.view(batch_size, -1, heads, head_dim)
        # 与 JointAttnProcessor2_0 一致：qk-norm 在拆头之后、拼接之前作用
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # ---- context 流投影（add_* 是独立的一套权重）----
        context_out: Optional[torch.Tensor] = None
        if encoder_hidden_states is not None:
            c_query = attn.add_q_proj(encoder_hidden_states).view(batch_size, -1, heads, head_dim)
            c_key = attn.add_k_proj(encoder_hidden_states).view(batch_size, -1, heads, head_dim)
            c_value = attn.add_v_proj(encoder_hidden_states).view(batch_size, -1, heads, head_dim)
            if getattr(attn, "norm_added_q", None) is not None:
                c_query = attn.norm_added_q(c_query)
            if getattr(attn, "norm_added_k", None) is not None:
                c_key = attn.norm_added_k(c_key)
            query = torch.cat([query, c_query], dim=1)
            key = torch.cat([key, c_key], dim=1)
            value = torch.cat([value, c_value], dim=1)

        # ---- (B, L, H, D) -> (B, H, L, D)，4D 上的 MatMul 在 ONNX 里就是批量矩阵乘 ----
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)

        scale = 1.0 / math.sqrt(head_dim)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if attention_mask is not None:
            mask = attention_mask
            if mask.ndim == 2:  # (B, Lk) -> (B, 1, 1, Lk)
                mask = mask.view(batch_size, 1, 1, -1)
            elif mask.ndim == 3:
                mask = mask.unsqueeze(1)
            scores = scores + mask.to(scores.dtype)
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v)

        out = out.transpose(1, 2).reshape(batch_size, -1, heads * head_dim)

        # ---- 拆回两条流 ----
        if encoder_hidden_states is not None:
            out, context_out = out[:, :seq_len], out[:, seq_len:]
            if not attn.context_pre_only:
                context_out = attn.to_add_out(context_out)

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if encoder_hidden_states is not None:
            return out, context_out
        return out


def set_onnx_attn_processors(module: torch.nn.Module) -> int:
    """把模块内所有 diffusers Attention 换成 OnnxAttentionProcessor，返回替换个数。"""
    try:
        from diffusers.models.attention_processor import Attention
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("需要 diffusers 才能安装 attention processor") from exc

    count = 0
    for sub in module.modules():
        if isinstance(sub, Attention):
            sub.set_processor(OnnxAttentionProcessor())
            count += 1
    LOG.info("installed OnnxAttentionProcessor on %d attention modules", count)
    if count == 0:
        raise RuntimeError("没有找到任何 diffusers Attention 模块，模型结构可能不符合预期")
    return count


def assert_processors_installed(module: torch.nn.Module) -> None:
    bad = [
        name
        for name, sub in module.named_modules()
        if sub.__class__.__name__ == "Attention"
        and not isinstance(getattr(sub, "processor", None), OnnxAttentionProcessor)
    ]
    if bad:
        raise RuntimeError(f"以下 attention 仍是原生 processor: {bad[:5]} ...")
