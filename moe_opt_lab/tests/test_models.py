"""真模型结构的数值一致性测试：patch 前后 logits 必须一致。

用 tiny Qwen2Moe（2 层 / 4 专家 / hidden 64）在 CPU 上跑，秒级完成：
  * grouped 与 HF 原实现 logits 对齐
  * impl="loop" 复刻 HF 路径，作为 logits 一致性的硬门
"""
import torch

from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM

from moeopt.models.qwen_moe_grouped import GroupedQwen2MoeBlock, patch_model
from moeopt.models.qwen_lora_moe import lora_moeify, trainable_parameters


def _tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        max_position_embeddings=64,
    )
    model = Qwen2MoeForCausalLM(cfg).eval()
    return model


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits.clone()


def test_grouped_patch_matches_hf():
    model = _tiny_model()
    ids = torch.randint(0, 128, (2, 16))
    ref = _logits(model, ids)
    n = patch_model(model, impl="grouped", keep_orig=True)
    assert n == 2
    out = _logits(model, ids)
    assert (out - ref).abs().max().item() < 1e-4, (out - ref).abs().max()


def test_loop_impl_reproduces_hf():
    model = _tiny_model(seed=1)
    ids = torch.randint(0, 128, (2, 16))
    ref = _logits(model, ids)
    patch_model(model, impl="loop", keep_orig=True)
    out = _logits(model, ids)
    assert (out - ref).abs().max().item() < 1e-5


def test_grouped_backward_reaches_stacked_weights():
    model = _tiny_model(seed=2)
    patch_model(model, impl="grouped")
    ids = torch.randint(0, 128, (2, 8))
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    grads = [(n, p.grad) for n, p in model.named_parameters() if n.endswith(("gate_up", "down"))]
    assert grads, "没有找到 stacked 专家参数"
    assert all(g is not None and torch.isfinite(g).all() for _, g in grads)


def test_lora_moe_trainable_params_are_complete():
    """回归测试：LoRAMoE 的可训练参数必须被 expert_params() 全覆盖。

    曾经踩过的坑：端到端对比用 `".gate."` 过滤 state_dict 做权重快照，
    漏掉了名字是 `base_gate.weight` 的参数，导致三种实现其实不是从同一权重出发，
    loss 差了 1.8 —— 这个测试把"参数集合完整"钉死。
    """
    from moeopt.models.qwen_lora_moe import freeze_all

    model = _tiny_model(seed=4)
    lora_moeify(model, num_experts=4, rank=8, top_k=2, r_pad=32, impl="pad", keep_shared=True)
    freeze_all(model)
    params = trainable_parameters(model, "lora")
    for p in params:
        p.requires_grad_(True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert len(trainable) == len(params), (len(trainable), len(params))
    assert any("base_gate" in n for n in trainable), "base_gate 没有被当成可训练参数"


def test_lora_moeify_keeps_model_runnable():
    model = _tiny_model(seed=3)
    stats = lora_moeify(model, num_experts=4, rank=8, top_k=2, r_pad=32, impl="pad")
    assert stats["replaced_layers"] == 2
    ids = torch.randint(0, 128, (2, 8))
    for impl in ("loop", "grouped", "pad"):
        for m in model.modules():
            if hasattr(m, "impl") and m.__class__.__name__ == "LowRankMoE":
                m.impl = impl
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        assert torch.isfinite(out.loss)
    assert trainable_parameters(model, "lora"), "LoRAMoE 可训练参数为空"
