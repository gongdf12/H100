"""多卡/DeepSpeed 配置的单元测试（CPU 可跑，不依赖 GPU 与 deepspeed 二进制）。

重点钉住两件容易出错的事：
  * ZeRO 配置在 stage2 必须只 offload 优化器、在 stage3 才允许 offload 参数；
  * `agree()` 的语义是"任一卡失败即全体失败"，扫描才不会不同步。
"""
import torch

from moeopt.parallel import ds_zero


def test_zero_config_stage2_shape():
    cfg = ds_zero.zero_config(world_size=2, micro_batch=5, stage=2)
    zero = cfg["zero_optimization"]
    assert zero["stage"] == 2
    assert zero["offload_optimizer"]["device"] == "cpu"
    assert "offload_param" not in zero, "stage2 不应 offload 参数（否则每层都要从 CPU 搬）"
    # DeepSpeed 从**顶层**配置读这个开关（runtime/config.py 的 DeepSpeedConfig.__init__
    # 用 param_dict 顶层取值），放进 zero_optimization 里会被静默忽略
    assert cfg["zero_force_ds_cpu_optimizer"] is False, "必须允许传 torch AdamW，避免 JIT 编译 CPUAdam"
    assert "zero_force_ds_cpu_optimizer" not in zero
    assert cfg["train_batch_size"] == 10
    assert cfg["bf16"]["enabled"] is True


def test_zero_config_stage3_offload_param():
    cfg = ds_zero.zero_config(world_size=2, micro_batch=1, stage=3, offload_param=True)
    zero = cfg["zero_optimization"]
    assert zero["offload_param"]["device"] == "cpu"
    assert zero["stage3_gather_16bit_weights_on_model_save"] is False


def test_agree_single_process_is_identity():
    assert ds_zero.agree([1, 0, 1]) == [1, 0, 1]
    assert ds_zero.agree([1]) == [1]


def test_fingerprint_stable_and_cheap():
    ps = [torch.nn.Parameter(torch.arange(4, dtype=torch.float32)),
          torch.nn.Parameter(torch.zeros(3)),
          torch.nn.Parameter(torch.ones(2))]
    fp = ds_zero.fingerprint(ps)
    assert len(fp) == 3 and fp[0] == 6.0 and fp[-1] == 2.0
    assert ds_zero.fingerprint([]) == []
