"""DeepSpeed ZeRO 封装：让"全参 AdamW 训练"在 2×H100 上跑得起来，从而把显存天花板从
"参数+梯度+优化器状态"变回"激活"。

为什么必须引入它：Qwen1.5-MoE 有 14.32B 参数，AdamW 全参训练的显存账是
    参数 bf16 26.7GiB + 梯度 bf16 26.7GiB + fp32 master 53.3GiB + m,v 106.7GiB
    ≈ 213GiB / 单卡 —— 80GiB 卡上根本不可能，之前只能退化成 SGD(无动量) 才测得动。
ZeRO 把这些状态按 world_size 切开并（可选）offload 到 CPU：
    stage 2 + offload_optimizer：卡上只剩 bf16 参数(每卡一份复制)，≈ 27GiB（本机实测
        27.25GiB；梯度按 bucket reduce-scatter 后立刻拷进 CPU 固定页，卡上不留常驻梯度）
    stage 3 + offload_optimizer：参数也切分，≈ 14GiB
于是 80GiB 卡上还剩 50GiB 以上给激活 —— 激活/碎片差异才可能成为天花板，5→8 这个
"batch 上限提升"才有得测（实测：固定 27.3GiB + 每 token ~5.8MB 激活）。
"""
from __future__ import annotations

import datetime
import os
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist


def dist_env() -> Dict[str, int]:
    """torchrun / deepspeed launcher 都会写好这四个环境变量。"""
    return {
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "rank": int(os.environ.get("RANK", "0")),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
    }


def init_dist(timeout_s: int = 180) -> Dict[str, int]:
    """初始化 NCCL 进程组并绑定当前进程的 GPU。

    timeout 特意调小：单卡 OOM 时另一张卡的梯度 all-reduce 会等在那里，
    默认 30 分钟会挂死整条流水线；180s 足够正常 step，异常时也能快速失败。
    """
    env = dist_env()
    if env["world_size"] > 1 and not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29591")
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=timeout_s))
    if torch.cuda.is_available():
        torch.cuda.set_device(env["local_rank"])
    env["device_index"] = torch.cuda.current_device() if torch.cuda.is_available() else -1
    env["device_name"] = torch.cuda.get_device_name(env["device_index"]) if env["device_index"] >= 0 else "cpu"
    return env


def is_main() -> bool:
    return dist_env()["rank"] == 0


def zero_config(
    world_size: int,
    micro_batch: int = 1,
    stage: int = 2,
    offload_optimizer: bool = True,
    offload_param: bool = False,
    grad_accum: int = 1,
) -> Dict[str, Any]:
    """ZeRO 配置。优化器由调用方以 torch.optim.AdamW 传入（见 `zero_force_ds_cpu_optimizer`）。

    `zero_force_ds_cpu_optimizer=False` 是关键：offload 时 DeepSpeed 默认会换成它自己的
    DeepSpeedCPUAdam（首次使用要 JIT 编译 C++ 扩展），关掉它就能用普通 torch 优化器
    在 CPU 侧更新，省掉编译依赖，任何环境都能复现。
    """
    zero: Dict[str, Any] = {
        "stage": stage,
        "reduce_bucket_size": 5e8,
        "allgather_bucket_size": 5e8,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "round_robin_gradients": True,
    }
    if offload_optimizer:
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
    if stage == 3:
        zero["stage3_prefetch_bucket_size"] = "auto"
        zero["stage3_param_persistence_threshold"] = "auto"
        zero["stage3_max_live_parameters"] = 1e9
        zero["stage3_max_reuse_distance"] = 1e9
        zero["stage3_gather_16bit_weights_on_model_save"] = False
        if offload_param:
            zero["offload_param"] = {"device": "cpu", "pin_memory": True}
    return {
        "train_batch_size": micro_batch * max(1, world_size) * grad_accum,
        "train_micro_batch_size_per_gpu": micro_batch,
        "gradient_accumulation_steps": grad_accum,
        "bf16": {"enabled": True},
        "zero_optimization": zero,
        # 顶层键（不是 zero_optimization 里的）：关掉"offload 时必须用 DeepSpeedCPUAdam"，
        # 这样才能直接用 torch.optim.AdamW，省掉 JIT 编译 C++ 扩展的依赖
        "zero_force_ds_cpu_optimizer": False,
        "steps_per_print": 10**9,
        "wall_clock_breakdown": False,
        "gradient_clipping": 0.0,
    }


def wrap(model: torch.nn.Module, params: List[torch.nn.Parameter], config: Dict[str, Any],
         optimizer: Optional[torch.optim.Optimizer] = None):
    """deepspeed.initialize 的薄封装，返回 (engine, optimizer, _, _)。"""
    import deepspeed

    return deepspeed.initialize(
        model=model,
        model_parameters=params,
        optimizer=optimizer,
        config=config,
        dist_init_required=False,
    )


# ---------------------------------------------------------------- 显存工具
def mem_snapshot() -> Dict[str, float]:
    free, total = torch.cuda.mem_get_info()
    return {
        "free_gib": round(free / 2**30, 2),
        "total_gib": round(total / 2**30, 2),
        "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
        "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
    }


_BALLAST: List[torch.Tensor] = []


def equalize_free_memory() -> float:
    """把各卡"可用显存"拉到一致，返回补的 ballast（GiB）。

    本机两张卡的**总容量相同（79.2GiB）**，但可用量可能不同：实测出现过 GPU0
    被别的用户的进程占着 ~8GiB 的情况。如果不补齐，batch 扫描时 rank0 先 OOM、
    rank1 还在 backward 里等梯度 all-reduce，会一直挂到 NCCL timeout。
    补一块空 tensor 让两卡可用显存相同，两卡就会在同一个 batch 上同时失败，
    扫描不会挂死（本次正式跑时两卡已齐平，ballast=0）。
    这块 ballast 是固定开销，不参与峰值增量统计。
    """
    free = torch.cuda.mem_get_info()[0]
    if dist.is_initialized() and dist.get_world_size() > 1:
        t = torch.tensor([free], dtype=torch.int64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        target = int(t.item())
    else:
        target = int(free)
    need = max(0, target - free)
    if need > 0:
        _BALLAST.append(torch.empty(need // 2, dtype=torch.bfloat16, device="cuda"))
    torch.cuda.synchronize()
    return need / 2**30


def release_ballast() -> None:
    _BALLAST.clear()
    torch.cuda.empty_cache()


def fingerprint(params: List[torch.nn.Parameter], k: int = 3) -> List[float]:
    """取几个参数的 float64 求和，用来断言各 rank 是同一份初始权重。"""
    if not params:
        return []
    idx = sorted({0, len(params) // 2, len(params) - 1})[: max(1, k)]
    return [round(float(params[i].detach().float().double().sum()), 3) for i in idx]


def agree(flags: List[int]) -> List[int]:
    """跨 rank 取 MIN：任何一张卡失败，全体按失败处理，避免扫描不同步。"""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return flags
    t = torch.tensor(flags, dtype=torch.int32, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return [int(x) for x in t.tolist()]


def ds_version() -> str:
    try:
        import deepspeed

        return deepspeed.__version__
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {type(exc).__name__}"
