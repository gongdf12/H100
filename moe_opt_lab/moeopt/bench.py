"""计时 / 显存 / 吞吐口径：全文所有数字都出自这里，避免各脚本口径不一。"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
from typing import Any, Callable, Dict, Iterable, List, Optional

import torch


def env_info() -> Dict[str, Any]:
    """环境指纹：换机器/换版本后数字不可比，所以每次结果都带上它。"""
    idx = torch.cuda.current_device()
    prop = torch.cuda.get_device_properties(idx)
    info: Dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
        "gpu": prop.name,
        "capability": f"{prop.major}.{prop.minor}",
        "sm_count": prop.multi_processor_count,
        "mem_gib": round(prop.total_memory / 2**30, 1),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import flash_attn.cute as _fa4  # noqa: F401

        from importlib.metadata import version

        info["flash_attn_4"] = version("flash-attn-4")
    except Exception as exc:  # noqa: BLE001
        info["flash_attn_4"] = f"unavailable: {type(exc).__name__}"
    try:
        import nvidia_cutlass_dsl  # noqa: F401

        from importlib.metadata import version

        info["nvidia_cutlass_dsl"] = version("nvidia-cutlass-dsl")
    except Exception as exc:  # noqa: BLE001
        info["nvidia_cutlass_dsl"] = f"unavailable: {type(exc).__name__}"
    info["grouped_mm"] = hasattr(torch, "_grouped_mm")
    info["flex_attention"] = hasattr(torch.nn.attention, "flex_attention")
    return info


def cuda_time(fn: Callable[[], Any], warmup: int = 3, iters: int = 20) -> Dict[str, float]:
    """CUDA event 计时：返回 median / p10 / p90（毫秒）。

    用 event 而不是 time.perf_counter，避免把 Python 侧 launch 开销算进来；
    warmup 让 cudnn/cublas heuristic 与 JIT 都进 cache。
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in events)
    n = len(times)
    return {
        "ms_median": statistics.median(times),
        "ms_p10": times[max(0, int(0.1 * n) - 1)],
        "ms_p90": times[min(n - 1, int(0.9 * n))],
    }


def peak_mem(fn: Callable[[], Any], reset: bool = True) -> Dict[str, float]:
    """执行一次 fn，返回峰值/常驻显存（GiB）。reset=True 时只统计 fn 期间的增量峰值。"""
    if reset:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    else:
        base = 0
    out = fn()
    torch.cuda.synchronize()
    return {
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "delta_peak_gib": (torch.cuda.max_memory_allocated() - base) / 2**30,
        "result": out,
    }


def tokens_per_s(tokens: int, ms_median: float) -> float:
    return tokens / (ms_median / 1e3)


def kernel_stats(fn: Callable[[], Any]) -> Dict[str, Any]:
    """用 profiler 取 kernel 名 + CUDA 时间，用来做「后端取证」（flash vs mem-efficient）。"""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    rows = []
    for evt in prof.key_averages():
        if evt.device_time_total <= 0:
            continue
        rows.append({"kernel": evt.key, "cuda_us": evt.device_time_total, "calls": evt.count})
    rows.sort(key=lambda r: -r["cuda_us"])
    return {"total_cuda_us": sum(r["cuda_us"] for r in rows), "kernels": rows[:20]}


def classify_sdpa_kernels(kernels: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """把 kernel 名归类成 flash / mem_efficient / math / other，用于断言回退是否消失。"""
    buckets = {"flash": 0, "mem_efficient": 0, "math": 0, "other": 0}
    for row in kernels:
        name = row["kernel"].lower()
        if "flash_fwd" in name or "flash_attn" in name:
            buckets["flash"] += row["calls"]
        elif "fmha_cutlass" in name or "mem_eff" in name or "memory_efficient" in name:
            buckets["mem_efficient"] += row["calls"]
        elif "softmax" in name and "attention" in name:
            buckets["math"] += row["calls"]
        else:
            buckets["other"] += row["calls"]
    return buckets


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)


def md_table(rows: List[Dict[str, Any]], cols: List[str]) -> str:
    """把 list[dict] 渲染成 markdown 表；数字保留 2~3 位有效，避免 15 位小数噪声。"""
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            if v == 0:
                return "0"
            if abs(v) < 1e-3 or abs(v) >= 1e5:
                return f"{v:.2e}"
            return f"{v:.3g}" if abs(v) < 10 else f"{v:.1f}"
        return str(v)

    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(fmt(row.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(__file__)).decode().strip()
    except Exception:  # noqa: BLE001
        return "no-git"
