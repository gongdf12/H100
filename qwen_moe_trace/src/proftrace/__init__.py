"""proftrace: PyTorch Profiler Chrome Trace 调用链还原工具。

    from proftrace import load_chains
    chains = load_chains("trace.json")
    chains.kernel_chain(0)   # ('<module>', 'train_step', 'aten::mm', 'cudaLaunchKernel', 'nvjet_...')
"""
from __future__ import annotations

__version__ = "0.1.0"

from .chain import Chains, CONF_HIGH, CONF_LOW, CONF_MID
from .reader import TraceReader
from .schema import TraceModel, add_raw


def load_model(path, progress=None) -> TraceModel:
    """第一遍：流式解析成列存。"""
    model = TraceModel()
    reader = TraceReader(path)
    for _raw, ev in reader:
        add_raw(model, ev)
        if progress is not None and model.n_events % 500_000 == 0:
            progress(model.n_events)
    model.meta = reader.meta
    return model


def load_chains(path, algo: str = "fast", match_window_us: float = 1e6):
    model = load_model(path)
    return Chains(model, algo=algo, match_window_us=match_window_us)


__all__ = ["load_model", "load_chains", "TraceModel", "Chains", "TraceReader", "add_raw",
           "CONF_HIGH", "CONF_MID", "CONF_LOW"]
