# proftrace

PyTorch Profiler Chrome trace 的**调用链还原**工具：把 `Python function → CPU op →
CUDA launch → GPU kernel` 完整拼回来，再用帧级聚合回答「GPU 时间到底花在哪个 Python 帧上」。

面向的是真实训练 trace（GB 级、几十万 kernel、MoE 小算子风暴），不是玩具数据：

* **全链归属**：每个 kernel 都能追到具体的 Python 帧（`self` / `inclusive` 两种口径）
* **autograd 跨迭代不错挂**：反向 op 跑在 engine 线程上、时间戳与下一轮前向重叠，
  按全局 `ts` 嵌套必挂错；这里按 ProfilerStep 窗口 + 5 级策略处理
* **可验证**：L0 内部自洽门 + L1 外部真值门（GT:: 锚点、合成盲热点），
  证据见 [`docs/VERIFICATION.md`](docs/VERIFICATION.md)

## 实测（真模型，不是合成数据）

`Qwen1.5-MoE-A2.7B-Chat`（14.32B / 24 层 / 60 experts，bf16 + SGD），单张 H100 80GB，
`torch.profiler(..., with_stack=True)` 采集，`GT::` 锚点埋在训练循环里作为独立真值：

| 配置 | trace | 事件 | kernel | 归属覆盖率 | 验收门 |
|---|---|---|---|---|---|
| b4×1024，3 个活跃 step | 670MB | 2.61M | 235k | 99.74% | **ALL PASS** |
| b2×512，4 个活跃 step | 870MB | 3.37M | 306k | 99.80% | **ALL PASS** |
| b2×512 + gradient checkpointing | 1.21GB | 4.65M | 409k | 99.85% | **ALL PASS** |

端到端（解析 + 建链 + 全部验收门）：670MB **31.8s**、1.21GB **45s**；常驻内存约 1.1× JSON 大小。

> 显存上限说明：权重 26.7GiB + 梯度 26.7GiB 是固定成本，激活约 3.3MB/token，单卡 80GB 的
> 安全线是 `batch*seq ≤ 4096` token（8192 token 的 backward 实测 OOM，需 `--grad-checkpointing`）。

## 安装 / 运行

纯 Python（`array` 列存 + 标准库流式 JSON 解析），核心零依赖；写富化 trace 时若有
`orjson` 会自动用它加速（没有则退回 `json`）：

```bash
export PYTHONPATH=src          # 或者 pip install -e . 之后直接用 proftrace
# pip install -e . 已在干净 venv（Python 3.13）验证：入口 proftrace --version -> 0.1.0，
# 运行时零依赖；不想装包时 python -m proftrace 与 proftrace 完全等价。

python -m proftrace info      --input trace.json
python -m proftrace report    --input trace.json --output report.md
python -m proftrace validate  --input trace.json      # L0/L1 验收门
python -m proftrace collapsed --input trace.json --output stacks.folded
python -m proftrace csv       --input trace.json --output kernels.csv
python -m proftrace convert   --input trace.json --output enriched.json
```

`--algo naive` 是保留的 O(Q×P) 朴素实现，只用于复现性能差距（400MB 上要跑几小时）。

## Python API

```python
from proftrace import load_chains

chains = load_chains("trace.json")
chains.kernel_chain(0)      # ('<module>', 'train_step', 'aten::mm', 'cudaLaunchKernel', 'nvjet_...')
chains.kernel_stack(0)      # 只有 Python 帧的那一段
```

## 目录

| 路径 | 内容 |
|---|---|
| `src/proftrace/reader.py` | 流式 chrome JSON 解析（大文件不爆内存） |
| `src/proftrace/schema.py` | 列存模型（`array("d")` / intern 名字池） |
| `src/proftrace/index.py` | 线程分组、ProfilerStep 去重、`step_of` 二分 |
| `src/proftrace/stackcache.py` | 扫描线 Python 栈解析（fast）+ 朴素基线（naive） |
| `src/proftrace/correlate.py` | kernel→launch→cpu_op 的 id/时间戳关联 |
| `src/proftrace/chain.py` | fwd/bwd 结构判定 + autograd 5 级反向归属 |
| `src/proftrace/diag.py` | 帧级聚合、idle、kernel storm、迭代统计 |
| `src/proftrace/export.py` | markdown 报告 / folded / csv / enriched trace |
| `src/proftrace/synth.py` | 合成 trace 生成器（真值可查、可注入热点） |
| `src/proftrace/cli.py` | 命令行 + 验收门实现 |
| `scripts/01_capture_trace.py` | 在真实 Qwen1.5-MoE 上抓带 GT:: 锚点的 trace |
| `scripts/02_bench.py` | naive vs fast 性能基准 |
| `tests/` | 合成真值回归 + 去重 + 验收门测试（`pytest tests -q`） |

## 文档

* [`docs/VERIFICATION.md`](docs/VERIFICATION.md)：验收门设计、真实 trace 结果、
  L1 盲验证、性能基准、已知边界
