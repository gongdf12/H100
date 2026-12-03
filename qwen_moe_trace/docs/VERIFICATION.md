# 验证报告：proftrace 调用链归属的正确性与性能

本文给出**可复现的证据**，回答两个问题：

1. 推断出来的 `Python 帧 → CPU op → launch → GPU kernel` 链**凭什么是对的**？
2. 这套实现**有多快**、为什么不能用朴素实现？

所有数字都来自本仓库的两个脚本：

```bash
# 真实负载（Qwen1.5-MoE-A2.7B-Chat, 5 step, batch 4, seq 1024, with_stack=True）
CUDA_VISIBLE_DEVICES=1 python scripts/01_capture_trace.py \
    --model /home/gdf/models/Qwen1.5-MoE-A2.7B-Chat \
    --out out/traces/qwen15moe_a27b_step.json --steps 5 --batch 4 --seq 1024

# 验收门（L0 关联正确性 + L1 盲验证）
PYTHONPATH=src python -m proftrace.cli validate --input out/traces/qwen15moe_a27b_step.json

# 性能基准
PYTHONPATH=src python scripts/02_bench.py --big 3.7e9
```

> 显存口径（H100 80GB，bf16，SGD）：14.32B 参数 = 26.7GiB 权重 + 26.7GiB 梯度，
> 激活约 3.3MB/token。`batch*seq ≈ 2048` token 峰值 55.4GiB（安全）；
> `batch*seq = 8192` token（b8×2048、b4×2048 都实测过）backward 需要 ~79GiB，**OOM**。
> 要更大 token 数只能开 `--grad-checkpointing`。所以本文所有真实结果都是 `batch*seq = 4096` 或更小。

真实 trace：`670.0MB`，`2,610,247` 事件，`269,231` python_function，`235,321` kernel
（其中 157,000 个短于 5us，是典型的 MoE 小算子风暴）。用同配置在另一天重跑得到
`670.2MB` / `2,610,960` 事件 / `235,374` kernel，验收门结论逐条相同（见 §2.4）。

---

## 1. 验收门的层次

| 层 | 门 | 判据 | 为什么这样设计 |
|---|---|---|---|
| L0 | L0.1–L0.9 | 用 trace 内部自洽性检验关联（覆盖率、双路交叉验证、时序、区间包含、跨迭代） | 不依赖任何外部真值，任何 trace 都能跑 |
| L1.1–L1.3 | GT:: 锚点 | 采集脚本在训练循环里 `record_function("GT::fwd/bwd/attn/moe")` 埋点，按**时间窗口**判定阶段 | 锚点与归属算法完全独立：只声明"这段时间物理上在做什么" |
| L1.4 | 合成盲热点 | 合成 trace 里注入一个 ×100 慢帧，只看工具能否盲排 Top1 | 真值在**排名算完之后**才读，杜绝"用答案对答案" |
| 单测 | `pytest tests` | 合成 trace 的逐 kernel 真值、ProfilerStep 去重、fast≡naive | 合成器写出的父链是构造出来的，可逐字比对 |

当前结果（真实 trace，`--min-coverage 0.99 --min-l1 0.95`）：

```
[PASS] L0.1 kernel→Python 栈覆盖率: 99.738% (门限 99.0%), kernel=235,321
[PASS] L0.2 kernel→launch 未解决率: 0.261% (门限 ≤ 1.0%)
[PASS] L0.3 launch→cpu_op 精确命中率: 99.998% via External id (门限 ≥ 90.0%), runtime=318,992
[PASS] L0.4 id 路径 vs 时间戳路径一致率: 318,987 一致 / 0 不一致 = 100.000%
[PASS] L0.5 时序一致性（kernel 不早于 launch）: 234,706/234,706 合规（违规 0）
[PASS] L0.6 前向 op 落在其 Python 帧区间内: 322,379/322,379 合规（越界 0）
[PASS] L0.7 反向 op 未跨迭代错挂: 769,027/769,027 合规（跨 step 0）
[PASS] L0.8 高置信度链路无时间戳猜测: 违规 0 条
[PASS] L0.9 低置信度不参与 Top 排名: low=617 / kernel=235,321（报告仅用 high+mid 排序）
[PASS] L1.1 GT::fwd 窗口内 kernel → 前向 Python 栈: 82,340/82,340 = 100.00%（门限 ≥ 95%）
[PASS] L1.2 GT::bwd 窗口内 kernel → 反向 autograd 链: 150,308/150,314 = 100.00%（门限 ≥ 95%）
[PASS] L1.3 GT::attn/GT::moe 窗口内 kernel 的帧级包含性: 3,362/3,373 = 99.67%（门限 ≥ 95%）
[PASS] L1.4 盲热点识别（合成 trace 注入 ×100 慢帧）: Top1=L2 > fwd_leaf_2_37
       期望=L2 > fwd_leaf_2_37，独占 GPU 55.3%（门限 ≥ 30%），events=5,442
=== ALL PASS ===
```

---

## 2. L1.1–L1.3：GT 锚点盲验证

锚点由采集脚本埋在训练循环里，**整条链条对归属算法不可见**：

```
GT::step{N} ⊃ GT::fwd{N} ⊃ (GT::attn / GT::moe) ⊃ GT::bwd{N} ⊃ GT::opt{N}
```

判据只看"物理上必然属于哪一阶段"：落在 `GT::fwd` 窗口里的 kernel 一定产生于前向，
落在 `GT::bwd` 窗口里的一定产生于反向，落在 `GT::attn` 窗口里的前向帧必须真的包住
（或落在）这段窗口内。工具内部用的是哪一级策略，门不关心。

### 2.1 只取训练线程上的锚点（踩过的坑）

kineto 会给每个 `user_annotation` 在 GPU 侧再输出一条 `gpu_user_annotation` 镜像，
cat 相同，但**窗口整体偏移约 100us**。若按 cat 过滤，镜像会和 CPU 侧锚点混在一起，
嵌套判定直接崩。正确做法是按 `(pid, tid)` 是否属于 python_function 线程来过滤 ——
镜像挂在伪线程上，天然被排除。

### 2.2 L1.2 剩下的 6 条（0.004%）不是错误

`150,314` 条里 6 条没走反向链，逐条查完（复现：把 `_l1_anchor_gates` 里 L1.2 的判定改成
"不匹配就打印 `kernel_stack(i)`"，每个 step 各 2 条），且都**帧级正确、只是阶段模糊**：

| kernel | 归属到的帧 | 为什么不是错误 |
|---|---|---|
| `nll_loss_forward_reduce_cuda_kernel`（19.8us） | `ForCausalLMLoss > fixed_cross_entropy > cross_entropy_loss` | 这是**前向**算子，只是 CUDA 异步：它在 `GT::fwd` 结束之后才被 GPU 调度到（锚点起点后 ~1.4–3.3ms）。归属到产生它的前向帧是对的 |
| `vectorized_elementwise_kernel`（`aten::fill_`，1.1us） | `torch/autograd/__init__.py(89): _make_grads > ones_like` | 在 `loss.backward()` 的 Python 帧内，但**不是** autograd 图节点，而是 live 栈上的普通 op。走 python_stack 才是对的 |

结论：L1.2 的判据是"阶段二分类"，表达不了"反向阶段里的非图节点 op"和"异步滞后的
前向 kernel"，这 6 条属于口径差异，不是归属错误。它们只占 0.004%，且置信度都是 high。

### 2.4 真模型多配置交叉验证

同一台机器（H100 80GB）、同一个已下载的模型，独立采集三次，全部 `=== ALL PASS ===`：

| 配置 | 步数(活跃) | 大小 | 事件 | kernel | L1.1 | L1.2 | L1.3 | 端到端 |
|---|---|---|---|---|---|---|---|---|
| b4×1024（归档同配重跑） | 5(3) | 670.2MB | 2,610,960 | 235,374 | 100.00% | 100.00% | 99.97% | 19.6s 解析+建链，31.8s 含 L1.4 |
| b2×512，6 步 | 6(4) | 869.7MB | 3,370,933 | 305,983 | 100.00% | 100.00% | 100.00% | 25.5s，RSS 970MB |
| b2×512 + **gradient checkpointing** | 6(4) | 1205.6MB | 4,648,937 | 408,898 | 100.00% | 99.99% | 100.00% | 35.4s，RSS 1.3GB |

要点：

* **换 shape 不改结论**：token 数、步数、trace 大小都变了，13 个门仍然全绿；kernel 覆盖率
  99.74% / 99.80% / 99.85%，未归属都 < 0.3%。
* **checkpointing 是本工具最难的一类真实负载**：反向阶段里会**重算前向**（`torch/utils/
  checkpoint.py: checkpoint → CheckpointFunction.backward`），于是 `GT::bwd` 窗口里出现大量
  本该属于前向的 kernel。结果：L1.2 仍达到 **99.99%**（302,247/302,275），因为这些重算 kernel 的父链被
  正确接到 `CheckpointFunction.backward` 这条 autograd 链上。代价是归属方式发生迁移 ——
  "算子名 LIFO 反查"从 58.66% 降到 42.79%，"逆序拓扑 rank 插值"从 ~0 升到 21.31%
  （重算段与原始前向是同一个 op 的第二次执行，LIFO 压栈顺序对不上，只能走拓扑兜底）。
  这说明兜底路径不是摆设，它在真实负载上确实承担了 1/5 的 GPU 时间。
* **可重复性**：同配置重跑，事件数差 713（0.03%），来自 profiler flush 边界；L0/L1 每条
  门限的判定完全一致，Top 帧排名前 3 也一致。
* 另有退化配置 b1×256、仅 1 个活跃 step（209.6MB / 813,544 事件）同样 ALL PASS，
  L1.1/L1.3 100.00%、L1.2 100.00%（48,106/48,107）—— 单 step 的 trace 也能验收。

---

## 3. L1.4：合成 trace 盲热点

`synth_trace` 造一份 6 step × 60 帧的 MoE 式 trace（前向 + 反向 + 正确的父链），把某个
叶子帧的 kernel 时长放大 100 倍，真值（每个 kernel 的期望调用链 + 热点位置）写到**独立
的 json**。门内严格分三段：

1. **生成段**：只调 `synth_trace`，得到 trace 文件；
2. **识别段**：`load_model → Chains → Diagnostics.top_frames`，这条路径没有任何读真值的入口；
3. **判分段**：排名**算完之后**才打开真值 json，比较 Top1 的帧是否命中注入点。

两个容易写错的细节：

* 必须按 `self_us`（独占）排名，不能按 `gpu_us`（累计）：累计口径下 `train_step` /
  `<module>` 这种根节点永远第一，热点根本浮不上来，这个门就变成"永远 PASS"的假门；
* 合成器的反向 op 必须按**算子**逆序发射。最初按"叶子帧逆序"发射，一个叶子有多个同名
  op 时 LIFO 会配错到隔壁叶子（`kernel_fwd_leaf_3_6_b` 被判给 `fwd_leaf_3_7`），
  `test_synth_gt_parent_chain` 直接暴露了这个问题 —— 这也是单测存在的意义。

当前结果：`Top1 = L2 > fwd_leaf_2_37`，与期望完全一致，独占 GPU 时间 55.3%。60 个前向叶子里
只有 1 个被放大 100 倍，却吃掉了一半以上的 GPU 时间 —— 与注入强度吻合，说明排名确实是靠
归属数据算出来的，而不是靠栈的深度或顺序。

---

## 4. 单元测试：合成 trace 的逐 kernel 真值

```bash
pytest tests -q        # 11 passed in 0.1s
```

| 用例 | 覆盖的缺陷/行为 |
|---|---|
| `test_synth_gt_parent_chain` | 每个 kernel 的推断栈与合成真值**逐字**一致（前向 + 反向） |
| `test_trace_meta_parsed` | 顶层 `deviceProperties` 能解析（前缀补全；否则 `convert` 会丢设备信息） |
| `test_backward_ops_have_autograd_attribution` | 反向 kernel 全部走 `autograd_lifo`，且没有一条反向 op 被当成前向 |
| `test_dual_profiler_step_deduped` | 重复 `ProfilerStep#N`（2us 影子事件 + 更短副本）不会污染 `step_of` |
| `test_step_of_is_monotonic_across_ops` | 全量 op 按时间扫描，`step_of` 单调不回退、覆盖到最后一个 step |
| `test_backward_step_matches_forward_step` | LIFO 配对的前向/反向 op 必属同一 ProfilerStep（不上演跨迭代错挂） |
| `test_fast_resolver_matches_naive` | 扫描线与朴素实现逐条一致（含边界时刻） |
| `test_l1_blind_hotspot_gate_pass` | L1.4 门在合成数据上独立可用 |
| `test_validate_all_pass_on_synth` / `..._skip_blind` | 端到端 `validate` 全绿；`--skip-blind` 只跳过 L1.4 |
| `test_top_frames_self_us_ranking` | `self_us` 排序结果有序、`min_depth` 生效、`self ≤ inclusive` |

`test_dual_profiler_step_deduped` 复现的是最开始的真实故障：kineto 为同一个
`ProfilerStep` 输出两条事件（主线程长事件 + 伪线程 ~2us 影子事件），旧实现按名字建索引时
被影子事件覆盖，导致**后续所有时刻的 `step_of` 返回 -1**，反向归属整体退化。现在的实现按
名字去重、取区间最长的那条。

---

## 5. 性能：朴素 O(Q×P) vs 扫描线 O(P + Q)

`resolve_many` 要在 `Q` 条查询（所有 cpu_op 的时刻）上找出 `P` 条 python_function 里最内层的
那一条。两套实现的复杂度差一个数量级：

* `naive_resolve_many`：每条查询都全量扫一遍 python_function → `O(Q × P)`
* `PyStackIndex.resolve_many`：每个线程一条扫描线，事件只 push/pop 一次 → `O(P log P + Q log Q)`

朴素实现在 Python 里跑 400MB 需要几小时，所以基准分两段：**小规模实测两种实现**（同时验证
结果逐条一致），**大 trace 只实测 fast**，再用实测的 µs/查询对系数外推 naive。

### 5.1 小规模实测（同一批查询，naive 与 fast 结果逐条相同）

| python_function | 查询数 | naive | fast | 加速比 | 结果一致 | naive µs/查询对 | fast µs/查询 |
|---|---|---|---|---|---|---|---|
| 206 | 401 | 0.02s | 0.34ms | 62× | ✓ | 0.253 | 0.845 |
| 406 | 801 | 0.08s | 0.56ms | 147× | ✓ | 0.254 | 0.701 |
| 806 | 1,601 | 0.32s | 1.11ms | 286× | ✓ | 0.246 | 0.693 |
| 1,606 | 3,201 | 0.92s | 1.68ms | 550× | ✓ | 0.179 | 0.524 |

`naive µs/查询对` 在 8 倍规模变化内稳定在 0.18–0.25（波动来自机器负载，不是算法），
说明它确实是纯 `Q×P` 的常数开销 —— 这就是外推可信的依据。

### 5.2 大 trace 全链路（fast，含 JSON 解析）

| trace | 事件 | kernel | python_function | 查询数 | 解析 | 建链 | 聚合 | 合计 | RSS | 覆盖率 |
|---|---|---|---|---|---|---|---|---|---|---|
| 445MB | 1,939,400 | 808,050 | 161,680 | 484,840 | 11.4s | 3.8s | 3.4s | **18.6s** | 514MB | 100.00% |
| 4.3GB | 18,974,330 | 7,589,700 | 1,265,020 | 5,059,810 | 111.3s | 39.8s | 35.9s | **187.1s** | 4,711MB | 100.00% |

### 5.3 朴素实现外推

| trace | 查询对 (Q×P) | 外推 naive | 实测 fast | 加速比 |
|---|---|---|---|---|
| 445MB | 7.84e10 | **5.1 小时** | 18.6s | 983× |
| 4.3GB | 6.4e12 | **414.1 小时（≈17 天）** | 187.1s | 7,970× |

外推口径：`Q × P × 0.233µs`。这不是"优化了多少倍"的营销数字，而是**可行性边界**：
400MB 量级上朴素实现要跑半天，`--algo naive` 只保留用来复现差距，生产路径永远是扫描线。

内存方面，RSS 约等于 JSON 文件大小的 1.1 倍（列存 + 名字池 + 索引），解析是主要成本。

---

## 6. 已知边界（以及为什么它们不影响结论）

| 现象 | 规模 | 处理方式 |
|---|---|---|
| kernel 完全无法关联（无 correlation id、多 stream memcpy、CUDA Graph replay） | 615 / 235,321 = 0.26% | 置信度记 `low`，**不参与 Top 排名**（L0.9），报告里单独列出条数 |
| `Fwd thread id` 字段不可用 | 全部且带该字段的前向 op | PyTorch 2.9 里该字段取值只有 `0/1`（不是线程号），且**保存下来的反向图前向 op 也带它**。fwd/bwd 切分改用结构判定（名字 / `evaluate_function:` 包含 / 线程无 python_function 事件） |
| `gpu_user_annotation` 镜像窗口偏移 ~100us | GT:: 锚点 | 只取训练线程（有 python_function 事件的线程）上的锚点，镜像挂在伪线程上被排除 |
| 阶段二分类表达不了"反向阶段里的非图节点 op" | 6 / 150,314 = 0.004% | 见 §2.2，帧级归属正确，只是不落在 autograd 链上 |
| `with_stack=True` 的采集开销 | 269,231 python_function 事件 | 只影响 CPU 侧绝对值（idle / op overhead），不影响归属关系与相对占比，报告开头有声明 |
| 单卡能采的 trace 上限（80GB） | 14.32B 模型 bf16 | 权重 26.7GiB + 梯度 26.7GiB 是固定成本，激活 ~3.3MB/token：`batch*seq = 8192` token 的 backward 就要 ~79GiB（实测 OOM），安全线是 4096 token。更大规模需 `--grad-checkpointing` 或多卡分片，与归属算法无关 |

另外两条口径声明：

* **inclusive vs self**：`gpu_us` 是含子树的累计时间，根节点必然第一；判断"谁自己吃掉了 GPU"
  必须看 `self_us`（L1.4 门和报告结论段都用它）。
* **多进程 trace**：本仓库的采集脚本是单进程（单进程内多线程：训练线程 + autograd engine
  线程 + 伪线程）。多 rank trace 需要先按 `pid` 拆分文件再跑，否则线程分组会混。

---

## 7. 复现清单

```bash
# 0) 真模型采集（三种配置，见 §2.4；单卡 80GB 上限 4096 token/step）
CUDA_VISIBLE_DEVICES=1 python scripts/01_capture_trace.py \
    --out out/traces/verify_b4s1024.json --steps 5 --batch 4 --seq 1024
CUDA_VISIBLE_DEVICES=1 python scripts/01_capture_trace.py \
    --out out/traces/verify_b2s512.json --steps 6 --batch 2 --seq 512
CUDA_VISIBLE_DEVICES=1 python scripts/01_capture_trace.py \
    --out out/traces/verify_b2s512_ckpt.json --steps 6 --batch 2 --seq 512 --grad-checkpointing

# 1) 单测（无需 GPU / 真实 trace，0.1s）
pytest tests -q

# 2) 真实 trace 的验收门（三次采集都应 ALL PASS）
PYTHONPATH=src python -m proftrace.cli validate --input out/traces/qwen15moe_a27b_step.json

# 3) 生成的报告（含 L0/L1 结果、Top 帧、idle、kernel storm、结论）
PYTHONPATH=src python -m proftrace.cli report \
    --input out/traces/qwen15moe_a27b_step.json --output out/report.md

# 4) 性能基准（复用 out/synth 下已生成的 trace，不重复造数据）
PYTHONPATH=src python scripts/02_bench.py --big 3.7e9

# 5) 只用合成数据跑验收门（没有 GT:: 锚点的 trace 会自动跳过 L1.1–L1.4 并说明原因）
PYTHONPATH=src python -m proftrace.cli validate --input out/synth/small_400.json
```

L1.4 是唯一不依赖真实 trace 的 L1 门，单独跑法：

```bash
PYTHONPATH=src python -c "
from types import SimpleNamespace
from proftrace.cli import _l1_blind_hotspot_gate
print(_l1_blind_hotspot_gate(SimpleNamespace())[0]['detail'])"
```

相关文件：

| 文件 | 作用 |
|---|---|
| `src/proftrace/stackcache.py` | 扫描线 Python 栈解析（fast）与朴素实现（naive 基线） |
| `src/proftrace/index.py` | ProfilerStep 去重 + `step_of` 二分 |
| `src/proftrace/chain.py` | fwd/bwd 结构判定与 5 级反向归属 |
| `src/proftrace/synth.py` | 合成 trace 生成器（真值可查、可注入热点） |
| `src/proftrace/cli.py` | `validate` 验收门（L0.1–L0.9、L1.1–L1.4） |
| `tests/test_proftrace.py` | 合成真值 + 去重 + fast≡naive + 验收门回归 |

