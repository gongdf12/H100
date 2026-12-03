# PyTorch Profiler Trace 调用链诊断报告

- 输入: `out/traces/qwen15moe_a27b_step.json`
- 生成工具: proftrace 0.1.0（Python Function → CPU Op → CUDA Runtime/Driver → GPU Kernel 全链还原）

## 1. 概览

| 指标 | 值 |
|---|---|
| 事件总数 | 2,610,247 |
| python_function | 269,231 |
| cpu_op + user_annotation | 1,091,451 |
| cuda_runtime + cuda_driver | 318,992 |
| kernel + memcpy/memset | 235,321 |
| GPU 时间（kernel 累加） | 1.690s |
| GPU 时间跨度 | 8.812s |
| ProfilerStep 步数 | 3 |
| 步内平均 GPU 利用率 | 18.8% |
| Python 帧数（去重栈） | 31,059 |
| kernel 归属覆盖率 | 99.738% |

> **采集口径提醒**：trace 内含 269,231 条 `python_function` 事件，说明采集时开了 `with_stack=True`。Python 栈采集会给每个算子额外加几十微秒 CPU 开销，所以下文的 **GPU idle / CPU 调度开销** 里包含采集开销，绝对值高于真实训练稳态；调用链归属关系与相对占比不受影响。

## 2. 关联质量（L0 验收）

| 链路 | 命中方式 | 数量 | 占比 |
|---|---|---|---|
| kernel → launch | correlation | 234,705 | 99.74% |
| kernel → launch | timestamp（兜底） | 1 | 0.00% |
| kernel → launch | unresolved | 615 | 0.26% |
| launch → cpu_op | external_id | 318,987 | 100.00% |
| launch → cpu_op | enclosing（兜底） | 4 | 0.00% |
| launch → cpu_op | nearest（兜底） | 1 | 0.00% |

| 置信度 | kernel 数 | 占比 |
|---|---|---|
| high（correlation + external_id + python 栈） | 84,395 | 35.86% |
| mid（含时间戳兜底 / autograd 名字反查） | 150,309 | 63.87% |
| low（猜测，不参与 Top 排名） | 617 | 0.26% |

**反向归属方式（按 GPU 时间加权 —— attribution 质量的真实口径）**

| 归属方式 | GPU 时间 | 占比 |
|---|---|---|
| 反向：算子名 LIFO 反查前向 | 994.09ms | 58.83% |
| 前向直连（cpu_op → python 栈） | 650.81ms | 38.52% |
| 未归属 | 44.85ms | 2.65% |

- 前向 op 322,379 / 反向 op 769,027；名字 LIFO 命中 70,404，逆序插值 13,935，子 op 继承 684,688，同线程活跃栈 0，窗口钳制残留 0

## 3. Step 概览

| step | 时长 | kernel 数 | GPU busy | 利用率 | GPU idle | 间隙数 | <5us kernel |
|---|---|---|---|---|---|---|---|
| 0 | 3.030s | 78,308 | 554.23ms | 18.3% | 2.476s | 78238 | 52357 |
| 1 | 2.896s | 78,176 | 541.55ms | 18.7% | 2.354s | 78111 | 52357 |
| 2 | 2.840s | 78,217 | 548.78ms | 19.3% | 2.291s | 78153 | 52286 |

## 4. Top Python 帧（inclusive GPU 时间）

| Python 栈（末 4 层） | kernel 数 | inclusive GPU | 占比 | self GPU | <5us |
|---|---|---|---|---|---|
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 232,651 | 1.496s | 88.5% | 0.0us | 156992 |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 232,582 | 1.402s | 83.0% | 0.0us | 156977 |
| `… > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward > transformers/modeling_layers.py(60): __call__` | 232,381 | 1.398s | 82.7% | 0.0us | 156872 |
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x77b2863dcaa0>` | 2,046 | 149.10ms | 8.8% | 149.10ms | 0 |
| `… > nn.Module: Qwen2MoeDecoderLayer_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,342 | 64.57ms | 3.8% | 118.5us | 7962 |
| `… > nn.Module: Qwen2MoeDecoderLayer_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,292 | 64.35ms | 3.8% | 121.5us | 7858 |
| `… > nn.Module: Qwen2MoeDecoderLayer_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,295 | 64.15ms | 3.8% | 118.5us | 7888 |
| `… > nn.Module: Qwen2MoeDecoderLayer_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,334 | 64.11ms | 3.8% | 118.3us | 7878 |
| `… > nn.Module: Qwen2MoeDecoderLayer_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,277 | 63.63ms | 3.8% | 119.9us | 7904 |
| `… > nn.Module: Qwen2MoeDecoderLayer_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 10,717 | 62.69ms | 3.7% | 118.6us | 7543 |
| `… > nn.Module: Qwen2MoeDecoderLayer_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,274 | 62.35ms | 3.7% | 120.1us | 7970 |
| `… > nn.Module: Qwen2MoeDecoderLayer_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,232 | 62.23ms | 3.7% | 118.5us | 7895 |
| `… > nn.Module: Qwen2MoeDecoderLayer_16 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,274 | 62.22ms | 3.7% | 117.3us | 7906 |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,271 | 62.09ms | 3.7% | 120.0us | 7903 |
| `… > nn.Module: Qwen2MoeDecoderLayer_17 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,229 | 62.00ms | 3.7% | 118.7us | 7874 |

## 5. Top Python 帧（self GPU 时间，不含子帧）

| Python 栈（末 4 层） | kernel 数 | self GPU | 占比 | 主要 kernel |
|---|---|---|---|---|
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x77b2863dcaa0>` | 2,046 | 149.10ms | 8.8% | void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorLis |
| `… > nn.Module: Linear_4521 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` | 15 | 44.28ms | 2.6% | Memset (Device)×6; nvjet_tst_320x128_64x3_1x2_h_bz_coopB_TNT×3; nvjet_tst_128x256_64x4_2x1_v_bz_coopA_NTN×3 |
| `… > transformers/loss/loss_utils.py(45): ForCausalLMLoss > transformers/loss/loss_utils.py(28): fixed_cross_entropy > torch/nn/functional.py(3375): cross_entropy > <built-in function cross_entropy_loss>` | 18 | 35.78ms | 2.1% | void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<float>, std::array<char*, 1ul> >(int |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,992 | 23.01ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,956 | 22.99ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,995 | 22.93ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,953 | 22.82ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,938 | 22.57ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,373 | 21.73ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_16 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,935 | 21.66ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,932 | 21.59ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,893 | 21.56ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,935 | 21.55ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,893 | 21.54ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,890 | 21.52ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |

## 6. CPU 调度开销 Top（op 内、launch 之前的时间）

| Python 栈 | op 内调度总时长 | 单次 | 排队延迟合计 | 平均排队延迟 |
|---|---|---|---|---|
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x77b2863dcaa0>` | 14.622s | 7146.62us/次 | 47.787s | 23356.2us |
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 8.428s | 36.23us/次 | 23.520s | 101.1us |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 8.418s | 36.19us/次 | 23.223s | 99.9us |
| `… > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward > transformers/modeling_layers.py(60): __call__` | 8.401s | 36.15us/次 | 22.325s | 96.1us |
| `… > nn.Module: Qwen2MoeDecoderLayer_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 464.91ms | 41.02us/次 | 427.87ms | 37.8us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 459.46ms | 41.79us/次 | 324.66ms | 29.5us |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 444.75ms | 39.46us/次 | 330.29ms | 29.3us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 439.25ms | 40.18us/次 | 228.29ms | 20.9us |
| `… > nn.Module: Qwen2MoeDecoderLayer_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 420.17ms | 37.42us/次 | 366.20ms | 32.6us |
| `… > nn.Module: Qwen2MoeDecoderLayer_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 419.72ms | 37.16us/次 | 399.54ms | 35.4us |
| `… > nn.Module: Qwen2MoeDecoderLayer_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 415.70ms | 37.46us/次 | 366.80ms | 33.1us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 414.74ms | 38.08us/次 | 262.25ms | 24.1us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 413.87ms | 37.78us/次 | 304.64ms | 27.8us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 410.19ms | 38.13us/次 | 268.27ms | 24.9us |
| `… > nn.Module: Qwen2MoeDecoderLayer_17 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 409.26ms | 36.45us/次 | 378.31ms | 33.7us |

## 7. GPU idle 归因（间隙期间 CPU 在做什么）

| Python 栈（间隙起始时刻） | 归属 idle 时长 |
|---|---|
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 7.006s |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 6.965s |
| `… > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward > transformers/modeling_layers.py(60): __call__` | 6.937s |
| `… > nn.Module: Qwen2MoeDecoderLayer_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 377.88ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 377.13ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 358.12ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 357.40ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 337.06ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 336.35ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 335.00ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 334.29ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 326.93ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 326.09ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 324.37ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 323.68ms |

## 8. Kernel Storm（< 5us 的碎片 kernel）

| Python 栈 | storm / 总数 | 占比 | 该帧 GPU 时间 |
|---|---|---|---|
| `… > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.70ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.69ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_15 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.70ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_16 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.70ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_17 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.69ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.69ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.70ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x77b2863dcaa0>` | 1,260/1,260 | 100.0% | 2.70ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,907/10,935 | 72.3% | 50.76ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,860/10,893 | 72.2% | 50.45ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,480/10,373 | 72.1% | 50.96ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_8 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,843/10,890 | 72.0% | 50.39ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_15 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,832/10,893 | 71.9% | 50.36ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,832/10,893 | 71.9% | 50.65ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,899/10,992 | 71.9% | 52.65ms |

## 9. Top GPU kernel

| kernel | 次数 | GPU 时间 | 均值 | 排队延迟 | grid | block | 占用率 | Python 栈 |
|---|---|---|---|---|---|---|---|---|
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a…` | 2,662 | 194.01ms | 72.88us | 17951.5us | 320 | 512 | 70.0% | `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x77b2863dcaa0>` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c1…` | 13,782 | 118.11ms | 8.57us | 134.1us | 8192 | 128 | 75.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a…` | 9,626 | 65.85ms | 6.84us | 107.9us | 11636 | 128 | 100.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::BinaryFunctor<c10:…` | 17,659 | 62.85ms | 3.56us | 110.6us | 4000 | 128 | 75.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > nn.Module: Qwen2MoeMLP_780 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(254): forward` |
| `nvjet_tst_320x128_64x3_1x2_h_bz_coopB_NNT` | 435 | 61.37ms | 141.09us | 770.7us | 114 | 384 | n/a | `… > nn.Module: Linear_4521 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `nvjet_tst_256x128_64x4_2x4_v_bz_coopA_NTT` | 4,784 | 47.93ms | 10.02us | 64.8us | 96 | 384 | n/a | `… > nn.Module: Linear_4509 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `void at_cuda_detail::cub::DeviceRadixSortSingleTileKernel<at_cuda_detail::cub::D…` | 8,564 | 47.88ms | 5.59us | 114.8us | 1 | 256 | n/a | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kerne…` | 72 | 36.12ms | 501.64us | 45.5us | 512 | 256 | n/a | `… > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(500): forward > <built-in function scaled_dot_product_attention>` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::FillFunctor<c10::B…` | 8,975 | 36.00ms | 4.01us | 129.5us | 8192 | 128 | 100.0% | `… > nn.Module: Qwen2MoeSparseMoeBlock_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method zeros of type object at 0x77b2863dcaa0>` |
| `nvjet_tst_320x128_64x3_1x2_h_bz_coopB_TNT` | 147 | 33.06ms | 224.87us | 387.4us | 114 | 384 | n/a | `… > nn.Module: Linear_2455 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `void at::native::indexFuncLargeIndex<c10::BFloat16, long, unsigned int, 2, 2, -2…` | 4,082 | 33.00ms | 8.08us | 7.3us | 912 | 128 | 50.0% | `… > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method index_add_ of Tensor object at 0x77ae851ef7a0>` |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::n…` | 4,378 | 30.42ms | 6.95us | 147.4us | 256 | 512 | 56.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, lo…` | 8,375 | 27.68ms | 3.30us | 50.3us | 2909 | 256 | 100.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` | 144 | 26.46ms | 183.76us | 1424.2us | 114 | 384 | n/a | `… > nn.Module: Linear_4518 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `nvjet_tst_176x128_64x5_1x2_h_bz_TNN` | 152 | 24.64ms | 162.13us | 70.4us | 114 | 384 | n/a | `… > nn.Module: Linear_2453 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |

## 10. 自动结论与优化方向

- **GPU 热点帧**：`01_capture_trace.py(158): <module> > 01_capture_trace.py(141): main` —— 1.645s，占全部 kernel 时间 97.3%（234,704 个 kernel）。
- **GPU idle**：7.097s，占时间跨度 80.5%。 → 优先查 CPU 侧瓶颈 / 同步点，而不是继续优化 kernel 本体。
- **kernel 碎片化**：157,000/235,321 个 kernel 短于 5us（66.7%）。 → 典型的逐元素/小算子风暴，建议算子融合、MoE grouped GEMM、或 CUDA Graph 捕获。
- **CPU 调度开销**：op 内 launch 前的总耗时 23.096s（相当于 kernel 时间的 1366.8%）。 → Python/ATen dispatch 已成瓶颈，建议 torch.compile / CUDA Graph / 减少每步 Python 逻辑。
- **self GPU 前三帧**：`… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x77b2863dcaa0>` 149.10ms（8.8%）；`… > nn.Module: Linear_4521 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` 44.28ms（2.6%）；`… > transformers/loss/loss_utils.py(45): ForCausalLMLoss > transformers/loss/loss_utils.py(28): fixed_cross_entropy > torch/nn/functional.py(3375): cross_entropy > <built-in function cross_entropy_loss>` 35.78ms（2.1%）。 → 这是真正「自己产生」GPU 时间的位置，优化动作应落在这里（inclusive 榜的第一名是根节点，无操作意义）。
- **最大 idle 责任帧**：`… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward`，归属 7.006s。
- **谨慎项**：617 个 kernel 只有低置信度归属（CUDA Graph replay / 缺 correlation / 多 stream memcpy 等），已排除在 Top 排名之外，需要人工复核。

---

口径说明：inclusive = 该帧及其子树 kernel 的 GPU 时间之和；self = 只算直接归属于该帧的 kernel；op_overhead = cpu_op 开始到它内部 launch 事件结束的 CPU 时间；排队延迟 = kernel 开始执行时间 - 对应 launch 事件时间（> 0 说明 GPU 侧排队）。
