# PyTorch Profiler Trace 调用链诊断报告

- 输入: `out/traces/verify_b4s1024.json`
- 生成工具: proftrace 0.1.0（Python Function → CPU Op → CUDA Runtime/Driver → GPU Kernel 全链还原）

## 1. 概览

| 指标 | 值 |
|---|---|
| 事件总数 | 2,610,960 |
| python_function | 269,289 |
| cpu_op + user_annotation | 1,091,811 |
| cuda_runtime + cuda_driver | 319,068 |
| kernel + memcpy/memset | 235,374 |
| GPU 时间（kernel 累加） | 1.667s |
| GPU 时间跨度 | 8.766s |
| ProfilerStep 步数 | 3 |
| 步内平均 GPU 利用率 | 18.6% |
| Python 帧数（去重栈） | 31,072 |
| kernel 归属覆盖率 | 99.737% |

> **采集口径提醒**：trace 内含 269,289 条 `python_function` 事件，说明采集时开了 `with_stack=True`。Python 栈采集会给每个算子额外加几十微秒 CPU 开销，所以下文的 **GPU idle / CPU 调度开销** 里包含采集开销，绝对值高于真实训练稳态；调用链归属关系与相对占比不受影响。

## 2. 关联质量（L0 验收）

| 链路 | 命中方式 | 数量 | 占比 |
|---|---|---|---|
| kernel → launch | correlation | 234,756 | 99.74% |
| kernel → launch | timestamp（兜底） | 1 | 0.00% |
| kernel → launch | unresolved | 617 | 0.26% |
| launch → cpu_op | external_id | 319,065 | 100.00% |
| launch → cpu_op | enclosing（兜底） | 2 | 0.00% |
| launch → cpu_op | nearest（兜底） | 1 | 0.00% |

| 置信度 | kernel 数 | 占比 |
|---|---|---|
| high（correlation + external_id + python 栈） | 84,412 | 35.86% |
| mid（含时间戳兜底 / autograd 名字反查） | 150,343 | 63.87% |
| low（猜测，不参与 Top 排名） | 619 | 0.26% |

**反向归属方式（按 GPU 时间加权 —— attribution 质量的真实口径）**

| 归属方式 | GPU 时间 | 占比 |
|---|---|---|
| 反向：算子名 LIFO 反查前向 | 977.58ms | 58.66% |
| 前向直连（cpu_op → python 栈） | 644.01ms | 38.64% |
| 未归属 | 45.00ms | 2.70% |

- 前向 op 322,450 / 反向 op 769,316；名字 LIFO 命中 70,419，逆序插值 13,938，子 op 继承 684,959，同线程活跃栈 0，窗口钳制残留 0

## 3. Step 概览

| step | 时长 | kernel 数 | GPU busy | 利用率 | GPU idle | 间隙数 | <5us kernel |
|---|---|---|---|---|---|---|---|
| 0 | 3.016s | 78,353 | 546.29ms | 18.1% | 2.470s | 78209 | 52314 |
| 1 | 2.878s | 78,130 | 534.47ms | 18.6% | 2.344s | 78010 | 52214 |
| 2 | 2.826s | 78,268 | 540.47ms | 19.1% | 2.285s | 78148 | 52297 |

## 4. Top Python 帧（inclusive GPU 时间）

| Python 栈（末 4 层） | kernel 数 | inclusive GPU | 占比 | self GPU | <5us |
|---|---|---|---|---|---|
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 232,702 | 1.472s | 88.4% | 0.0us | 156818 |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 232,633 | 1.379s | 82.7% | 0.0us | 156803 |
| `… > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward > transformers/modeling_layers.py(60): __call__` | 232,432 | 1.375s | 82.5% | 0.0us | 156697 |
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x7a589b9dcaa0>` | 2,046 | 149.07ms | 8.9% | 149.07ms | 0 |
| `… > nn.Module: Qwen2MoeDecoderLayer_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,283 | 63.37ms | 3.8% | 118.2us | 7906 |
| `… > nn.Module: Qwen2MoeDecoderLayer_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,292 | 63.36ms | 3.8% | 119.6us | 7848 |
| `… > nn.Module: Qwen2MoeDecoderLayer_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,334 | 63.28ms | 3.8% | 120.3us | 7877 |
| `… > nn.Module: Qwen2MoeDecoderLayer_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,294 | 63.03ms | 3.8% | 119.7us | 7880 |
| `… > nn.Module: Qwen2MoeDecoderLayer_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,277 | 62.67ms | 3.8% | 120.2us | 7898 |
| `… > nn.Module: Qwen2MoeDecoderLayer_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 10,839 | 61.72ms | 3.7% | 119.1us | 7628 |
| `… > nn.Module: Qwen2MoeDecoderLayer_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,274 | 61.45ms | 3.7% | 121.1us | 7975 |
| `… > nn.Module: Qwen2MoeDecoderLayer_16 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,274 | 61.19ms | 3.7% | 119.2us | 7893 |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,271 | 61.17ms | 3.7% | 120.1us | 7880 |
| `… > nn.Module: Qwen2MoeDecoderLayer_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,232 | 61.14ms | 3.7% | 118.6us | 7902 |
| `… > nn.Module: Qwen2MoeDecoderLayer_17 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 11,229 | 61.13ms | 3.7% | 118.7us | 7864 |

## 5. Top Python 帧（self GPU 时间，不含子帧）

| Python 栈（末 4 层） | kernel 数 | self GPU | 占比 | 主要 kernel |
|---|---|---|---|---|
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x7a589b9dcaa0>` | 2,046 | 149.07ms | 8.9% | void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorLis |
| `… > nn.Module: Linear_4524 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` | 15 | 44.33ms | 2.7% | Memset (Device)×6; nvjet_tst_320x128_64x3_1x2_h_bz_coopB_TNT×3; nvjet_tst_128x256_64x4_2x1_v_bz_coopA_NTN×3 |
| `… > transformers/loss/loss_utils.py(45): ForCausalLMLoss > transformers/loss/loss_utils.py(28): fixed_cross_entropy > torch/nn/functional.py(3375): cross_entropy > <built-in function cross_entropy_loss>` | 18 | 35.76ms | 2.1% | void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<float>, std::array<char*, 1ul> >(int |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,995 | 23.05ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,955 | 22.92ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,931 | 22.90ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,953 | 22.84ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,938 | 22.54ms | 1.4% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,498 | 21.91ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_16 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,935 | 21.61ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,932 | 21.57ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,935 | 21.55ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_17 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,890 | 21.55ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,893 | 21.54ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_15 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 10,893 | 21.52ms | 1.3% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |

## 6. CPU 调度开销 Top（op 内、launch 之前的时间）

| Python 栈 | op 内调度总时长 | 单次 | 排队延迟合计 | 平均排队延迟 |
|---|---|---|---|---|
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x7a589b9dcaa0>` | 14.529s | 7101.01us/次 | 47.963s | 23442.5us |
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 8.349s | 35.88us/次 | 22.922s | 98.5us |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 8.343s | 35.87us/次 | 22.627s | 97.3us |
| `… > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward > transformers/modeling_layers.py(60): __call__` | 8.330s | 35.84us/次 | 21.717s | 93.4us |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 470.92ms | 41.78us/次 | 266.49ms | 23.6us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 465.59ms | 42.59us/次 | 192.37ms | 17.6us |
| `… > nn.Module: Qwen2MoeDecoderLayer_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 441.38ms | 38.94us/次 | 315.21ms | 27.8us |
| `… > nn.Module: Qwen2MoeDecoderLayer_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 440.88ms | 39.74us/次 | 309.73ms | 27.9us |
| `… > nn.Module: Qwen2MoeDecoderLayer_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 440.39ms | 39.00us/次 | 260.38ms | 23.1us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 435.86ms | 39.64us/次 | 250.49ms | 22.8us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 435.52ms | 40.49us/次 | 238.52ms | 22.2us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 434.87ms | 39.70us/次 | 197.50ms | 18.0us |
| `… > nn.Module: Qwen2MoeDecoderLayer_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 429.60ms | 38.08us/次 | 271.47ms | 24.1us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 423.96ms | 38.78us/次 | 205.86ms | 18.8us |
| `… > nn.Module: Qwen2MoeDecoderLayer_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 417.11ms | 36.93us/次 | 309.74ms | 27.4us |

## 7. GPU idle 归因（间隙期间 CPU 在做什么）

| Python 栈（间隙起始时刻） | 归属 idle 时长 |
|---|---|
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 6.990s |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 6.949s |
| `… > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward > transformers/modeling_layers.py(60): __call__` | 6.922s |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 382.48ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 381.81ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 358.07ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 357.37ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 355.16ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 355.14ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 354.46ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 354.46ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 343.40ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 342.76ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 339.04ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 337.78ms |

## 8. Kernel Storm（< 5us 的碎片 kernel）

| Python 栈 | storm / 总数 | 占比 | 该帧 GPU 时间 |
|---|---|---|---|
| `… > nn.Module: Qwen2MoeSparseMoeBlock_4 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.68ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_5 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.66ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_6 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.67ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_7 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.67ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_8 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.65ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.67ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.65ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x7a589b9dcaa0>` | 1,260/1,260 | 100.0% | 2.66ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,912/10,935 | 72.4% | 50.83ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,852/10,893 | 72.1% | 50.52ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,565/10,498 | 72.1% | 51.06ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_8 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,843/10,890 | 72.0% | 50.34ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,839/10,893 | 72.0% | 50.52ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,818/10,890 | 71.8% | 50.24ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 7,843/10,931 | 71.8% | 52.37ms |

## 9. Top GPU kernel

| kernel | 次数 | GPU 时间 | 均值 | 排队延迟 | grid | block | 占用率 | Python 栈 |
|---|---|---|---|---|---|---|---|---|
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a…` | 2,664 | 194.11ms | 72.86us | 18004.2us | 320 | 512 | 70.0% | `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x7a589b9dcaa0>` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c1…` | 13,785 | 117.95ms | 8.56us | 131.1us | 8192 | 128 | 75.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_4 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a…` | 9,628 | 65.76ms | 6.83us | 99.0us | 564 | 128 | 31.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_4 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::BinaryFunctor<c10:…` | 17,663 | 62.75ms | 3.55us | 110.8us | 194 | 128 | 11.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > nn.Module: Qwen2MoeMLP_302 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(254): forward` |
| `nvjet_tst_320x128_64x3_1x2_h_bz_coopB_NNT` | 435 | 61.43ms | 141.22us | 646.0us | 114 | 384 | n/a | `… > nn.Module: Linear_4524 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `void at_cuda_detail::cub::DeviceRadixSortSingleTileKernel<at_cuda_detail::cub::D…` | 8,566 | 47.76ms | 5.58us | 119.0us | 1 | 256 | n/a | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `nvjet_tst_256x128_64x4_2x4_v_bz_coopA_NTT` | 4,652 | 47.30ms | 10.17us | 66.3us | 96 | 384 | n/a | `… > nn.Module: Linear_4512 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::FillFunctor<c10::B…` | 8,977 | 35.97ms | 4.01us | 125.9us | 8192 | 128 | 100.0% | `… > nn.Module: Qwen2MoeSparseMoeBlock_5 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method zeros of type object at 0x7a589b9dcaa0>` |
| `void at::native::indexFuncLargeIndex<c10::BFloat16, long, unsigned int, 2, 2, -2…` | 4,103 | 33.11ms | 8.07us | 7.0us | 912 | 128 | 50.0% | `… > nn.Module: Qwen2MoeSparseMoeBlock_4 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method index_add_ of Tensor object at 0x7a549a8c2f80>` |
| `nvjet_tst_320x128_64x3_1x2_h_bz_coopB_TNT` | 147 | 32.82ms | 223.28us | 328.8us | 114 | 384 | n/a | `… > nn.Module: Linear_943 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::n…` | 4,379 | 30.51ms | 6.97us | 148.2us | 256 | 512 | 56.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, lo…` | 8,397 | 27.69ms | 3.30us | 56.0us | 141 | 256 | 15.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_4 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` | 144 | 26.51ms | 184.11us | 1316.0us | 114 | 384 | n/a | `… > nn.Module: Linear_4521 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `nvjet_tst_176x128_64x5_1x2_h_bz_TNN` | 154 | 24.71ms | 160.45us | 71.9us | 114 | 384 | n/a | `… > nn.Module: Linear_941 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `nvjet_tst_128x128_64x6_2x1_v_bz_NTT` | 3,930 | 22.88ms | 5.82us | 149.0us | 114 | 384 | n/a | `… > nn.Module: Linear_4518 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |

## 10. 自动结论与优化方向

- **GPU 热点帧**：`01_capture_trace.py(158): <module> > 01_capture_trace.py(141): main` —— 1.622s，占全部 kernel 时间 97.3%（234,755 个 kernel）。
- **GPU idle**：7.074s，占时间跨度 80.7%。 → 优先查 CPU 侧瓶颈 / 同步点，而不是继续优化 kernel 本体。
- **kernel 碎片化**：156,825/235,374 个 kernel 短于 5us（66.6%）。 → 典型的逐元素/小算子风暴，建议算子融合、MoE grouped GEMM、或 CUDA Graph 捕获。
- **CPU 调度开销**：op 内 launch 前的总耗时 22.924s（相当于 kernel 时间的 1375.5%）。 → Python/ATen dispatch 已成瓶颈，建议 torch.compile / CUDA Graph / 减少每步 Python 逻辑。
- **self GPU 前三帧**：`… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x7a589b9dcaa0>` 149.07ms（8.9%）；`… > nn.Module: Linear_4524 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` 44.33ms（2.7%）；`… > transformers/loss/loss_utils.py(45): ForCausalLMLoss > transformers/loss/loss_utils.py(28): fixed_cross_entropy > torch/nn/functional.py(3375): cross_entropy > <built-in function cross_entropy_loss>` 35.76ms（2.1%）。 → 这是真正「自己产生」GPU 时间的位置，优化动作应落在这里（inclusive 榜的第一名是根节点，无操作意义）。
- **最大 idle 责任帧**：`… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward`，归属 6.990s。
- **谨慎项**：619 个 kernel 只有低置信度归属（CUDA Graph replay / 缺 correlation / 多 stream memcpy 等），已排除在 Top 排名之外，需要人工复核。

---

口径说明：inclusive = 该帧及其子树 kernel 的 GPU 时间之和；self = 只算直接归属于该帧的 kernel；op_overhead = cpu_op 开始到它内部 launch 事件结束的 CPU 时间；排队延迟 = kernel 开始执行时间 - 对应 launch 事件时间（> 0 说明 GPU 侧排队）。
