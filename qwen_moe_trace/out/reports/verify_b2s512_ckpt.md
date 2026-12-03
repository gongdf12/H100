# PyTorch Profiler Trace 调用链诊断报告

- 输入: `out/traces/verify_b2s512_ckpt.json`
- 生成工具: proftrace 0.1.0（Python Function → CPU Op → CUDA Runtime/Driver → GPU Kernel 全链还原）

## 1. 概览

| 指标 | 值 |
|---|---|
| 事件总数 | 4,648,937 |
| python_function | 710,518 |
| cpu_op + user_annotation | 1,852,796 |
| cuda_runtime + cuda_driver | 540,287 |
| kernel + memcpy/memset | 408,898 |
| GPU 时间（kernel 累加） | 1.735s |
| GPU 时间跨度 | 13.181s |
| ProfilerStep 步数 | 4 |
| 步内平均 GPU 利用率 | 12.9% |
| Python 帧数（去重栈） | 30,897 |
| kernel 归属覆盖率 | 99.847% |

> **采集口径提醒**：trace 内含 710,518 条 `python_function` 事件，说明采集时开了 `with_stack=True`。Python 栈采集会给每个算子额外加几十微秒 CPU 开销，所以下文的 **GPU idle / CPU 调度开销** 里包含采集开销，绝对值高于真实训练稳态；调用链归属关系与相对占比不受影响。

## 2. 关联质量（L0 验收）

| 链路 | 命中方式 | 数量 | 占比 |
|---|---|---|---|
| kernel → launch | correlation | 408,282 | 99.85% |
| kernel → launch | timestamp（兜底） | 1 | 0.00% |
| kernel → launch | unresolved | 615 | 0.15% |
| launch → cpu_op | external_id | 540,277 | 100.00% |
| launch → cpu_op | enclosing（兜底） | 9 | 0.00% |
| launch → cpu_op | nearest（兜底） | 1 | 0.00% |

| 置信度 | kernel 数 | 占比 |
|---|---|---|
| high（correlation + external_id + python 栈） | 106,026 | 25.93% |
| mid（含时间戳兜底 / autograd 名字反查） | 302,248 | 73.92% |
| low（猜测，不参与 Top 排名） | 624 | 0.15% |

**反向归属方式（按 GPU 时间加权 —— attribution 质量的真实口径）**

| 归属方式 | GPU 时间 | 占比 |
|---|---|---|
| 反向：算子名 LIFO 反查前向 | 742.33ms | 42.79% |
| 前向直连（cpu_op → python 栈） | 577.97ms | 33.31% |
| 反向：逆序拓扑 rank 插值 | 369.64ms | 21.31% |
| 未归属 | 44.92ms | 2.59% |

- 前向 op 427,118 / 反向 op 1,425,602；名字 LIFO 命中 93,450，逆序插值 18,726，子 op 继承 1,313,426，同线程活跃栈 0，窗口钳制残留 0

## 3. Step 概览

| step | 时长 | kernel 数 | GPU busy | 利用率 | GPU idle | 间隙数 | <5us kernel |
|---|---|---|---|---|---|---|---|
| 0 | 3.305s | 102,194 | 428.99ms | 13.0% | 2.876s | 102185 | 77434 |
| 1 | 3.350s | 101,943 | 415.84ms | 12.4% | 2.934s | 101932 | 77345 |
| 2 | 3.280s | 102,036 | 422.27ms | 12.9% | 2.858s | 102024 | 77351 |
| 3 | 3.200s | 102,102 | 422.36ms | 13.2% | 2.778s | 102092 | 77463 |

## 4. Top Python 帧（inclusive GPU 时间）

| Python 栈（末 4 层） | kernel 数 | inclusive GPU | 占比 | self GPU | <5us |
|---|---|---|---|---|---|
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 405,545 | 1.492s | 86.0% | 0.0us | 309578 |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 405,461 | 1.460s | 84.1% | 0.0us | 309546 |
| `… > torch/_dynamo/eval_frame.py(1039): _fn > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380>` | 401,189 | 1.442s | 83.1% | 354.54ms | 306335 |
| `… > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380> > torch/utils/checkpoint.py(224): forward` | 302,111 | 1.088s | 62.7% | 0.0us | 229510 |
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x76736e9dcaa0>` | 2,720 | 198.27ms | 11.4% | 198.27ms | 0 |
| `… > nn.Module: Qwen2MoeDecoderLayer_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,760 | 50.35ms | 2.9% | 40.9us | 11651 |
| `… > nn.Module: Qwen2MoeDecoderLayer_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,760 | 50.30ms | 2.9% | 39.8us | 11682 |
| `… > nn.Module: Qwen2MoeDecoderLayer_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,775 | 50.30ms | 2.9% | 38.5us | 11687 |
| `… > nn.Module: Qwen2MoeDecoderLayer_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,744 | 50.05ms | 2.9% | 40.5us | 11677 |
| `… > nn.Module: Qwen2MoeDecoderLayer_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,695 | 49.94ms | 2.9% | 40.3us | 11648 |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,696 | 49.90ms | 2.9% | 39.7us | 11624 |
| `… > nn.Module: Qwen2MoeDecoderLayer_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,696 | 49.89ms | 2.9% | 39.7us | 11645 |
| `… > nn.Module: Qwen2MoeDecoderLayer_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,695 | 49.86ms | 2.9% | 39.4us | 11670 |
| `… > nn.Module: Qwen2MoeDecoderLayer_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,699 | 49.82ms | 2.9% | 39.2us | 11635 |
| `… > nn.Module: Qwen2MoeDecoderLayer_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 14,696 | 49.78ms | 2.9% | 41.4us | 11688 |

## 5. Top Python 帧（self GPU 时间，不含子帧）

| Python 栈（末 4 层） | kernel 数 | self GPU | 占比 | 主要 kernel |
|---|---|---|---|---|
| `… > torch/_dynamo/eval_frame.py(1039): _fn > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380>` | 401,189 | 354.54ms | 20.4% | Memcpy DtoH (Device -> Pinned)×69; void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_noc |
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x76736e9dcaa0>` | 2,720 | 198.27ms | 11.4% | void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous namespace)::TensorLis |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,275 | 20.61ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,337 | 20.60ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_21 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,336 | 20.56ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,320 | 20.55ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_22 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,336 | 20.47ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,272 | 20.40ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_16 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,271 | 20.32ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_15 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,272 | 20.31ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,272 | 20.30ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,271 | 20.29ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,271 | 20.28ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,272 | 20.24ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_17 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 14,212 | 20.20ms | 1.2% | void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina |

## 6. CPU 调度开销 Top（op 内、launch 之前的时间）

| Python 栈 | op 内调度总时长 | 单次 | 排队延迟合计 | 平均排队延迟 |
|---|---|---|---|---|
| `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x76736e9dcaa0>` | 20.232s | 7438.37us/次 | 63.253s | 23254.7us |
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 12.158s | 29.98us/次 | 3.745s | 9.2us |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 12.140s | 29.94us/次 | 3.620s | 8.9us |
| `… > torch/_dynamo/eval_frame.py(1039): _fn > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380>` | 11.992s | 29.89us/次 | 2.812s | 7.0us |
| `… > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380> > torch/utils/checkpoint.py(224): forward` | 8.806s | 29.15us/次 | 2.087s | 6.9us |
| `… > nn.Module: Qwen2MoeDecoderLayer_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 484.27ms | 32.95us/次 | 100.57ms | 6.8us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 477.87ms | 33.49us/次 | 97.17ms | 6.8us |
| `… > nn.Module: Qwen2MoeDecoderLayer_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 474.74ms | 33.77us/次 | 94.79ms | 6.7us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 468.33ms | 34.36us/次 | 91.46ms | 6.7us |
| `… > nn.Module: Qwen2MoeDecoderLayer_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 467.66ms | 31.82us/次 | 100.48ms | 6.8us |
| `… > nn.Module: Qwen2MoeDecoderLayer_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 467.37ms | 31.81us/次 | 100.28ms | 6.8us |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 464.31ms | 31.59us/次 | 100.50ms | 6.8us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 461.28ms | 32.32us/次 | 97.12ms | 6.8us |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 460.93ms | 32.30us/次 | 96.91ms | 6.8us |
| `… > nn.Module: Qwen2MoeDecoderLayer_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 458.13ms | 31.17us/次 | 100.44ms | 6.8us |

## 7. GPU idle 归因（间隙期间 CPU 在做什么）

| Python 栈（间隙起始时刻） | 归属 idle 时长 |
|---|---|
| `… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward` | 11.371s |
| `… > nn.Module: Qwen2MoeModel_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(791): forward` | 11.369s |
| `… > torch/_dynamo/eval_frame.py(1039): _fn > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380>` | 11.229s |
| `… > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380> > torch/utils/checkpoint.py(224): forward` | 8.362s |
| `… > nn.Module: Qwen2MoeDecoderLayer_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 432.60ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 429.81ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 422.68ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 419.61ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 417.50ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 413.68ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 411.10ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 408.66ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 407.64ms |
| `… > nn.Module: Qwen2MoeDecoderLayer_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/deprecation.py(120): wrapped_func > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward` | 406.99ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 403.47ms |

## 8. Kernel Storm（< 5us 的碎片 kernel）

| Python 栈 | storm / 总数 | 占比 | 该帧 GPU 时间 |
|---|---|---|---|
| `… > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x76736e9dcaa0>` | 1,440/1,440 | 100.0% | 2.80ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_15 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x76736e9dcaa0>` | 1,440/1,440 | 100.0% | 2.80ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_16 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x76736e9dcaa0>` | 1,440/1,440 | 100.0% | 2.80ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x76736e9dcaa0>` | 1,440/1,440 | 100.0% | 2.80ms |
| `… > nn.Module: Qwen2MoeSparseMoeBlock_20 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x76736e9dcaa0>` | 1,440/1,440 | 100.0% | 2.80ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_10 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,548/14,272 | 80.9% | 46.04ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_9 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,531/14,271 | 80.8% | 46.11ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_8 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,315/14,018 | 80.7% | 45.23ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_13 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,325/14,038 | 80.7% | 45.30ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_15 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,511/14,272 | 80.7% | 45.90ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_12 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,509/14,271 | 80.6% | 46.21ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_17 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,461/14,212 | 80.6% | 45.79ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_11 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,505/14,272 | 80.6% | 46.16ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_18 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,534/14,320 | 80.5% | 46.31ms |
| `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` | 11,496/14,275 | 80.5% | 46.07ms |

## 9. Top GPU kernel

| kernel | 次数 | GPU 时间 | 均值 | 排队延迟 | grid | block | 占用率 | Python 栈 |
|---|---|---|---|---|---|---|---|---|
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a…` | 3,336 | 243.23ms | 72.91us | 18960.7us | 320 | 512 | 70.0% | `… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x76736e9dcaa0>` |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a…` | 19,202 | 72.54ms | 3.78us | 11.0us | 148 | 128 | 8.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `nvjet_tst_128x128_64x6_2x1_v_bz_NTT` | 10,750 | 58.80ms | 5.47us | 7.5us | 114 | 384 | n/a | `… > nn.Module: Linear_4506 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::BinaryFunctor<c10:…` | 29,306 | 56.91ms | 1.94us | 7.6us | 51 | 128 | 3.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > nn.Module: Qwen2MoeMLP_907 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(254): forward` |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c1…` | 18,522 | 55.25ms | 2.98us | 7.8us | 2048 | 128 | 75.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at_cuda_detail::cub::DeviceRadixSortSingleTileKernel<at_cuda_detail::cub::D…` | 11,452 | 53.58ms | 4.68us | 5.9us | 1 | 256 | n/a | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a…` | 11,452 | 49.01ms | 4.28us | 7.6us | 8 | 128 | n/a | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::(anonymous namespace)::write_indices<long>(long*, at::native::(…` | 11,452 | 38.16ms | 3.33us | 6.0us | 1 | 256 | n/a | `… > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x76736e9dcaa0>` |
| `void at::native::indexFuncLargeIndex<c10::BFloat16, long, unsigned int, 2, 2, -2…` | 9,600 | 37.93ms | 3.95us | 6.9us | 592 | 128 | 32.0% | `… > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method index_add_ of Tensor object at 0x766f6be27160>` |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::n…` | 5,822 | 37.18ms | 6.39us | 6.7us | 64 | 512 | 14.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_23 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, lo…` | 16,144 | 35.53ms | 2.20us | 7.5us | 37 | 256 | 4.0% | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `nvjet_tst_24x64_64x16_4x1_v_bz_TNN` | 4,564 | 33.22ms | 7.28us | 8.1us | 60 | 384 | n/a | `… > nn.Module: Linear_2810 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a…` | 11,564 | 32.07ms | 2.77us | 7.6us | 1 | 128 | n/a | `… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` |
| `void at_cuda_detail::cub::DeviceSelectSweepKernel<at_cuda_detail::cub::detail::d…` | 11,452 | 31.50ms | 2.75us | 5.8us | 1 | 384 | n/a | `… > nn.Module: Qwen2MoeSparseMoeBlock_14 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward > <built-in method where of type object at 0x76736e9dcaa0>` |
| `nvjet_tst_128x128_64x6_1x2_h_bz_NTT` | 5,375 | 30.90ms | 5.75us | 8.1us | 114 | 384 | n/a | `… > nn.Module: Linear_4507 > torch/nn/modules/module.py(1779): _call_impl > torch/nn/modules/linear.py(130): forward > <built-in function linear>` |

## 10. 自动结论与优化方向

- **GPU 热点帧**：`01_capture_trace.py(158): <module> > 01_capture_trace.py(141): main` —— 1.690s，占全部 kernel 时间 97.4%（408,274 个 kernel）。
- **GPU idle**：11.440s，占时间跨度 86.8%。 → 优先查 CPU 侧瓶颈 / 同步点，而不是继续优化 kernel 本体。
- **kernel 碎片化**：309,593/408,898 个 kernel 短于 5us（75.7%）。 → 典型的逐元素/小算子风暴，建议算子融合、MoE grouped GEMM、或 CUDA Graph 捕获。
- **CPU 调度开销**：op 内 launch 前的总耗时 32.437s（相当于 kernel 时间的 1869.7%）。 → Python/ATen dispatch 已成瓶颈，建议 torch.compile / CUDA Graph / 减少每步 Python 逻辑。
- **self GPU 前三帧**：`… > torch/_dynamo/eval_frame.py(1039): _fn > torch/utils/checkpoint.py(342): checkpoint > torch/autograd/function.py(565): apply > <built-in method apply of FunctionMeta object at 0x23935380>` 354.54ms（20.4%）；`… > torch/optim/sgd.py(105): step > torch/optim/sgd.py(250): sgd > torch/optim/sgd.py(378): _multi_tensor_sgd > <built-in method _foreach_add_ of type object at 0x76736e9dcaa0>` 198.27ms（11.4%）；`… > transformers/models/qwen2_moe/modeling_qwen2_moe.py(669): forward > nn.Module: Qwen2MoeSparseMoeBlock_19 > torch/nn/modules/module.py(1779): _call_impl > transformers/models/qwen2_moe/modeling_qwen2_moe.py(605): forward` 20.61ms（1.2%）。 → 这是真正「自己产生」GPU 时间的位置，优化动作应落在这里（inclusive 榜的第一名是根节点，无操作意义）。
- **最大 idle 责任帧**：`… > nn.Module: Qwen2MoeForCausalLM_0 > torch/nn/modules/module.py(1779): _call_impl > transformers/utils/generic.py(912): wrapper > transformers/models/qwen2_moe/modeling_qwen2_moe.py(1062): forward`，归属 11.371s。
- **谨慎项**：624 个 kernel 只有低置信度归属（CUDA Graph replay / 缺 correlation / 多 stream memcpy 等），已排除在 Top 排名之外，需要人工复核。

---

口径说明：inclusive = 该帧及其子树 kernel 的 GPU 时间之和；self = 只算直接归属于该帧的 kernel；op_overhead = cpu_op 开始到它内部 launch 事件结束的 CPU 时间；排队延迟 = kernel 开始执行时间 - 对应 launch 事件时间（> 0 说明 GPU 侧排队）。
