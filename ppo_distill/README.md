# ppo_distill —— DMD2 蒸馏 / PPO 训练

```
test.py        SDXL DMD2 4-step 推理最小复现（hf-mirror 加载 tianweiy/DMD2 unet + LCMScheduler）
DMD2/          完整训练框架（fork 自 tianweiy/DMD2，NeurIPS 2024）
  main/        train_sd.py, sd_guidance.py, sd_unified_model.py, edm/, sdxl/, coco_eval/, data/
  dnnlib/ torch_utils/ third_party/edm/     StyleGAN2/EDM 基础设施
  experiments/{sdv1.5,sdxl,imagenet}/       各模型训练配置
  fsdp_configs/ docs/ figures/
  train_old.log        初始训练日志（12K）
  train_new_a3c.log    actor-critic（PPO 式）训练日志（2.0M）
wandb_runs/            /home/gdf/wandb/wandb 的 7 个 run（2025-12-21 ~ 12-28）日志快照
```

上游：<https://github.com/tianweiy/DMD2>（论文 arXiv 2405.14867）。

### 未上传

| 路径 | 体积 | 原因 |
|---|---|---|
| `DMD2/data_model_train/` | 51G | 训练数据 + 中间模型 |
| `DMD2/wandb/` | 1.1G | wandb 运行记录 |
| `DMD2/train_change.log` | 155M | 超长训练日志 |
| `DMD2/.git/` | 4.7M | 上游仓库历史（保持快照干净） |

### 跑

```bash
cd DMD2 && pip install -r requirements.txt
python main/train_sd.py --config experiments/sdxl/*.yaml   # 具体配置见 experiments/
python ../test.py                                          # 4-step 推理冒烟测试
```
