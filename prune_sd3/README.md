# prune_sd3 —— SD3-Medium 剪枝

SD3-Medium（MMDiT）上做**一次性剪枝**的工作区，三种技术路线并存：

| 子目录 | 内容 |
|---|---|
| `totol_code/` | 主入口：`main.py`、`rl_agent_structured.py`、`lib/`、`scripts/`（OBS_Diff_Structured/Semi/Unstructured、rl_*、sdxl_dist 等 9 个启动脚本）、`data/`（剪枝预算 json）、`sd3_medium_json_data/`（逐层重要性/OBS 统计，每份 244K） |
| `OBS-Diff-main/` | OBS-Diff 官方实现（非结构化剪枝基线）；`figures/`（8.9M 论文配图）未上传 |
| `RL_obs/` | RL + OBS 的结构化剪枝变体；`data/`（2.8G 校准激活）未上传 |
| `total_code_large/` | **SD3-Large** 分支的整套代码（`lib/dist_rl_sd3large.py`、`prune.py`、`rl.py`、`dataloader.py`、`test.py` 等 7 个文件与 `totol_code` 不同） |
| `total_model_sdxl/` | **SDXL** 分支的整套代码（`lib/dist_rl_sdxl.py`、`dataloader.py`、`prune.py`、`rl.py`、`test.py` 等 8 个文件与 `totol_code` 不同） |
| `GCC3/` | `fruit.csv` + `Validation_GCC-1.1.0-Validation.tsv`（2.6M）；`Train_GCC-training*.tsv`（1.08G）未上传 |
| `local_dataset/` | `dataset_dict.json`（COCO 采样字典）；`train/`+`test2017/` 图像 7G 未上传 |

上游代码：OBS-Diff（<https://arxiv.org/abs/2510.06751>，Apache-2.0）。

### 未上传

* `sd3-medium-diffusers/`（29G，原始权重，可从 `stabilityai/stable-diffusion-3-medium-diffusers` 获取）
* `eval/`（213M，213 张全量评测图；代表性对比图见 `../eval_output/`）
* 剪枝产物 `pruned_model_0.45.pt` / `diff_pruning_sd3medium_20.pth`（见 `../out_model/README.md`）

### 跑

```bash
pip install -r requirements.txt
bash totol_code/scripts/OBS_Diff_Structured.sh   # 结构化 OBS 剪枝
bash totol_code/scripts/rl_obs.sh                # RL + OBS
bash totol_code/scripts/OBS_Diff_Unstructured.sh # 非结构化基线
```

脚本内的路径默认指向本机绝对路径（`/home/gdf/prune_sd3/...`），迁移时需改 `data/*.json` 与脚本头部变量。
