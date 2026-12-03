# 未上传的剪枝权重

`diff_pruning_sd3medium_20.pth`（**3.4 GB**）超出 GitHub 单文件限制，因此没有放进仓库。
本文件是可复原的元信息：

| 项 | 值 |
|---|---|
| 文件名 | `diff_pruning_sd3medium_20.pth` |
| 本机路径 | `/home/gdf/out_model/diff_pruning_sd3medium_20.pth` |
| 大小 | 3,641,877,534 字节（3.4 GiB） |
| 修改时间 | 2026-04-14 |
| MD5 | `6cc469a31e131153bf8a99bfd6855645` |

校验方式：

```bash
md5sum diff_pruning_sd3medium_20.pth
# 期望输出：6cc469a31e131153bf8a99bfd6855645  diff_pruning_sd3medium_20.pth
```

## 它是什么

对 SD3-Medium（MMDiT）做 20% **差分/结构化剪枝**后得到的模型权重，是
`prune_sd3/`（剪枝）与 `sd3_edge_mobile/`（INT4 端侧导出）之间的中间产物：

```
prune_sd3  ──►  out_model/diff_pruning_sd3medium_20.pth  ──►  sd3_edge_mobile (INT4 ONNX + Android)
```

对比效果图见 [`../eval_output/Diff_Pruning_SD3_test.png`](../eval_output/Diff_Pruning_SD3_test.png)。

如果需要托管，建议用 Git LFS 或 Hugging Face Hub：

```bash
# Git LFS 方案
git lfs install && git lfs track "*.pth"
cp /home/gdf/out_model/diff_pruning_sd3medium_20.pth . && git add .gitattributes diff_pruning_sd3medium_20.pth

# 或直接传 HF
huggingface-cli upload <user>/<repo> /home/gdf/out_model/diff_pruning_sd3medium_20.pth
```
