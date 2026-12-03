#!/usr/bin/env bash

BASE_ARGS=(
    --model_path /home/gdf/prune_sd3/sd3-medium-diffusers
    --model_family sd3
    --prune_method diff-pruning
    --seed 24432
    --sparsity_type structured
    --diff_pruning_thr 0.05
    --diff_pruning_max_steps 1000
    --timestep_weight_strategy log_decrease
    --timestep_min_weight 0.8
    --timestep_max_weight 1.2
    --dataset gcc3m
    --num_samples 50
    --num_inference_steps 25
    --batch_size 4
    --height 1024
    --width 1024
    --guidance_scale 7.0
    --num_pruned_groups 4
    --device cuda:1
    --demo_evaluate
    --demo_dir Diff_Pruning_SD3_test.png
    --save_model /home/gdf/prune_sd3/save_model/diff_prun
)

# 循环 sparsity_ratio: 0.1, 0.2, 0.3, ..., 0.6
for ratio in $(seq 0.30 0.15 0.6); do
    echo "========================================="
    echo "正在运行 sparsity_ratio = $ratio"
    echo "========================================="

    python /home/gdf/prune_sd3/RL_obs/lib/diff_pruning_main.py \
        "${BASE_ARGS[@]}" \
        --sparsity_ratio "$ratio"
done

echo "全部完成！"



#-------------------------------------------
# set -euo pipefail

# BASE_ARGS=(
#     --model_path /root/autodl-tmp/modelscope_models/sd35_large
#     --model_family sd3
#     --prune_method diff-pruning
#     --seed 24432
#     --sparsity_type structured
#     --diff_pruning_thr 0.05
#     --diff_pruning_max_steps 1000
#     --timestep_weight_strategy uniform
#     --timestep_min_weight 0.8
#     --timestep_max_weight 1.2
#     --dataset gcc3m
#     --num_samples 50
#     --num_inference_steps 25
#     --batch_size 1
#     --height 1024
#     --width 1024
#     --guidance_scale 7.0
#     --num_pruned_groups 4
#     --demo_evaluate
#     --demo_dir Diff_Pruning_SD3_test.png
#     --save_model /root/autodl-tmp/prune_sd3/save_model/diff_sd3large
#     --maxlayer 36
# )

# for ratio in $(seq 0.15 0.15 0.9); do
#     echo "========================================="
#     echo "正在运行 sparsity_ratio = $ratio"
#     echo "========================================="

#     python /root/autodl-tmp/prune_sd3/RL_obs/lib/diff_pruning_main.py \
#         "${BASE_ARGS[@]}" \
#         --sparsity_ratio "$ratio"
# done

# echo "全部完成！"

#------------------------------------------------------------------------------------
# BASE_ARGS=(
#     --model_path /root/autodl-tmp/modelscope_models/sdxl
#     --model_family sdxl
#     --prune_method diff-pruning
#     --seed 24432
#     --sparsity_type structured
#     --diff_pruning_thr 0.05
#     --diff_pruning_max_steps 1000
#     --timestep_weight_strategy uniform
#     --timestep_min_weight 0.8
#     --timestep_max_weight 1.2
#     --dataset gcc3m
#     --num_samples 50
#     --num_inference_steps 25
#     --batch_size 4
#     --height 1024
#     --width 1024
#     --guidance_scale 7.0
#     --num_pruned_groups 4
#     --demo_evaluate
#     --demo_dir Diff_Pruning_SD3_test.png
#     --save_model /root/autodl-tmp/prune_sd3/save_model/diff_sdxl
# )

# for ratio in $(seq 0.1 0.1 0.9); do
#     echo "========================================="
#     echo "正在运行 sparsity_ratio = $ratio"
#     echo "========================================="

#     python /root/autodl-tmp/prune_sd3/RL_obs/lib/diff_pruning_main.py \
#         "${BASE_ARGS[@]}" \
#         --sparsity_ratio "$ratio"
# done

# echo "全部完成！"