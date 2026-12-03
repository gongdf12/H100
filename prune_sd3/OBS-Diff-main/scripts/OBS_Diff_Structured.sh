python /home/gdf/prune_sd3/OBS-Diff-main/main.py \
    --model_path  /home/gdf/prune_sd3/sd3-medium-diffusers \
    --prune_method OBS-Diff-Structured \
    --seed 24432 \
    --sparsity_ratio 0.15 \
    --sparsity_type structured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --minlayer 0 \
    --maxlayer 23 \
    --dataset gcc3m \
    --num_samples 50 \
    --num_inference_steps 25 \
    --batch_size 4 \
    --height 1024 \
    --width 1024 \
    --guidance_scale 5.0 \
    --num_pruned_groups 4 \
    --save_model /home/gdf/prune_sd3/save_model/oral_sdmedium \
    --demo_evaluate \
    --demo_dir OBS_Diff_Structured_test3.png
#------------------下面的是large-------------------
# set -euo pipefail

# BASE_ARGS=(
#     --model_path /root/autodl-tmp/modelscope_models/sd35_large
#     --prune_method OBS-Diff-Structured
#     --seed 24432
#     --sparsity_type structured
#     --timestep_weight_strategy log_decrease
#     --timestep_min_weight 0.8
#     --timestep_max_weight 1.2
#     --minlayer 0
#     --maxlayer  36
#     --dataset gcc3m
#     --num_samples 50
#     --num_inference_steps 25
#     --batch_size 4
#     --height 1024
#     --width 1024
#     --guidance_scale 7.0
#     --num_pruned_groups 4
#     --save_model /root/autodl-tmp/prune_sd3/save_model/sdlarge
#     --demo_evaluate
# )

# for ratio in $(seq 0.15 0.15 0.9); do
#     echo "========================================="
#     echo "正在运行 sparsity_ratio = $ratio"
#     echo "========================================="

#     python /root/autodl-tmp/prune_sd3/OBS-Diff-main/main.py \
#         "${BASE_ARGS[@]}" \
#         --sparsity_ratio "$ratio"
# done

# echo "全部完成！"
#     --demo_dir OBS_Diff_Structured_test3.png


#-------------------------------------------

