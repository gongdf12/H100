python /home/gdf/prune_sd3/RL_obs/lib/wanda_main_sd3.py \
    --model_family sdxl \
    --model_path /home/gdf/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-xl-base-1.0 \
    --prune_method wanda \
    --sparsity_ratio 0.10 \
    --sparsity_type structured \
    --num_samples 50 \
    --batch_size 4 \
    --dataset gcc3m \
    --height 1024 \
    --width 1024 \
    --num_inference_steps 25 \
    --guidance_scale 7.0 \
    --minlayer 0 \
    --num_pruned_groups 4 \
    --seed 24432 \
    --timestep_weight_strategy uniform \
    --device cuda:0 \
    --demo_dir Wanda_Structured_SDXL_test.png \
    --demo_evaluate

#-----------------sdxl_wanda
# BASE_ARGS=(
#     --model_family sdxl
#     --model_path /root/autodl-tmp/modelscope_models/sdxl
#     --prune_method wanda
#     --sparsity_type structured
#     --num_samples 50
#     --batch_size 4
#     --dataset gcc3m
#     --height 1024
#     --width 1024
#     --num_inference_steps 25
#     --guidance_scale 7.0
#     --minlayer 0
#     --num_pruned_groups 4
#     --seed 24432
#     --timestep_weight_strategy uniform
#     --device cuda:0
#     --demo_dir Wanda_SD3_Structured_test.png
#     --save_model /root/autodl-tmp/prune_sd3/save_model/wandasdxl
#     --demo_evaluate
# )

# # 循环 sparsity_ratio: 0.1, 0.2, 0.3, ..., 0.6
# for ratio in $(seq 0.1 0.1 0.9); do
#     echo "========================================="
#     echo "正在运行 sparsity_ratio = $ratio"
#     echo "========================================="

#     python /root/autodl-tmp/prune_sd3/RL_obs/lib/wanda_main_sd3.py \
#         "${BASE_ARGS[@]}" \
#         --sparsity_ratio "$ratio"
# done

# echo "全部完成！"