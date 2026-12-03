export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL

mkdir -p /root/autodl-tmp/tmp
export TMPDIR=/root/autodl-tmp/tmp


CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2  /root/autodl-tmp/prune_total/RL_obs/lib/dist_rl_sd3large.py \
    --model_path  /root/autodl-tmp/sd_large/stabilityai/stable-diffusion-3.5-large \
    --prune_method rl_OBS_Diff_Structured \
    --seed 24432 \
    --sparsity_ratio 0.80 \
    --sparsity_type rl_structured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --minlayer 0 \
    --dataset gcc3m \
    --num_samples 50 \
    --num_inference_steps 6 \
    --batch_size 1 \
    --height 512 \
    --width 512 \
    --guidance_scale 7.0 \
    --num_pruned_groups 6 \
    --save_model /root/autodl-tmp/prune_total/save_model \
    --demo_evaluate \
    --demo_dir OBS_Diff_Structured_test_sdxl.png \
    --prune_num 1 \
    --norm_dataset gcc3m \
    --task_dataset task_aware \
    --rl_sample_num 2 \
    --model_family sd3 \