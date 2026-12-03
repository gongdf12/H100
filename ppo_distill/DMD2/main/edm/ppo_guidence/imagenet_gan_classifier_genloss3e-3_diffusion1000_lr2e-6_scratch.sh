export CHECKPOINT_PATH=/home/gdf/asychronous_decent_adam/distill/DMD2/data_model_train/data
export WANDB_ENTITY='gdf'
export WANDB_PROJECT='edm_train'
export PYTHONPATH=/home/gdf/asychronous_decent_adam/distill/DMD2:$PYTHONPATH
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
CUDA_VISIBLE_DEVICES=3,5,7  torchrun --nproc_per_node 3 --nnodes 1 main/edm/ppo_guidence/new_train_edm_a3c.py \
    --generator_lr 2e-6  \
    --guidance_lr 2e-6  \
    --cls_lr 2e-6 \
    --train_iters 400000 \
    --output_path /home/gdf/asychronous_decent_adam/distill/DMD2/data_model_train/data/imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch \
    --batch_size 16 \
    --initialie_generator --log_iters 500 \
    --resolution 64 \
    --label_dim 1000 \
    --dataset_name "imagenet" \
    --seed 10 \
    --model_id data_model_train/data/edm-imagenet-64x64-cond-adm.pkl \
    --use_fp16 \
    --real_image_path data_model_train/data/imagenet-64x64_lmdb \
    --dfake_gen_update_ratio 5 \
    --cls_loss_weight 1e-2 \
    --ppo_loss_weight 1e-2 \
    --gan_classifier \
    --gen_cls_loss_weight 3e-3 \
    --diffusion_gan \
    --diffusion_gan_max_timestep 1000 \
    --delete_ckpts \
    --max_checkpoint 500 \
    --wandb_iters 900 \
    --wandb_entity 'gdf' \
    --wandb_project 'edm_train' \
    --wandb_name "imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch"   \
    --adv_clip_ratio 0.2 \
    --checkpoint_path /home/gdf/asychronous_decent_adam/distill/DMD2/data_model_train/data/imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch/time_1760171191_seed10_2.18/checkpoint_model_149500 \
 