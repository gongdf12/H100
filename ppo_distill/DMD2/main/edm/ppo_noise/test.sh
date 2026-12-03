export WANDB_MODE=offline
export WANDB_ENTITY='test'
export WANDB_PROJECT='gdf'
export PYTHONPATH=/home/gdf/ppo_distill/DMD2:$PYTHONPATH
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

CUDA_VISIBLE_DEVICES=1 python /home/gdf/ppo_distill/DMD2/main/edm/ppo_noise/evaluate_model.py \
    --folder /home/gdf/ppo_distill/DMD2/data_model_train/data/imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch/time_1766900743_seed10 \
    --wandb_name test_imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch \
    --wandb_entity $WANDB_ENTITY \
    --wandb_project $WANDB_PROJECT \
    --resolution 64 --label_dim 1000  \
    --ref_path /home/gdf/ppo_distill/DMD2/data_model_train/data/imagenet_fid_refs_edm.npz \
    --detector_url /home/gdf/ppo_distill/DMD2/data_model_train/data/inception-2015-12-05.pkl  