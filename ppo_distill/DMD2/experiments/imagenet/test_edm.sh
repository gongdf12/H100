# Change TIMESTAMP_TBD to the real one
export WANDB_MODE=offline
export WANDB_ENTITY='test'
export WANDB_PROJECT='gdf'
CUDA_VISIBLE_DEVICES=9 python /home/gdf/asychronous_decent_adam/distill/DMD2/main/edm/test_folder_edm.py \
    --folder /home/gdf/asychronous_decent_adam/distill/DMD2/data_model_train/data/imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch/time_1760407287_seed10 \
    --wandb_name test_imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch \
    --wandb_entity $WANDB_ENTITY \
    --wandb_project $WANDB_PROJECT \
    --resolution 64 --label_dim 1000  \
    --ref_path /home/gdf/asychronous_decent_adam/distill/DMD2/data_model_train/data/imagenet_fid_refs_edm.npz \
    --detector_url /home/gdf/asychronous_decent_adam/distill/DMD2/data_model_train/data/inception-2015-12-05.pkl  