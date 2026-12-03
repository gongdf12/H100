python /home/gdf/prune_sd3/RL_obs/lib/concept_main.py \
  --model_path /home/gdf/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-xl-base-1.0 \
  --model_family sdxl \
  --concept_prompt "/home/gdf/prune_sd3/local_dataset/train/final_pure_cat_prompts.tsv" \
  --concept_mode fused \
  --concept_save_path "/home/gdf/prune_sd3/save_model/concept_attribution.pt" \
  --height 1024 \
  --width 1024 \
  --num_inference_steps 25 \
  --guidance_scale 7.0 \
  --concept_num_latent_samples 2 \
  --concept_n_est 2 \
  --concept_fused_alpha 0.5 \
  --concept_fused_beta 0.5 \
 
