from third_party.edm.training.networks import EDMPrecond
from main.edm.edm_network import get_imagenet_edm_config
from accelerate.utils import ProjectConfiguration
from accelerate.utils import set_seed
from accelerate import Accelerator
from tqdm import tqdm 
import numpy as np 
import argparse 
import dnnlib
import pickle
import wandb 
import torch 
import scipy 
import glob 
import json 
import time 
import os 
import pandas as pd
import csv
import signal
import sys

wandb.init(project="my_project", mode="offline")
import os
os.environ['WANDB_DIR'] = '/home/gdf/wandb'  # 设置wandb目录

class EvaluateModel:
    def __init__(self, folder, args):
        self.folder = folder
        self.args = args
        self.evaluated_checkpoints = set()
        self.overall_stats = {}
        self.keep_running = True
        
        # Initialize CSV file for FID scores
        self.csv_path = os.path.join(folder, "fid_scores.csv")
        self._init_csv_file()
        
        # Initialize accelerator
        accelerator_project_config = ProjectConfiguration(logging_dir=args.folder)
        self.accelerator = Accelerator(
            gradient_accumulation_steps=1,
            mixed_precision="no",
            log_with="wandb",
            project_config=accelerator_project_config
        )
        
        # Load previous stats
        self._load_previous_stats()
        
        # Initialize wandb
        if self.accelerator.is_main_process:
            self._init_wandb()
            
        # Initialize evaluator
        self.evaluator, self.evaluator_kwargs, self.feature_dim = self.create_evaluator(args.detector_url)
        self.evaluator = self.accelerator.prepare(self.evaluator)
        self.generator = None
        
        # Load reference statistics
        with dnnlib.util.open_url(args.ref_path) as f:
            self.ref_dict = dict(np.load(f))
        
        # Set up signal handler for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle interrupt signals for graceful shutdown"""
        print(f"Received signal {signum}, shutting down gracefully...")
        self.keep_running = False
    
    def _init_csv_file(self):
        """Initialize CSV file for storing FID scores"""
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['checkpoint', 'fid_score', 'evaluation_time'])
    
    def _save_fid_to_csv(self, checkpoint, fid_score):
        """Save FID score to CSV file"""
        evaluation_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        
        with open(self.csv_path, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([checkpoint, fid_score, evaluation_time])
    
    def _load_previous_stats(self):
        """Load previously evaluated statistics"""
        info_path = os.path.join(self.folder, "stats.json")
        if os.path.isfile(info_path) and not self.args.no_resume:
            with open(info_path, "r") as f:
                self.overall_stats = json.load(f)
                self.evaluated_checkpoints = set(self.overall_stats.keys())
        
        if self.accelerator.is_main_process:
            print(f"Folder to evaluate: {self.folder}")
    
    def _init_wandb(self):
        """Initialize wandb logging"""
        run = wandb.init(
            config=self.args, 
            dir='/home/gdf/wandb', 
            mode="online", 
            entity=self.args.wandb_entity, 
            project=self.args.wandb_project
        )
        wandb.run.name = self.args.wandb_name
        print(f"wandb run dir: {run.dir}")
    def find_model_file(self, checkpoint_dir):
        """自动查找模型文件，支持多种格式"""
        # 支持的模型文件格式优先级
        possible_names = [
            "model.safetensors",
            "model.bin",
            "model.pth",
            "model.pt",
            "pytorch_model.bin",
            "checkpoint.pt",
            "weights.bin"
        ]
        
        for name in possible_names:
            model_path = os.path.join(checkpoint_dir, name)
            if os.path.exists(model_path):
                return model_path
        
        # 如果没有找到标准名称，查找目录下所有.bin、.safetensors、.pth、.pt文件
        for ext in [".bin", ".safetensors", ".pth", ".pt"]:
            files = glob.glob(os.path.join(checkpoint_dir, f"*{ext}"))
            if files:
                # 返回第一个找到的文件
                return files[0]
        
        return None
    @staticmethod
    def get_imagenet_config():
        base_config = {
            "img_resolution": 64,
            "img_channels": 3,
            "label_dim": 1000,
            "use_fp16": False,
            "sigma_min": 0,
            "sigma_max": float("inf"),
            "sigma_data": 0.5,
            "model_type": "DhariwalUNet"
        }   
        base_config.update(get_imagenet_edm_config())
        return base_config
    
    def create_generator(self, checkpoint_path, base_model=None):
            """修改create_generator以接收目录而不是文件路径"""
            # 查找模型文件
            model_path = self.find_model_file(checkpoint_path)
            if model_path is None:
                raise FileNotFoundError(f"No model file found in {checkpoint_dir}")
            
            print(f"Found model file: {model_path}")
            
            if base_model is None:
                base_config = self.get_imagenet_config()
                generator = EDMPrecond(**base_config)
                del generator.model.map_augment
                generator.model.map_augment = None
            else:
                generator = base_model

            max_attempts = 3
            for attempt in range(max_attempts):
                try:
                    # 根据文件扩展名使用不同的加载方法
                    if model_path.endswith('.safetensors'):
                        from safetensors.torch import load_file
                        state_dict = load_file(model_path, device="cpu")
                    else:
                        # 对于.bin, .pth, .pt文件使用torch.load
                        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
                    
                    print(f"Successfully loaded checkpoint {model_path} on attempt {attempt+1}")
                    break 
                except Exception as e:
                    print(f"Attempt {attempt+1} failed to load checkpoint {model_path}: {str(e)}")
                    if attempt < max_attempts - 1:
                        print(f"Waiting 5 seconds before retry...")
                        time.sleep(5)
                    else:
                        # 最后一次尝试
                        if model_path.endswith('.safetensors'):
                            # 尝试用torch加载safetensors文件（作为特殊情况处理）
                            try:
                                state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
                                print(f"Successfully loaded safetensors with torch")
                                break
                            except Exception as torch_error:
                                raise Exception(f"Failed to load checkpoint {model_path} after {max_attempts} attempts: {torch_error}")
                        else:
                            raise Exception(f"Failed to load checkpoint {model_path} after {max_attempts} attempts: {e}")

            # 加载状态字典
            missing_keys, unexpected_keys = generator.load_state_dict(state_dict, strict=False)
            print(f"Missing keys: {len(missing_keys)}, Unexpected keys: {len(unexpected_keys)}")
            
            if missing_keys:
                print(f"First 5 missing keys: {missing_keys[:5]}")
            if unexpected_keys:
                print(f"First 5 unexpected keys: {unexpected_keys[:5]}")
            
            return generator 
    
    @staticmethod
    def create_evaluator(detector_url):
        detector_kwargs = dict(return_features=True)
        feature_dim = 2048
        with dnnlib.util.open_url(detector_url, verbose=False) as f:
            detector_net = pickle.load(f)

        detector_net.eval()
        return detector_net, detector_kwargs, feature_dim
    
    @torch.no_grad()
    def sample(self, current_model, args, model_index):
        timesteps = torch.ones(args.eval_batch_size, device=self.accelerator.device, dtype=torch.long)
        current_model.eval()
        all_images = [] 
        all_images_tensor = []

        current_index = 0 

        all_labels = torch.arange(0, args.total_eval_samples*2, 
            device=self.accelerator.device, dtype=torch.long) % args.label_dim

        set_seed(args.seed + self.accelerator.process_index)

        while len(all_images_tensor) * args.eval_batch_size * self.accelerator.num_processes < args.total_eval_samples:
            noise = torch.randn(args.eval_batch_size, 3, 
                args.resolution, args.resolution, device=self.accelerator.device
            ) 

            random_labels = all_labels[current_index:current_index+args.eval_batch_size]
            one_hot_labels = torch.eye(args.label_dim, device=self.accelerator.device)[
                random_labels
            ]

            current_index += args.eval_batch_size

            eval_images = current_model(noise * args.conditioning_sigma, timesteps * args.conditioning_sigma, one_hot_labels) 
            eval_images = ((eval_images + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
            eval_images = eval_images.contiguous() 

            gathered_images = self.accelerator.gather(eval_images)

            all_images.append(gathered_images.cpu().numpy())
            all_images_tensor.append(gathered_images.cpu())

        if self.accelerator.is_main_process:
            print("all_images len ", len(torch.cat(all_images_tensor, dim=0)))

        all_images = np.concatenate(all_images, axis=0)[:args.total_eval_samples]
        all_images_tensor = torch.cat(all_images_tensor, dim=0)[:args.total_eval_samples]

        if self.accelerator.is_main_process:
            grid_size = int(args.test_visual_batch_size**(1/2))
            eval_images_grid = all_images[:grid_size*grid_size].reshape(grid_size, grid_size, args.resolution, args.resolution, 3)
            eval_images_grid = np.swapaxes(eval_images_grid, 1, 2).reshape(grid_size*args.resolution, grid_size*args.resolution, 3)

            data_dict = {
                "generated_image_grid": wandb.Image(eval_images_grid)
            }

            data_dict['image_mean'] = all_images_tensor.float().mean().item()
            data_dict['image_std'] = all_images_tensor.float().std().item()

            wandb.log(
                data_dict,
                step=model_index
            )

        self.accelerator.wait_for_everyone()
        return all_images_tensor 
    
    @torch.no_grad()
    def calculate_inception_stats(self, all_images_tensor, max_batch_size):
        mu = torch.zeros([self.feature_dim], dtype=torch.float64, device=self.accelerator.device)
        sigma = torch.ones([self.feature_dim, self.feature_dim], dtype=torch.float64, device=self.accelerator.device)
        num_batches = ((len(all_images_tensor) - 1) // (max_batch_size * self.accelerator.num_processes ) + 1) * self.accelerator.num_processes 
        all_batches = torch.arange(len(all_images_tensor)).tensor_split(num_batches)
        rank_batches = all_batches[self.accelerator.process_index :: self.accelerator.num_processes]

        for i in tqdm(range(num_batches//self.accelerator.num_processes), unit='batch', disable=not self.accelerator.is_main_process):
            images = all_images_tensor[rank_batches[i]]
            features = self.evaluator(images.permute(0, 3, 1, 2).to(self.accelerator.device), **self.evaluator_kwargs).to(torch.float64)
            mu += features.sum(0)
            sigma += features.T @ features

        # Calculate grand totals.
        mu = self.accelerator.reduce(mu) 
        sigma = self.accelerator.reduce(sigma)
        mu /= len(all_images_tensor)
        sigma -= mu.ger(mu) * len(all_images_tensor)
        sigma /= len(all_images_tensor) - 1
        return mu.cpu().numpy(), sigma.cpu().numpy()
    
    @staticmethod
    def calculate_fid_from_inception_stats(mu, sigma, mu_ref, sigma_ref):
        m = np.square(mu - mu_ref).sum()
        s, _ = scipy.linalg.sqrtm(np.dot(sigma, sigma_ref),disp=False)
        fid = m + np.trace(sigma + sigma_ref - s * 2)
        return float(np.real(fid))
    
    def evaluate_single_checkpoint(self, checkpoint):
        """Evaluate a single checkpoint and save FID to CSV"""
        try:
            if self.accelerator.is_main_process:
                print(f"Evaluating {checkpoint}")
            
            model_index = int(checkpoint.replace("/", "").split("_")[-1])
            
            self.generator = self.create_generator(
                checkpoint, #传递目录进去
                base_model=self.generator
            )
            self.generator = self.generator.to(self.accelerator.device)

            all_images_tensor = self.sample(
                self.generator,
                self.args,
                model_index
            )

            stats = {}
            pred_mu, pred_sigma = self.calculate_inception_stats(
                all_images_tensor, self.args.max_batch_size
            )

            if self.accelerator.is_main_process:
                fid = self.calculate_fid_from_inception_stats(
                    pred_mu, pred_sigma, self.ref_dict['mu'], self.ref_dict['sigma']
                )
                stats["fid"] = fid
            
                print(f"checkpoint {checkpoint} fid {fid}")
                self.overall_stats[checkpoint] = stats
                
                # Save FID score to CSV
                self._save_fid_to_csv(checkpoint, fid)
            
            print('stats', stats.get("fid", "N/A"))
            
            wandb.log(stats, step=model_index)
            torch.cuda.empty_cache()
            
            return stats
            
        except Exception as e:
            if self.accelerator.is_main_process:
                print(f"Error evaluating checkpoint {checkpoint}: {str(e)}")
            # 清理GPU内存
            torch.cuda.empty_cache()
            # 重新抛出异常，让外层处理
            raise
    
    def evaluate_all(self):
        """Continuously evaluate all checkpoints in the folder, checking every 30 seconds"""
        
        if self.accelerator.is_main_process:
            print(f"Starting continuous evaluation. Checking for folder and new checkpoints every 30 seconds.")
            print("Press Ctrl+C to stop.")
        
        check_interval = 30  # 30 seconds
        
        while self.keep_running:
            # Check if folder exists
            if not os.path.exists(self.folder):
                if self.accelerator.is_main_process:
                    print(f"Folder '{self.folder}' does not exist yet. Waiting {check_interval} seconds...")
                
                # Wait for the specified interval before checking again
                for _ in range(check_interval):
                    if not self.keep_running:
                        break
                    time.sleep(1)
                continue  # Skip the rest of the loop and check again
            
            # Get all checkpoints
            new_checkpoints = sorted(glob.glob(os.path.join(self.folder, "*checkpoint_*")))
            
            # Check if any checkpoints were found
            if len(new_checkpoints) == 0:
                if self.accelerator.is_main_process:
                    print(f"No checkpoints found in folder '{self.folder}'. Waiting {check_interval} seconds...")
            else:
                # Filter out already evaluated checkpoints
                new_checkpoints = set(new_checkpoints) - self.evaluated_checkpoints
                new_checkpoints = sorted(list(new_checkpoints))
                
                if len(new_checkpoints) == 0:
                    if self.accelerator.is_main_process:
                        print(f"All {len(new_checkpoints)} checkpoints have been evaluated. Waiting {check_interval} seconds for new ones...")
                else:
                    if self.accelerator.is_main_process:
                        print(f"Found {len(new_checkpoints)} new checkpoints to evaluate")
                    
                    # Evaluate each checkpoint
                    for checkpoint in new_checkpoints:
                        if not self.keep_running:  # Check if we should stop
                            break
                        
                        try:
                            self.evaluate_single_checkpoint(checkpoint)
                            self.evaluated_checkpoints.add(checkpoint)
                        except Exception as e:
                            if self.accelerator.is_main_process:
                                print(f"Failed to evaluate checkpoint {checkpoint}: {str(e)}")
                                print("Clearing current checkpoint list and will retry in next iteration...")
                            # Clear the current new_checkpoints list to force re-detection in next iteration
                            new_checkpoints = []
                            break  # Break out of the checkpoint evaluation loop

                    if self.accelerator.is_main_process and self.keep_running and new_checkpoints:
                        # Save stats to folder only if we successfully evaluated at least one checkpoint
                        with open(os.path.join(self.folder, "stats.json"), "w") as f:
                            json.dump(self.overall_stats, f, indent=2)
                        print(f"Evaluation completed. Waiting {check_interval} seconds for new checkpoints...")
            
            # Wait for the specified interval before checking again
            if self.keep_running:
                # Wait in small increments to allow for graceful shutdown
                for _ in range(check_interval):
                    if not self.keep_running:
                        break
                    time.sleep(1)
        
        if self.accelerator.is_main_process:
            print("Evaluation stopped by user.")
    
    def get_fid_dataframe(self):
        """Return FID scores as a pandas DataFrame"""
        if os.path.exists(self.csv_path):
            return pd.read_csv(self.csv_path)
        else:
            return pd.DataFrame(columns=['checkpoint', 'fid_score', 'evaluation_time'])


if __name__ == "__main__":
    # Example usage
    parser = argparse.ArgumentParser(description="Evaluate model checkpoints")
    parser.add_argument("--folder", type=str, required=True, help="pass to folder")
    parser.add_argument("--wandb_entity", type=str)
    parser.add_argument("--wandb_project", type=str)
    parser.add_argument("--wandb_name", type=str)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--resolution", type=int, default=32)
    parser.add_argument("--total_eval_samples", type=int, default=50000)
    parser.add_argument("--label_dim", type=int, default=10)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--test_visual_batch_size", type=int, default=100)
    parser.add_argument("--max_batch_size", type=int, default=128)
    parser.add_argument("--ref_path", type=str, help="reference fid statistics")
    parser.add_argument("--detector_url", type=str)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--dataset_name", type=str, default="imagenet")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--conditioning_sigma", type=float, default=80.0)

    args = parser.parse_args()
    
    # Initialize and run evaluation
    evaluator = EvaluateModel(folder=args.folder, args=args)
    
    try:
        evaluator.evaluate_all()
    except KeyboardInterrupt:
        print("Evaluation interrupted by user.")
    finally:
        # Print FID scores
        fid_df = evaluator.get_fid_dataframe()
        print("FID Scores:")
        print(fid_df)