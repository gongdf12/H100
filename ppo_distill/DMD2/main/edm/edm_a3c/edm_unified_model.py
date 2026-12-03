# A single unified model that wraps both the generator and discriminator
from main.edm.edm_a3c.edm_guidance import EDMGuidance
from torch import nn
import torch 
import copy
import torch.nn as nn
from loguru import logger
import torch.nn.functional as F

# 用来当critic模型
class AttentionBatchScoringModel(nn.Module):
    def __init__(self):
        super(AttentionBatchScoringModel, self).__init__()
        
        # 单图像特征提取器 (缩小版)
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 16), 
            nn.ReLU(),
            nn.MaxPool2d(2),   # 32x32

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 32), 
            nn.ReLU(),
            nn.MaxPool2d(2),   # 16x16

            nn.AdaptiveAvgPool2d(1)  # 输出 [batch, 32, 1, 1]
        )
        
        # 注意力机制 (缩小版)
        self.attention = nn.Sequential(
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )
        
        # 批级别评分 (缩小版)
        self.batch_scorer = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1)
        )
    
    def forward(self, x):
        # 输入 [B, 3, 64, 64]，这里 B=32
        B, C, H, W = x.shape
        
        # 特征提取
        features = self.image_encoder(x)  # [B, 32, 1, 1]
        features = features.view(B, 32)   # [B, 32]
        # print(f"features requires_grad: {features.requires_grad}")
        # 注意力权重
        attention_weights = F.softmax(self.attention(features), dim=0)  # [B, 1]
        weighted_features = torch.sum(features * attention_weights, dim=0)  # [32]
        # print(f"weighted_features requires_grad: {weighted_features.requires_grad}")
        # 批次得分
        score = self.batch_scorer(weighted_features)  # [1]
        # print(f"score requires_grad: {score.requires_grad}")
        return score[0]
    



class EDMUniModel(nn.Module):
    def __init__(self, args, accelerator):
        super().__init__()

        self.guidance_model = EDMGuidance(args, accelerator) 

        self.guidance_min_step = self.guidance_model.min_step
        self.guidance_max_step = self.guidance_model.max_step

        if args.initialie_generator:
            self.feedforward_model = copy.deepcopy(self.guidance_model.fake_unet)
            # self.feedforward_model2 = copy.deepcopy(self.guidance_model.fake_unet)
        else:
            raise NotImplementedError("Only support initializing generator from guidance model.")
        
      
        self.critic = AttentionBatchScoringModel()
        self.feedforward_model.requires_grad_(True)
        # self.feedforward_model2.requires_grad_(True)
        self.accelerator = accelerator 
        self.num_train_timesteps = args.num_train_timesteps
  

    def forward(self, scaled_noisy_image,
        timestep_sigma, labels,  
        real_train_dict=None,
        compute_generator_gradient=False,
        generator_turn=False,
        
        guidance_turn=False,
        C_turn = False,
        guidance_data_dict=None,
        
    ):        
        assert (generator_turn and not guidance_turn ) or (guidance_turn and not generator_turn)

        if generator_turn:
            if not compute_generator_gradient:
                with torch.no_grad():
                     generated_image1 = self.feedforward_model(scaled_noisy_image[0], timestep_sigma, labels[0])
                     generated_image2 = self.feedforward_model(scaled_noisy_image[1], timestep_sigma, labels[1])
                     # print(generated_image1.shape,'++++++++')
                     generated_image = torch.stack([generated_image1, generated_image2], dim=0)
            else:            
                generated_image1 = self.feedforward_model(scaled_noisy_image[0], timestep_sigma, labels[0])
                generated_image2 = self.feedforward_model(scaled_noisy_image[1], timestep_sigma, labels[1])
                # print(generated_image1.shape,'++++++++')
                generated_image = torch.stack([generated_image1, generated_image2], dim=0)
            if compute_generator_gradient:
                generator_data_dict = {
                    "image": generated_image,
                    "label": labels,
                    "real_train_dict": real_train_dict,
                    "sigma": timestep_sigma
                }

                # as we don't need to compute gradient for guidance model
                # we disable gradient to avoid side effects (in GAN Loss computation)
                # if hasattr(self.guidance_model, 'module'):
                # # 如果使用了 DDP 包装，通过 .module 访问原始模型
                #    self.guidance_model.module.fake_unet.requires_grad_(False)
                # else:
                # # 如果没有使用 DDP，直接访问
                #    self.guidance_model.fake_unet.requires_grad_(False) #这句导致了梯度消失
                # 在这个地方图片是有梯度的，fakenet参数没有，可以进行反向传播
                self.guidance_model.requires_grad_(False)
                # self.critic.requires_grad_(True)
                loss_dict, log_dict = self.guidance_model(
                    generator_turn=True,
                    guidance_turn=False,
                    generator_data_dict=generator_data_dict,
                    criticmodel=self.critic
                )
                self.guidance_model.requires_grad_(True)
            else:
                loss_dict = {} 
                log_dict = {} 

            log_dict['generated_image'] = generated_image1.detach() 
            
            log_dict['guidance_data_dict'] = {
                "image": generated_image.detach(),
                "label": labels.detach(),
                "real_train_dict": real_train_dict
            }
           
        
        elif guidance_turn:
            assert guidance_data_dict is not None 
            # logger.info('have into gui')
            # self.guidance_model.module.fake_unet.requires_grad_(True)
            # self.guidance_model.module.critic.requires_grad_(False)
            # for name, param in self.guidance_model.named_parameters():
            #   if param.grad is None:
            #     print(name)
            loss_dict, log_dict = self.guidance_model(
                generator_turn=False,
                guidance_turn=True,
                guidance_data_dict=guidance_data_dict,
                criticmodel=self.critic
            )
            # print('have done ++++++++++++++++++++++++++++++++++++++++++++++')

        return loss_dict, log_dict




