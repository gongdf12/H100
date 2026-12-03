from main.edm.edm_network import get_edm_network
import torch.nn.functional as F
import torch.nn as nn
import dnnlib 
import pickle 
import torch
import copy 
from loguru import logger
import statistics

# import os
# os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'
def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0):
    # from https://github.com/crowsonkb/k-diffusion
    ramp = torch.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas


#  用于判别器的模型和更新,实际上完成了GAN的训练
import torch.nn.functional as F 
from torchvision.models import inception_v3
import torchvision.models as models
import numpy as np
from scipy.linalg import sqrtm
from torch.nn.functional import adaptive_avg_pool2d






def extract_features(images, model, batch_size=16, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    从图像批次中提取Inception-v3特征
    
    参数:
        images: 图像张量，形状为 [N, 3, H, W]，值范围应在[0, 1]
        model: *经过修改的*预训练Inception-v3模型 (其fc层应为nn.Identity)
        batch_size: 每次处理的图像数量
        device: 计算设备
    
    返回:
        features: 提取的特征，形状为 [N, 2048]
    """
    # model.to(device) 和 model.eval() 应该在函数外部完成，避免重复操作
    
    # 确保图像尺寸正确
    if images.shape[2] != 299 or images.shape[3] != 299:
        images = torch.nn.functional.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
    
    # 将图像值从[0,1]归一化到[-1,1]，这是Inception模型期望的输入范围
    images = images * 2 - 1
    
    features = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size].to(device)
            
            # 因为模型被修改过，feat直接就是我们需要的2048维特征
            feat = model(batch)
            
            # Inception-v3在训练模式下可能会返回一个包含辅助输出的元组
            # 在eval模式下通常不会，但为了代码健壮性，保留此检查
            if isinstance(feat, tuple):
                feat = feat[0]
            
            # 【已修正】下面的代码是错误的根源，需要被移除
            # 因为修改后的模型已经隐式地包含了全局平均池化并且输出了2D张量
            # feat = adaptive_avg_pool2d(feat, (1, 1)) # <-- 错误行，移除
            # feat = feat.view(feat.size(0), -1)      # <-- 无需展平，移除
            
            features.append(feat.cpu())
    
    return torch.cat(features, dim=0)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    计算两个多元高斯分布之间的Fréchet距离 (数值稳定版本)
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    assert mu1.shape == mu2.shape, "均值向量维度不匹配"
    assert sigma1.shape == sigma2.shape, "协方差矩阵维度不匹配"
    
    diff = mu1 - mu2
    
    # 加上一个小的对角正则，防止协方差矩阵奇异
    offset = np.eye(sigma1.shape[0]) * eps
    covmean, _ = sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
    covmean = np.nan_to_num(covmean,nan=0.0, posinf=1e10, neginf=-1e10)
    # 如果有 nan 或 inf，重算一次
    if not np.isfinite(covmean).all():
        covmean, _ = sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)

    # 如果有虚部，直接取实部（标准做法）
    if np.iscomplexobj(covmean):
        if np.max(np.abs(covmean.imag)) > 1e-6:
            print(f"[警告] 协方差矩阵平方根存在虚部，最大值 {np.max(np.abs(covmean.imag))}，已取实部")
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    fid = (diff.dot(diff) + np.trace(sigma1) +
           np.trace(sigma2) - 2 * tr_covmean)
    return fid


def calculate_fid(batch1, batch2, model):
    """
    计算两个图像批次之间的Fréchet Inception Distance
    
    参数:
        batch1: 第一个图像批次，形状为 [N, 3, H, W]
        batch2: 第二个图像批次，形状为 [M, 3, H, W]
        model: *经过修改的*预训练Inception-v3模型
    
    返回:
        fid_score: FID分数
    """
    # print('batch1size', batch1.shape, 'batch2size', batch2.shape)
    if model is None:
        raise ValueError("必须提供一个预训练并修改过的Inception-v3模型")
    
    # 提取特征
    # 注意：这里的model应该是已经.to(device)和.eval()过的
    features1 = extract_features(batch1, model)
    features2 = extract_features(batch2, model)
    features1 = torch.nan_to_num(features1, nan=0.0)
    features2 = torch.nan_to_num(features2, nan=0.0)
    # 转换为numpy数组
    f1 = features1.numpy()
    f2 = features2.numpy()
    
    # 计算均值和协方差
    mu1, sigma1 = np.mean(f1, axis=0), np.cov(f1, rowvar=False)
    mu2, sigma2 = np.mean(f2, axis=0), np.cov(f2, rowvar=False)
    
    # 计算FID
    fid_score = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    
    return fid_score



class EDMGuidance(nn.Module):
    def __init__(self, args, accelerator):
        super().__init__()
        self.args = args 
        self.accelerator = accelerator 

        with dnnlib.util.open_url(args.model_id) as f:
            temp_edm = pickle.load(f)['ema']

        # initialize the real unet  #在这个地方引入真实模型，并且固定
        self.real_unet = get_edm_network(args)        
        self.real_unet.load_state_dict(temp_edm.state_dict(), strict=True)
        self.real_unet.requires_grad_(False)
        del self.real_unet.model.map_augment
        self.real_unet.model.map_augment = None

        # initialize the fake unet  # 拷贝一个对抗虚拟可改变模型
        self.fake_unet = copy.deepcopy(self.real_unet)            
        self.fake_unet.requires_grad_(True)
        #critic model
        # self.critic = AttentionBatchScoringModel()
        # self.critic.requires_grad_(True)
        #打分系统

        self.inception_model = inception_v3(weights=models.Inception_V3_Weights.DEFAULT, transform_input=False)
         
        self.inception_model.fc = nn.Identity() 
        self.inception_model.requires_grad_(False)
        #加入一个数组用于实现GRPO
        self.scores = []
        # some training hyper-parameters 
        self.sigma_data = args.sigma_data
        self.sigma_max = args.sigma_max
        self.sigma_min = args.sigma_min
        self.rho = args.rho

        self.gan_classifier = args.gan_classifier
        self.diffusion_gan = args.diffusion_gan 
        self.diffusion_gan_max_timestep = args.diffusion_gan_max_timestep

        if self.gan_classifier:
            self.cls_pred_branch = nn.Sequential(
                nn.Conv2d(kernel_size=4, in_channels=768, out_channels=768, stride=2, padding=1), # 8x8 -> 4x4 
                nn.GroupNorm(num_groups=32, num_channels=768),
                nn.SiLU(),
                nn.Conv2d(kernel_size=4, in_channels=768, out_channels=768, stride=4, padding=0), # 4x4 -> 1x1
                nn.GroupNorm(num_groups=32, num_channels=768),
                nn.SiLU(),
                nn.Conv2d(kernel_size=1, in_channels=768, out_channels=1, stride=1, padding=0), # 1x1 -> 1x1
            ) 
            self.cls_pred_branch.requires_grad_(True)       

        self.num_train_timesteps = args.num_train_timesteps  
        # small sigma first, large sigma later
        karras_sigmas = torch.flip(
            get_sigmas_karras(self.num_train_timesteps, sigma_max=self.sigma_max, sigma_min=self.sigma_min, 
                rho=self.rho
            ),
            dims=[0]
        )    
        self.register_buffer("karras_sigmas", karras_sigmas)

        self.min_step = int(args.min_step_percent * self.num_train_timesteps)
        self.max_step = int(args.max_step_percent * self.num_train_timesteps)
        del temp_edm
    



    '''-------------------------------------------------------------------'''
    def compute_diff_actions(self,latents,labels,real_image,model,dict_old):
        original_latents = latents 
        batch_size = latents.shape[0]
        # for name, param in self.critic.named_parameters():
        #     print(f'name: {name}: requires_grad: {param.requires_grad}+++++++++++++')
        with torch.no_grad():
            timesteps = torch.randint(
                self.min_step, 
                min(self.max_step+1, self.num_train_timesteps),
                [batch_size, 1, 1, 1], 
                device=latents.device,
                dtype=torch.long
            )

            noise = torch.randn_like(latents)
            # noise1 = torch.randn_like(latents)

            timestep_sigma = self.karras_sigmas[timesteps]
            noisy_latents = latents + timestep_sigma.reshape(-1, 1, 1, 1) * noise
            # noisy_latents1 = latents + timestep_sigma.reshape(-1, 1, 1, 1) * noise1



            pred_real_image = self.real_unet(noisy_latents, timestep_sigma, labels)
            pred_fake_image = self.fake_unet(noisy_latents, timestep_sigma, labels)

            # pred_real_image1 = self.real_unet(noisy_latents1, timestep_sigma, labels)
            #控制变量，产生两个real_image和一个fake-imge  
            p_real = (latents - pred_real_image) # score of real_net
            # p_real1 = (latents - pred_real_image1)
            p_fake = (latents - pred_fake_image)  # score of fake_net
            p_fake_old = (latents - dict_old["pred_fake_image"])
            # 裁剪guidence输出的score，防止剧烈变动
            r = torch.clamp(p_fake_old/p_fake, min=1.0-self.args.adv_clip_ratio, max=1.0+self.args.adv_clip_ratio)
            p_fake = r * p_fake
            ##################
            weight_factor = torch.abs(p_real).mean(dim=(1,2,3),keepdim=True)
            grad = (p_real - p_fake)/weight_factor
            grad = torch.nan_to_num(grad)
      
            s_r = calculate_fid(latents, real_image, self.inception_model)
            s_r = torch.as_tensor(s_r,dtype=torch.float32, device=grad.device)
          
        s_c=model(grad.detach())
       
        loss = 0.5 * F.mse_loss(original_latents, (original_latents-grad).detach(), reduction="mean")
       
        dict_actions ={
            "kl": loss,
            "s_c": s_c,
            "s_r": s_r,
            
        }
        dict_log = {
            "dmtrain_noisy_latents": noisy_latents.detach(),
            "dmtrain_pred_real_image": pred_real_image.detach(),
            "dmtrain_pred_fake_image": pred_fake_image.detach(),
            "dmtrain_grad": grad.detach(),
            "dmtrain_gradient_norm": torch.norm(grad).item(),
            "dmtrain_timesteps": timesteps.detach(),
            "dmtrain_latents": latents.detach(),
            
        }
       
        return dict_actions,dict_log

  
    ''' ------------------------------------------------------------------'''
    def compute_distribution_matching_loss( #计算伪网络与真实网络的差异，分布匹配损失，最终返回 MSE 损失来优化 fake_unet。
        self, 
        latents,
        labels
    ):
        original_latents = latents 
        batch_size = latents.shape[0]

        with torch.no_grad():
            timesteps = torch.randint(
                self.min_step, 
                min(self.max_step+1, self.num_train_timesteps),
                [batch_size, 1, 1, 1], 
                device=latents.device,
                dtype=torch.long
            )

            noise = torch.randn_like(latents)

            timestep_sigma = self.karras_sigmas[timesteps]
            
            noisy_latents = latents + timestep_sigma.reshape(-1, 1, 1, 1) * noise

            pred_real_image = self.real_unet(noisy_latents, timestep_sigma, labels)

            pred_fake_image = self.fake_unet(
                noisy_latents, timestep_sigma, labels
            )

            p_real = (latents - pred_real_image) # score of real_net
            p_fake = (latents - pred_fake_image)  # score of fake_net

            weight_factor = torch.abs(p_real).mean(dim=[1, 2, 3], keepdim=True)    
            grad = (p_real - p_fake) / weight_factor
                
            grad = torch.nan_to_num(grad) 

        # this loss gives the grad as gradient through autodiff, following https://github.com/ashawkey/stable-dreamfusion 
        loss = 0.5 * F.mse_loss(original_latents, (original_latents-grad).detach(), reduction="mean")   # 梯度二范数的平方      

        loss_dict = {
            "loss_dm": loss 
        }

        dm_log_dict = {
            "dmtrain_noisy_latents": noisy_latents.detach(),
            "dmtrain_pred_real_image": pred_real_image.detach(),
            "dmtrain_pred_fake_image": pred_fake_image.detach(),
            "dmtrain_grad": grad.detach(),
            "dmtrain_gradient_norm": torch.norm(grad).item(),
            "dmtrain_timesteps": timesteps.detach(),
        }
        return loss_dict, dm_log_dict

    def compute_loss_fake(    #  该函数主要用于优化生成器。
        self,
        latents,  # scaled_noise 传进来的
        labels,
    ):
        
        batch_size = latents.shape[0]
        # print(latents.shape,'----------------------------------------')
        latents = latents.detach() # no gradient to generator 
    
        noise = torch.randn_like(latents)

        timesteps = torch.randint(
            0,
            self.num_train_timesteps,
            [batch_size, 1, 1, 1], 
            device=latents.device,
            dtype=torch.long
        )
        timestep_sigma = self.karras_sigmas[timesteps]  #取出时间步骤下的噪声强度
        noisy_latents = latents + timestep_sigma.reshape(-1, 1, 1, 1) * noise  #给图片加噪
        # 三个输入都没有梯度最后输出有梯度
        # print(timestep_sigma.requires_grad,'--------------------------------')
        fake_x0_pred = self.fake_unet(
            noisy_latents, timestep_sigma, labels
        )  # 输入经过diffusion的图片，时间，标签，预测原始图片
        # print(fake_x0_pred.requires_grad,'[[[[[[[[[[[[[[[[]]]]]]]]]]]]]]]]')
        snrs = timestep_sigma**-2

        # weight_schedule karras 
        weights = snrs + 1.0 / self.sigma_data**2

        target = latents 

        loss_fake = torch.mean(
            weights * (fake_x0_pred - target)**2  # 预测与真实的差，去训练guidence
        )  #这个loss是score的二范数
        # 这个地方加一个前后网络的范数以稳定fake网络的训练
        loss_dict = {
            "loss_fake_mean": loss_fake
        }

        fake_log_dict = {
            "faketrain_latents": latents.detach(),
            "faketrain_noisy_latents": noisy_latents.detach(),
            "faketrain_x0_pred": fake_x0_pred.detach()
        }
        return loss_dict, fake_log_dict
   

   
    def compute_cls_logits(self, image, label):  # 分类器引导损失
        if self.diffusion_gan:
            timesteps = torch.randint(
                0, self.diffusion_gan_max_timestep, [image.shape[0]], device=image.device, dtype=torch.long
            )
            timestep_sigma = self.karras_sigmas[timesteps]
            image = image + timestep_sigma.reshape(-1, 1, 1, 1) * torch.randn_like(image)
        else:
            timesteps = torch.zeros([image.shape[0]], dtype=torch.long, device=image.device)
            timestep_sigma = self.karras_sigmas[timesteps]

        rep = self.fake_unet(
            image, timestep_sigma, label, return_bottleneck=True
        ).float() 
        # logger.info(f'repshape:{rep.shape}')
        logits = self.cls_pred_branch(rep).squeeze(dim=[2, 3]) # 自写的网络层
        #logger.info(f'logitshape:{logits.shape},logits:{logits}')
        return logits

    def compute_generator_clean_cls_loss(self, fake_image, fake_labels):

        """生成器的分类损失：
           输入伪造图像和标签；
           使用 compute_cls_logits 获取 logit；
           使用 -softplus(logit) 作为损失，鼓励生成器生成能欺骗分类器的图像
           """
        loss_dict = {} 

        pred_realism_on_fake_with_grad = self.compute_cls_logits(
            image=fake_image, 
            label=fake_labels
        )
        loss_dict["gen_cls_loss"] = F.softplus(-pred_realism_on_fake_with_grad).mean()
        return loss_dict 

    def compute_guidance_clean_cls_loss(self, real_image, fake_image, real_label, fake_label):
        """指导器的分类损失：

            输入真实图像和伪造图像；
            使用 compute_cls_logits 得到真假 logits；
            使用 softplus(-logit_real) + softplus(logit_fake) 作为对抗损失；
            返回分类器引导的损失。"""
        
        
        
        pred_realism_on_real = self.compute_cls_logits(
            real_image.detach(), real_label, 
        )
        pred_realism_on_fake = self.compute_cls_logits(
            fake_image.detach(), fake_label, 
        )
        classification_loss = F.softplus(pred_realism_on_fake) + F.softplus(-pred_realism_on_real)

        log_dict = {
            "pred_realism_on_real": torch.sigmoid(pred_realism_on_real).squeeze(dim=1).detach(),
            "pred_realism_on_fake": torch.sigmoid(pred_realism_on_fake).squeeze(dim=1).detach()
        }

        loss_dict = {
            "guidance_cls_loss": classification_loss.mean()
        }
        return loss_dict, log_dict 

    def generator_forward(
        self,
        image,
        labels,
        real_image,
        model
    ):
        loss_dict = {} 
        log_dict = {}
        g1 ,log1= self.compute_diff_actions(image[0],labels[0],real_image=real_image,model=model)
        g2 ,log2= self.compute_diff_actions(image[1],labels[1],real_image=real_image,model=model)
        
        s_c=torch.stack([g1['s_c'],g2['s_c']],dim=0)

        s_r = torch.stack([g1['s_r'],g2['s_r']],dim=0)

        #  这个地方的s_c应该用grpo算法。
        a=g1['s_c'].item()
        b=g2['s_c'].item()

        if len(self.scores)<10:
           self.scores.append(a)
           self.scores.append(b)
           alpha=torch.sigmoid(g1['s_c'].detach().clone())
           beta=torch.sigmoid(g2['s_c'].detach().clone())
           loss_actor = -torch.log(torch.sigmoid(alpha*g1['kl']+beta*g2['kl']))
        else:
           
           alpha = (a-statistics.mean(self.scores))/(statistics.variance(self.scores))
           beta =(b-statistics.mean(self.scores))/(statistics.variance(self.scores))
           self.scores.pop(0)
           self.scores.append(a)
           self.scores.pop(0)
           self.scores.append(b)
           loss_actor = -torch.log(torch.sigmoid(alpha*g1['kl']+beta*g2['kl']))
        
        loss_critic= 0.5*F.mse_loss(s_c,s_r)
       
        loss_dict.update({
            "loss_dm":loss_actor,
            "loss_critic":loss_critic
        })
        # image.requires_grad_(True)
        #dm_dict, dm_log_dict = self.compute_distribution_matching_loss(image, labels)

        # loss_dict.update(dm_dict)
        # log_dict.update(dm_log_dict)

        if self.gan_classifier:
            clean_cls_loss_dict = self.compute_generator_clean_cls_loss(image, labels)
            loss_dict.update(clean_cls_loss_dict) 
            # 字典的合并操作，相当于在之前的分布匹配损失上加上了gan损失
       
        log_dict.update(log1)
        
        return loss_dict, log_dict 

    def guidance_forward(
        self,
        image,
        labels,
        real_train_dict=None
    ):  
      
        fake_dict, fake_log_dict = self.compute_loss_fake(
            image, labels
        ) #

        loss_dict = fake_dict 
        log_dict = fake_log_dict

        if self.gan_classifier:
            clean_cls_loss_dict, clean_cls_log_dict = self.compute_guidance_clean_cls_loss(
                real_image=real_train_dict['real_image'], 
                fake_image=image,
                real_label=real_train_dict['real_label'],
                fake_label=labels
            )
            loss_dict.update(clean_cls_loss_dict)
            log_dict.update(clean_cls_log_dict)
        return loss_dict, log_dict 

    def forward(
        self,
        generator_turn=False,
        guidance_turn=False,
        generator_data_dict=None, 
        guidance_data_dict=None,
        criticmodel=None
    ):  
         
        if generator_turn:
            loss_dict, log_dict = self.generator_forward(
                image=generator_data_dict['image'],
                labels=generator_data_dict['label'],
                real_image=generator_data_dict['real_train_dict']['real_image'],
                model=criticmodel
            )
        elif guidance_turn:
            
            loss_dict, log_dict = self.guidance_forward(
                image=guidance_data_dict['image'][0],
                labels=guidance_data_dict['label'][0],
                real_train_dict=guidance_data_dict['real_train_dict']
            ) 
        else:
            raise NotImplementedError 

        return loss_dict, log_dict 