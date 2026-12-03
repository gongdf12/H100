from main.edm.ppo_noise.edm_network import get_edm_network
import torch.nn.functional as F
import torch.nn as nn
import dnnlib 
import pickle 
import torch
import copy 
import numpy as np
import main.edm.ppo_noise.networks_edm2 as nets
from loguru import logger
import math
def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0):
    # from https://github.com/crowsonkb/k-diffusion
    ramp = torch.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas


class UniformNoiseSampler:
    def __init__(self, sigma_min=0.002, sigma_max=80.0, rho=7, steps=1000):
        ramp = torch.linspace(0, 1, steps)
        min_inv_rho = sigma_min ** (1 / rho)
        max_inv_rho = sigma_max ** (1 / rho)
        self.sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
        
    def __call__(self, ref):
        idx = torch.randint(0, len(self.sigmas), [ref.shape[0]])
        sigma = self.sigmas[idx].view(-1, 1, 1, 1).to(ref)
        return sigma

#----------------------------------------------------------------------------
# LogNormal noise sampler.

class LogNormalNoiseSampler:
    def __init__(self, P_mean=-0.8, P_std=1.6):
        self.P_mean = P_mean
        self.P_std = P_std

    def __call__(self, ref):
        rnd_normal = torch.randn([ref.shape[0], 1, 1, 1])
        sigma = (rnd_normal * self.P_std + self.P_mean).exp().to(ref)
        return sigma

def cosine_annealing_with_restarts(t, T_0, T_mult, eta_max, eta_min=0):
    """
    带重启的余弦退火公式
    """
    # 计算当前周期
    T_cur = t
    T_i = T_0
    cycles = 0
    
    while T_cur >= T_i:
        T_cur -= T_i
        T_i *= T_mult
        cycles += 1
    
    # return eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * T_cur / T_i))
    return 0.5
def convert_small_negatives_by_quantile(tensor, ratio=1.0):
    """
    将较小的负数转为0，保留较大的负数
    ratio: 转换比例，0.5表示大约50%的负数会被转为0
    """
    negative_mask = tensor < 0
    negatives = tensor[negative_mask]
    
    if len(negatives) == 0:
        return tensor.clone()
    
    # 计算负数的分位数
    quantile_val = torch.quantile(negatives.abs(), ratio)
    
    # 创建结果张量
    result = tensor.clone()
    
    # 将绝对值小于等于分位数的负数转为相反数（即较小的负数转为正数）
    small_neg_mask = negative_mask & (tensor.abs() <= quantile_val)
    result[small_neg_mask] = -result[small_neg_mask]  # 取相反数
    result[small_neg_mask] = 0.0
    return result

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

        # some training hyper-parameters 
        self.sigma_data = args.sigma_data
        self.sigma_max = args.sigma_max
        self.sigma_min = args.sigma_min
        self.rho = args.rho

        self.gan_classifier = args.gan_classifier
        self.diffusion_gan = args.diffusion_gan 
        self.diffusion_gan_max_timestep = args.diffusion_gan_max_timestep
        # self.cos = cosine_annealing_with_restarts(0, , args.cos_T_mult, eta_max=0.5, eta_min=0.3)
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
    def compute_generator_ration(self,latents,labels,dict_all):
       
        if dict_all.get('generated_image_old') is None :
            # loss_fake=torch.tensor(0.0,device=latents.device)
            ratio = torch.tensor(1.0,device=latents.device)
            logger.debug("frist step")
        
        else:
                # latents = latents
                # batch_size = latents.shape[0]
                latent_new = dict_all['generated_image_old']
                start_img = dict_all['scaled_noisy_image']
                timestep_sigma = dict_all['timestep_sigma']
            
                score_new = start_img - latent_new
                score_old = dict_all['score'] #老的score
                # 这个函数用来计算前半段损失
            
                snrs = timestep_sigma**-2
            
                
                weights = snrs + 1.0 / self.sigma_data**2
                weights = weights.view(self.args.batch_size, 1, 1, 1)
                log_new = torch.nan_to_num(score_new)
                log_old = torch.nan_to_num(score_old)
                # with torch.no_grad():
                    
                #     # weight_factor = torch.abs(score_old).mean(dim=[1, 2, 3], keepdim=True)    
                #     # grad = (score_new-score_old) / weight_factor
                #     grad = score_new -score_old
                #     grad = torch.nan_to_num(grad) 
                # log_new = score_new#.mean(dim = tuple(range(1,score_new.ndim)))
                # log_old = score_old#.mean(dim = tuple(range(1,score_old.ndim)))
                # logger.debug(f's1_shape:{score_new.shape},s2_shape:{score_old.shape},weight:{weights.shape}')
                # assert not torch.isnan(score_new).any(), "score_new has NaN"
                # assert not torch.isnan(score_old).any(), "score_old has NaN"
                # assert not torch.isnan(weights).any(), "weights has NaN"
                # inside_exp = weights * score_new - weights * score_old
                # assert not torch.isnan(inside_exp).any(), "inside_exp has NaN"               
                ratio = torch.exp(weights*(log_new-log_old)).mean(dim = tuple(range(1,score_new.ndim)))
                # assert not torch.isnan(ratio).any(), "ratio has NaN"
                # logger.debug(f'ratio:{ratio}')
                # reversed_kl = 
        dict_r={'ratio':ratio,
                
                }
        # dict_all=dict_all
        return dict_r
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
            kl = torch.exp(p_fake) - torch.exp(p_real)
        # this loss gives the grad as gradient through autodiff, following https://github.com/ashawkey/stable-dreamfusion 
        loss = 0.5 * F.mse_loss(original_latents, (original_latents-grad).detach(), reduction="mean")   # 梯度二范数的平方      

        loss_dict = {
            "loss_dm": loss ,
            'kl': kl.mean(dim=[1, 2, 3]),
        }

        dm_log_dict = {
            "dmtrain_noisy_latents": noisy_latents.detach(),
            "dmtrain_pred_real_image": pred_real_image.detach(),
            "dmtrain_pred_fake_image": pred_fake_image.detach(),
            "dmtrain_grad": grad.detach(),
            "dmtrain_gradient_norm": torch.norm(grad).item(),
            "dmtrain_timesteps": timesteps.detach(),
            "dmtrain_timestep_sigma": timestep_sigma.detach(),
            "dmtrain_labels": labels.detach(),
            "dmtrain_latents": latents.detach()
        }
        return loss_dict, dm_log_dict

    def compute_loss_fake(    #  该函数主要用于优化生成器。
        self,
        latents,  # scaled_noise 传进来的
        labels,
        dict_all # 这个字典是用来传递p_thetha计算的必要信息的，包括latents，nosie，sigma，labels，fake_x0_pred,
    ):
       if dict_all.get('latents') is None :
            loss_fake=torch.tensor(0.0,device=latents.device)
            ratio = torch.tensor(1.0,device=latents.device)
            pi_new = torch.tensor(0.0,device=latents.device)
            kl = torch.tensor(0.0,device=latents.device)
            logger.debug("frist step")
            
       else:
            '------------------计算这一轮的更新loss----------' 
            batch_size = latents.shape[0]
            latents_old = dict_all["latents"]
            # noise_old = dict_all["noise"]
            timestep_sigma_old = dict_all["timestep_sigma"]
            sigma_img = dict_all["sigma_img"].reshape(-1, 1, 1, 1)

            noisy_latents_old = dict_all["noisy_latents"]
            labels_old = dict_all["labels"]
            fake_x0_pred = self.fake_unet(
                noisy_latents_old, timestep_sigma_old, labels_old
            ) 
            fake_x0_pred_old = dict_all["fake_x0_pred"]
            # logger.debug(f"sigma_img:{sigma_img.shape},timestep_sigma_old:{timestep_sigma_old.shape}")
            # logger.debug(f"fake_x0_pred_old:{fake_x0_pred_old.shape},fake_x0_pred:{fake_x0_pred.shape},latentsold:{latents_old.shape}")
            ###开始计算g_thetha,但是这个计算太麻烦，会有精度问题
            # t_sigma=(sigma_img**2)*(1.0-(sigma_img/(sigma_img+timestep_sigma_old))**2)
            # u_old=fake_x0_pred_old+ sigma_img/(sigma_img+timestep_sigma_old)*(latents_old-fake_x0_pred_old)
            # u_new=fake_x0_pred+ sigma_img/(sigma_img+timestep_sigma_old)*(latents_old-fake_x0_pred) 
            # g_old = 1.0/(torch.sqrt(2*torch.pi*t_sigma))*torch.exp(-(fake_x0_pred_old-u_old)**2/(2*t_sigma))
            # g_new = 1.0/(torch.sqrt(2*torch.pi*t_sigma))*torch.exp(-(fake_x0_pred-u_new)**2/(2*t_sigma))
            # t=torch.tensor(1.0,device=latents.device)
            # ratio = torch.abs(g_new/g_old-t).mean()
            # logger.debug(f"ratio:{ratio}")
            ## 另一种衡量两个分布差距的计算方式
            sns= timestep_sigma_old**-2
            weights = sns + 1.0 / self.sigma_data**2
            score_new =weights*(latents_old-fake_x0_pred)#.mean(dim = tuple(range(1,)))
            score_old =weights*(latents_old-fake_x0_pred_old)
            log_new = score_new.mean(dim = tuple(range(1,score_new.ndim)))
            log_old = score_old.mean(dim = tuple(range(1,score_old.ndim)))
            # logger.debug(f"log_:{log_new-log_old},{self.args.adv_clip_ratio}")
            # logger.debug(f"log_new:{log_new}")
            # logger.debug(f"log_old:{log_old}")
            pi_new = torch.exp(log_new)
            ratio = torch.exp(log_new-log_old)
            # logger.debug(f"ratio:{ratio}")
            # ratio = log_new/log_old
            # logger.debug(f"k1:{k1}")
            #计算这一轮的kl散度

            sns= timestep_sigma_old**-2
            weights = sns + 1.0 / self.sigma_data**2
            loss_fake = torch.mean(weights*(fake_x0_pred-latents_old)**2)
           
            with torch.no_grad():
              kl = ((torch.exp(latents_old-fake_x0_pred)-torch.exp(dict_all['noise']))*weights).mean(dim=[1,2,3])
              # logger.debug(f"loss_fake:{kl}")






       '------------------计算下一轮的必要信息----------------------'
       with torch.no_grad():
        
            batch_size = latents.shape[0]

            latents1 = latents.detach() # no gradient to generator 
        
            noise = torch.randn_like(latents)

            timesteps = torch.randint(
                0,
                self.num_train_timesteps,
                [batch_size, 1, 1, 1], 
                device=latents.device,
                dtype=torch.long
            )
            timestep_sigma = self.karras_sigmas[timesteps]  #取出时间步骤下的噪声强度
            # logger.debug(f"timestep_sigma111:{timestep_sigma.shape}")
            noisy_latents = latents + timestep_sigma.reshape(-1, 1, 1, 1) * noise  #给图片加噪

            fake_x0_pred_next = self.fake_unet(
                noisy_latents, timestep_sigma, labels
            )  # 输入经过diffusion的图片，时间，标签，预测原始图片

            # snrs = timestep_sigma**-2

            # # weight_schedule karras 
            # weights = snrs + 1.0 / self.sigma_data**2

            # target = latents 

            # loss_fake = torch.mean(
            #     weights * (fake_x0_pred - target)**2  # 预测与真实的差，去训练guidence
            # )  #这个loss是score的二范数

       loss_dict = {
            "loss_fake_mean": loss_fake,
            "ratio":ratio,
            "pi_new": pi_new,
            'kl': kl.detach(),

        }

       fake_log_dict = {
            "faketrain_latents": latents.detach(),
            "faketrain_noisy_latents": noisy_latents.detach(),
            "faketrain_x0_pred": fake_x0_pred_next.detach(),
            "fake_x0_pred": fake_x0_pred_next.detach(),
            "timestep_sigma": timestep_sigma.detach(),
            "noisy_latents": noisy_latents.detach(),
            "latents":latents1.detach(),
            "noise": noise.detach(),
        }
       dict_all = {
            "latents": latents1.detach(),
            "noise": noise.detach(),
            "timestep_sigma": timestep_sigma.detach(),
            "noisy_latents": noisy_latents.detach(),
            "labels": labels.detach(),  
            "fake_x0_pred": fake_x0_pred_next.detach(),
            # "fake_x0_pred_next": fake_x0_pred_next.detach(),
            
        }
       return loss_dict, fake_log_dict,dict_all
    # def compute_closs(self,image,label):

    #     pass
        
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
    
    def compute_generator_clean_cls_loss(self, fake_image, fake_labels,dict_r,dm_dict,step):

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
        with torch.no_grad():
            #  a = convert_small_negatives_by_quantile(pred_realism_on_fake_with_grad)
             
            a = torch.tanh(pred_realism_on_fake_with_grad)
            #  b = torch.tanh(-dm_dict['kl'] * 100)
            #  logger.debug(f'gener_kl:{dm_dict["kl"]}')
            #  D = a + b
            D=a
            #  kl = -dm_dict['kl']
            # D = F.softplus(-pred_realism_on_fake_with_grad)
        # logger.debug(f"D:{D.mean()}")
        # logger.debug(f"ratio:{dict_r['ratio']}")
        loss1= -dict_r["ratio"]*D
        r2=torch.clamp(dict_r['ratio'],1.0-self.args.adv_g_clip_ratio, max=1.0+self.args.adv_g_clip_ratio)
        loss2 = -r2*D
        loss = torch.max(loss1,loss2)
        # logger.debug(f"ppo_loss:{loss.mean()}")
        r=cosine_annealing_with_restarts(step,50 , 2, eta_max=0.5, eta_min=0.3)
        loss_dict["ppo_loss"] = r*loss.mean()
        loss_dict["gen_cls_loss"] = (1.0-r)*F.softplus(-pred_realism_on_fake_with_grad).mean()
        return loss_dict 

    def compute_guidance_clean_cls_loss(self, real_image, fake_image, real_label, fake_label,fake_dict,step ):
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
        # logger.debug(f"pred_realism_on_fake:{pred_realism_on_fake},self.step:{self.step}")
        classification_loss = F.softplus(pred_realism_on_fake) + F.softplus(-pred_realism_on_real)
        

        with torch.no_grad():
            # adv1=torch.where(pred_realism_on_fake>=0.5,torch.ones_like(pred_realism_on_fake),-torch.ones_like(pred_realism_on_fake))
        # 2.直接使用pred_realism_on_fake
            # adv3 = (pred_realism_on_fake - torch.mean(pred_realism_on_fake))/torch.std(pred_realism_on_fake)
            adv2 = torch.tanh(pred_realism_on_fake)
            # adv4 = torch.tanh(1.0-pred_realism_on_fake)
            # a = (pred_realism_on_fake>torch.median(pred_realism_on_fake)).float()
            # # D= 1.0/(grad/pred_fake_image).mean(dim=[1, 2, 3])
            
            # adv5 = a - (1.0-a)*fake_dict['pi_new']/(D-fake_dict['pi_new'])
            # a =  convert_small_negatives_by_quantile(pred_realism_on_fake)
            
            a = torch.tanh(pred_realism_on_fake)
            # b= torch.tanh(-fake_dict['kl'])
            # logger.debug(f'guid_kl:{b}')
            adv6= a
            
            # logger.debug(f"adv6:{adv6}")
        ##对分类损失进行相关裁剪
        logger.debug(f"step:{step}")
        r=cosine_annealing_with_restarts(step,50 , 2, eta_max=0.5, eta_min=0.3)
        loss1=-fake_dict['ratio'] * adv6
        ratio2 = torch.clamp(fake_dict['ratio'], 1.0-self.args.adv_clip_ratio, max=1.0+self.args.adv_clip_ratio)
        loss2 = -ratio2 * adv6
        loss = torch.max(loss1, loss2)
        log_dict = {
            "pred_realism_on_real": torch.sigmoid(pred_realism_on_real).squeeze(dim=1).detach(),
            "pred_realism_on_fake": torch.sigmoid(pred_realism_on_fake).squeeze(dim=1).detach()
        }

        loss_dict = {
            "guidance_cls_loss": r*loss.mean()+(1-r)*classification_loss.mean()
        }
        return loss_dict, log_dict 

    def generator_forward(
        self,
        image,
        labels,
        dict_all=None,
        step = None,
    ):
        loss_dict = {}
        log_dict = {}
      
        # image.requires_grad_(True)
        dict_r =self.compute_generator_ration(image, labels,dict_all)
        dm_dict, dm_log_dict = self.compute_distribution_matching_loss(image, labels)

        loss_dict.update(dm_dict)
        log_dict.update(dm_log_dict)
       
        if self.gan_classifier:
            clean_cls_loss_dict = self.compute_generator_clean_cls_loss(image, labels,dict_r,dm_dict,step= step)
            loss_dict.update(clean_cls_loss_dict) 
            # 字典的合并操作，相当于在之前的分布匹配损失上加上了gan损失

        # loss_dm = loss_dict["loss_dm"]
        # gen_cls_loss = loss_dict["gen_cls_loss"]

        # grad_dm = torch.autograd.grad(loss_dm, image, retain_graph=True)[0]
        # grad_cls = torch.autograd.grad(gen_cls_loss, image, retain_graph=True)[0]

        # print(f"dm {grad_dm.abs().mean()} cls {grad_cls.abs().mean()}")
        # logger.debug(f'dic_g-all:{dict_all['score']}')
        return loss_dict, log_dict 

    def guidance_forward(
        self,
        image,
        labels,
        real_train_dict=None,
        dict_all=None,
        step = None,
    ):
        fake_dict, fake_log_dict,dict_all = self.compute_loss_fake(
            image, labels,dict_all
        ) #

        loss_dict = fake_dict 
        log_dict = fake_log_dict

        if self.gan_classifier:
            clean_cls_loss_dict, clean_cls_log_dict = self.compute_guidance_clean_cls_loss(
                real_image=real_train_dict['real_image'], 
                fake_image=image,
                real_label=real_train_dict['real_label'],
                fake_label=labels,
                fake_dict=fake_dict,
                step = step

            )
            loss_dict.update(clean_cls_loss_dict)
            log_dict.update(clean_cls_log_dict)
        return loss_dict, log_dict ,dict_all

    def forward(
        self,
        generator_turn=False,
        guidance_turn=False,
        generator_data_dict=None, 
        guidance_data_dict=None,
        step =None
    ):          
        if generator_turn:
            
            loss_dict, log_dict = self.generator_forward(
                image=generator_data_dict['image'],
                labels=generator_data_dict['label'],
                dict_all = generator_data_dict['dict_g_all'],
                step = step
         
            )
            return loss_dict, log_dict 
        elif guidance_turn:
            loss_dict, log_dict ,dict_all= self.guidance_forward(
                image=guidance_data_dict['image'],
                labels=guidance_data_dict['label'],
                real_train_dict=guidance_data_dict['real_train_dict'],
                dict_all = guidance_data_dict['dict_all'],
                step=step
            ) 
            return loss_dict, log_dict ,dict_all
        else:
            raise NotImplementedError 

        # return loss_dict, log_dict 