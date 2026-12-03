# A single unified model that wraps both the generator and discriminator
from main.edm.ppo_noise.edm_guidance import EDMGuidance
from torch import nn
import torch 
import copy
from loguru import logger
class EDMUniModel(nn.Module):
    def __init__(self, args, accelerator):
        super().__init__()
        
        self.guidance_model = EDMGuidance(args, accelerator) 

        self.guidance_min_step = self.guidance_model.min_step
        self.guidance_max_step = self.guidance_model.max_step

        if args.initialie_generator:
            self.feedforward_model = copy.deepcopy(self.guidance_model.fake_unet)
        else:
            raise NotImplementedError("Only support initializing generator from guidance model.")
        
        import torch.nn as nn

        self.netC = nn.Sequential(
            # 输入: [B, 3, 64, 64]
            nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, stride=2, padding=1),   # 64x64 -> 32x32
            nn.GroupNorm(num_groups=32, num_channels=128),
            nn.SiLU(),

            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1), # 32x32 -> 16x16
            nn.GroupNorm(num_groups=32, num_channels=256),
            nn.SiLU(),

            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4, stride=2, padding=1), # 16x16 -> 8x8
            nn.GroupNorm(num_groups=32, num_channels=512),
            nn.SiLU(),

            nn.Conv2d(in_channels=512, out_channels=768, kernel_size=4, stride=2, padding=1), # 8x8 -> 4x4
            nn.GroupNorm(num_groups=32, num_channels=768),
            nn.SiLU(),

            nn.Conv2d(in_channels=768, out_channels=768, kernel_size=4, stride=4, padding=0), # 4x4 -> 1x1
            nn.GroupNorm(num_groups=32, num_channels=768),
            nn.SiLU(),

            nn.Conv2d(in_channels=768, out_channels=1, kernel_size=1, stride=1, padding=0),   # 1x1 -> 1x1
            nn.Sigmoid()
        )
          # 用这个网络做简单的分类器,它会输出一个batch_size的概率。它的标签是真假label，判断图片是r/f。
        
        # self.netC.requires_grad_(True)

        self.feedforward_model.requires_grad_(True)

        self.accelerator = accelerator 
        self.num_train_timesteps = args.num_train_timesteps
    def criterion(self,image,labels):
        out = self.netC(image).squeeze(dim=[2, 3])#输入形式【batchsize，768，8，8】
        err = nn.BCELoss()(out,labels)
        return err

    def forward(self, scaled_noisy_image,
        timestep_sigma, labels,  
        real_train_dict=None,
        compute_generator_gradient=False,
        generator_turn=False,
        guidance_turn=False,
        C_turn = False,
        guidance_data_dict=None,
        step = None,
    ):        
        assert (generator_turn and not guidance_turn) or (guidance_turn and not generator_turn) 
        dict_g_all = real_train_dict['dict_g_all']
        if generator_turn:
            if not compute_generator_gradient:
                with torch.no_grad():
                    # logger.debug(f"shape of gensigma:{timestep_sigma.shape}")
                    generated_image = self.feedforward_model(scaled_noisy_image, timestep_sigma, labels)
            else:            
                generated_image = self.feedforward_model(scaled_noisy_image, timestep_sigma, labels)
                with torch.no_grad():
                    score = scaled_noisy_image - generated_image
                
                # 这个用来产生kl散度
                if dict_g_all.get('scaled_noisy_image') is not None:
                    generated_image_old =self.feedforward_model(dict_g_all['scaled_noisy_image'],dict_g_all['timestep_sigma'],dict_g_all['labels'])
                    # 这个用来计算ppo损失(旧的noise从新生成)
                

                    real_train_dict['dict_g_all'].update ({'generated_image_old':generated_image_old,
                                                       
                                                       })
            if compute_generator_gradient:
                generator_data_dict = {
                    "image": generated_image,
                    "label": labels,
                    "real_train_dict": real_train_dict,
                    "dict_g_all":real_train_dict['dict_g_all'],
                    
                }

                # as we don't need to compute gradient for guidance model
                # we disable gradient to avoid side effects (in GAN Loss computation)
                self.guidance_model.requires_grad_(False)
                loss_dict, log_dict = self.guidance_model(
                    generator_turn=True,
                    guidance_turn=False,
                    generator_data_dict=generator_data_dict,
                    step = step

                )
                self.guidance_model.requires_grad_(True)
                dict_g_all.update({'score':score.detach(),
                                                'timestep_sigma':timestep_sigma.detach(),
                                                'labels':labels.detach(),
                                                'scaled_noisy_image':scaled_noisy_image.detach(),})
            else:
                loss_dict = {} 
                log_dict = {} 
                dict_g_all =real_train_dict['dict_g_all']

            log_dict['generated_image'] = generated_image.detach() 

            log_dict['guidance_data_dict'] = {
                "image": generated_image.detach(),
                "label": labels.detach(),
                "real_train_dict": real_train_dict,
                # "sigma_img": timestep_sigma.detach(),
            }
          
            return loss_dict, log_dict,dict_g_all
        elif guidance_turn:
            assert guidance_data_dict is not None 
            loss_dict, log_dict,dict_all = self.guidance_model(
                generator_turn=False,
                guidance_turn=True,
                guidance_data_dict=guidance_data_dict,
                step = step

            )
            return loss_dict, log_dict,dict_all

        return loss_dict, log_dict




