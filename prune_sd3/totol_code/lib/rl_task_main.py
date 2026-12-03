import argparse
import os 
import numpy as np
import torch
import tempfile
import os
import sys
from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel

from dataloader import get_loaders
from prune import task_aware_prune
from diffusers import StableDiffusion3Pipeline
from  rl  import RLStructuredOBSPruner, RLSearchConfig, ReplayEntry
import tqdm
import torch.nn as nn
from typing import Callable, List, Optional, Tuple,Dict
import copy
from pathlib import Path





def count_params(m):
    return sum(p.numel() for p in m.parameters())

def find_layers(module, layers=[nn.Linear], name=''):  
    '''  递归遍历一个模块，把所有 nn.Linear默认收集成 {完整名字: 模块对象} 的 dict。
    你后面用这些 key 去匹配 "attn.to_q"、"ff.net.2" 等名字。逐行/逐块：'''
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


def sample_trajectory(
    hyper,
    cur_step: int,
    agent,
    original_model ,
    target_modules,
    timestep_weight,
    rm_model,
    eval_prompts,
    q_value_dict: Dict[int, torch.Tensor],
    id = None, # 这个是存储模型的编号，和cur_step合起来可以锁定唯一父模型
    td = None,
) -> None:
    """
    DFS sampler
    """
    if cur_step == int(agent.cfg.sample_step):
        return
    
    cur_n = agent.cfg.sample_num
    q_value_dict[cur_step] = torch.zeros((cur_n,), dtype=torch.float32) # 每一个记录的是一个model_id对应的Q
   
    for i in range(cur_n):
        # generated_model = copy.deepcopy(original_model).to(agent.device) # 拷贝老的模型
        if cur_step ==0 :
            temp_dir = tempfile.TemporaryDirectory() # 创建临时文件夹
            td = temp_dir.name
            print(td,"-----临时文件夹--------")
            # 当模型在第一层的时候不考虑i,此时也不能放在临时文件夹中，会被销毁，放入save_model
            load_path =   os.path.join(hyper.save_model, "base_step_0.pt")    # 上一个采样步的地址
        else :
            td = td 
            load_path =   os.path.join(td, f"base_step{cur_step}_{id}.pt")    # 上一个采样步的地址
        
        if not os.path.exists(load_path):  # 判断文件是否存在
           # 先保存再从保存的模型中开始调用
           torch.save(original_model.transformer, load_path) # 为空将传入的模型存入CPU内存
           

        generated_model = torch.load(load_path, map_location="cuda",weights_only=False)        # 从cpu和内存导入模型
        original_model.transformer = generated_model
        print(f"这是第几次裁剪{i}")
        project,action = agent.sample_action()   # 生成裁剪动作
        #  裁剪模型
        pipe = task_aware_prune(args=hyper,
                    pipe=original_model, 
                    sparsity = project,
                    target_modules=target_modules, 
                    dev=agent.device,
                    timestep_weight=timestep_weight,
                    agent=agent)
        
        # 计算及时奖励
        q = agent.q_from_imagereward(
            pipe=pipe,
            rm_model =rm_model,
            prompts=eval_prompts,
        )  
        q_value_dict[cur_step][i] = float(q)  # 奖励添加
        # 递归调用
        sample_trajectory(cur_step=cur_step + 1, 
                          hyper=hyper,
                          original_model=pipe, 
                          agent=agent,
                          target_modules=target_modules,
                          timestep_weight=timestep_weight,
                          rm_model=rm_model,
                          eval_prompts=eval_prompts,
                          q_value_dict=q_value_dict,
                          id=i,
                          td=td
                    )
        # 计算奖励
        if cur_step + 1 in q_value_dict:
            q_value_dict[cur_step][i] += agent.cfg.discount_factor * torch.max(q_value_dict[cur_step + 1])
        # 这个字典的关键字为采样的步骤，但是对应list【i】是在这个步骤的第i次尝试，只有当采用步骤为0才知道会知道这个动作的好坏
        # 将这些存入buffer
        if cur_step == 0:
            agent.push_replay(
                    q_value=q_value_dict[0][i],
                    action=action,
                    project =project,
            )
            # 临时文件夹的删除
            temp_dir.cleanup() # 整个采样完成，删除临时文件夹
            print('-----------------   finish a dsf')
def sample_trajectory_copy(   
    # 这个函数传入应当是pipe 和 一个基transformer模型，先copy transformer然后将copy与pipe组合生成待裁剪模型，这样可以避免污染
    hyper,
    cur_step: int,
    agent,
    pipe ,
    transformer,
    target_modules,
    timestep_weight,
    rm_model,
    eval_prompts,
    q_value_dict: Dict[int, torch.Tensor],
   
) -> None:
    """
    DFS sampler,这个是copy版本
    """
    if cur_step == int(agent.cfg.sample_step):
        return
    
    cur_n = agent.cfg.sample_num
    q_value_dict[cur_step] = torch.zeros((cur_n,), dtype=torch.float32) # 每一个记录的是一个model_id对应的Q
   
    for i in range(cur_n):
        # 拷贝 pipe的transformer模块
        generated_model_transformer = copy.deepcopy(transformer).to(agent.device).eval()
        pipe.transformer = generated_model_transformer
        generated_model = pipe 
        project,action = agent.sample_action()   # 生成裁剪动作
        #  裁剪模型
        pipe = task_aware_prune(args=hyper,
                    pipe=generated_model, 
                    sparsity = project,
                    target_modules=target_modules, 
                    dev=agent.device,
                    timestep_weight=timestep_weight,
                    agent=agent)
        q = agent.q_from_imagereward(
            pipe=pipe,
            rm_model =rm_model,
            prompts=eval_prompts,
        )  
        
        q_value_dict[cur_step][i] = float(q)  # 奖励添加
        
        next_transformer = pipe.transformer
        # 递归调用
        sample_trajectory_copy(cur_step=cur_step + 1, 
                          hyper=hyper,
                          pipe=pipe, 
                          transformer = next_transformer,
                          agent=agent,
                          target_modules=target_modules,
                          timestep_weight=timestep_weight,
                          rm_model=rm_model,
                          eval_prompts=eval_prompts,
                          q_value_dict=q_value_dict,
                          td=td)
        # 计算奖励
        if cur_step + 1 in q_value_dict:
            q_value_dict[cur_step][i] += agent.cfg.discount_factor * torch.max(q_value_dict[cur_step + 1])
        # 这个字典的关键字为采样的步骤，但是对应list【i】是在这个步骤的第i次尝试，只有当采用步骤为0才知道会知道这个动作的好坏
        # 将这些存入buffer
        if cur_step == 0:
            agent.push_replay(
                ReplayEntry(
                    q_value=float(q),
                    action=action,
                    project = project,
                )
            )

    pass
def rl_search_and_prune(
    *,
    hyper ,
    original_model ,
    prune_agent,
    rm_model,
    eval_prompts,
    target_modules,
    timestep_weight,

) -> Tuple[nn.Module, float]:
    best_Q = 0
    print(prune_agent.cfg,'-------')
    # 进行新的采样，清理save_model文件夹
    file_path = Path(hyper.save_model+"/base_step_0.pt") # 将上一轮的这个文件清理干净

    if file_path.exists():
        file_path.unlink()
        print(f"Deleted: {file_path}")
    else:
        print(f"File not found: {file_path}")
    for rl_epoch in range(0,prune_agent.cfg.rl_epoch):
        Q_dict = {}
        sample_trajectory(
                    hyper=hyper,
                    cur_step=0,
                    original_model=original_model,
                    rm_model=rm_model,
                    eval_prompts=eval_prompts,
                    agent=prune_agent,
                    q_value_dict=Q_dict,
                    target_modules=target_modules,
                    timestep_weight=timestep_weight,
                    
                    )
        print("have finish a  sample -----------",rl_epoch)
        cur_Q_v = torch.max(Q_dict[0]).item()
        if cur_Q_v > best_Q:
            best_Q = cur_Q_v
            pd= prune_agent._pd_update_ppo() # 更新pd
    
    best_model = prune_agent.select_final_entry()  # 这个best_model是一个replaybuffer类型的
    return best_model,best_Q




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, help='text-to-image model, e.g. SD3')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4", "structured","rl_structured"])
    parser.add_argument("--prune_method", type=str, choices=["magnitude", "wanda", "OBS-Diff", "OBS-Diff-Structured", "dsnot", "magnitude_structured","rl_OBS_Diff_Structured"])
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the pruned model.')
    parser.add_argument('--dataset', type=str, default="gcc3m", help='Dataset to use for calibration.')
    parser.add_argument('--num_samples', type=int, default=50, help='Number of samples to use for calibration.')
    parser.add_argument('--minlayer', type=int, default=None, help='Minimum layer to prune')
    parser.add_argument('--maxlayer', type=int, default=None, help='Maximum layer to prune')
    parser.add_argument('--demo_evaluate', action="store_true", help="A single image evaluation by the pruned model")
    parser.add_argument("--demo_dir", type=str, default="eval_output.png", help="Path to save the demo images.")
    parser.add_argument("--num_pruned_groups", type=int, default=4, help="Number of pruned groups.")
    parser.add_argument("--timestep_weight_strategy", type=str, default="uniform", 
                       choices=["uniform", "linear_increase", "linear_decrease", "log_increase", "log_decrease"], help="Timestep weight strategy for Hessian update")
    parser.add_argument("--timestep_min_weight", type=float, default=0.8, help="Min weight for timestep-aware weighting")
    parser.add_argument("--timestep_max_weight", type=float, default=1.2, help="Max weight for timestep-aware weighting")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of inference steps")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--height", type=int, default=512, help="Height of the image")
    parser.add_argument("--width", type=int, default=512, help="Width of the image")
    parser.add_argument("--guidance_scale", type=float, default=7.0, help="Guidance scale")
    parser.add_argument("--no_compensate", action="store_true", help="Skip error compensation in OBS-Diff")
    parser.add_argument("--percdamp", type=float, default=0.01, help="Hessian dampening factor")
    parser.add_argument('--norm_dataset', type=str, default="gcc3m", help='Dataset to use for calibration.')
    parser.add_argument('--task_dataset', type=str, default="task_aware", help='Dataset to use for calibration.')
    parser.add_argument("--prune_num",type=int,default=4)
    args = parser.parse_args()

    # Setting seeds for reproducibility
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    # Handling n:m sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured" and args.sparsity_type != "structured" and args.sparsity_type!="rl_structured":
        assert args.sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))
  
    device = torch.device("cuda:0")
   
    
    print(f"loading model {args.model_path}")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16
    ).to("cuda")
    pipe.transformer.eval()


    if args.minlayer is not None and args.maxlayer is not None:
        args.minlayer = max(args.minlayer, 0)
        args.maxlayer = min(args.maxlayer, pipe.transformer.config.num_layers)
    elif args.minlayer is not None:
        args.minlayer = max(args.minlayer, 0)
        args.maxlayer = pipe.transformer.config.num_layers
    elif args.maxlayer is not None:
        args.maxlayer = min(args.maxlayer, pipe.transformer.config.num_layers)
        args.minlayer = 0
    else:
        args.minlayer = 0
        args.maxlayer = pipe.transformer.config.num_layers
    
    # To ensure the last layer is not pruned (we prune the complete MMDiT layers in structured pruning)
    if args.sparsity_type == "structured":
        if args.maxlayer == pipe.transformer.config.num_layers:
            args.maxlayer = pipe.transformer.config.num_layers - 1
    print(f"pruning from layer {args.minlayer} to {args.maxlayer}")
    print(f"use device {device}")

   
    target_modules = [
            "ff.net.2",
            "ff_context.net.2",
            "ff_context.net.0.proj",
            "ff.net.0.proj",
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
        ]

    if args.sparsity_type == "rl_structured":
        target_modules = [
            "ff.net.2",
            "ff_context.net.2",
            "attn.to_out.0"
        ]
    # if args.prune_method == "rl_OBS_Diff_Structured":
    if args.timestep_weight_strategy == "linear_increase":
        timestep_weight = np.linspace(args.timestep_min_weight, args.timestep_max_weight, args.num_inference_steps)
    elif args.timestep_weight_strategy == "linear_decrease":
        timestep_weight = np.linspace(args.timestep_max_weight, args.timestep_min_weight, args.num_inference_steps)
    elif args.timestep_weight_strategy == "uniform":
        timestep_weight = np.ones(args.num_inference_steps)
    elif args.timestep_weight_strategy == "log_increase":
        linear_space = np.arange(0, args.num_inference_steps)
        timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)

    elif args.timestep_weight_strategy == "log_decrease":
        linear_space = np.arange(0, args.num_inference_steps)
        timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
        timestep_weight = timestep_weight[::-1]

    # print(f"timestep_weight: {timestep_weight}")
    # 统计是否完成裁剪的比例
    # 初始化agent 并且进行裁剪循环
    blocks = pipe.transformer.transformer_blocks
    target_param_nums = {}  # (block_idx, name) -> param_num
    W_num = 0
    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                m = all_module_dict[name]
                # 该模块自身参数量（weight + bias 等）
                param_num = sum(p.numel() for p in m.parameters(recurse=False))
                W_num += param_num
                target_param_nums[(i, name)] = param_num
    
    sum_num = 0
    t={}
    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in all_module_dict:
                m = all_module_dict[name]
                # 该模块自身参数量（weight + bias 等）
                param_num = sum(p.numel() for p in m.parameters(recurse=False))
                sum_num += param_num
                t[(i, name)] = param_num
#    #  统计完整的层和数据
#     print(sum_num,"===========最初总的数据和====")
#     print(t,"------最初的模型层的参数-------")

    cfg = RLSearchConfig()
    agent = RLStructuredOBSPruner(cfg=cfg,totals=target_param_nums,target_global_sparsity=args.sparsity_ratio,device=device,W_num = W_num,total_num =sum_num,pipe=pipe)
    agent._init_pd(pd_init="weights") # 对 pd 进行初始化
    # print("pd init 完成================")
    agent._load_imagereward_model()  # 评估模型
    rm_model = agent.rw
    # 导入评估数据集
    eval_data  = get_loaders(args.task_dataset, 
        num_samples=int(agent.cfg.eval_num_prompts)
    )
    # 这样设计产生的效果是第i个保存模型的裁剪方案是第i个json文件
    prune_num = int(args.sparsity_ratio/cfg.num_prune_ratio)
    torch.save(pipe.transformer,args.save_model+"/best_0_model.pt")
    best_prune = None
    with tqdm.tqdm(total = prune_num , desc=f'Compressing', unit='epoch') as pbar:
        for i in range(0,prune_num):   # prune_num是控制每一轮裁剪多少
            # 每次rl_search_and_prune 都是从上次最强的地方开始的
            # 开始先判断导入，然后组装pipe，使用上次迭代出来的最优方案裁剪，然后保存这个最优同时删除上一次的最优
            save_path = os.path.join(args.save_model,f"best_{i}_model.pt")
            load_path = os.path.join(args.save_model,f"best_{i-1}_model.pt")
            if  os.path.exists(load_path):
                last_model=torch.load(load_path,map_location="cuda",weights_only=False)
                pipe.transformer = last_model
                pipe = task_aware_prune(args=args,
                                        pipe=pipe,
                                        sparsity=best_prune.pd_project,
                                        target_modules=target_modules,
                                        timestep_weight=timestep_weight,
                                        agent=agent,
                                        dev=agent.device)
                torch.save(pipe.transformer,save_path)
                # 删除导入的
                # Path(load_path).unlink()
            best_prune,Q = rl_search_and_prune(
                    hyper=args,
                    original_model=pipe,
                    eval_prompts=eval_data,
                    rm_model=rm_model,
                    prune_agent=agent,
                    target_modules=target_modules,
                    timestep_weight=timestep_weight
                    )
            # blocks = pipe.transformer.transformer_blocks
            # s = 0
            # t_s={}
            # for i in range(args.minlayer, args.maxlayer):
            #     block = blocks[i]
            #     all_module_dict = find_layers(block)
            #     for name in all_module_dict:
            #             m = all_module_dict[name]
            #             # 该模块自身参数量（weight + bias 等）
            #             param_num = sum(p.numel() for p in m.parameters(recurse=False))
            #             s += param_num
            #             t_s[(i, name)] = param_num
            # #  统计完整的层和数据
            # print(s,"===========裁剪一次总的数据和====")
            # print(t_s,"------裁剪一次的模型层的参数-------")
            # assert False


            json_name  = f"prune_num{i}.json"
            agent.save_replay0_to_json(output_dir=args.save_model,file_name=json_name)
            
            print(f"第{i}次打印")
            pbar.update(1)
    last_model=torch.load(args.save_model+f"/best_{prune_num-1}_model.pt",map_location="cuda",weights_only=False)
    pipe.transformer = last_model
    pipe = task_aware_prune(args=args,
                                        pipe=pipe,
                                        sparsity=best_prune.pd_project,
                                        target_modules=target_modules,
                                        timestep_weight=timestep_weight,
                                        agent=agent,
                                        dev=agent.device)
    torch.save(pipe.transformer,args.save_model+f"/best_{prune_num}_model.pt")
    # 保存类对象的relay池子
    agent.save_replay_to_json(output_dir=args.save_model)

        # 评估与保存最优模型
        # 1.检查是否完成了裁剪率
        # 2.检查模型在特定任务上的表现
        # 3.保存模型的参数与相应的裁剪率（.pt 与 json格式）
        

if __name__ == '__main__':
    main()