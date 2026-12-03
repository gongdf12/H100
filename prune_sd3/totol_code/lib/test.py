# a=[1,2]
# b=[1,3]
# c=a+b
# print(c)
# from collections import defaultdict
# modules_by_block = defaultdict(list)  # 创建一个字典
# modules_by_block[1].append('111')
# print(modules_by_block)
# a=[[(0,'attn.0'),(0,"attn.1")],[(1,'ff.2'),(1,'ff.3')]]
# for g_idx, group in enumerate(a):
#         print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")
# import numpy as np
# a={1:1,2:2}
# c=[1,2]
# a.values()*2
# print(a)
# # d=a.values()+c
# # print (d)
# import torch
# m=torch.tensor([1.0,2.0,3.0])
# print(float(m[1]))
# import os 
# print(os.path.isdir('/home/gdf/prune_sd3/save_model'))
# import torch
# import torch.nn as nn

# class Dispatcher:
#     def __init__(self):
#         self.mode = 'normal'   # 'normal' or 'task'

#     def set_mode(self, mode):
#         self.mode = mode

#     def hook(self, module, input, output):
#         if self.mode == 'normal':
#             return self._normal_hook(module, input, output)
#         elif self.mode == 'task':
#             return self._task_hook(module, input, output)
#         # 其他情况不执行任何操作

#     def _normal_hook(self, module, input, output):
#         print("Normal hook logic")
#         return output

#     def _task_hook(self, module, input, output):
#         print("Task hook logic")
#         # 修改输出示例
#         return output * 2

# model = nn.Linear(10, 5)
# dispatcher = Dispatcher()

# # 只注册一个钩子
# model.register_forward_hook(dispatcher.hook)

# # 测试
# x = torch.randn(1, 10)
# dispatcher.set_mode('normal')
# out = model(x)          # 打印 "Normal hook logic"

# dispatcher.set_mode('task')
# out = model(x)          # 打印 "Task hook logic"
# import torch 
# a=torch.inf
# b=0.9
# c=a+b
# print(1/2 * c)
# import os
# from pathlib import Path
# from modelscope import snapshot_download

# # 先在线下载到 ModelScope 缓存
# ms_image_reward_dir = snapshot_download("zai-org/ImageReward")
# ms_bert_dir = snapshot_download("AI-ModelScope/bert-base-uncased")

# # 给 bert 补一个可选空文件（防止 transformers 请求它时报错）
# added = Path(ms_bert_dir) / "added_tokens.json"
# if not added.exists():
#     added.write_text("{}", encoding="utf-8")

# repo_to_dir = {
#     "THUDM/ImageReward": Path(ms_image_reward_dir),
#     "bert-base-uncased": Path(ms_bert_dir),
# }

# import huggingface_hub
# import huggingface_hub.file_download as fd
# import transformers.utils.hub as tfhub

# def _ms_hf_hub_download(repo_id, filename, *args, **kwargs):
#     rid = repo_id.split("@")[0]
#     if rid in repo_to_dir:
#         p = repo_to_dir[rid] / filename.replace("\\", "/")
#         if p.is_file():
#             print(f"[ms-hit] {rid}/{filename} -> {p}")
#             return str(p)
#         # 可选文件兜底
#         if rid == "bert-base-uncased" and filename == "added_tokens.json":
#             return str(added)
#         raise FileNotFoundError(f"Missing {rid}/{filename} in {repo_to_dir[rid]}")
#     raise FileNotFoundError(f"Repo {rid} is not mapped to ModelScope")

# huggingface_hub.hf_hub_download = _ms_hf_hub_download
# fd.hf_hub_download = _ms_hf_hub_download
# tfhub.hf_hub_download = _ms_hf_hub_download

# # 关键：同时 patch 两个模块
# import ImageReward.models.BLIP.blip as blip_mod
# import ImageReward.models.BLIP.blip_pretrain as blip_pretrain_mod
# from transformers import BertTokenizer

# def init_tokenizer_local():
#     tok = BertTokenizer.from_pretrained(ms_bert_dir, local_files_only=True)
#     tok.add_special_tokens({'bos_token': '[DEC]'})
#     tok.add_special_tokens({'additional_special_tokens': ['[ENC]']})
#     tok.enc_token_id = tok.additional_special_tokens_ids[0]
#     return tok

# blip_mod.init_tokenizer = init_tokenizer_local
# blip_pretrain_mod.init_tokenizer = init_tokenizer_local

# # 再加载
# import os
# import torch
# import ImageReward as RM
# import ImageReward.utils as IRU
# IRU.hf_hub_download = _ms_hf_hub_download
# prompt = "a painting of an ocean with clouds and birds, day time, low depth field effect"
# prompts = ["a painting of an ocean with clouds and birds, day time, low depth field effect","a serene seascape painting with drifting clouds and birds in the sky, bright daytime lighting, and a shallow depth-of-field effect"]
# img_prefix = "assets/images"
# generations = [f"{pic_id}.webp" for pic_id in range(1, 3)]
# img_list = [os.path.join(img_prefix, img) for img in generations]
# model = RM.load("ImageReward-v1.0")
# # with torch.no_grad():
# #     ranking, rewards = model.inference_rank(prompt, img_list)
# #     # Print the result
# #     print("\nPreference predictions:\n")
# #     print(f"ranking = {ranking}")
# #     print(f"rewards = {rewards}")
# #     for index in range(len(img_list)):
# #         score = model.score(prompt, img_list[index])
# #         print(f"{generations[index]:>16s}: {score:.2f}")
# rewds =  model.score(prompts,img_list)
# print(rewds)
# import json
# import torch
# import numpy as np
# from pathlib import Path
# def _to_jsonable(obj):
#     if isinstance(obj, torch.Tensor):
#         obj = obj.detach().cpu()
#         return obj.item() if obj.numel() == 1 else obj.tolist()
#     if isinstance(obj, np.ndarray):
#         return obj.tolist()
#     if isinstance(obj, np.generic):
#         return obj.item()
#     if isinstance(obj, dict):
#         # 关键：把 key 转成 str，避免 tuple key 报错
#         return {str(k): _to_jsonable(v) for k, v in obj.items()}
#     if isinstance(obj, (list, tuple, set)):
#         return [_to_jsonable(v) for v in obj]
#     if obj is None or isinstance(obj, (str, int, float, bool)):
#         return obj
#     return str(obj)
# payload = {"1": 1, "2": {(0,0): 0}}
# out = Path("/home/gdf/prune_sd3/save_model/replay0.json")
# out.parent.mkdir(parents=True, exist_ok=True)
# payload = _to_jsonable(payload)
# with out.open("w", encoding="utf-8") as f:
#     json.dump(payload, f, ensure_ascii=False, indent=2)
# import os 
# p = os.path.join('/home/gdf/prune_sd3/save_model'+"/111")
# print(p)
# if  os.path.exists(p): # 如果存在这个路径进入，否则不进入
#     print(111)
# import torch 
# noise = torch.randn(23) * float(0.004) * torch.rand(0.1).item()
# print(noise)
# import pandas as pd
# TSV_FILE_PATH = "/home/gdf/prune_sd3/GCC3/Train_GCC-training_with_header.tsv"
# def get_gcc3m(num_samples):
#     try:
#         df = pd.read_csv(TSV_FILE_PATH, sep='\t', encoding='utf-8')
#         print(f"Successfully read TSV file: {TSV_FILE_PATH}")
#         print(f"Total number of rows: {len(df)}")
#         print(f"Column names: {list(df.columns)}")

#         if 'caption' not in df.columns:
#             raise KeyError("Column 'caption' not found in TSV.")

#         n = num_samples
#         prompts = df['caption'].dropna().sample(n=n, random_state=None).tolist()
#         print(f"Randomly extracted {len(prompts)} prompts from GCC3M")

#         return prompts

#     except FileNotFoundError:
#         print(f"Error: File {TSV_FILE_PATH} does not exist.")
#         return []
#     except Exception as e:
#         print(f"Error occurred while reading the file: {str(e)}")
#         return []
# a = get_gcc3m(num_samples=50)
# print(a)
# def payload_to_pd(payload_item) :
#     return {(int(x["block_idx"]), str(x["module_name"])): float(x["value"]) for x in payload_item["pd_action"]}

# z= {
#     "q_value": 0.8231,
#     "pd_action": [
#       {"block_idx": 0, "module_name": "attn.to_out.0", "value": 0.12},
#       {"block_idx": 0, "module_name": "ff.net.2", "value": 0.08},
#       {"block_idx": 0, "module_name": "ff_context.net.2", "value": 0.10},
#     ]
#   }
# d= payload_to_pd(z)
# print(d)
# import torch

# # 查看 PyTorch 内置的 NCCL 版本
# if torch.cuda.is_available():
#     print(f"PyTorch NCCL Version: {torch.cuda.nccl.version()}")
# else:
#     print("CUDA is not available.")
# from modelscope import snapshot_download
# from diffusers import StableDiffusion3Pipeline
# import torch
# model_dir = snapshot_download(
#     "AI-ModelScope/stable-diffusion-3.5-large",
#     allow_patterns=[
#         "model_index.json",
#         "LICENSE.md",
#         "scheduler/*",
#         "tokenizer/*",
#         "tokenizer_2/*",
#         "tokenizer_3/*",
#         "text_encoder/config.json",
#         "text_encoder/model.fp16.safetensors",
#         "text_encoder_2/config.json",
#         "text_encoder_2/model.fp16.safetensors",
#         "text_encoder_3/config.json",
#         "text_encoder_3/model.fp16-00001-of-00002.safetensors",
#         "text_encoder_3/model.fp16-00002-of-00002.safetensors",
#         "text_encoder_3/model.safetensors.index.fp16.json",
#         "transformer/*",
#         "vae/*",
#     ],
# )
# pipe = StableDiffusion3Pipeline.from_pretrained(
#     model_dir,
#     variant="fp16",
#     torch_dtype=torch.float16,
#     use_safetensors=True,
# )
# pipe.enable_model_cpu_offload()

# image = pipe(
#     "a cat holding a sign that says hello world",
#     num_inference_steps=28,
#     guidance_scale=4.5,
# ).images[0]

# image.save("out.png")
# print(model_dir)
import argparse
from pathlib import Path
import warnings

import pandas as pd


warnings.filterwarnings("ignore", message=".*promote_options.*")
warnings.filterwarnings("ignore", message=".*precompiled_charsmap.*")



MIN_WORDS = 30


def _find_column(df, target_name):
    for col in df.columns:
        if str(col).strip().lower() == target_name:
            return col
    return None


def _normalize_prompt(value):
    if value is None or pd.isna(value):
        return None

    text = str(value).strip().strip("_")
    text = text.replace("_", " ")
    text = " ".join(text.split())
    return text or None


def build_prompt_table(input_path, output_path, min_words):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    print(f"Reading the original file {input_path} ...")
    df = pd.read_csv(input_path, encoding="utf-8-sig")
    print(f"File read completed, {len(df)} rows.")
    print(f"Column names: {list(df.columns)}")

    prompt_col = _find_column(df, "prompt")
    image_col = _find_column(df, "image")
    if prompt_col is None:
        raise KeyError("Column 'Prompt' or 'prompt' not found in the input file.")

    rows = []
    invalid_count = 0
    for _, row in df.iterrows():
        prompt = _normalize_prompt(row[prompt_col])
        if prompt is None or len(prompt.split()) < int(min_words):
            invalid_count += 1
            continue

        item = {"prompt": prompt}
        if image_col is not None:
            item["image"] = row[image_col]
        rows.append(item)

    out_df = pd.DataFrame(rows)
    if image_col is not None and not out_df.empty:
        out_df = out_df[["prompt", "image"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sep = "\t" if output_path.suffix.lower() == ".tsv" else ","
    out_df.to_csv(output_path, sep=sep, index=False, encoding="utf-8")

    print(f"Successfully wrote processed data to {output_path}")
    print(f"Valid prompts: {len(out_df)}, invalid prompts skipped: {invalid_count}")
    return output_path


def get_labels_task(num_samples, file_path):
    file_path = Path(file_path)
    sep = "\t" if file_path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(file_path, sep=sep, encoding="utf-8-sig")

    if "prompt" not in df.columns:
        raise KeyError("Column 'prompt' not found in processed file.")

    n = min(int(num_samples), len(df))
    if n <= 0:
        return []

    prompts = df["prompt"].sample(n=n).tolist()
    print(f"Successfully read processed prompt file: {file_path}")
    print(f"Randomly extracted {len(prompts)} prompts")
    return prompts


def main():
    file = "/home/gdf/prune_sd3/local_dataset/train/fruit_prompts.csv"
    out = "/home/gdf/prune_sd3/GCC3/fruit.csv"
    output_path = build_prompt_table(
        input_path=file,
        output_path=out,
        min_words=2,
    )

    # print(f"--- Trying to load {args.num_samples} samples ---")
    prompts = get_labels_task(
        num_samples=100,
        file_path=output_path,
        
    )

    print("--- Demo output results ---")
    if prompts:
        for idx, prompt in enumerate(prompts, 1):
            print(f"{idx}: {prompt}")
    else:
        print("No prompts available.")


if __name__ == "__main__":
    main()
