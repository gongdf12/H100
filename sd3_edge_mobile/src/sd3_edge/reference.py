"""ONNX 推理参考实现（host 端 golden path，同时是 Android 端逐行对齐的算法真源）。

包含：
  * FlowMatch Euler 采样的 sigma 表（与 diffusers `FlowMatchEulerDiscreteScheduler` 逐位一致）；
  * prompt embedding 拼装（CLIP-L + CLIP-G → pad 4096 → 与 T5 按 token 维拼接）；
  * 完整的 ORT pipeline：text encode → N 步 CFG 去噪 → VAE decode；
  * torch(diffusers) golden pipeline，用于端到端数值比对。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# 采样调度：逐位复刻 diffusers FlowMatchEulerDiscreteScheduler（非 dynamic shifting）
# --------------------------------------------------------------------------------------


def flow_match_schedule(
    num_inference_steps: int = 28,
    shift: float = 3.0,
    num_train_timesteps: int = 1000,
    sigma_max_raw: float = 1.0,
    sigma_min_raw: float = 0.001,
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (timesteps[N], sigmas[N+1])，逐位对齐 diffusers。

    ⚠ 关键细节：`FlowMatchEulerDiscreteScheduler.__init__` 里
        sigmas = linspace(1, 1000, 1000)[::-1] / 1000
        sigmas = shift*sigmas/(1+(shift-1)*sigmas)     # ← 这里已经 shift 过一次
        sigma_min = sigmas[-1]; sigma_max = sigmas[0]
    所以 `set_timesteps` 拿到的 sigma_min 是 **已 shift 的 0.002994**（shift=3 时），
    再走一遍 shift。少做这一层会导致末段 sigma 偏小、最后几步步子迈小 → 画面偏糊。

    set_timesteps 等价实现：
        timesteps = linspace(_sigma_to_t(sigma_max), _sigma_to_t(sigma_min), N)   # _sigma_to_t(s) = s*1000
        sigmas    = timesteps / num_train_timesteps
        sigmas    = shift*sigmas/(1+(shift-1)*sigmas)
        timesteps = sigmas * num_train_timesteps
        sigmas    = cat([sigmas, 0])
    """

    def _shift(s):
        return shift * s / (1.0 + (shift - 1.0) * s)

    s_max = _shift(sigma_max_raw)
    s_min = _shift(sigma_min_raw)
    t = np.linspace(s_max * num_train_timesteps, s_min * num_train_timesteps, num_inference_steps)
    sigmas = _shift(t / num_train_timesteps)
    timesteps = sigmas * num_train_timesteps
    sigmas = np.concatenate([sigmas, np.zeros(1)])
    return timesteps.astype(np.float64), sigmas.astype(np.float64)


def verify_schedule_against_diffusers(
    num_inference_steps: int = 28,
    shift: float = 3.0,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """用本机 diffusers 实测校验 sigma 表（跑一次即可，脚本 07 会调用）。"""
    from diffusers import FlowMatchEulerDiscreteScheduler

    sch = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
    sch.set_timesteps(num_inference_steps)
    ts_ref = sch.timesteps.detach().cpu().numpy().astype(np.float64)
    sg_ref = sch.sigmas.detach().cpu().numpy().astype(np.float64)
    ts, sg = flow_match_schedule(num_inference_steps, shift)
    return {
        "timesteps_max_abs_diff": float(np.max(np.abs(ts - ts_ref))),
        "sigmas_max_abs_diff": float(np.max(np.abs(sg - sg_ref))),
        "ok": bool(np.allclose(ts, ts_ref, atol=atol) and np.allclose(sg, sg_ref, atol=atol)),
        "sigma_first": float(sg[0]),
        "sigma_last": float(sg[-1]),
    }


def euler_step(latents: np.ndarray, velocity: np.ndarray, sigma: float, sigma_next: float) -> np.ndarray:
    """diffusers: prev = sample + (sigma_next - sigma) * model_output（fp32 计算）。"""
    out = latents.astype(np.float32) + (sigma_next - sigma) * velocity.astype(np.float32)
    return out.astype(latents.dtype)


# --------------------------------------------------------------------------------------
# prompt embedding 拼装
# --------------------------------------------------------------------------------------
JOINT_ATTENTION_DIM = 4096
# 两个 CLIP 的 pad token **不同**（实测 SD3-medium，见 tokenizers_io 的自检 JSON）
CLIP_L_PAD_ID = 49407  # tokenizer   : <|endoftext|>
CLIP_G_PAD_ID = 0  # tokenizer_2 : "!"（SD3 仓库的怪癖，直接影响负向 prompt 的嵌入）
CLIP_BOS_ID = 49406
CLIP_EOS_ID = 49407


def assemble_joint_embeds(
    clip_l_hidden: np.ndarray,
    clip_g_hidden: np.ndarray,
    t5_hidden: Optional[np.ndarray],
    joint_dim: int = JOINT_ATTENTION_DIM,
) -> np.ndarray:
    """(B,77,768)+(B,77,1280) -> pad 到 4096 -> 与 T5(B,L,4096) 在 token 维拼接。"""
    clip = np.concatenate([clip_l_hidden, clip_g_hidden], axis=-1)
    if clip.shape[-1] < joint_dim:
        pad = joint_dim - clip.shape[-1]
        clip = np.pad(clip, ((0, 0), (0, 0), (0, pad)))
    if t5_hidden is None:
        return clip
    if t5_hidden.shape[-1] != joint_dim:
        raise ValueError(f"T5 hidden {t5_hidden.shape[-1]} != joint_attention_dim {joint_dim}")
    return np.concatenate([clip, t5_hidden], axis=1)


def assemble_pooled(clip_l_pooled: np.ndarray, clip_g_pooled: np.ndarray) -> np.ndarray:
    return np.concatenate([clip_l_pooled, clip_g_pooled], axis=-1)


# --------------------------------------------------------------------------------------
# ORT session 小工具
# --------------------------------------------------------------------------------------
_ORT_TO_NP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


class Session:
    """ORT CPU session 包装：自动按模型 IO dtype 转换输入，便于 fp32/fp16 混合测试。"""

    def __init__(self, path: str | Path, intra_op_threads: int = 8, inter_op_threads: int = 1) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_threads)
        so.inter_op_num_threads = int(inter_op_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = True

        self.path = str(path)
        self.session = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
        self.input_dtypes = {i.name: _ORT_TO_NP.get(i.type, np.float32) for i in self.session.get_inputs()}
        self.output_dtypes = {o.name: _ORT_TO_NP.get(o.type, np.float32) for o in self.session.get_outputs()}

    @property
    def input_names(self) -> List[str]:
        return list(self.input_dtypes)

    @property
    def output_names(self) -> List[str]:
        return list(self.output_dtypes)

    def run(
        self, feeds: Dict[str, np.ndarray], output_names: Optional[Sequence[str]] = None
    ) -> Dict[str, np.ndarray]:
        cast: Dict[str, np.ndarray] = {}
        for k, v in feeds.items():
            if k not in self.input_dtypes:
                continue
            cast[k] = v.astype(self.input_dtypes[k], copy=False)
        names = list(output_names) if output_names else list(self.output_dtypes)
        outs = self.session.run(names, cast)
        return dict(zip(names, outs))


# --------------------------------------------------------------------------------------
# ONNX 全链路 pipeline
# --------------------------------------------------------------------------------------
class SD3OnnxPipeline:
    """SD3-medium(int4/fp32 ONNX) 的完整推理链；Android 端 Kotlin 实现与之逐行对应。"""

    def __init__(
        self,
        transformer_path: str | Path,
        vae_path: str | Path,
        clip_l_path: Optional[str | Path] = None,
        clip_g_path: Optional[str | Path] = None,
        t5_path: Optional[str | Path] = None,
        intra_op_threads: int = 8,
        vae_scaling_factor: float = 1.5305,
        vae_shift_factor: float = 0.0609,
        latent_channels: int = 16,
        vae_scale_factor: int = 8,
        clip_l_pad_id: int = CLIP_L_PAD_ID,
        clip_g_pad_id: int = CLIP_G_PAD_ID,
        t5_pad_id: int = 0,
    ) -> None:
        self.transformer = Session(transformer_path, intra_op_threads)
        self.vae = Session(vae_path, intra_op_threads)
        self.clip_l = Session(clip_l_path, intra_op_threads) if clip_l_path else None
        self.clip_g = Session(clip_g_path, intra_op_threads) if clip_g_path else None
        self.t5 = Session(t5_path, intra_op_threads) if t5_path else None
        self.vae_scaling_factor = float(vae_scaling_factor)
        self.vae_shift_factor = float(vae_shift_factor)
        self.latent_channels = int(latent_channels)
        self.vae_scale_factor = int(vae_scale_factor)
        # ⚠ 两个 CLIP 的 pad id **不一样**（实测 SD3-medium）：
        #     tokenizer   (CLIP-L) pad=49407=eos
        #     tokenizer_2 (CLIP-G) pad=0     ← SD3 仓库里 tokenizer_2 的 pad_token 是 "!"
        self.clip_l_pad_id = int(clip_l_pad_id)
        self.clip_g_pad_id = int(clip_g_pad_id)
        self.t5_pad_id = int(t5_pad_id)

    # ---------------------------- text ----------------------------
    def encode_prompt(
        self,
        clip_input_ids: np.ndarray,
        t5_input_ids: Optional[np.ndarray],
        clip_input_ids_g: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (joint_embeds (B, 77+L, 4096), pooled (B, 2048))。"""
        if self.clip_l is None or self.clip_g is None:
            raise RuntimeError("未加载 CLIP 文本编码器")
        ids_g = clip_input_ids if clip_input_ids_g is None else clip_input_ids_g
        out_l = self.clip_l.run({"input_ids": clip_input_ids.astype(np.int64)})
        out_g = self.clip_g.run({"input_ids": ids_g.astype(np.int64)})
        h_l, p_l = _split_clip_output(out_l)
        h_g, p_g = _split_clip_output(out_g)
        t5_h = None
        if self.t5 is not None and t5_input_ids is not None:
            t5_h = list(self.t5.run({"input_ids": t5_input_ids.astype(np.int64)}).values())[0]
        return assemble_joint_embeds(h_l, h_g, t5_h), assemble_pooled(p_l, p_g)

    # ---------------------------- denoise ----------------------------
    def denoise(
        self,
        latents: np.ndarray,
        joint_embeds: np.ndarray,
        pooled: np.ndarray,
        num_steps: int = 28,
        guidance_scale: float = 4.5,
        shift: float = 3.0,
        neg_joint_embeds: Optional[np.ndarray] = None,
        neg_pooled: Optional[np.ndarray] = None,
        on_step: Optional[Callable[[int, float, np.ndarray], None]] = None,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        timesteps, sigmas = flow_match_schedule(num_steps, shift)
        do_cfg = guidance_scale > 1.0
        if do_cfg and (neg_joint_embeds is None or neg_pooled is None):
            raise ValueError("guidance_scale > 1 需要同时提供 negative prompt 的 embeds")

        cur = latents.astype(np.float32)
        history: List[np.ndarray] = []
        for i in range(num_steps):
            if do_cfg:
                model_latents = np.concatenate([cur, cur], axis=0)
                embeds = np.concatenate([neg_joint_embeds, joint_embeds], axis=0)
                pooled_in = np.concatenate([neg_pooled, pooled], axis=0)
            else:
                model_latents = cur
                embeds = joint_embeds
                pooled_in = pooled

            t = np.full((model_latents.shape[0],), timesteps[i], dtype=np.float32)
            out = self.transformer.run(
                {
                    "hidden_states": model_latents,
                    "encoder_hidden_states": embeds,
                    "pooled_projections": pooled_in,
                    "timestep": t,
                }
            )
            velocity = list(out.values())[0]
            if do_cfg:
                uncond, cond = velocity[:1], velocity[1:]
                velocity = uncond + guidance_scale * (cond - uncond)
            cur = euler_step(cur, velocity, sigmas[i], sigmas[i + 1])
            history.append(cur.copy())
            if on_step is not None:
                on_step(i, float(timesteps[i]), cur)
        return cur, history

    # ---------------------------- decode ----------------------------
    def decode(self, latents: np.ndarray) -> np.ndarray:
        """latents -> image uint8 HWC。ONNX 图里已含 /scaling_factor + shift_factor。"""
        out = self.vae.run({"latents": latents.astype(np.float32)})
        image = list(out.values())[0]
        return to_uint8_hwc(image)

    # ---------------------------- end2end ----------------------------
    def generate(
        self,
        clip_input_ids: np.ndarray,
        t5_input_ids: Optional[np.ndarray],
        clip_input_ids_g: Optional[np.ndarray] = None,
        neg_clip_input_ids: Optional[np.ndarray] = None,
        neg_t5_input_ids: Optional[np.ndarray] = None,
        neg_clip_input_ids_g: Optional[np.ndarray] = None,
        height: int = 512,
        width: int = 512,
        num_steps: int = 28,
        guidance_scale: float = 4.5,
        shift: float = 3.0,
        seed: int = 0,
        latents: Optional[np.ndarray] = None,
        on_step: Optional[Callable[[int, float, np.ndarray], None]] = None,
    ) -> Dict[str, Any]:
        import time

        h = height // self.vae_scale_factor
        w = width // self.vae_scale_factor
        if latents is None:
            rng = np.random.default_rng(seed)
            latents = rng.standard_normal((1, self.latent_channels, h, w)).astype(np.float32)

        t0 = time.perf_counter()
        joint, pooled = self.encode_prompt(clip_input_ids, t5_input_ids, clip_input_ids_g)
        t_text = time.perf_counter() - t0

        neg_joint = neg_pooled = None
        if guidance_scale > 1.0:
            ids_l = (
                _uncond_clip_ids(clip_input_ids, self.clip_l_pad_id)
                if neg_clip_input_ids is None
                else neg_clip_input_ids
            )
            g_src = clip_input_ids if clip_input_ids_g is None else clip_input_ids_g
            ids_g = (
                _uncond_clip_ids(g_src, self.clip_g_pad_id)
                if neg_clip_input_ids_g is None
                else neg_clip_input_ids_g
            )
            neg_t5 = None
            if self.t5 is not None:
                neg_t5 = _uncond_t5_ids(t5_input_ids) if neg_t5_input_ids is None else neg_t5_input_ids
            neg_joint, neg_pooled = self.encode_prompt(ids_l, neg_t5, ids_g)

        t1 = time.perf_counter()
        final, _ = self.denoise(
            latents,
            joint,
            pooled,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            shift=shift,
            neg_joint_embeds=neg_joint,
            neg_pooled=neg_pooled,
            on_step=on_step,
        )
        t_denoise = time.perf_counter() - t1

        t2 = time.perf_counter()
        image = self.decode(final)
        t_vae = time.perf_counter() - t2

        return {
            "image": image,
            "latents": final,
            "seconds": {
                "text": t_text,
                "denoise": t_denoise,
                "vae": t_vae,
                "total": time.perf_counter() - t0,
            },
            "seconds_per_step": t_denoise / max(num_steps, 1),
        }


def _split_clip_output(out: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """按维数判定：3D 是 hidden_states，2D 是 text_embeds。"""
    arrays = list(out.values())
    hidden = next(a for a in arrays if a.ndim == 3)
    pooled = next(a for a in arrays if a.ndim == 2)
    return hidden, pooled


def to_uint8_hwc(image: np.ndarray) -> np.ndarray:
    """(B,3,H,W) 或 (3,H,W) in [-1,1] -> (H,W,3) uint8。"""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr / 2.0 + 0.5, 0.0, 1.0)
    arr = np.transpose(arr, (1, 2, 0))
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _uncond_clip_ids(ids: np.ndarray, pad_id: int = CLIP_L_PAD_ID) -> np.ndarray:
    """CLIP 空 prompt：`<|startoftext|>`(49406) + `<|endoftext|>`(49407) + pad。

    ⚠ pad 值取决于 tokenizer：CLIP-L 用 49407，CLIP-G(tokenizer_2) 用 0。
    """
    out = np.full(ids.shape, pad_id, dtype=np.int64)
    out[:, 0] = CLIP_BOS_ID
    if ids.shape[1] > 1:
        out[:, 1] = CLIP_EOS_ID
    return out


def _uncond_t5_ids(ids: np.ndarray) -> np.ndarray:
    """T5 空 prompt：`tokenizer("")` = [1] 后补 pad(0)。注意 EOS 在**首位**。"""
    out = np.zeros(ids.shape, dtype=np.int64)
    out[:, 0] = 1
    return out



