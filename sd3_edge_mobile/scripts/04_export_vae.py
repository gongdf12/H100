"""04 导出 VAE decoder（含 /scaling_factor + shift_factor 烘进图里）。

为什么只导 decoder：T2I 只需要 latents → image，encoder 是训练/TI 才用的，去掉省 ~34MB。

默认同时产出 fp32 与 fp16 两个版本：
    * fp32 用于数值基准（04/07 的比对参照）
    * fp16 是端上默认（84M 参数 → 168MB），Conv/GroupNorm 都支持 fp16，
      CPU EP 会自动把 fp16 Conv 走 oneDNN 的 fp32 累加路径

python scripts/04_export_vae.py                     # fp32 + fp16
python scripts/04_export_vae.py --dtypes fp32       # 只要基准
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from _common import S04, add_common_args, compare_and_log, latent_hw, load_config, save_report, stage
from sd3_edge.calibrate import make_noise_latents, psnr
from sd3_edge.export_onnx import VaeDecoderWrapper, export_onnx, print_onnx_report
from sd3_edge.reference import Session, to_uint8_hwc
from sd3_edge.utils import LOG, file_size, human_size


def load_vae(base_dir: Path, dtype: torch.dtype = torch.float32):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(str(base_dir), subfolder="vae", torch_dtype=dtype)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--dtypes", default="fp32", help="逗号分隔：fp32 / fp16（fp16 在 ORT-CPU 上极慢，仅作留档）")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base = Path(cfg["source"]["base_pipeline"])
    out = stage(S04)
    hw = latent_hw(cfg)
    channels = int(cfg["export"]["latent_channels"])
    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]

    latents = make_noise_latents(args.seed, batch=1, channels=channels, height=hw, width=hw)

    vae = load_vae(base, torch.float32)
    wrapper = VaeDecoderWrapper(vae).eval()
    LOG.info(
        "vae scaling_factor=%.4f shift_factor=%.4f latent=%s",
        wrapper.scaling_factor,
        wrapper.shift_factor,
        latents.shape,
    )

    ref_fp32 = None
    ref_pipeline = None
    if not args.skip_parity:
        with torch.no_grad():
            ref_fp32 = wrapper(torch.from_numpy(latents)).numpy()
            # 真正的 oracle：diffusers pipeline 的 decode 路径
            #   pipeline 先做 (latents / scaling) + shift，再调 vae.decode（内部先 post_quant_conv）
            z = torch.from_numpy(latents) / wrapper.scaling_factor + wrapper.shift_factor
            ref_pipeline = vae.decode(z, return_dict=False)[0].numpy()
        LOG.info("torch fp32 decode -> %s", ref_fp32.shape)
        d = float(np.abs(ref_fp32 - ref_pipeline).max())
        LOG.info("wrapper vs AutoencoderKL.decode: max|diff|=%.3e", d)
        if d > 1e-4:
            raise RuntimeError(
                "VaeDecoderWrapper 与 diffusers 的 decode 路径不一致"
                f"（max|diff|={d:.3e}）：检查 post_quant_conv 挂在 latent 还是 image 上"
            )

    report = {"latents_shape": list(latents.shape), "variants": {}, "metrics": {}}
    onnx_fp32 = {}
    for dt in dtypes:
        is_fp16 = dt == "fp16"
        if is_fp16:
            wrapper.half()
        onnx_path = out / f"vae_decoder_{dt}.onnx"
        torch_dtype = torch.float16 if is_fp16 else torch.float32
        export_onnx(
            wrapper,
            (torch.from_numpy(latents).to(torch_dtype),),
            onnx_path,
            input_names=["latents"],
            output_names=["image"],
            dynamic_axes={"latents": {0: "batch"}, "image": {0: "batch"}},
            opset=int(cfg["export"].get("opset", 17)),
            exporter=cfg["export"].get("exporter", "ts"),
        )
        info = print_onnx_report(onnx_path, f"vae_decoder_{dt}")

        sess = Session(onnx_path, intra_op_threads=args.threads)
        got = list(sess.run({"latents": latents.astype(np.float16 if is_fp16 else np.float32)}).values())[0]
        if not args.skip_parity:
            if is_fp16 and sess.output_dtypes[list(sess.output_dtypes)[0]] == np.float16:
                got = got.astype(np.float32)
            if not is_fp16 and ref_fp32 is not None:
                report["metrics"][dt] = compare_and_log("vae_fp32_onnx_vs_torch", ref_fp32, got, threshold=2e-3)
            elif ref_fp32 is not None:
                m = compare_and_log("vae_fp16_onnx_vs_fp32", ref_fp32, got)
                u_ref, u_got = to_uint8_hwc(ref_fp32).astype(np.float64), to_uint8_hwc(got).astype(np.float64)
                m["psnr_uint8"] = psnr(u_ref / 255.0, u_got / 255.0)
                LOG.info("   fp16 vs fp32 图像 PSNR = %.2f dB", m["psnr_uint8"])
                report["metrics"][dt] = m
        if not is_fp16:
            onnx_fp32[dt] = got

        report["variants"][dt] = {
            "path": str(onnx_path),
            "bytes": file_size(onnx_path),
            "human": human_size(file_size(onnx_path)),
            "inputs": info["inputs"],
            "outputs": info["outputs"],
            "op_counts": info["op_counts"],
            "output_shape": list(got.shape),
        }

    vae_config = {
        "scaling_factor": float(getattr(vae.config, "scaling_factor", cfg["vae"]["scaling_factor"])),
        "shift_factor": float(getattr(vae.config, "shift_factor", cfg["vae"]["shift_factor"]) or 0.0),
        "latent_channels": channels,
        "vae_scale_factor": int(cfg["export"]["vae_scale_factor"]),
        "block_out_channels": list(getattr(vae.config, "block_out_channels", [])),
    }
    report["vae_config"] = vae_config
    save_report(S04, report)
    LOG.info("vae_config=%s", vae_config)
    LOG.info("下一步：python scripts/05_export_text_encoders.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
