"""09 打包 Android assets：模型 + 分词器 + 一份自描述 manifest。

产出结构（`--dest android/app/src/main/assets` 时的样子）：

    assets/
      sd3_manifest.json          ← 端上唯一的"事实来源"：尺寸/sha256/IO 形状/采样参数/tokenizer 口径
      models/
        transformer_int4.onnx(+.data)
        clip_l_int4.onnx
        clip_g_int4.onnx
        t5_int4.onnx
        vae_decoder.onnx
      tokenizers/
        tokenizer/{vocab.json,merges.txt,...}
        tokenizer_2/{...}
        tokenizer_3/{tokenizer.json,spiece.model,...}
        tokenizer_selftest.json   ← App 启动自检，不一致就降级 t5_mode=none

体积提醒：
    Android 的 assets 会整体打进 APK/AAB。AAB 单包上限 4GB（Play），APK 上限 2GB，
    assets 超过 ~2GB 时强烈建议改用 asset pack 或首启动下载；本脚本会打印实际体积并生成
    `push_assets.sh`（adb push 到 app 私有目录，绕过打包体积限制）。

python scripts/09_pack_android_assets.py                       # 只生成 out/09 并校验
python scripts/09_pack_android_assets.py --dest android/app/src/main/assets
python scripts/09_pack_android_assets.py --link                # 用硬链接，省一半磁盘
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

from _common import (
    S06,
    S09,
    add_common_args,
    load_config,
    sampling_params,
    save_report,
    stage,
    summarize_sizes,
    t5_enabled,
    t5_max_length,
)
from sd3_edge.export_onnx import inspect_onnx
from sd3_edge.reference import CLIP_BOS_ID, CLIP_EOS_ID, CLIP_G_PAD_ID, CLIP_L_PAD_ID, flow_match_schedule
from sd3_edge.tokenizers_io import dump_tokenizer_assets
from sd3_edge.utils import LOG, file_size, human_size, sha256_file, write_json

MODEL_FILES = {
    "transformer": "transformer_int4.onnx",
    "clip_l": "clip_l_int4.onnx",
    "clip_g": "clip_g_int4.onnx",
    "t5": "t5_int4.onnx",
    "vae": "vae_decoder.onnx",
}


def place(src: Path, dst: Path, link: bool) -> Dict[str, Any]:
    """把模型文件（含 .data）放到目标目录，返回体积与 sha256。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)

    sidecars: List[str] = []
    for suffix in (".data", ".onnx_data"):
        side = Path(str(src) + suffix)
        if not side.is_file():
            continue
        target = Path(str(dst) + suffix)
        if target.exists() or target.is_symlink():
            target.unlink()
        if link:
            try:
                os.link(side, target)
            except OSError:
                shutil.copy2(side, target)
        else:
            shutil.copy2(side, target)
        sidecars.append(target.name)

    # ⚠ 两个体积必须分开暴露：
    #   bytes      = 主文件 + 外置权重(.data)，端上算"这个模型占多少磁盘"
    #   main_bytes = 只有主文件，端上判断"文件是否已就位/要不要重新展开"只能用这个
    # 之前只给了 bytes，ModelAssets 拿它去比主文件长度（1.6MB vs 1.09GB）永远不等，
    # 结果每次启动都把 3GB 的 T5 重拷一遍。
    main_bytes = dst.stat().st_size
    return {
        "name": dst.name,
        "bytes": file_size(dst),
        "main_bytes": main_bytes,
        "human": human_size(file_size(dst)),
        "sha256": sha256_file(dst),
        "sidecars": sidecars,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--dest", default=None, help="Android assets 目录，默认 out/09_android_assets/assets")
    parser.add_argument("--link", action="store_true", help="用硬链接代替拷贝（同一文件系统时省磁盘）")
    parser.add_argument("--skip-t5", action="store_true", help="不打包 T5（CLIP-only 兜底模式）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = stage(S09)
    dest = Path(args.dest) if args.dest else out / "assets"
    model_dir = dest / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    use_t5 = t5_enabled(cfg) and not args.skip_t5
    wanted = ["transformer", "clip_l", "clip_g", "vae"] + (["t5"] if use_t5 else [])
    quant_dir = stage(S06)

    models: Dict[str, Any] = {}
    sizes: Dict[str, int] = {}
    for key in wanted:
        src = quant_dir / MODEL_FILES[key]
        if not src.is_file():
            raise FileNotFoundError(f"缺少 {src}（先跑 06_quantize_int4.py）")
        info = place(src, model_dir / MODEL_FILES[key], args.link)
        graph = inspect_onnx(model_dir / MODEL_FILES[key])
        info["inputs"] = graph["inputs"]
        info["outputs"] = graph["outputs"]
        info["matmul_nbits"] = graph["matmul_nbits"]
        models[key] = info
        sizes[info["name"]] = info["bytes"]
        LOG.info("%-12s %-26s %s", key, info["name"], info["human"])

    # ------------------------------ 分词器 ------------------------------
    tok = dump_tokenizer_assets(
        cfg["source"]["base_pipeline"],
        out,
        max_sequence_length=t5_max_length(cfg),
    )
    tok_dst = dest / "tokenizers"
    if tok_dst.exists():
        shutil.rmtree(tok_dst)
    shutil.copytree(Path(tok["root"]), tok_dst)
    for f in tok["files"]:
        sizes[f"tokenizers/{f['rel']}"] = f["bytes"]
    selftest_path = tok_dst / "tokenizer_selftest.json"
    sizes["tokenizers/tokenizer_selftest.json"] = file_size(selftest_path)

    # ------------------------------ manifest ------------------------------
    sp = sampling_params(cfg)
    timesteps, sigmas = flow_match_schedule(
        sp["num_inference_steps"], sp["shift"], sp["num_train_timesteps"], sp["sigma_max_raw"], sp["sigma_min_raw"]
    )
    manifest = {
        "format": "sd3-edge-manifest/1",
        "created_by": "scripts/09_pack_android_assets.py",
        "config": cfg["_config_path"],
        "models": models,
        "tokenizers": {
            "clip_l": {
                "dir": "tokenizers/tokenizer",
                "pad_id": CLIP_L_PAD_ID,
                "bos_id": CLIP_BOS_ID,
                "eos_id": CLIP_EOS_ID,
                "max_length": 77,
            },
            "clip_g": {
                "dir": "tokenizers/tokenizer_2",
                "pad_id": CLIP_G_PAD_ID,
                "bos_id": CLIP_BOS_ID,
                "eos_id": CLIP_EOS_ID,
                "max_length": 77,
            },
            "t5": {
                "dir": "tokenizers/tokenizer_3",
                "pad_id": 0,
                "eos_id": 1,
                "max_length": t5_max_length(cfg),
                "enabled": use_t5,
            },
            "selftest": "tokenizers/tokenizer_selftest.json",
        },
        "sampling": {
            **sp,
            "timesteps": [round(float(x), 6) for x in timesteps],
            "sigmas": [round(float(x), 8) for x in sigmas],
        },
        "vae": {
            "scaling_factor": float(cfg["vae"]["scaling_factor"]),
            "shift_factor": float(cfg["vae"]["shift_factor"]),
            "latent_channels": int(cfg["export"]["latent_channels"]),
            "vae_scale_factor": int(cfg["export"]["vae_scale_factor"]),
            "resolution": int(cfg["export"]["resolution"]),
        },
        "text": {
            "clip_l_hidden": int(cfg["text_encoder"]["clip_l_hidden"]),
            "clip_g_hidden": int(cfg["text_encoder"]["clip_g_hidden"]),
            "joint_attention_dim": int(cfg["text_encoder"]["joint_attention_dim"]),
            "pooled_projection_dim": int(cfg["text_encoder"]["pooled_projection_dim"]),
            "t5_enabled": use_t5,
        },
        "android": {
            "ort_version": cfg["android"]["ort_version"],
            "intra_op_threads": int(cfg["android"]["intra_op_threads"]),
            "providers": ["CPUExecutionProvider"],
            "note": "MatMulNBits 不被 NNAPI/QNN 支持，必须锁 CPU EP",
        },
        "sizes": summarize_sizes(sizes),
    }
    manifest_path = write_json(dest / "sd3_manifest.json", manifest)
    LOG.info("manifest -> %s", manifest_path)

    # ------------------------------ 辅助脚本 ------------------------------
    push = out / "push_assets.sh"
    pkg = cfg["android"]["package_name"]
    # 用脚本自身位置推导 assets 目录：换机器 / 换克隆路径都不用改
    push_template = r"""#!/usr/bin/env bash
# 把 assets 推到已连接设备的外部私有目录（App 优先读它，不需要 root / run-as）
# 目标 = getExternalFilesDir(null)/sd3edge_assets =
#        /sdcard/Android/data/<pkg>/files/sd3edge_assets
# 用法: bash push_assets.sh [package_name]
# 注意: 卸载 App 会连带删掉这个目录，重装后必须重新 push
set -euo pipefail
PKG="${1:-__PKG__}"
SRC="$(cd "$(dirname "$0")" && pwd)/assets"
DEST="/sdcard/Android/data/$PKG/files/sd3edge_assets"

command -v adb >/dev/null || { echo "adb 不在 PATH（用 Android SDK 的 platform-tools）"; exit 1; }
adb get-state >/dev/null 2>&1 || { echo "没检测到设备：先 adb devices，状态要是 device"; exit 1; }
[ -d "$SRC" ] || { echo "找不到 $SRC（先跑 09_pack_android_assets.py）"; exit 1; }

# 目录的父级由 App 首次启动时创建（getExternalFilesDir）；这里补一次，避免 Android 11+ 报 No such file
adb shell mkdir -p "$DEST"
echo "推送 $SRC"
echo "     -> $DEST"
echo "（约 4.9GB；USB3 约 2~5 分钟，USB2 约 15 分钟）"
adb push "$SRC/." "$DEST/"

# ---------- 校验：先全量比大小，再对能塞进 adb 的小文件算 sha256 ----------
bad=0
echo "校验文件大小…"
while IFS= read -r rel; do
  want=$(stat -c %s "$SRC/$rel")
  got=$(adb shell stat -c %s "$DEST/$rel" 2>/dev/null | tr -d '\r')
  if [ "$want" = "$got" ]; then
    printf '  ok   %-40s %s\n' "$rel" "$want"
  else
    printf '  FAIL %-40s local=%s device=%s\n' "$rel" "$want" "$got"; bad=1
  fi
done < <(cd "$SRC" && find . -type f | sed 's|^\./||' | sort)

if adb shell 'command -v sha256sum' >/dev/null 2>&1; then
  echo "校验 sha256（<256MB 的文件）…"
  while IFS= read -r rel; do
    want=$(sha256sum "$SRC/$rel" | awk '{print $1}')
    got=$(adb shell "sha256sum '$DEST/$rel'" 2>/dev/null | awk '{print $1}' | tr -d '\r')
    if [ "$want" = "$got" ]; then
      printf '  ok   %s\n' "$rel"
    else
      printf '  FAIL %s (local=%s device=%s)\n' "$rel" "$want" "$got"; bad=1
    fi
  done < <(cd "$SRC" && find . -type f -size -256M | sed 's|^\./||' | sort)
else
  echo "设备没有 sha256sum，跳过 sha256 校验"
fi

if [ "$bad" != "0" ]; then echo "校验失败，重新 push"; exit 1; fi
echo "全部校验通过。重启 App 生效: adb shell am force-stop $PKG"
echo "清理: adb shell rm -rf $DEST"
"""
    push.write_text(push_template.replace("__PKG__", pkg), encoding="utf-8")
    push.chmod(0o755)

    total = sum(sizes.values())
    LOG.info("assets 总计 %s（%d 个文件）-> %s", human_size(total), len(sizes), dest)
    if total > 2 * (1 << 30):
        LOG.warning("assets 超过 2GB：APK(2GB 上限)/AAB(4GB 上限) 打包会失败，请用 asset pack 或 `bash %s` + 首启下载", push.name)

    report = {
        "dest": str(dest),
        "models": models,
        "tokenizer_files": len(tok["files"]),
        "selftest_cases": tok.get("selftest_cases", 0),
        "total_bytes": total,
        "total_human": human_size(total),
        "manifest": str(manifest_path),
        "push_script": str(push),
        "over_2gb": total > 2 * (1 << 30),
    }
    save_report(S09, report)
    LOG.info("完成：把 %s 作为 Android assets（或 adb push）即可", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

