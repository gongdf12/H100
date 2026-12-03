"""分词器：host 端编码 + 端侧资源落盘 + 自检向量生成。

Android 端需要自己实现 CLIP BPE（纯 Kotlin）与 T5 unigram（纯 Kotlin），
所以这里额外产出 `tokenizer_selftest.json`：一组 prompt 及其在三套 tokenizer 下的
input_ids。App 启动时跑自检，一致才启用 T5；不一致自动降级为 t5_mode=none（CLIP-only），
避免"tokenizer 悄悄错位导致出图变糊"这种难以定位的问题。
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .utils import LOG, ensure_dir, write_json

CLIP_MAX_LENGTH = 77

# 覆盖大小写、标点、数字、子词、CJK、超长截断等边界
SELFTEST_PROMPTS: Sequence[str] = (
    "a photo of a cat",
    "An astronaut riding a horse on the moon, digital art",
    "Hello, World! 12345",
    "photo of a red car; cinematic lighting, 8k, ultra detailed",
    "超级可爱的橘猫坐在窗台上，水彩画风格",
    "don't stop believin'",
    "a b c d e f g",
    "  leading and trailing spaces  ",
    "hyphen-ated compound-words and under_scores",
    "MIXED case WITH numbers 42 and symbols @#$%^&*()",
    "a very long prompt that should be truncated by the tokenizer because it exceeds the maximum sequence length of seventy seven tokens for CLIP text encoders",
    "the quick brown fox jumps over the lazy dog",
    "oil painting of mountains at sunrise",
    "3D render of a futuristic cityscape, neon lights",
    "a bowl of ramen with soft boiled egg",
    "portrait of an old fisherman, black and white photograph",
)


def load_tokenizers(base_dir: str | Path, t5_max_length: int = 77):
    """返回 (clip_l_tok, clip_g_tok, t5_tok)。全部从本地目录加载，不联网。"""
    from transformers import CLIPTokenizer, T5TokenizerFast

    base = Path(base_dir)
    tok_l = CLIPTokenizer.from_pretrained(str(base / "tokenizer"))
    tok_g = CLIPTokenizer.from_pretrained(str(base / "tokenizer_2"))
    tok_t5 = T5TokenizerFast.from_pretrained(str(base / "tokenizer_3"))
    tok_t5.model_max_length = t5_max_length
    return tok_l, tok_g, tok_t5


def encode_prompt_ids(tokenizers, prompt: str, max_sequence_length: int = 77) -> Dict[str, np.ndarray]:
    """与 StableDiffusion3Pipeline 的分词口径完全一致。"""
    tok_l, tok_g, tok_t5 = tokenizers
    clip_l = tok_l(
        prompt, padding="max_length", max_length=CLIP_MAX_LENGTH, truncation=True, return_tensors="np"
    ).input_ids
    clip_g = tok_g(
        prompt, padding="max_length", max_length=CLIP_MAX_LENGTH, truncation=True, return_tensors="np"
    ).input_ids
    t5 = tok_t5(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="np",
    ).input_ids
    return {
        "clip_l_input_ids": clip_l.astype(np.int64),
        "clip_g_input_ids": clip_g.astype(np.int64),
        "t5_input_ids": t5.astype(np.int64),
    }


def encode_prompts(tokenizers, prompts: Sequence[str], max_sequence_length: int = 77) -> Dict[str, np.ndarray]:
    """批量版：保持 batch 维，便于 CFG 一次跑完。"""
    per = [encode_prompt_ids(tokenizers, p, max_sequence_length) for p in prompts]
    return {k: np.concatenate([d[k] for d in per], axis=0) for k in per[0]}


def build_selftest(
    tokenizers, prompts: Sequence[str] = SELFTEST_PROMPTS, max_sequence_length: int = 77
) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []
    for prompt in prompts:
        ids = encode_prompt_ids(tokenizers, prompt, max_sequence_length)
        cases.append(
            {
                "prompt": prompt,
                "clip_l_input_ids": ids["clip_l_input_ids"][0].tolist(),
                "clip_g_input_ids": ids["clip_g_input_ids"][0].tolist(),
                "t5_input_ids": ids["t5_input_ids"][0].tolist(),
            }
        )
    return {
        "clip_max_length": CLIP_MAX_LENGTH,
        "t5_max_length": max_sequence_length,
        "cases": cases,
    }


TOKENIZER_FILES = (
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer_2/vocab.json",
    "tokenizer_2/merges.txt",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_3/tokenizer.json",
    "tokenizer_3/spiece.model",
    "tokenizer_3/special_tokens_map.json",
    "tokenizer_3/tokenizer_config.json",
)


def dump_tokenizer_assets(
    base_dir: str | Path,
    out_dir: str | Path,
    max_sequence_length: int = 77,
    write_selftest: bool = True,
) -> Dict[str, Any]:
    """把端侧需要的分词器文件复制到 out_dir/tokenizers/ 并生成自检向量。"""
    base, out = Path(base_dir), ensure_dir(out_dir)
    tok_root = ensure_dir(out / "tokenizers")

    copied: List[Dict[str, Any]] = []
    for rel in TOKENIZER_FILES:
        src = base / rel
        if not src.is_file():
            LOG.warning("缺少分词器文件: %s（若端上不用该编码器可忽略）", rel)
            continue
        dst = tok_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append({"rel": rel, "bytes": dst.stat().st_size})

    result: Dict[str, Any] = {"files": copied, "root": str(tok_root)}

    if write_selftest:
        tokenizers = load_tokenizers(base, max_sequence_length)
        selftest = build_selftest(tokenizers, max_sequence_length=max_sequence_length)
        path = write_json(tok_root / "tokenizer_selftest.json", selftest)
        result["selftest"] = str(path)
        result["selftest_cases"] = len(selftest["cases"])
        LOG.info("tokenizer selftest: %d cases -> %s", len(selftest["cases"]), path.name)
    return result


def check_tokenizers_available(base_dir: str | Path) -> Dict[str, bool]:
    base = Path(base_dir)
    return {name: (base / name).is_dir() for name in ("tokenizer", "tokenizer_2", "tokenizer_3")}


def clip_vocab_size(base_dir: str | Path) -> Optional[int]:
    """CLIP vocab 大小（用于生成 uncond id 常量：49407 pad / 49406 bos）。"""
    import json

    path = Path(base_dir) / "tokenizer" / "vocab.json"
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    eot = vocab.get("<|endoftext|>")
    return int(eot) if eot is not None else None

