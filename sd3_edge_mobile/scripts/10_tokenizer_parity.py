"""10 分词器算法参考实现（Python 版 = Kotlin 版的逐行对照）+ 与 HF 的实测比对。

为什么需要这个脚本：
    Android 端不能用 Python，也不能带 sentencepiece/JNI，必须用纯 Kotlin 实现：
      * CLIP：byte-level BPE（vocab.json + merges.txt）
      * T5  ：Unigram Viterbi（tokenizer.json 的 model.vocab + scores）
    分词错一位 → 嵌入全错 → 画面糊/跑偏，而且极难定位。所以这里先用 Python
    把「与 Kotlin 完全相同的算法」写一遍，跑 16 条覆盖大小写/标点/CJK/超长截断的 prompt，
    与 HF transformers 的输出逐 id 比对；只有这一步 100% 一致，Kotlin 实现才值得信任。

    Android 侧还有第二道保险：`tokenizer_selftest.json`（09 打包）+ 启动自检，
    id 不一致自动降级 t5_mode=none。

python scripts/10_tokenizer_parity.py
python scripts/10_tokenizer_parity.py --verbose      # 打印每条 prompt 的差异
"""
from __future__ import annotations

import argparse
import html
import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from _common import S10, add_common_args, load_config, save_report, stage
from sd3_edge.tokenizers_io import SELFTEST_PROMPTS
from sd3_edge.utils import LOG, write_json

CLIP_BOS, CLIP_EOS, CLIP_PAD_L, CLIP_PAD_G = 49406, 49407, 49407, 0
T5_EOS, T5_PAD, T5_UNK = 1, 0, 2


# ======================================================================================
# CLIP：byte-level BPE（对应 Kotlin ClipBpe）
# ======================================================================================
def bytes_to_unicode() -> Dict[int, str]:
    """OpenAI CLIP 的字节→可见字符映射（Kotlin：ClipBpe.bytesToUnicode）。"""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def get_pairs(word: Sequence[str]) -> set:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


# 与 HF CLIPTokenizer.pat 等价（Java/Kotlin 的正则同样支持 \p{L} \p{N}）
CLIP_PAT = r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"""


class ClipBpe:
    """CLIP byte-level BPE。Kotlin 版：ClipBpe.kt，API 一一对应。

    ⚠ special/added tokens 必须先切出来再 BPE：
        tokenizer_2 (CLIP-G) 的 `added_tokens_decoder` 把 **"!" → id 0** 注册成了 special token
        （因为它的 pad_token 是 "!"）。所以 prompt 里出现 "!" 时，HF 直接吐 0，而不是走 BPE
        得到 "!</w>"(256)。差额 256 vs 0 足以让 CLIP-G 的 embed 整体偏移 —— 必须复刻。
    """

    def __init__(self, vocab: Dict[str, int], merges_text: str, added_tokens: Optional[Dict[str, int]] = None) -> None:
        self.encoder = vocab
        self.added = dict(added_tokens or {})
        self.byte_encoder = bytes_to_unicode()
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for line in merges_text.splitlines():
            line = line.strip()
            if not line or line.startswith("#version"):
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            self.bpe_ranks[(parts[0], parts[1])] = len(self.bpe_ranks)
        self.cache: Dict[str, str] = {}
        # Kotlin: Regex(CLIP_PAT, RegexOption.IGNORE_CASE)
        import regex  # 只有 Python 需要这个包；Java/Kotlin 原生支持 \p{L}

        self.pat = regex.compile(CLIP_PAT, regex.IGNORECASE)

    # --- 文本清理：对应 HF basic_clean + whitespace_clean。
    #     ⚠ HF 的 basic_clean 调 ftfy.fix_text，其默认 normalization="NFKC"，
    #     实测「，」会被折成 ","、全角字符折半角。NFC 归一是不够的（会导致 CJK 标点分叉）。---
    @staticmethod
    def clean(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = html.unescape(html.unescape(text))
        text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or not unicodedata.category(ch).startswith("C"))
        text = " ".join(text.split())  # 折叠空白并去首尾
        return text.strip().lower()

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = list(token)
        word[-1] = word[-1] + "</w>"
        pairs = get_pairs(word)
        if not pairs:
            out = word[0]
            self.cache[token] = out
            return out
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 1 << 30))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
            pairs = get_pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def tokenize(self, text: str) -> List[str]:
        pieces: List[str] = []
        for token in self.pat.findall(self.clean(text)):
            mapped = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            pieces.extend(self.bpe(mapped).split(" "))
        return pieces

    def encode(self, text: str, max_length: int = 77, pad_id: int = CLIP_PAD_L) -> List[int]:
        body: List[int] = []
        for seg, token_id in self._split_added_tokens(text):
            if token_id is not None:
                body.append(token_id)
                continue
            body.extend(self.encoder[p] for p in self.tokenize(seg) if p in self.encoder)
        ids = [CLIP_BOS] + body
        if len(ids) > max_length - 1:
            ids = ids[: max_length - 1]
        ids.append(CLIP_EOS)
        ids.extend([pad_id] * (max_length - len(ids)))
        return ids[:max_length]

    def _split_added_tokens(self, text: str):
        """按 HF 的 trie 语义（最长匹配）把 special token 切出来；返回 [(片段, id|None)]。"""
        if not self.added or not text:
            return [(text, None)]
        ordered = sorted(self.added, key=len, reverse=True)
        out: List[Tuple[str, Optional[int]]] = []
        buf = ""
        i = 0
        while i < len(text):
            hit = next((t for t in ordered if text.startswith(t, i)), None)
            if hit is None:
                buf += text[i]
                i += 1
                continue
            if buf:
                out.append((buf, None))
                buf = ""
            out.append((hit, self.added[hit]))
            i += len(hit)
        if buf:
            out.append((buf, None))
        return out



# ======================================================================================
# T5：Unigram Viterbi（对应 Kotlin T5Unigram）
# ======================================================================================
class T5Unigram:
    """SentencePiece Unigram。Kotlin 版：T5Unigram.kt。

    与 sentencepiece 的差异（刻意为之，并在 09 的自检里兜住）：
      * 归一化用 NFKC（Java `Normalizer.normalize(text, Form.NFKC)`），
        sentencepiece 用的是 nmt_nfkc（在 NFKC 之上多了若干 SP 特有替换）；
      * 未知字符按单字符 <unk> 处理（id=2），与 SP 的 unk 惩罚一致。
    """

    def __init__(
        self, pieces: Sequence[Tuple[str, float]], unk_id: int = T5_UNK, min_score: Optional[float] = None
    ) -> None:
        self.ids: Dict[str, int] = {}
        self.scores: Dict[str, float] = {}
        for idx, (piece, score) in enumerate(pieces):
            self.ids[piece] = idx
            self.scores[piece] = float(score)
        self.unk_id = unk_id
        self.min_score = min(self.scores.values()) if min_score is None else min_score
        self.max_piece_len = max((len(p) for p in self.ids), default=16)

    @staticmethod
    def normalize(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = "".join(" " if ch in "\t\r\n" else ch for ch in text)
        text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("C"))
        text = " ".join(text.split()) if text else ""
        return text.strip()

    def encode(self, text: str, max_length: int = 77) -> List[int]:
        norm = self.normalize(text)
        # Metaspace(prepend_scheme=always)：空格→▁，且开头补一个 ▁
        sp = ("▁" + norm.replace(" ", "▁")) if norm else "▁"
        n = len(sp)
        best_score = [-1e30] * (n + 1)
        best_prev = [-1] * (n + 1)
        best_piece: List[str] = [""] * (n + 1)
        best_score[0] = 0.0
        unk_score = self.min_score - 10.0
        for i in range(n):
            if best_score[i] <= -1e29:
                continue
            # 词表里以 sp[i] 开头的 piece 逐个尝试（Kotlin 用 Trie，这里用长度枚举）
            for j in range(i + 1, min(n, i + self.max_piece_len) + 1):
                sub = sp[i:j]
                score = self.scores.get(sub)
                if score is None:
                    continue
                cand = best_score[i] + score
                if cand > best_score[j]:
                    best_score[j] = cand
                    best_prev[j] = i
                    best_piece[j] = sub
            cand = best_score[i] + unk_score
            if cand > best_score[i + 1]:
                best_score[i + 1] = cand
                best_prev[i + 1] = i
                best_piece[i + 1] = "<unk>"

        pieces: List[str] = []
        pos = n
        while pos > 0 and best_prev[pos] >= 0:
            pieces.append(best_piece[pos])
            pos = best_prev[pos]
        pieces.reverse()

        # sentencepiece 会把 **连续未知字符合并成一个 <unk>**（实测：'中文' → [▁, <unk>]），
        # 不合并会让 T5 看到一串 <unk>，语义完全不同。
        merged: List[str] = []
        for p in pieces:
            if p == "<unk>" and merged and merged[-1] == "<unk>":
                continue
            merged.append(p)

        ids = [self.ids.get(p, self.unk_id) for p in merged]
        if len(ids) > max_length - 1:
            ids = ids[: max_length - 1]
        ids.append(T5_EOS)
        ids.extend([T5_PAD] * (max_length - len(ids)))
        return ids[:max_length]



# ======================================================================================
# 加载 + 比对
# ======================================================================================
def load_clip(base: Path, sub: str) -> ClipBpe:
    vocab = json.loads((base / sub / "vocab.json").read_text(encoding="utf-8"))
    merges = (base / sub / "merges.txt").read_text(encoding="utf-8")
    added: Dict[str, int] = {}
    cfg_path = base / sub / "tokenizer_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for idx, info in (cfg.get("added_tokens_decoder") or {}).items():
            content = info.get("content") if isinstance(info, dict) else info
            if content is not None and (info.get("special", True) if isinstance(info, dict) else True):
                added[str(content)] = int(idx)
    return ClipBpe(vocab, merges, added)


def load_t5(base: Path, sub: str = "tokenizer_3") -> T5Unigram:
    data = json.loads((base / sub / "tokenizer.json").read_text(encoding="utf-8"))
    model = data["model"]
    return T5Unigram([tuple(x) for x in model["vocab"]], unk_id=int(model.get("unk_id", T5_UNK)))


def compare(name: str, ours: List[int], ref: List[int], verbose: bool) -> Dict[str, object]:
    first_diff = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), None)
    ok = ours == ref
    if not ok and verbose:
        i = first_diff or 0
        LOG.warning("%s 首个差异 idx=%s ours=%s ref=%s", name, first_diff, ours[max(0, i - 3) : i + 6], ref[max(0, i - 3) : i + 6])
    return {"match": ok, "first_diff": first_diff}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--t5-max-length", type=int, default=77)
    args = parser.parse_args()

    cfg = load_config(args.config)
    base = Path(cfg["source"]["base_pipeline"])
    out = stage(S10)

    from sd3_edge.tokenizers_io import load_tokenizers

    hf_l, hf_g, hf_t5 = load_tokenizers(base, args.t5_max_length)
    our_l, our_g = load_clip(base, "tokenizer"), load_clip(base, "tokenizer_2")
    our_t5 = load_t5(base)

    cases: List[Dict[str, object]] = []
    summary = {"clip_l": 0, "clip_g": 0, "t5": 0}
    total = 0
    for prompt in SELFTEST_PROMPTS:
        total += 1
        ref_l = hf_l(prompt, padding="max_length", max_length=77, truncation=True).input_ids
        ref_g = hf_g(prompt, padding="max_length", max_length=77, truncation=True).input_ids
        ref_t5 = hf_t5(prompt, padding="max_length", max_length=args.t5_max_length, truncation=True).input_ids
        ours = {
            "clip_l": our_l.encode(prompt, 77, CLIP_PAD_L),
            "clip_g": our_g.encode(prompt, 77, CLIP_PAD_G),
            "t5": our_t5.encode(prompt, args.t5_max_length),
        }
        row: Dict[str, object] = {"prompt": prompt}
        for key, ref in (("clip_l", ref_l), ("clip_g", ref_g), ("t5", ref_t5)):
            r = compare(f"{key}:{prompt[:20]}", ours[key], list(ref), args.verbose)
            row[key] = r
            summary[key] += int(r["match"])
        cases.append(row)

    for key, hits in summary.items():
        LOG.info("%-7s %2d/%2d 条 prompt 与 HF 完全一致", key, hits, total)

    write_json(out / "parity.json", {"total": total, "summary": summary, "cases": cases})
    ok = all(v == total for v in summary.values())
    if ok:
        LOG.info("分词算法与 HF 100% 一致，Kotlin 实现可照此逐行翻译 ✔")
    else:
        LOG.warning("存在不一致：端上自检 JSON 会兜住并降级 t5_mode=none，但建议按 --verbose 修 Kotlin 实现")
    save_report(S10, {"total": total, "summary": summary, "all_match": ok})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
