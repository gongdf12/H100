package com.gdf.sd3edge.text

import org.json.JSONObject
import java.text.Normalizer

/**
 * T5 / SentencePiece **Unigram** 分词器 —— 逐行对照 `scripts/10_tokenizer_parity.py::T5Unigram`。
 *
 * 为什么不用 sentencepiece 的 JNI：T5-XXL 的词表只是 32100 条 piece + 分数，
 * Unigram 的 Viterbi 本身就是十几行代码，自己实现可以省掉一个 5MB 的 native 依赖，
 * 也避免 ABI 兼容问题。
 *
 * 三个必须复刻的细节（Python 版已验证 16/16 与 HF 一致）：
 *  1. 归一化 = NFKC（sentencepiece 是 nmt_nfkc，NFKC 是最接近的可移植近似）+ 控制字符剔除 + 空白折叠；
 *  2. Metaspace：空格→"▁"，且**开头强制补一个 "▁"**（prepend_scheme=always）；
 *  3. **连续未知字符合并成一个 <unk>**（"中文" → [▁, <unk>]，而不是 [▁, <unk>, <unk>]）。
 */
class T5Unigram(
    pieces: List<Pair<String, Float>>,
    val unkId: Int = 2,
    val eosId: Int = 1,
    val padId: Int = 0,
) {
    private class Node {
        val next = HashMap<Char, Node>(4)
        var id: Int = -1
        var score: Float = 0f
    }

    private val root = Node()
    private val ids = HashMap<String, Int>(pieces.size * 2)
    private val unkScore: Float

    init {
        var minScore = Float.MAX_VALUE
        for ((idx, pair) in pieces.withIndex()) {
            val (piece, score) = pair
            ids[piece] = idx
            if (score < minScore) minScore = score
            var node = root
            for (ch in piece) {
                node = node.next.getOrPut(ch) { Node() }
            }
            node.id = idx
            node.score = score
        }
        // sentencepiece 对未知字符的惩罚：min_score - 10.0
        unkScore = minScore - 10.0f
    }

    fun encode(text: String, maxLength: Int = 77): IntArray {
        val norm = normalize(text)
        val sp = if (norm.isEmpty()) "▁" else "▁" + norm.replace(' ', '▁')
        val n = sp.length
        val best = FloatArray(n + 1) { NEG }
        val prev = IntArray(n + 1) { -1 }
        val prevId = IntArray(n + 1) { -1 }
        best[0] = 0f

        for (i in 0 until n) {
            if (best[i] <= NEG / 2) continue
            var node: Node? = root
            var j = i
            while (j < n) {
                val nxt = node?.next?.get(sp[j]) ?: break
                j++
                node = nxt
                if (nxt.id >= 0) {
                    val cand = best[i] + nxt.score
                    if (cand > best[j]) {
                        best[j] = cand
                        prev[j] = i
                        prevId[j] = nxt.id
                    }
                }
            }
            val cand = best[i] + unkScore
            if (cand > best[i + 1]) {
                best[i + 1] = cand
                prev[i + 1] = i
                prevId[i + 1] = unkId
            }
        }

        // 回溯 + 合并连续 unk
        val rev = ArrayList<Int>(n)
        var pos = n
        while (pos > 0 && prev[pos] >= 0) {
            rev.add(prevId[pos])
            pos = prev[pos]
        }
        val merged = ArrayList<Int>(rev.size)
        for (k in rev.indices.reversed()) {
            val id = rev[k]
            if (id == unkId && merged.isNotEmpty() && merged.last() == unkId) continue
            merged.add(id)
        }

        val out = IntArray(maxLength) { padId }
        val keep = minOf(merged.size, maxLength - 1)
        for (i in 0 until keep) out[i] = merged[i]
        out[keep] = eosId
        return out
    }

    companion object {
        private const val NEG = -1e30f
        private val WHITESPACE = Regex("\\s+")

        fun normalize(text: String): String {
            var t = Normalizer.normalize(text, Normalizer.Form.NFKC)
            t = t.map { if (it == '\t' || it == '\r' || it == '\n') ' ' else it }.joinToString("")
            t = t.filter { ch ->
                when (Character.getType(ch)) {
                    Character.CONTROL.toInt(), Character.FORMAT.toInt(), Character.SURROGATE.toInt(),
                    Character.PRIVATE_USE.toInt(), Character.UNASSIGNED.toInt() -> false
                    else -> true
                }
            }
            return t.trim().split(WHITESPACE).filter { it.isNotEmpty() }.joinToString(" ")
        }

        /** 从 `tokenizer/tokenizer.json` 读取 Unigram 词表 */
        fun fromTokenizerJson(json: String): T5Unigram {
            val obj = JSONObject(json)
            val model = obj.getJSONObject("model")
            val vocab = model.getJSONArray("vocab")
            val pieces = ArrayList<Pair<String, Float>>(vocab.length())
            for (i in 0 until vocab.length()) {
                val entry = vocab.getJSONArray(i)
                pieces.add(entry.getString(0) to entry.getDouble(1).toFloat())
            }
            return T5Unigram(pieces, unkId = model.optInt("unk_id", 2))
        }
    }
}
