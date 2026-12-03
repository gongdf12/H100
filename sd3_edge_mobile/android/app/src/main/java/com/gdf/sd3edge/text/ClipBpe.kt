package com.gdf.sd3edge.text

import java.text.Normalizer

/**
 * CLIP byte-level BPE —— **逐行对照** `scripts/10_tokenizer_parity.py::ClipBpe`。
 * 该 Python 版已对 SD3-medium 的 tokenizer/tokenizer_2 做了 16/16 逐 id 一致性验证。
 *
 * 关键坑（都是实测踩出来的）：
 *  1. 归一化必须是 **NFKC**（HF 的 basic_clean 走 ftfy.fix_text，默认 NFKC）。
 *     用 NFC 的话「，」「：」等全角标点不会折叠，BPE 结果与 HF 分叉。
 *  2. `tokenizer_2`(CLIP-G) 把 **"!" 注册成了 special token(id 0)**（它的 pad_token 是 "!"），
 *     所以要先按 special token 切分，再对剩下的片段做 BPE。
 *  3. 末尾字符要加 `"</w>"` 再合并；单字符 token 直接返回 `token + "</w>"`。
 *  4. 文本要**先小写**再匹配正则。
 */
class ClipBpe(
    private val encoder: Map<String, Int>,
    mergesText: String,
    private val addedTokens: Map<String, Int> = emptyMap(),
) {
    private val byteEncoder: Array<String> = buildByteEncoder()

    /** 用 "a\u0000b" 拼 key，避免 Pair 装箱开销（merges 有 4.8 万条） */
    private val bpeRanks = HashMap<String, Int>(65536)
    private val cache = HashMap<String, String>(4096)
    private val pattern = Regex(CLIP_PAT, RegexOption.IGNORE_CASE)
    private val addedOrdered: List<String> = addedTokens.keys.sortedByDescending { it.length }

    init {
        var rank = 0
        for (raw in mergesText.lineSequence()) {
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith("#version")) continue
            val sp = line.indexOf(' ')
            if (sp <= 0) continue
            val a = line.substring(0, sp)
            val b = line.substring(sp + 1).trim()
            if (b.isEmpty()) continue
            bpeRanks[key(a, b)] = rank++
        }
    }

    /** 与 HF CLIPTokenizer 的 build_inputs_with_special_tokens 一致：BOS + body + EOS + pad */
    fun encode(text: String, maxLength: Int = 77, padId: Int = 49407): IntArray {
        val body = ArrayList<Int>()
        for ((segment, specialId) in splitAddedTokens(text)) {
            if (specialId != null) {
                body.add(specialId)
            } else {
                for (piece in tokenize(segment)) {
                    encoder[piece]?.let { body.add(it) }
                }
            }
        }
        val out = IntArray(maxLength) { padId }
        val keep = minOf(body.size, maxLength - 2)
        out[0] = CLIP_BOS
        for (i in 0 until keep) out[1 + i] = body[i]
        out[keep + 1] = CLIP_EOS
        return out
    }

    private fun tokenize(text: String): List<String> {
        val pieces = ArrayList<String>()
        for (m in pattern.findAll(clean(text))) {
            val token = m.value
            val sb = StringBuilder()
            for (b in token.toByteArray(Charsets.UTF_8)) {
                sb.append(byteEncoder[b.toInt() and 0xFF])
            }
            pieces.addAll(bpe(sb.toString()).split(' '))
        }
        return pieces
    }

    /** 对应 HF basic_clean + whitespace_clean + lower */
    private fun clean(text: String): String {
        var t = Normalizer.normalize(text, Normalizer.Form.NFKC)
        t = unescapeHtml(unescapeHtml(t))
        t = t.filter { ch ->
            ch == '\n' || ch == '\t' || !isControlCategory(ch)
        }
        t = t.trim().split(WHITESPACE).filter { it.isNotEmpty() }.joinToString(" ")
        return t.trim().lowercase()
    }

    private fun splitAddedTokens(text: String): List<Pair<String, Int?>> {
        if (addedOrdered.isEmpty() || text.isEmpty()) return listOf(text to null)
        val out = ArrayList<Pair<String, Int?>>()
        val buf = StringBuilder()
        var i = 0
        while (i < text.length) {
            val hit = addedOrdered.firstOrNull { text.startsWith(it, i) }
            if (hit == null) {
                buf.append(text[i]); i++
                continue
            }
            if (buf.isNotEmpty()) {
                out.add(buf.toString() to null); buf.setLength(0)
            }
            out.add(hit to addedTokens[hit])
            i += hit.length
        }
        if (buf.isNotEmpty()) out.add(buf.toString() to null)
        return out
    }


    /** 与 Python 版 `bpe()` 完全一致的合并循环 */
    private fun bpe(token: String): String {
        cache[token]?.let { return it }
        if (token.isEmpty()) return token
        var word = ArrayList<String>(token.length)
        for (i in 0 until token.length - 1) word.add(token[i].toString())
        word.add(token[token.length - 1] + "</w>")
        var pairs = pairsOf(word)
        while (true) {
            var bigram: Pair<Int, Int>? = null
            var bestRank = Int.MAX_VALUE
            for (p in pairs) {
                val r = bpeRanks[key(word[p.first], word[p.second])] ?: continue
                if (r < bestRank) {
                    bestRank = r
                    bigram = p
                }
            }
            if (bigram == null) break
            val first = word[bigram.first]
            val second = word[bigram.second]
            val newWord = ArrayList<String>(word.size)
            var i = 0
            while (i < word.size) {
                var j = -1
                for (k in i until word.size) {
                    if (word[k] == first) { j = k; break }
                }
                if (j < 0) {
                    for (k in i until word.size) newWord.add(word[k])
                    break
                }
                for (k in i until j) newWord.add(word[k])
                i = j
                if (word[i] == first && i < word.size - 1 && word[i + 1] == second) {
                    newWord.add(first + second)
                    i += 2
                } else {
                    newWord.add(word[i])
                    i += 1
                }
            }
            word = newWord
            if (word.size == 1) break
            pairs = pairsOf(word)
        }
        val out = word.joinToString(" ")
        cache[token] = out
        return out
    }

    private fun pairsOf(word: List<String>): List<Pair<Int, Int>> {
        if (word.size < 2) return emptyList()
        val out = ArrayList<Pair<Int, Int>>(word.size - 1)
        for (i in 0 until word.size - 1) out.add(i to i + 1)
        return out
    }

    private fun key(a: String, b: String) = "$a\u0000$b"

    companion object {
        const val CLIP_BOS = 49406
        const val CLIP_EOS = 49407
        private const val CLIP_PAT =
            """<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"""

        private val WHITESPACE = Regex("\\s+")

        /** OpenAI CLIP 的字节→可见字符表（保证不出现空白/控制字符） */
        fun buildByteEncoder(): Array<String> {
            val bs = ArrayList<Int>()
            for (b in '!'.code..'~'.code) bs.add(b)
            for (b in '¡'.code..'¬'.code) bs.add(b)
            for (b in '®'.code..'ÿ'.code) bs.add(b)
            val cs = ArrayList<Int>(bs)
            var n = 0
            for (b in 0..255) {
                if (!bs.contains(b)) {
                    bs.add(b)
                    cs.add(256 + n)
                    n++
                }
            }
            val out = Array(256) { "" }
            for (i in bs.indices) out[bs[i]] = cs[i].toChar().toString()
            return out
        }

        private fun isControlCategory(ch: Char): Boolean = when (Character.getType(ch)) {
            Character.CONTROL.toInt(), Character.FORMAT.toInt(), Character.SURROGATE.toInt(),
            Character.PRIVATE_USE.toInt(), Character.UNASSIGNED.toInt() -> true
            else -> false
        }

        /** 只处理最常见的几个实体；与 Python html.unescape 的差异由启动自检兜住 */
        private fun unescapeHtml(text: String): String = text
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&apos;", "'")
            .replace("&nbsp;", "\u00A0")
    }
}
