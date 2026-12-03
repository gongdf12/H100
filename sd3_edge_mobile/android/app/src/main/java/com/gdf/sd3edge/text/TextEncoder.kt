package com.gdf.sd3edge.text

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log
import com.gdf.sd3edge.ModelAssets
import java.nio.FloatBuffer
import java.nio.LongBuffer
import org.json.JSONArray

/**
 * 三个文本编码器 + prompt 拼装。
 *
 * 口径严格对齐 diffusers `StableDiffusion3Pipeline.encode_prompt`：
 *   clip_l_hidden(77×768) ⧺ clip_g_hidden(77×1280) = 77×2048 → 零填充到 4096
 *   → 与 T5(77×4096) 在 **token 维** 拼接 = 154×4096
 *   pooled = clip_l_text_embeds(768) ⧺ clip_g_text_embeds(1280) = 2048
 *
 * 内存策略：T5-XXL 的 4bit 权重约 2.6GB，编码完就没用了。所以 `close()` 会显式释放
 * 三个 session —— 手机 RAM 只有 8~12GB，不释放的话去噪阶段会直接 OOM。
 */
class TextEncoder(
    private val assets: ModelAssets,
    private val threads: Int,
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var sessL: OrtSession? = null
    private var sessG: OrtSession? = null
    private var sessT5: OrtSession? = null

    private val manifest get() = assets.manifest

    /** 启动自检结果：T5 分词不一致时降级为 CLIP-only（画面会差些，但不会崩/乱码） */
    var t5Usable: Boolean = false
        private set
    var selfTestDetail: String = ""
        private set

    /**
     * T5 的 token 数。0 表示"用 manifest 里的值"（默认 256，与 diffusers 一致，最忠实）。
     * 但 256 token 的 T5-XXL 前向在手机上约 30~60s，追求速度可以调到 77/128
     * （T5 图已导出成 seq 维动态，任意长度都能跑）。CLIP 永远固定 77。
     */
    var t5Length: Int = 0
        set(value) {
            field = if (value <= 0) 0 else value.coerceIn(8, 512)
        }

    /** 实际使用长度：未设置则回落到 manifest */
    private val effectiveT5Length: Int
        get() = if (t5Length <= 0) manifest.t5.maxLength else t5Length

    // ---------------------------------------------------------------- sessions
    private fun options(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        // 只允许 CPU：MatMulNBits(4bit) 不被 NNAPI/QNN 支持，挂了也没用
        setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
    }

    private fun session(file: java.io.File): OrtSession = env.createSession(file.absolutePath, options())

    /** org.json 的 JSONArray 没有 toIntArray()（那是 Array<Int> 的扩展），selftest 比对时自己补一个 */
    private fun JSONArray.toIntArray(): IntArray = IntArray(length()) { getInt(it) }

    /**
     * 用 09 打包的 `tokenizer_selftest.json` 校验 Kotlin 分词实现。
     * 16 条 prompt 里任意一条不一致就不启用 T5（那条链路的影响最大）。
     */
    fun runSelfTest(): Boolean {
        val json = assets.readText(manifest.selftestAsset)
        val root = org.json.JSONObject(json)
        val cases = root.getJSONArray("cases")
        var clipOk = 0
        var t5Ok = 0
        val t5 = runCatching { t5() }.getOrNull()
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val prompt = c.getString("prompt")
            val refL = c.getJSONArray("clip_l_input_ids").toIntArray()
            val refG = c.getJSONArray("clip_g_input_ids").toIntArray()
            if (clipL().encode(prompt, manifest.clipL.maxLength, manifest.clipL.padId).contentEquals(refL)) clipOk++
            if (clipG().encode(prompt, manifest.clipG.maxLength, manifest.clipG.padId).contentEquals(refG)) clipOk++
            if (t5 != null) {
                if (t5.encode(prompt, manifest.t5.maxLength).contentEquals(c.getJSONArray("t5_input_ids").toIntArray())) {
                    t5Ok++
                }
            }
        }
        val clipTotal = cases.length() * 2
        t5Usable = manifest.t5.enabled && t5 != null && t5Ok == cases.length()
        selfTestDetail = "CLIP $clipOk/$clipTotal, T5 $t5Ok/${cases.length()} → t5=${if (t5Usable) "on" else "off"}"
        Log.i(TAG, "tokenizer selftest: $selfTestDetail")
        return clipOk == clipTotal
    }

    // ---------------------------------------------------------------- tokenizers
    private var clipLCache: ClipBpe? = null
    private var clipGCache: ClipBpe? = null
    private var t5Cache: T5Unigram? = null

    private fun clipL(): ClipBpe = clipLCache ?: loadClip(manifest.clipL.dir).also { clipLCache = it }
    private fun clipG(): ClipBpe = clipGCache ?: loadClip(manifest.clipG.dir).also { clipGCache = it }
    private fun t5(): T5Unigram = t5Cache ?: T5Unigram
        .fromTokenizerJson(assets.readText("${manifest.t5.dir}/tokenizer.json"))
        .also { t5Cache = it }

    private fun loadClip(dir: String): ClipBpe {
        val vocabJson = org.json.JSONObject(assets.readText("$dir/vocab.json"))
        val vocab = HashMap<String, Int>(vocabJson.length() * 2)
        for (k in vocabJson.keys()) vocab[k] = vocabJson.getInt(k)
        val merges = assets.readText("$dir/merges.txt")
        // special/added tokens：CLIP-G 把 "!" 标成了 special(id 0)，必须照抄
        val added = HashMap<String, Int>()
        runCatching {
            val cfg = org.json.JSONObject(assets.readText("$dir/tokenizer_config.json"))
            val dec = cfg.optJSONObject("added_tokens_decoder")
            if (dec != null) {
                for (k in dec.keys()) {
                    val o = dec.getJSONObject(k)
                    if (o.optBoolean("special", true)) added[o.getString("content")] = k.toInt()
                }
            }
        }
        return ClipBpe(vocab, merges, added)
    }


    // ---------------------------------------------------------------- encode
    class Embeddings(val joint: FloatArray, val seqLen: Int, val pooled: FloatArray)

    private class Mat(val data: FloatArray, val dim2: Int)

    private var pooledL: FloatArray? = null
    private var pooledG: FloatArray? = null

    /** 正向 prompt → joint[seq,4096] + pooled[2048] */
    fun encode(prompt: String): Embeddings {
        val idsL = clipL().encode(prompt, manifest.clipL.maxLength, manifest.clipL.padId)
        val idsG = clipG().encode(prompt, manifest.clipG.maxLength, manifest.clipG.padId)
        val t5Ids = if (t5Usable) t5().encode(prompt, effectiveT5Length) else null
        return encodeIds(idsL, idsG, t5Ids)
    }

    /**
     * CFG 的 uncond（空 prompt）：
     *   CLIP-L [BOS, EOS, pad(49407)…]
     *   CLIP-G [BOS, EOS, pad(0)…]      ← pad id 不同（SD3 的 tokenizer_2 用 "!" 当 pad）
     *   T5     [EOS(1), pad(0)…]        ← EOS 在**首位**
     *
     * ⚠ T5 的空 prompt **也要跑**（77 个 token），否则 cond/uncond 的 token 数不一致，
     *   joint attention 拼接会直接崩溃。
     */
    fun encodeUncond(): Embeddings {
        val idsL = IntArray(manifest.clipL.maxLength) { manifest.clipL.padId }
        idsL[0] = ClipBpe.CLIP_BOS
        if (idsL.size > 1) idsL[1] = ClipBpe.CLIP_EOS
        val idsG = IntArray(manifest.clipG.maxLength) { manifest.clipG.padId }
        idsG[0] = ClipBpe.CLIP_BOS
        if (idsG.size > 1) idsG[1] = ClipBpe.CLIP_EOS
        val t5Ids = if (t5Usable) {
            IntArray(effectiveT5Length) { manifest.t5.padId }.also { it[0] = manifest.t5.eosId }
        } else {
            null
        }
        return encodeIds(idsL, idsG, t5Ids)
    }

    private fun encodeIds(idsL: IntArray, idsG: IntArray, t5Ids: IntArray?): Embeddings {
        val jointDim = manifest.jointAttentionDim
        val hL = clipRun("clip_l", idsL)
        val hG = clipRun("clip_g", idsG)
        val pL = pooledL ?: error("clip_l 缺少 text_embeds")
        val pG = pooledG ?: error("clip_g 缺少 text_embeds")

        val clipSeq = hL.data.size / hL.dim2
        var seq = clipSeq
        var t5Data: FloatArray? = null
        if (t5Ids != null) {
            t5Data = t5Run(t5Ids)
            if (t5Data != null && t5Data.size / t5Ids.size == jointDim) {
                seq += t5Ids.size
            } else {
                Log.w(TAG, "T5 输出维度异常，降级为 CLIP-only")
                t5Data = null
            }
        }

        val joint = FloatArray(seq * jointDim)
        for (t in 0 until clipSeq) {
            val base = t * jointDim
            System.arraycopy(hL.data, t * hL.dim2, joint, base, hL.dim2)
            System.arraycopy(hG.data, t * hG.dim2, joint, base + hL.dim2, hG.dim2)
            // 剩余 jointDim-(768+1280)=2048 维保持 0（与 diffusers 的 F.pad 等价）
        }
        if (t5Data != null) {
            System.arraycopy(t5Data, 0, joint, clipSeq * jointDim, t5Data.size)
        }

        val pooled = FloatArray(manifest.pooledDim)
        System.arraycopy(pL, 0, pooled, 0, pL.size)
        System.arraycopy(pG, 0, pooled, pL.size, pG.size)
        return Embeddings(joint, seq, pooled)
    }

    /** CLIP-L / CLIP-G：输出 (hidden_states[-2], text_embeds) */
    private fun clipRun(key: String, ids: IntArray): Mat {
        val session = if (key == "clip_l") {
            sessL ?: session(assets.modelPath(key)).also { sessL = it }
        } else {
            sessG ?: session(assets.modelPath(key)).also { sessG = it }
        }
        val tensor = OnnxTensor.createTensor(env, LongBuffer.wrap(toLongs(ids)), longArrayOf(1, ids.size.toLong()))
        tensor.use {
            session.run(mapOf("input_ids" to it)).use { result ->
                val hidden = result.get(0) as OnnxTensor
                val dim2 = hidden.info.shape[2].toInt()
                val pooled = readFloats(result.get(1) as OnnxTensor)
                if (key == "clip_l") pooledL = pooled else pooledG = pooled
                return Mat(readFloats(hidden), dim2)
            }
        }
    }

    // ---------------------------------------------------------------- ORT helpers
    private fun toLongs(ids: IntArray): LongArray = LongArray(ids.size) { ids[it].toLong() }

    private fun readFloats(t: OnnxTensor): FloatArray {
        var n = 1L
        for (d in t.info.shape) n *= d
        val out = FloatArray(n.toInt())
        val buf: FloatBuffer = t.floatBuffer
        buf.get(out)
        return out
    }

    /** T5：input_ids（通常 77）→ last_hidden_state [77, 4096] */
    private fun t5Run(ids: IntArray): FloatArray? {
        val session = sessT5 ?: session(assets.modelPath("t5")).also { sessT5 = it }
        return runCatching {
            val tensor = OnnxTensor.createTensor(env, LongBuffer.wrap(toLongs(ids)), longArrayOf(1, ids.size.toLong()))
            tensor.use {
                session.run(mapOf("input_ids" to it)).use { result ->
                    readFloats(result.get(0) as OnnxTensor)
                }
            }
        }.onFailure { Log.e(TAG, "T5 前向失败", it) }.getOrNull()
    }

    /** 释放全部 session：T5 int4 约占 2.6GB，不释放会在去噪阶段 OOM */
    fun close() {
        runCatching { sessT5?.close() }
        runCatching { sessL?.close() }
        runCatching { sessG?.close() }
        sessT5 = null
        sessL = null
        sessG = null
        pooledL = null
        pooledG = null
    }

    companion object {
        private const val TAG = "Sd3Text"
    }
}
