package com.gdf.sd3edge

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import com.gdf.sd3edge.text.TextEncoder
import java.nio.FloatBuffer
import kotlin.math.roundToInt

/**
 * 端上推理主流程：text encode → N 步 CFG 去噪 → VAE decode。
 *
 * 与 host 侧 `src/sd3_edge/reference.py::SD3OnnxPipeline` 逐行对应，每一步都能在 07 脚本里
 * 找到同口径的数值验收（transformer int4 vs fp32、端到端 PSNR）。
 *
 * 资源策略（手机 RAM 只有 8~12GB）：
 *   * 文本编码器用完立刻 close（T5 int4 ≈ 2.6GB）
 *   * transformer(0.8GB) + VAE(0.19GB) 常驻
 *   * 所有张量都复用 FloatArray，不做 per-step 分配，避免 GC 抖动
 */
class Sd3Engine(private val context: Context) {

    interface Listener {
        fun onProgress(step: Int, total: Int, message: String)
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val assets = ModelAssets(context)
    private val manifest get() = assets.manifest
    private val scheduler = FlowMatchScheduler(manifest.sampling)

    private var transformer: OrtSession? = null
    private var vae: OrtSession? = null
    private var textEncoder: TextEncoder? = null

    @Volatile
    var cancelled = false

    /** 启动自检：分词器一致性 + 资源是否齐备 */
    fun warmUp(report: (String) -> Unit): Boolean {
        report("校验分词器…")
        val te = TextEncoder(assets, manifest.intraOpThreads)
        val ok = te.runSelfTest()
        report(te.selfTestDetail)
        if (!ok) {
            report("⚠ CLIP 分词自检未通过，效果可能异常（详见 logcat）")
        }
        textEncoder = te
        report("加载 transformer (int4)…")
        transformerSession()
        report("就绪（t5=${if (te.t5Usable) "on" else "off"}，${manifest.vae.resolution}px）")
        return ok
    }

    private fun sessionOptions(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(manifest.intraOpThreads)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
    }

    private fun transformerSession(): OrtSession =
        transformer ?: env.createSession(assets.modelPath("transformer").absolutePath, sessionOptions())
            .also { transformer = it }

    private fun vaeSession(): OrtSession =
        vae ?: env.createSession(assets.modelPath("vae").absolutePath, sessionOptions()).also { vae = it }

    /**
     * 生成一张图。
     * @param seed 随机种子；同一个 seed + prompt + steps 在 host 上可完全复现（07 的 e2e 校验方式）
     */
    fun generate(
        prompt: String,
        steps: Int = manifest.sampling.steps,
        guidanceScale: Float = manifest.sampling.guidanceScale,
        seed: Long = 0L,
        t5Length: Int = 0,
        listener: Listener? = null,
    ): Bitmap {
        val vaeSpec = manifest.vae
        val latentH = vaeSpec.resolution / vaeSpec.vaeScaleFactor
        val latentW = latentH
        val latentSize = vaeSpec.latentChannels * latentH * latentW
        val doCfg = guidanceScale > 1f

        // ---------------- text ----------------
        listener?.onProgress(0, steps, "编码 prompt…")
        val te = textEncoder ?: TextEncoder(assets, manifest.intraOpThreads).also { textEncoder = it }
        te.t5Length = t5Length
        val pos = te.encode(prompt)
        val neg = if (doCfg) te.encodeUncond() else pos
        val jointDim = manifest.jointAttentionDim
        val seqLen = pos.seqLen
        te.close() // 立刻释放 CLIP+T5（2.6GB+）
        check(seqLen == neg.seqLen) { "cond/uncond 的 token 数不一致：$seqLen vs ${neg.seqLen}" }

        // ---------------- latents ----------------
        val latents = FloatArray(latentSize)
        val rng = java.util.Random(seed)
        for (i in latents.indices) {
            // Box-Muller：与 numpy 的 standard_normal 分布一致（具体数值不同，不影响出图质量）
            val u1 = (rng.nextDouble() + 1e-12).toFloat()
            val u2 = rng.nextFloat()
            val n = (Math.sqrt(-2.0 * Math.log(u1.toDouble())) * Math.cos(2.0 * Math.PI * u2)).toFloat()
            latents[i] = n
        }

        val schedule = scheduler.schedule(steps)
        val session = transformerSession()
        val batch = if (doCfg) 2 else 1
        val hidden = FloatArray(batch * latentSize)
        val joint = FloatArray(batch * seqLen * jointDim)
        val pooled = FloatArray(batch * manifest.pooledDim)
        val tsBuf = FloatArray(batch)
        val velocity = FloatArray(batch * latentSize)

        for (i in 0 until steps) {
            if (cancelled) throw InterruptedException("已取消")
            listener?.onProgress(i, steps, "去噪 ${i + 1}/$steps")
            System.arraycopy(latents, 0, hidden, 0, latentSize)
            if (doCfg) {
                System.arraycopy(latents, 0, hidden, latentSize, latentSize)
                System.arraycopy(neg.joint, 0, joint, 0, seqLen * jointDim)
                System.arraycopy(pos.joint, 0, joint, seqLen * jointDim, seqLen * jointDim)
                System.arraycopy(neg.pooled, 0, pooled, 0, manifest.pooledDim)
                System.arraycopy(pos.pooled, 0, pooled, manifest.pooledDim, manifest.pooledDim)
            } else {
                System.arraycopy(pos.joint, 0, joint, 0, seqLen * jointDim)
                System.arraycopy(pos.pooled, 0, pooled, 0, manifest.pooledDim)
            }
            java.util.Arrays.fill(tsBuf, schedule.timesteps[i])

            runTransformer(session, hidden, joint, pooled, tsBuf, velocity, batch, seqLen, latentH, latentW)

            if (doCfg) {
                for (k in 0 until latentSize) {
                    val u = velocity[k]
                    val c = velocity[latentSize + k]
                    velocity[k] = u + guidanceScale * (c - u)
                }
            }
            scheduler.step(latents, velocity, schedule.sigmas[i], schedule.sigmas[i + 1])
        }

        // ---------------- vae ----------------
        listener?.onProgress(steps, steps, "VAE 解码…")
        return decode(latents, latentH, latentW)
    }


    /** transformer 前向：一次调用同时算 cond 与 uncond（batch=2），CFG 在本地合并 */
    private fun runTransformer(
        session: OrtSession,
        hidden: FloatArray,
        joint: FloatArray,
        pooled: FloatArray,
        timestep: FloatArray,
        outVelocity: FloatArray,
        batch: Int,
        seqLen: Int,
        latentH: Int,
        latentW: Int,
    ) {
        val channels = manifest.vae.latentChannels
        val jointDim = manifest.jointAttentionDim
        OnnxTensor.createTensor(
            env, FloatBuffer.wrap(hidden),
            longArrayOf(batch.toLong(), channels.toLong(), latentH.toLong(), latentW.toLong()),
        ).use { tHidden ->
            OnnxTensor.createTensor(
                env, FloatBuffer.wrap(joint), longArrayOf(batch.toLong(), seqLen.toLong(), jointDim.toLong())
            ).use { tJoint ->
                OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(pooled), longArrayOf(batch.toLong(), manifest.pooledDim.toLong())
                ).use { tPooled ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(timestep), longArrayOf(batch.toLong())).use { t ->
                        val feeds = mapOf(
                            "hidden_states" to tHidden,
                            "encoder_hidden_states" to tJoint,
                            "pooled_projections" to tPooled,
                            "timestep" to t,
                        )
                        session.run(feeds).use { result ->
                            val v = result.get(0) as OnnxTensor
                            v.floatBuffer.get(outVelocity, 0, outVelocity.size)
                        }
                    }
                }
            }
        }
    }

    /** VAE decode（图里已含 /scaling_factor + shift_factor）→ Bitmap */
    private fun decode(latents: FloatArray, latentH: Int, latentW: Int): Bitmap {
        val channels = manifest.vae.latentChannels
        val session = vaeSession()
        OnnxTensor.createTensor(
            env, FloatBuffer.wrap(latents),
            longArrayOf(1, channels.toLong(), latentH.toLong(), latentW.toLong()),
        ).use { input ->
            session.run(mapOf("latents" to input)).use { result ->
                val t = result.get(0) as OnnxTensor
                val shape = t.info.shape
                val h = shape[2].toInt()
                val w = shape[3].toInt()
                val image = FloatArray(3 * h * w)
                t.floatBuffer.get(image)
                return toBitmap(image, h, w)
            }
        }
    }

    /** NCHW[-1,1] → ARGB_8888 */
    private fun toBitmap(image: FloatArray, h: Int, w: Int): Bitmap {
        val plane = h * w
        val pixels = IntArray(plane)
        for (i in 0 until plane) {
            val r = ((image[i].coerceIn(-1f, 1f) + 1f) * 127.5f).roundToInt()
            val g = ((image[plane + i].coerceIn(-1f, 1f) + 1f) * 127.5f).roundToInt()
            val b = ((image[2 * plane + i].coerceIn(-1f, 1f) + 1f) * 127.5f).roundToInt()
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }

    fun close() {
        runCatching { textEncoder?.close() }
        runCatching { transformer?.close() }
        runCatching { vae?.close() }
        textEncoder = null
        transformer = null
        vae = null
    }
}
