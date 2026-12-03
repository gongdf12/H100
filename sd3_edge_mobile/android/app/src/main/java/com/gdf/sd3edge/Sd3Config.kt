package com.gdf.sd3edge

import org.json.JSONObject

/**
 * `assets/sd3_manifest.json` 的强类型视图（由 scripts/09_pack_android_assets.py 生成）。
 *
 * 设计原则：**端上不硬编码任何模型细节**。维度、pad id、sigma 表、VAE 缩放系数全部从
 * manifest 读，这样重新剪枝/换量化参数后只要重新跑 09，App 不用改一行代码。
 */
data class ModelEntry(
    val name: String,
    /** 主文件 + 外置权重(.data) 的总字节数：算"占多少磁盘"用 */
    val bytes: Long,
    /** 只有主文件的字节数：判断"是否已复制到位"必须用它（老 manifest 缺这个字段时回落成 bytes） */
    val mainBytes: Long,
    val sha256: String,
    val sidecars: List<String>,
) {
    companion object {
        fun fromJson(key: String, o: JSONObject) = ModelEntry(
            name = o.optString("name", "$key.onnx"),
            bytes = o.optLong("bytes"),
            mainBytes = o.optLong("main_bytes", 0L).takeIf { it > 0L } ?: o.optLong("bytes"),
            sha256 = o.optString("sha256"),
            sidecars = o.optJSONArray("sidecars")?.let { arr ->
                (0 until arr.length()).map { arr.getString(it) }
            } ?: emptyList(),
        )
    }
}

data class TokenizerSpec(
    val dir: String,
    val padId: Int,
    val bosId: Int,
    val eosId: Int,
    val maxLength: Int,
    val enabled: Boolean = true,
)

/** FlowMatch 采样参数：sigma 表由 host 侧与 diffusers 逐位对齐后直接带过来。 */
data class SamplingSpec(
    val steps: Int,
    val shift: Float,
    val numTrainTimesteps: Int,
    val sigmaMaxRaw: Float,
    val sigmaMinRaw: Float,
    val guidanceScale: Float,
    val timesteps: FloatArray,
    val sigmas: FloatArray,
)

data class VaeSpec(
    val scalingFactor: Float,
    val shiftFactor: Float,
    val latentChannels: Int,
    val vaeScaleFactor: Int,
    val resolution: Int,
)

data class Sd3Manifest(
    val models: Map<String, ModelEntry>,
    val clipL: TokenizerSpec,
    val clipG: TokenizerSpec,
    val t5: TokenizerSpec,
    val selftestAsset: String,
    val sampling: SamplingSpec,
    val vae: VaeSpec,
    val jointAttentionDim: Int,
    val pooledDim: Int,
    val intraOpThreads: Int,
) {
    companion object {
        fun parse(root: JSONObject): Sd3Manifest {
            val modelsJson = root.getJSONObject("models")
            val models = modelsJson.keys().asSequence().associateWith { k ->
                ModelEntry.fromJson(k, modelsJson.getJSONObject(k))
            }
            val tok = root.getJSONObject("tokenizers")
            fun spec(key: String): TokenizerSpec {
                val o = tok.getJSONObject(key)
                return TokenizerSpec(
                    dir = o.getString("dir"),
                    padId = o.optInt("pad_id", 0),
                    bosId = o.optInt("bos_id", -1),
                    eosId = o.optInt("eos_id", 1),
                    maxLength = o.optInt("max_length", 77),
                    enabled = o.optBoolean("enabled", true),
                )
            }
            val s = root.getJSONObject("sampling")
            fun floats(key: String): FloatArray {
                val arr = s.optJSONArray(key) ?: return FloatArray(0)
                return FloatArray(arr.length()) { arr.getDouble(it).toFloat() }
            }
            val sampling = SamplingSpec(
                steps = s.optInt("num_inference_steps", 28),
                shift = s.optDouble("shift", 3.0).toFloat(),
                numTrainTimesteps = s.optInt("num_train_timesteps", 1000),
                sigmaMaxRaw = s.optDouble("sigma_max_raw", 1.0).toFloat(),
                sigmaMinRaw = s.optDouble("sigma_min_raw", 0.001).toFloat(),
                guidanceScale = s.optDouble("guidance_scale", 4.5).toFloat(),
                timesteps = floats("timesteps"),
                sigmas = floats("sigmas"),
            )
            val v = root.getJSONObject("vae")
            val text = root.getJSONObject("text")
            return Sd3Manifest(
                models = models,
                clipL = spec("clip_l"),
                clipG = spec("clip_g"),
                t5 = spec("t5"),
                selftestAsset = tok.optString("selftest", "tokenizers/tokenizer_selftest.json"),
                sampling = sampling,
                vae = VaeSpec(
                    scalingFactor = v.optDouble("scaling_factor", 1.5305).toFloat(),
                    shiftFactor = v.optDouble("shift_factor", 0.0609).toFloat(),
                    latentChannels = v.optInt("latent_channels", 16),
                    vaeScaleFactor = v.optInt("vae_scale_factor", 8),
                    resolution = v.optInt("resolution", 512),
                ),
                jointAttentionDim = text.optInt("joint_attention_dim", 4096),
                pooledDim = text.optInt("pooled_projection_dim", 2048),
                intraOpThreads = root.optJSONObject("android")?.optInt("intra_op_threads", 4) ?: 4,
            )
        }
    }
}
