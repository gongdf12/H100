package com.gdf.sd3edge

import android.content.Context
import android.util.Log
import java.io.File
import java.security.MessageDigest

/**
 * 资产定位与落地。
 *
 * 优先级（顺序很重要）：
 *   1. `filesDir/sd3edge_assets/` —— adb push 进来的（见 out/09_android_assets/push_assets.sh）
 *      ⇒ 适合 2~4GB 的大模型：不占 APK 体积、不需要每次装机重传
 *   2. `assets/` —— 打进 APK 的那份（小模型 / 演示）
 *
 * 为什么一定要落到 filesDir：
 *   ORT 的 C++ 层按**文件路径**加载模型，且 int4 模型的权重在外部 `.data` 文件里，
 *   需要随机访问（mmap）。asset 里的流式读取满足不了，必须先复制成真正的文件。
 */
class ModelAssets(private val context: Context) {

    /** 从 assets 展开后的落地目录（app 私有，不可 adb push） */
    private val localRoot: File = File(context.filesDir, "models")

    /**
     * adb push 目标目录：
     *   /sdcard/Android/data/com.gdf.sd3edge/files/sd3edge_assets
     * 正好等于 getExternalFilesDir(null)/sd3edge_assets —— 不需要 root、不需要 run-as，
     * 直接 `adb push out/09_android_assets/assets/. /sdcard/Android/data/<pkg>/files/sd3edge_assets/`
     */
    private val pushRoot: File = File(context.getExternalFilesDir(null), "sd3edge_assets")

    val manifest: Sd3Manifest by lazy {
        val text = readText("sd3_manifest.json")
        Sd3Manifest.parse(org.json.JSONObject(text))
    }

    fun readText(rel: String): String = openStream(rel).bufferedReader().use { it.readText() }

    /**
     * push 目录里的**模型**文件。
     * assets 布局是 `<root>/models/xxx.onnx(+.data)`，`sd3_manifest.json` 里的 `name`
     * 只有裸文件名，所以这里必须补上 `models/` 这一层——否则永远找不到 pushed 文件，
     * 会静默回落到空的 assets 分支（没内嵌模型时表现为首启直接 FileNotFound）。
     */
    private fun pushFile(name: String) = File(File(pushRoot, "models"), name)

    private fun openStream(rel: String) = when {
        File(pushRoot, rel).isFile -> File(pushRoot, rel).inputStream()
        else -> context.assets.open(rel)
    }

    /**
     * 返回可直接交给 ORT 的本地文件路径；必要时从 assets 复制（含 `.data` 外置权重）并校验 sha256。
     * @param onProgress (已复制字节, 总字节) —— 2.6GB 的 T5 复制要几十秒，必须给用户反馈
     */
    fun modelPath(key: String, onProgress: ((Long, Long) -> Unit)? = null): File {
        val entry = manifest.models[key] ?: error("manifest 里没有模型 $key")
        val pushed = pushFile(entry.name)
        if (pushed.isFile) {
            // 外置权重缺了就别用：ORT 会在加载阶段报一个和"文件不存在"毫不相干的错
            val missing = entry.sidecars.filter { !pushFile(it).isFile }
            if (missing.isEmpty()) {
                Log.i(TAG, "使用 adb push 的模型: ${pushed.absolutePath}")
                return pushed
            }
            Log.w(TAG, "push 的 ${entry.name} 缺少外置权重 ${missing.joinToString()}，改用 assets")
        }
        val out = File(localRoot, entry.name)
        // ⚠ 只能用 mainBytes 比：entry.bytes 含外置 .data（1.6MB vs 1.09GB），
        //   拿它比会让 needCopy 恒为 true → 每次启动重拷 3GB 的 T5。
        val needCopy = !(out.isFile && out.length() == entry.mainBytes && entry.sha256.isNotEmpty())
        out.parentFile?.mkdirs()
        if (needCopy) {
            val total = entry.bytes
            var copied = 0L
            val digest = MessageDigest.getInstance("SHA-256")
            // assets 分支在“没内嵌模型”时必然失败，直接给一句能照着做的错误，而不是裸的 FileNotFoundException
            val stream = runCatching { openStream("models/${entry.name}") }.getOrElse {
                error(
                    "找不到模型 ${entry.name}：$pushRoot 下没有（adb push 未做或不完整），" +
                        "APK 里也没内嵌（bundleModels=false）。" +
                        "请在开发机执行 bash out/09_android_assets/push_assets.sh，见 android/DEPLOY.md"
                )
            }
            stream.use { input ->
                out.outputStream().use { output ->
                    val buf = ByteArray(1 shl 20)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                        digest.update(buf, 0, n)
                        copied += n
                        if (copied % (64L shl 20) < n) onProgress?.invoke(copied, total)
                    }
                }
            }
            onProgress?.invoke(copied, total)
            val got = digest.digest().joinToString("") { "%02x".format(it) }
            if (entry.sha256.isNotEmpty() && got != entry.sha256) {
                out.delete()
                error("模型 ${entry.name} sha256 不匹配：期望 ${entry.sha256.take(16)}… 实际 ${got.take(16)}…")
            }
        }
        // 外置权重：`transformer_int4.onnx.data` 必须和 .onnx 放在同一目录，否则 ORT 加载失败。
        // 这里独立判断，避免"主文件在、.data 缺"的残局把 ORT 直接搞崩。
        for (side in entry.sidecars) {
            val sideOut = File(out.parentFile, side)
            if (sideOut.isFile && sideOut.length() > 0) continue
            openStream("models/$side").use { input ->
                sideOut.outputStream().use { output -> input.copyTo(output, 1 shl 20) }
            }
            Log.i(TAG, "已展开外置权重 $side (${sideOut.length() / 1048576}MB)")
        }
        Log.i(TAG, "已展开 ${entry.name} -> ${out.absolutePath} (${out.length() / 1048576}MB)")
        return out
    }

    /** 当前可用空间是否够放下全部模型（不预留的话大模型会在复制中途 ENOSPC） */
    fun requireFreeSpace(needBytes: Long) {
        context.filesDir.mkdirs()
        val free = context.filesDir.usableSpace
        if (free < needBytes) {
            error("机身存储不足：需要 ${needBytes / 1048576}MB，可用 ${free / 1048576}MB")
        }
    }

    /** 还需要复制多少字节（0 表示已全部就位，含 adb push 的情况） */
    fun missingLocalBytes(): Long = manifest.models.values.sumOf { e ->
        val inPush = pushFile(e.name)
        val inLocal = File(localRoot, e.name)
        val pushComplete = inPush.isFile && inPush.length() == e.mainBytes &&
            e.sidecars.all { pushFile(it).isFile }
        val localComplete = inLocal.isFile && inLocal.length() == e.mainBytes &&
            e.sidecars.all { File(localRoot, it).isFile }
        when {
            pushComplete || localComplete -> 0L
            // 主文件缺失：整个模型都要再过一遍
            !inLocal.isFile || inLocal.length() != e.mainBytes -> e.bytes
            // 主文件在、外置权重缺：只需要补 .data 那部分
            else -> (e.bytes - e.mainBytes).coerceAtLeast(0L)
        }
    }

    companion object {
        private const val TAG = "Sd3Assets"
    }
}
