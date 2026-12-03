package com.gdf.sd3edge

import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.util.concurrent.Executors

/**
 * 单屏 demo：输入 prompt → 生成 512×512。
 *
 * 线程模型：所有 ORT 调用都在一个单线程 executor 上串行执行（ORT session 内部已多线程，
 * 再叠一层并发只会抢核）。UI 更新统一 post 回主线程。
 */
class MainActivity : AppCompatActivity() {

    private lateinit var promptInput: EditText
    private lateinit var generateButton: Button
    private lateinit var statusText: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var imageView: ImageView

    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private var engine: Sd3Engine? = null
    private var busy = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        promptInput = findViewById(R.id.promptInput)
        generateButton = findViewById(R.id.generateButton)
        statusText = findViewById(R.id.statusText)
        progressBar = findViewById(R.id.progress)
        imageView = findViewById(R.id.imageView)

        val eng = Sd3Engine(applicationContext)
        engine = eng
        generateButton.isEnabled = false
        status("初始化中…（模型来源：优先 adb push 的 sd3edge_assets，否则从 assets 展开）")

        worker.execute {
            try {
                val ok = eng.warmUp { msg -> status(msg) }
                status(if (ok) "就绪" else "就绪（分词自检有偏差，建议检查 assets 版本）")
                main.post { generateButton.isEnabled = true }
            } catch (t: Throwable) {
                Log.e(TAG, "初始化失败", t)
                status("初始化失败：${t.message}\n（若是资产缺失，见 android/README.md 的 adb push 方式）")
            }
        }

        generateButton.setOnClickListener {
            if (busy) return@setOnClickListener
            val prompt = promptInput.text.toString().trim()
            if (prompt.isEmpty()) return@setOnClickListener
            busy = true
            generateButton.isEnabled = false
            progressBar.progress = 0
            val started = System.currentTimeMillis()
            worker.execute {
                try {
                    val bitmap = eng.generate(prompt = prompt, listener = object : Sd3Engine.Listener {
                        override fun onProgress(step: Int, total: Int, message: String) {
                            val pct = if (total <= 0) 0 else (step * 100 / total)
                            main.post {
                                progressBar.progress = pct
                                statusText.text = message
                            }
                        }
                    })
                    val secs = (System.currentTimeMillis() - started) / 1000.0
                    main.post {
                        imageView.setImageBitmap(bitmap)
                        status("完成，用时 %.1fs".format(secs))
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "生成失败", t)
                    status("生成失败：${t.message}")
                } finally {
                    main.post {
                        busy = false
                        generateButton.isEnabled = true
                        progressBar.progress = 100
                    }
                }
            }
        }
    }

    private fun status(text: String) {
        main.post { statusText.text = text }
    }

    override fun onDestroy() {
        engine?.cancelled = true
        engine?.close()
        worker.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MainActivity"
    }
}
