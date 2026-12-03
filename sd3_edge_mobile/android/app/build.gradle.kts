plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.gdf.sd3edge"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.gdf.sd3edge"
        minSdk = 26          // ORT Android 需要 24+；26 起 java.nio/CompletableFuture 用起来更省心
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        ndk {
            // 只打 arm64；ORT 的 x86 库在真机上没用，去掉能省 ~30MB
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false   // 反射式调用 ORT，先不开混淆，免得排查困难
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    // ⚠ onnx 必须不压缩：
    //   1) AAPT 默认会 deflate 压缩 assets，运行时得整包解压到内存（2.6GB 的 T5 直接 OOM）；
    //   2) ORT 读外部权重 .data 需要文件偏移，压缩后无法 mmap。
    androidResources {
        noCompress += listOf("onnx", "data", "json", "model")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        resources.excludes += setOf("META-INF/*.kotlin_module", "META-INF/AL2.0", "META-INF/LGPL2.1")
    }

    // ⚠ 大模型默认【不】打进 APK：out/09 里是 4.88GB，AAPT 会直接失败（或产出 5GB 的包）。
    //   需要内嵌（仅适合去掉 T5、≤2GB 的裁剪版）时显式打开：
    //     ./gradlew :app:assembleDebug -PbundleModels=true
    //   常规部署走 adb push：bash out/09_android_assets/push_assets.sh
    val bundleModels = (findProperty("bundleModels")?.toString() ?: "false").toBoolean()
    val generatedAssets = file("../../out/09_android_assets/assets")
    val assetDirs = listOf("src/main/assets", generatedAssets.path)
        .filter { file(it).isDirectory && (bundleModels || it != generatedAssets.path) }
    sourceSets["main"].assets.srcDirs(assetDirs)
    if (bundleModels) {
        logger.lifecycle("bundleModels=true：把 ${generatedAssets.path} 打进 APK（体积会非常大）")
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    // 4bit MatMulNBits 只有 CPU EP 支持；NNAPI/QNN 会直接不支持该算子
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
