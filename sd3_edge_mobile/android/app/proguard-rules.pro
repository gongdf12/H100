# ONNX Runtime 通过 JNI + 反射回调，别裁剪
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
