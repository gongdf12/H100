package com.gdf.sd3edge

/**
 * FlowMatch Euler 离散采样调度 —— **逐位复刻** diffusers `FlowMatchEulerDiscreteScheduler`。
 *
 * 本项目 host 侧 `src/sd3_edge/reference.py::flow_match_schedule` 已与该实现逐位对齐
 * （误差 ~3e-8，07 脚本每次都会校验），manifest 里也直接带了 `timesteps/sigmas` 两张表，
 * 所以端上默认**直接用表**；只有在 steps/shift 与 manifest 不同的时候才用下面的公式重算。
 *
 * ⚠ 容易踩的坑：diffusers 的 `__init__` 里已经对 sigmas 做过一次 shift，
 *   `set_timesteps` 拿到的 sigma_min 是**已 shift** 的 0.002994（shift=3），要再 shift 第二层。
 *   少这一层 → 末段 sigma 偏小 → 最后几步步长不足 → 画面偏糊。
 */
class FlowMatchScheduler(private val spec: SamplingSpec) {

    class Schedule(val timesteps: FloatArray, val sigmas: FloatArray)

    /** 优先复用 manifest 里的表（与 host 逐位一致），否则按公式重算 */
    fun schedule(steps: Int = spec.steps, shift: Float = spec.shift): Schedule {
        if (steps == spec.steps && shift == spec.shift &&
            spec.timesteps.size == steps && spec.sigmas.size == steps + 1
        ) {
            return Schedule(spec.timesteps, spec.sigmas)
        }
        return compute(steps, shift, spec.numTrainTimesteps, spec.sigmaMaxRaw, spec.sigmaMinRaw)
    }

    /** Euler 一步：x_{next} = x + (sigma_next - sigma) * v */
    fun step(latents: FloatArray, velocity: FloatArray, sigma: Float, sigmaNext: Float) {
        val d = sigmaNext - sigma
        for (i in latents.indices) latents[i] += d * velocity[i]
    }

    companion object {
        private fun applyShift(s: Float, shift: Float) = shift * s / (1f + (shift - 1f) * s)

        fun compute(
            steps: Int,
            shift: Float,
            numTrainTimesteps: Int = 1000,
            sigmaMaxRaw: Float = 1.0f,
            sigmaMinRaw: Float = 0.001f,
        ): Schedule {
            val sMax = applyShift(sigmaMaxRaw, shift)
            val sMin = applyShift(sigmaMinRaw, shift)
            val timesteps = FloatArray(steps)
            val sigmas = FloatArray(steps + 1)
            val lo = sMax * numTrainTimesteps
            val hi = sMin * numTrainTimesteps
            for (i in 0 until steps) {
                val t = if (steps == 1) lo else lo + (hi - lo) * i / (steps - 1)
                val s = applyShift(t / numTrainTimesteps, shift)
                sigmas[i] = s
                timesteps[i] = s * numTrainTimesteps
            }
            sigmas[steps] = 0f
            return Schedule(timesteps, sigmas)
        }
    }
}
