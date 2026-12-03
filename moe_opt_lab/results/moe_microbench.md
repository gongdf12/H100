# E×r 交叉点（相对逐专家 loop 的加速比；>1 即更快）

## 倾斜路由（pad 用精确 capacity）


**Weight Pad**

| E \ r | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | 0.81x | 0.80x | 0.81x | 0.79x | 0.78x |
| 4 | 1.23x | 1.23x | 1.23x | 1.22x | 1.20x |
| 8 | 1.74x | 1.75x | 1.75x | 1.74x | 1.73x |
| 16 | 2.73x | 2.73x | 2.73x | 2.72x | 2.69x |
| 60 | 6.24x | 6.26x | 6.28x | 6.28x | 5.57x |

**Grouped GEMM**

| E \ r | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | 1.19x | 1.21x | 1.20x | 1.27x | 1.25x |
| 4 | 2.19x | 2.19x | 2.18x | 2.33x | 2.30x |
| 8 | 3.99x | 4.00x | 4.00x | 4.26x | 4.24x |
| 16 | 7.58x | 7.59x | 7.61x | 8.07x | 7.99x |
| 60 | 21.04x | 21.11x | 20.82x | 22.55x | 22.08x |

**赢家**

| E \ r | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | grouped | grouped | grouped | grouped | grouped |
| 4 | grouped | grouped | grouped | grouped | grouped |
| 8 | grouped | grouped | grouped | grouped | grouped |
| 16 | grouped | grouped | grouped | grouped | grouped |
| 60 | grouped | grouped | grouped | grouped | grouped |

## 均衡路由（pad 用静态 capacity）


**Weight Pad**

| E \ r | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | 0.83x | 0.85x | 0.84x | 0.83x | 0.82x |
| 4 | 1.46x | 1.46x | 1.46x | 1.45x | 1.45x |
| 8 | 2.75x | 2.77x | 2.76x | 2.75x | 2.74x |
| 16 | 5.39x | 5.38x | 5.37x | 5.37x | 5.38x |
| 60 | 19.45x | 19.52x | 19.47x | 19.44x | 19.49x |

**Grouped GEMM**

| E \ r | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | 1.20x | 1.22x | 1.21x | 1.29x | 1.28x |
| 4 | 2.13x | 2.12x | 2.11x | 2.26x | 2.25x |
| 8 | 4.01x | 4.00x | 4.00x | 4.28x | 4.24x |
| 16 | 7.70x | 7.69x | 7.72x | 8.26x | 8.16x |
| 60 | 26.15x | 26.26x | 25.88x | 27.65x | 26.83x |

**赢家**

| E \ r | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | grouped | grouped | grouped | grouped | grouped |
| 4 | grouped | grouped | grouped | grouped | grouped |
| 8 | grouped | grouped | grouped | grouped | grouped |
| 16 | grouped | grouped | grouped | grouped | grouped |
| 60 | grouped | grouped | grouped | grouped | grouped |
