# Classic 四杆机构参数与接口规范

版本：1.0；实验日期：2026-11-23。本文面向机械结构、CAD 装配和可视化团队。使用本文及交付的 JSON / CSV 即可建立机构，无需阅读训练源码。

**交接入口：** `examples/mechanical/classic-prediction.json` 是完整模型输出；`examples/mechanical/classic-cad.json` 是毫米尺寸与初始铰点坐标。只将 `status=SUCCESS` 的结果作为通过轨迹拟合验收的设计候选。

## 1. 拓扑、坐标系与自由度

机构闭环为 **A—B—C—D—A**。AD 是机架，AB 是主动曲柄，BC 是连杆，CD 是从动杆；A、B、C、D 均为转动副。A、D 固定于机架，画笔点 P 刚性附着于 BC 或 BC 的刚性延伸板上，P 不是额外铰接点。

平面机构自由度为 `3×(4−1)−2×4=1`。唯一驱动输入是 AB 相对局部 +x 轴的角度 θ。θ 增大为逆时针；V1 驱动方向固定为 CCW，θ 从 0 到 2π。角速度与弧长采样不是同一回事：模型输入按弧长采样，电机匀速转动通常不产生匀速画笔。

局部机械坐标采用右手平面 XY：x 向右，y 向上，z 指向观察者；所有角度均为弧度，正角逆时针。归一化局部坐标：

- A = (0, 0)，机架与主动杆的固定铰点。
- D = (1, 0)，机架与从动杆的固定铰点。
- B = a(cosθ, sinθ)，主动杆与连杆的活动铰点。
- C 同时满足 `|C−B|=b`、`|C−D|=c`，是连杆与从动杆的活动铰点。

示意图：

```text
             C ●
              / \
      连杆 BC /   \ 从动杆 CD
            /     \
         B ●       \
          /         \
    AB   /           \
       A ●============● D
             固定机架 AD

P 与 BC 刚性连接；实际 P 可位于 BC 外侧或延长线上。
```

图只是拓扑示意，实际坐标以 JSON 为准。轨迹对比见 `benchmarks/classic/trajectory_comparisons.png`；网页可播放完整机构运动。

## 2. 五个输出参数

输出顺序严格为 **[a, b, c, u, v]**。JSON 使用参数名，避免顺序误解。所有值均为相对于机架铰点间距 AD 的无量纲比值。

| 参数 | 几何意义 | V1 单参数范围 | 换算为 mm |
|---|---|---:|---|
| a | AB 两个铰点的中心距 | 0.12 ≤ a ≤ 0.65 | a × L |
| b | BC 两个铰点的中心距 | 0.20 ≤ b ≤ 2.34 | b × L |
| c | CD 两个铰点的中心距 | 0.20 ≤ c ≤ 2.34 | c × L |
| u | P 相对 B 沿 B→C 单位方向的有符号距离 | −0.50 ≤ u ≤ 2.80 | u × L |
| v | P 相对 B 沿 B→C 左侧法向的有符号距离 | −1.40 ≤ v ≤ 1.40 | v × L |
| d | AD 机架中心距，固定值，模型不预测 | d = 1 | L |

**单参数范围不能代替联合机构验证。** 实际训练及模型输出使用以下保守联合域：

```text
1 + a + 0.08 ≤ b + c ≤ 3.8
|b − c| ≤ 1 − a − 0.08
```

其中 0.08 是以 AD 为单位的闭合余量。范围包含端点，但随机训练采样通常落在内部。一般仿真验证器也可检查此保守域以外的四杆机构；V1 模型只保证训练域中的预测。

长度是**铰点中心距**，不是杆件外轮廓长度、孔径、板厚或轴长。u、v 是笔尖安装点的坐标，可为负，也可超出 BC 的中心线段。机械组可用连杆延长板、三角安装板或刚性支架实现 P，不能把 u 错当成 BP 长度；正确的 BP 长度为 `sqrt(u²+v²)×L`。

## 3. 画笔点局部坐标

定义

```text
e = (C − B) / b
n = (−e_y, e_x)             # e 逆时针旋转 90°
P = B + u e + v n
```

u>0 表示从 B 沿 C 的方向前进，u<0 表示反向延伸；v>0 表示 B→C 方向的左侧，v<0 表示右侧。局部 e、n 随 BC 一起转动。因此应把 P 与 BC 做刚性连接，不能将 u、v 作为世界坐标位移。

机械组建立 BC 局部坐标系时，将原点放在 B，局部 x 轴指向 C，局部 y 轴为左法向，直接把 P 固定在 `(uL, vL)`。

## 4. 正向运动学与装配分支

给定 θ 后，计算：

```text
B = (a cosθ, a sinθ)
r_vec = D − B
r = |r_vec|
q = r_vec / r
q_perp = (−q_y, q_x)
x = (b² − c² + r²) / (2r)
h = sqrt(b² − x²)
C = B + x q + s h q_perp
```

分支 `s=assembly_branch` 取 +1 或 −1，对应：

```text
s = sign(cross(D−B, C−B))
```

**分支是相对 B→D 的左右侧，不是 C 的世界 y 坐标正负。** 在不同 θ 下，C 可以穿过世界 x 轴而分支不变。V1 数据、MLP、候选检索均训练和使用 +1 分支；仿真器支持 −1，并已通过测试。JSON Schema 为后续版本预留两个分支值，当前模型不预测分支。

不得在每个动画帧选“离目标更近”的交点，也不得在运动过程中随机切换圆交点。CAD 初始装配时应选择与 `cad_handoff.json` 的 θ=0 铰点坐标一致的 C；随后驱动 AB，保持同一连续装配状态。

如果 `b²−x²<0`，机构在该角度不能闭合；若 h 接近 0，则接近切点与奇异位置。程序绝不把 `sqrt(abs(...))` 当作可装配性处理：正向函数的安全截断只用于返回数值，`feasible` 标记和独立验证决定是否有效。

## 5. 有效性判定及实际设计边界

全转时 B、D 间距的精确范围为 `[|1−a|, 1+a]`。保持非切点圆交点要求：

```text
b+c > 1+a
|b−c| < |1−a|
```

这两个严格不等式与实际全周仿真联合使用。**不会仅根据 Grashof 判有效。** 已测试一个满足 Grashof、但指定 AB 不能全转的反例。

正常推理进行 721 个角度检查，含 θ=0 和 θ=2π；连续性检查与精确全周闭合区间共同保障运动分支。检查内容：

| 检查项 | 阈值或约定 |
|---|---|
| 全周闭合余量 | `min(b+c−(1+a), |1−a|−|b−c|)>1e−6` |
| 最小圆交点高度 | h ≥ 0.03 |
| 最小传动角正弦绝对值 | ≥ 0.04 |
| 杆长闭合残差 | ≤ 1e−8，单位 AD |
| 分支符号 | 全周固定为 s |
| C 的相邻角度位移 | ≤ `40×Δθ`，并检查周期端点 |
| θ=0 与 2π 的 C、P 距离 | ≤ 1e−9 |
| 画笔轨迹 | 有二维范围，不是点或近直线 |

`validation.valid=true` 表示上述**平面运动学有效**。机械组仍需检查杆件干涉、不同层间间隙、轴承与孔配合、笔尖支架刚度、驱动转矩、板厚和强度。当前系统没有三维碰撞、力学或公差模型，不能把运动学状态解释为已完成制造认证。

## 6. 实际尺寸、整体位置和角度

设实际 AD 的中心距为 L mm。所有归一化机械点 `X_local` 在 CAD 局部坐标中的位置是 `L X_local`，杆长和 u、v 均乘同一个 L。改变 L 不改变归一化形状，会等比例改变轨迹和机构尺寸。

尺寸选择规则：

- 输入单位为 mm/cm/m 且没有指定 `--ground-mm`：自动根据轨迹的原始尺度选择 L，每输入单位分别为 1、10、1000 mm；`scale_policy=fit_input_units`。
- 显式指定 `--ground-mm L`：采用该 AD 尺寸，`scale_policy=explicit_ground`。若它与拟合草图推导出的长度不同，实体会等比例缩放，不能继续宣称物理尺寸与原始毫米草图完全一致。
- 输入为 px/arbitrary 且没有指定尺寸：默认 L=100 mm，`scale_policy=default_100mm_ground`。像素不自动等于毫米；制作前可指定合理 L。

完整 JSON 的 `placement` 恢复机构在原始草图坐标中的位置，定义：

```text
X_input = origin_input + input_units_per_ground × R(angle_rad) × X_local
R(φ) = [[cosφ, −sinφ], [sinφ, cosφ]]
```

`origin_input` 是 A 在草图坐标中的位置，不是轨迹中心；D 位于 `origin_input + input_units_per_ground × (cosφ,sinφ)`。

若输入是毫米且采用自动尺寸：`input_units_per_ground=L`；在上述位置放置 CAD 即可恢复原始大小与方向。输入为 cm/m 时先统一单位。若用于浏览器画布，画布 y 通常向下，应在显示层做 y 轴翻转；不要改变 u、v 或装配分支去补偿屏幕坐标。

计算 placement 时同时使用输入轨迹的归一化变换、预测轨迹的归一化变换以及拟合旋转。单独使用输入 PCA 角度放置机架是不正确的：机架 AD 通常不与轨迹主轴平行。

`phase_shift_samples` 和 `traversal_reversed_for_comparison` 只表示形状比较的弧长索引对齐，不是 θ 的初相位或电机方向。V1 初始机械姿态仍为 θ0=0、CCW。若要笔尖从用户落笔位置开始，需要后续单独求 θ0，并在此基础上选择驱动方向。

## 7. 用户输入格式与标准化

输入文件必须为有序闭合折线，格式例如：

```json
{
  "schema_version": "1.0",
  "closed": true,
  "unit": "mm",
  "points": [[10.0, 0.0], [0.0, 8.0], [-10.0, 0.0], [0.0, -8.0]]
}
```

这里仅展示数据结构，不表示这个四点菱形已经拟合成功。真实可运行输入见 `examples/target_trajectory.json`。

`points` 至少含 3 个二维点，最多 100,000 个；点必须按轨迹行进顺序排列，闭合由最后一个点到第一个点的线段补全。首尾可以相同，程序会删除重复尾点。`unit` 可为 mm、cm、m、px、arbitrary，默认 arbitrary；`closed` 可省略，传入 false 会被输入 Schema 拒绝。当前 V1 不自动推断或拟合开放轨迹。

处理流程：

1. 删除连续重复点和重复闭合端点；不删除非连续重访点，因为它们可能表示自交。
2. 有限异常点：若非有限点不超过 10%，删除并记录 warning；超过比例或点数不足则拒绝。极端远离主体的点默认拒绝；调用标准化函数时可显式选择 `outliers="drop"`，删除比例仍不得超过 10%。
3. 对闭合折线精确计算按弧长加权的中心与 PCA 协方差，避免原始采样密度或起点影响 PCA。
4. 用 PCA 主轴归一化方向；径向三阶偏斜矩解决可识别的 180° 歧义。
5. 无法可靠判断主轴符号时枚举两个代表方向，标记 `twofold`；PCA 各向异性小于 0.02 时保留自由方向并标记 `continuous`。这些标记表示没有稳定唯一方向。
6. 在方向代表中选择支撑顶点作为弧长采样起点；以有符号面积选择 CCW。面积近零的自交轨迹显式比较两个方向代表。
7. 等弧长取 64 点，不重复闭合首点；再次将采样点均值归零，RMS 半径归一为 1。

空间变换、采样起点、遍历方向三者分开记录。**近圆或对称曲线不保证逐点唯一标准数组；正确的不变量是允许旋转、起点变化和反向遍历后的形状距离。** 训练 MLP 可能受这种表示不稳定影响，因此完整推理还使用不变特征候选和真实仿真优化。

## 8. 归一化元数据与还原公式

`normalization` 字段包含：

| 字段 | 说明 |
|---|---|
| center | 原始单位下的平移中心，已含最终 64 点再中心化补偿 |
| scale | 原始单位下的 RMS 半径，已含最终采样补偿 |
| angle | 世界坐标到标准方向的旋转参考角，rad |
| start_vertex | 清理后折线的起点顶点索引，不是原输入索引 |
| reversed | 相对于清理后输入是否反向 |
| rotation_ambiguity | none / twofold / continuous |
| pca_anisotropy | `(λmax−λmin)/(λmax+λmin)` |
| warnings | 异常点处理、方向歧义等信息 |
| original_point_count | 清理前点数 |

对列向量使用：

```text
X_normalized = R(−angle) (X_original − center) / scale
X_original = center + scale R(angle) X_normalized
```

源码使用行向量，所以对应乘法是 `(X−center) @ R(angle)`。机械组按上面的列向量公式实现即可。`Normalization.normalize()` 与 `restore()` 可对任意原始点做可逆空间变换，测试恢复误差为浮点精度。

等弧长重采样和异常点删除是有信息损失的。`restore(64个标准点)` 恢复的是原空间中的 64 个采样点，不会凭空恢复所有手绘原点。原始折线应单独保留；训练数据已保留 256 点原始仿真轨迹。

## 9. 预测输出 JSON Schema 与实例

权威可机读约束分别位于：

- 输入：`docs/input.schema.json`。
- 输出：`docs/prediction.schema.json`，Draft 2020-12。

Schema 检查字段、类型和单参数范围；联合杆长条件和真实全周仿真必须由验证器检查。当前所有导出的成功、低置信度和无效输入结果均已经过 Schema 验证。

以下摘录来自**真实测试轨迹的模型预测**，完整实例见 `examples/mechanical/classic-prediction.json`：

```json
{
  "schema_version": "1.0",
  "mechanism_type": "four_bar",
  "status": "SUCCESS",
  "input_unit": "mm",
  "mechanism": {
    "ground_length_normalized": 1.0,
    "parameters": {
      "a": 0.1360035978,
      "b": 1.6810233405,
      "c": 1.5423506958,
      "u": 0.8568939407,
      "v": 0.3732756945
    },
    "assembly_branch": 1,
    "drive": {
      "theta0_rad": 0.0,
      "direction": "CCW",
      "full_revolution": true
    },
    "manufacturing": {
      "ground_length_mm": 80.48941272,
      "links_mm": {
        "AB": 10.94684971,
        "BC": 135.30458144,
        "CD": 124.14290171,
        "AD": 80.48941272
      },
      "pen_offset_mm": {
        "u": 68.97089005,
        "v": 30.04474143
      },
      "scale_policy": "fit_input_units"
    }
  },
  "placement": {
    "origin_input": [157.55639561, 100.73413834],
    "angle_rad": 0.5559241558,
    "input_units_per_ground": 80.48941272,
    "phase_shift_samples": -0.08219412,
    "traversal_reversed_for_comparison": false
  },
  "fit": {
    "trajectory_rmse": 0.000037328816,
    "acceptance_threshold": 0.05,
    "score_is_probability": false
  }
}
```

该摘录省略了 message、normalization、validation、64 点轨迹数组、优化详情等必需字段，不应直接拿摘录做 Schema 验证；使用完整实例验证。

结果字段说明：

- `mechanism`：连续几何参数、固定分支、驱动约定、毫米尺寸、独立验证结果。
- `fit.normalized_target`：64×2 目标轨迹。
- `fit.normalized_simulation_aligned`：64×2 仿真轨迹，已做形状比较对齐。
- `fit.baseline_rmse`：单次 MLP 预测的轨迹误差。
- `fit.selected_source`：mlp / training_candidate / mlp_optimized / training_candidate_optimized。
- `fit.optimization_attempts`：每个候选的初始误差、优化后误差、SciPy nfev 计数和求解器收敛状态。nfev 不含有限差分雅可比的额外函数调用，`residual_calls` 记录实际调用数。预算中断时 `nfev` / `solver_status` 为 null，`termination_reason` 说明原因；已校验的有效候选仍可返回。最终状态依据实际仿真误差。
- `elapsed_ms`：本次预测总耗时，含标准化、仿真、排序和后处理，不含模型首次加载。

## 10. 状态与失败处理

| 顶层 status | 使用方式 |
|---|---|
| SUCCESS | 运动学有效且拟合误差不超过指定阈值，可交机械组进一步 CAD 检查 |
| LOW_CONFIDENCE | 存在可仿真的候选，但误差超阈值；可展示候选，不作为通过设计 |
| INVALID_INPUT | 点数、异常值、退化曲线等问题；mechanism/fit/placement 为 null |
| SIMULATION_FAILURE | 没有可用的物理有效候选；mechanism/fit/placement 为 null |

`validation.code` 的独立失败含义：

| code | 含义 |
|---|---|
| VALID | 通过全周、杆长、分支、非退化检查 |
| INVALID_PARAMETERS | 参数不是五个有限实数 |
| INVALID_BRANCH | 分支不是 ±1 |
| INVALID_LENGTH | a/b/c 存在非正长度 |
| OUT_OF_DOMAIN | 超出 V1 长度、笔偏移或总杆长范围 |
| NO_FULL_ROTATION | 全周闭合区间失败或出现切点 |
| NON_CLOSURE | 实际圆交点仿真存在不能闭合的角度 |
| NEAR_SINGULAR | h 或传动角余量过小 |
| DISCONTINUOUS_BRANCH | 分支符号、相邻姿态位移或周期连续性失败 |
| NUMERICAL_FAILURE | 非有限结果或杆长残差过大 |
| DEGENERATE_TRAJECTORY | 画笔轨迹接近点或直线 |

`fit_score=max(0,1−error/0.2)` 是便于界面展示的误差评分，**不是成功概率**，`score_is_probability=false`。低误差不证明四杆逆解唯一，也不代表制造没有干涉。

## 11. 误差的计算和解释

令目标和仿真轨迹各有 N=64 点。分别平移中心并使 RMS 半径为 1，允许：

- 整体平移、均匀尺度变化；
- SO(2) 旋转，禁止镜像反射；
- 闭合轨迹起点变化，整数循环移位及邻域内连续 Fourier 相位优化；
- 顺/逆遍历，但这不改变机构实际装配分支。

然后计算最小

```text
E = sqrt((1/N) Σ ||Q_target[i] − Q_sim_aligned[i]||²)
```

E 是相对于目标 RMS 半径的无量纲误差。E=0.05 表示点对点 RMS 误差为目标 RMS 半径的 5%；它不是最大偏差、Hausdorff 距离、杆长误差或实际毫米误差。毫米近似 RMS 偏差为 `E × 原目标轨迹的RMS半径(mm)`。非光滑手绘曲线用 Fourier 插值可能有局部过冲，V1 的误差不替代笔尖公差检查。

默认成功阈值为 0.05，另报告 0.02、0.10 的比例。参数指标是五个归一化机构参数与数据真值的 MSE/各参数 MAE，训练损失另按各参数范围缩放。二者不是同一数值。

逆解存在多解：例如 u=v=0 时 P=B，任何可行 b/c 均产生相同的圆；不同 a 的圆经过 RMS 归一化也相同。因此应以仿真轨迹、物理有效性和成功比例验收，不能要求预测恢复唯一“原机构”。

## 12. 本次真实验证结果

数据：50,000 组有效四杆；训练/验证/测试为 37,977 / 5,622 / 6,401。按不变 Fourier 特征分区，集合边界留出 0.01 的轨迹误差下界，避免近似重复形状泄漏；候选库仅含训练集合。MLP 完成 100 轮 CPU 训练。

| 指标 | 单次 MLP，全 6,401 条测试 | 同一随机 256 条的 MLP | 完整流程，同一 256 条 |
|---|---:|---:|---:|
| 平均轨迹 RMS 误差 | 0.088153 | 0.084169 | 0.000713 |
| 中位轨迹误差 | 0.063088 | 0.058472 | 0.000235 |
| 误差 P95 | 0.257168 | 0.279563 | 0.003161 |
| 运动学有效率 | 100% | 100% | 100% |
| E≤0.05 成功比例 | 40.23% | 45.70% | 100% |
| E≤0.02 成功比例 | 13.23% | 16.41% | 99.61% |
| 参数 MSE | 0.080455 | 0.081590 | 0.044183 |

完整流程为单次 MLP + 不变特征检索 32 个训练候选、取最优 3 个 + 五参数/旋转/弧长相位的真实仿真局部最小二乘。每个候选设置 max_nfev=80（不含有限差分雅可比的额外函数调用），没有使用正向代理模型或伪造轨迹。

以上为历史实验协议。2026-12-08 的运行时修复将默认上限调整为 64 次
求解器评估 / 512 次实际残差调用，达到原阈值后不再启动后续候选优化；
历史指标和模型保持原样。当前测量见[性能验收](performance-audit.md)。

单次 MLP 模型中位耗时 0.058 ms，不含仿真；完整流程中位耗时 128.0 ms、P95 243.8 ms，不含首次加载。完整流程的 100% 是 **256 个固定随机测试样本的结果**，不是全部测试集的保证；其 Wilson 95% 成功比例区间约为 [98.52%,100%]，不能外推为所有用户手绘轨迹均成功。

五瓣星 E=0.2137，方形 E=0.1183，三角形 E=0.1283，均返回 LOW_CONFIDENCE；退化直线返回 INVALID_INPUT。这只说明当前范围和搜索预算内未达到阈值，不是对所有四杆机构无法拟合的数学证明。

指标和测试 ID 见 `benchmarks/classic/metrics.json`，失败图见 `benchmarks/classic/out_of_family.png`。逐样本结果可通过评测命令重新生成。

## 13. CAD 实施步骤

1. 检查完整预测的 `status=SUCCESS` 和 `validation.valid=true`；选定毫米机架中心距 L。
2. 打开 `examples/mechanical/classic-cad.json` 或自行运行 CAD 导出命令，读取铰点坐标和铰点中心距。
3. 在 XY 平面创建固定 A=(0,0)、D=(L,0)，将 AD 固定。初始 θ=0，所以 B=(aL,0)。
4. 依据给出的 C 坐标建立 BC、CD；不要自行选择另一个圆交点。用中心距约束 AB、BC、CD。
5. 在 A、B、C、D 建立四个转动副；固定 AD，只对 AB 加一个旋转驱动，其余构件由闭环约束运动。
6. 在 BC 的 B 原点局部坐标中固定 P=(uL,vL)，制作刚性笔尖支架；校验 v 的符号。
7. 驱动 θ 从 0 到 360°，保留初始装配分支；检查全周机构闭合和笔尖轨迹。
8. 根据 placement 旋转、平移整台机构，在目标原始位置显示轨迹；制造默认局部 XY 坐标可以保持 A 在原点。
9. 确定各构件在 z 方向的层级、垫片、孔径和板厚，完成干涉与驱动力检查，再输出零件图。

本次示例 θ=0 的局部 CAD 坐标（mm）：

| 点 | x | y |
|---|---:|---:|
| A | 0.000000 | 0.000000 |
| B | 10.946850 | 0.000000 |
| C | 66.538975 | 123.356578 |
| D | 80.489413 | 0.000000 |
| P | 11.893025 | 75.224829 |

这些值为计算值，不代表已指定加工精度；实际 CAD 建模应优先使用 JSON / CSV 的完整数值。

## 14. 机械组最小运行命令

在项目根目录、安装依赖后：

```bash
python -m sketch2link.predict examples/target_trajectory.json \
  --output results/my_prediction.json

python -m sketch2link.export_cad results/my_prediction.json \
  --output results/my_cad
```

需要固定 AD=100 mm 时追加 `--ground-mm 100`；若原输入是毫米，尺寸会按新的 AD 等比例改变。导出器会拒绝 LOW_CONFIDENCE 和失败结果。已有的交接示例可直接读取，无需重新训练。

## 15. Web 对接

Web 工作台沿用本文的五参数、全转验证、固定 +1 分支、笔尖定义和全部合法范围。运行 `python -m sketch2link.web --port 8000` 后访问 `http://127.0.0.1:8000`；GitHub Pages 版本使用同一物理服务在浏览器内计算。

Web 原始轨迹使用固定 SVG 坐标，x 向右、y 向下；后端保留原点列表，仅用另一个 `(x,−y)` 副本进入 V1。模型恢复出的同一相似变换用于 A/B/C/D/P 和整台机构，橙色实际描迹直接来自每帧真实 P，绝不使用逐点形变。窗口变化仅影响观察镜头。

Web 画布单位与毫米分开：默认 CAD 机架为 100 mm，改变毫米尺寸不改变屏幕上的目标或机构；`geometry.local_to_screen_matrix` 专门用于 Web 显示，`cad` 专门用于毫米装配。`prediction` 子对象仍是本文的 V1 JSON 格式。

运行方式和接口见 [Web 接口](web-api.md)。服务器版本提供 `/api/predict`、`/api/designs/{id}/state?theta=...` 和 `/api/designs/{id}/export`；静态版本直接在浏览器计算并导出同一结果结构。
