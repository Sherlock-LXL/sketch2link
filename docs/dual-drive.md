# DualDrive 五杆机构参数与接口规范

版本 2.0，2026-11-23。本文定义双驱五杆的几何、控制、画布恢复和机械交接接口。四杆约定见 [Classic 规范](classic.md)，运行方式见 [Web 接口](web-api.md)。

## 1. 模式和兼容性

产品仅有 `classic`（简易模式，单电机四杆）和 `dual_drive`（复杂模式，双电机五杆）。页面默认简易模式；简易模式超出既有拟合误差阈值时，画布左下角提示切换复杂模式，手动模式切换始终保留。`POST /api/predict` 未提供 `mode` 时仍走 Classic，以兼容已有调用方。Classic 五参数 `[a,b,c,u,v]`、机架 `d=1`、正向运动学和 checkpoint 不变；响应仅补充模式字段。

DualDrive 的 `api_version`、预测 `schema_version` 为 `2.0`，`mechanism_type="five_bar_parallel"`。前端依据 `geometry.mode` 选择正向运动学；机械组依据顶层和 CAD 的 `mode` 选择拓扑。禁止将 DualDrive 参数解释为 Classic 的五参数。

## 2. 连接拓扑和坐标

闭环为 `A—B—P—C—D—A`，机架 AD 固定，四根活动杆为 AB、BP、DC、CP。A、D 是独立电机轴，B、C 是肘铰，P 是两根远端杆的公共铰点，同时安装画笔。P 没有 Classic 的 `u,v` 偏置支架。

局部平面笛卡尔坐标：A=(0,0)，D=(1,0)，+x 沿 A→D，+y 向上。归一化机架 AD=1，角度 rad，物理时间 s。左角 θ₁ 是 A→B 相对 +x 的角度；右角 θ₂ 是 D→C 相对同一个 +x 的角度。两者正方向均为从 +x 向 +y 的逆时针，不以右侧向左方向作为零位。

## 3. 杆长及毫米尺寸

`mechanism.parameters`：

| 字段 | 杆件 | 单位 |
|---|---|---|
| `left_proximal` | AB | AD |
| `left_distal` | BP | AD |
| `right_proximal` | DC | AD |
| `right_distal` | CP | AD |

四个值必须为正有限数，可以彼此不相等。`manufacturing.ground_length_mm` 默认为 100 mm，可以显式传入正值。`links_mm` 给出 AB、BP、DC、CP、AD；活动杆毫米中心距=对应归一化长度×AD 毫米长度。

模型内部八维几何为 `[AB,BP,DC,CP,base_span,base_x,base_y,base_angle]`，前七维以目标 RMS 半径为单位，角度 rad。当前优化范围分别为 `[.35,.35,.35,.35,.6,-1.5,-5.5,-.8]` 到 `[4.5,4.5,4.5,4.5,4,1.5,-.3,.8]`。四个 Web 杆长为内部杆长除以 `base_span`；不要直接把网络输出当成局部杆长。

这些范围只约束当前求解器，不是所有五杆机构的制造范围。系统的“机构有效”指经密集运动学检查的候选；碰撞、层间布置、关节直径、电机扭矩、惯量、杆件强度、机械限位、公差和安全速度需机械组进一步验证。尤其自交描迹不等于连杆碰撞已排除。

## 4. 正向和逆向运动学

记 l₁=AB，l₂=BP，r₁=DC，r₂=CP：

```text
B = l₁ [cos θ₁, sin θ₁]
C = [1,0] + r₁ [cos θ₂, sin θ₂]
v = C-B, ρ=|v|, e=v/ρ, n=[-e_y,e_x]
x = (l₂²-r₂²+ρ²)/(2ρ)
h² = l₂²-x²
P = B + x e + assembly_branch √h² n
```

ρ 接近零或 h²<0 时正向闭合失败。Web JavaScript 和 Python 都解同一个圆交点方程，不插值铰点。

对目标 P，左侧原点 A、右侧原点 D，令 q=P−O、ρ=|q|，侧边近端长度 L、远端长度 R：

```text
θ = atan2(q_y,q_x) + elbow_sign arccos((L²+ρ²-R²)/(2Lρ))
```

可达条件是 `|L−R|≤ρ≤L+R` 且 ρ 非零。Web 固定肘分支 `[+1,−1]`，即左侧采用加 arccos，右侧减 arccos。对整条轨迹展开角度（unwrap），保持同一肘分支。`assembly_branch` 为 `sign(cross(C−B,P−B))`，整个周期必须不变。不得在某帧选“看起来更近”的另一个解来跳过奇异点。

Python：

```python
from sketch2link.dual_drive.kinematics import forward, inverse, validate_path, workspace
ik = inverse(lengths, target_local, elbow_branches=(1, -1))
validity = validate_path(lengths, target_local)
state = forward(lengths, ik["angles"], validity["assembly_branch"])
# state: A,B,P,C,D，以及 feasible；每个坐标数组为 Nx2
```

## 5. 原图恢复与画布单位

蓝色原始点 `input.points_screen` 全程保留。标准化和内部几何搜索使用独立副本，不能修改原始点。模型输入为 64×2 等弧长标准化轨迹；控制路径另外使用原始折线，避免遗漏窄尖角。

`prediction.placement` 给出局部→原始笛卡尔转换：

```text
X_cartesian = origin_input + input_units_per_ground R(angle_rad) X_local
X_screen = [X_cartesian.x, -X_cartesian.y]
```

`geometry.local_to_screen_matrix=[a,b,c,d,e,f]` 对应 SVG：

```text
x_screen=a*x_local+c*y_local+e
y_screen=b*x_local+d*y_local+f
```

同一个相似变换应用于 A、B、P、C、D 和实际轨迹。系统没有对笔尖逐点形变。动画镜头通过统一 SVG viewBox 缩小以容纳全周期运动包络，一圈结束再平滑恢复初始视图；这不改变原始坐标。

令 s=`input_units_per_ground`，实际每个画布单位对应 AD_mm/s 毫米。任意原图屏幕点先转换到上述局部坐标，再乘 AD_mm 即为 CAD 平面坐标。固定 AD_mm 只确定输出机构物理比例；画布“100 单位”并不自动等于 100 mm。

## 6. 连续控制和紧凑表示

第一层：原始折线经周期 C² 五次路径插值。检测到的大尖角作为精确结点，结点速度和加速度取零，允许在尖角减速；通过真实解析 IK 获得双角轨迹。

第二层：尝试 Fourier 阶数 8、16、32、64、128、256。每次都用重建角度重新运行 FK，测量误差和闭合有效率；不得只看角度 MSE。相对连续参考路径要求 RMS<0.0008、最大误差<0.0025（目标 RMS 单位），否则用周期电机三次样条。`compact_experiments` 保留每个已尝试阶数的实测结果，`path_details.sharp_corners` 给出尖角数量。周期样条不是强制低阶平滑近似。

Fourier，u=t/T：

```text
θ_j(u)=offset_j+2π winding_j u
        + Σ_k [cos_jk cos(2πku)+sin_jk sin(2πku)]
```

`cos`、`sin` 为 2×order，`offset`、`winding` 长度 2。`winding` 允许整数圈数，所以 θ(T)−θ(0)=2πn；不能要求角度的数值首尾完全相等。角速度和角加速度分别由对 u 的导数除以 T 和 T² 获得。

周期样条：`knots` 为递增 u 结点，`coefficients[motor][interval]` 为降幂 `[c3,c2,c1,c0]`，以 `x=u−knots[interval]` 求值。系数已包含该周期内的绕转趋势；超出 [0,1) 时先按周期取余，再加 `floor(u)*2π*winding`。样条、速度、加速度在周期接缝连续。

真实物理周期 T 至少 8 s，并自动增大，使密集检查的 |ω|≤1.5 rad/s、|α|≤3 rad/s²。当前为几何路径参数化后的统一时间伸缩，没有电机力矩模型。`motor_data` 包含含末点的 721 个等时间采样：`time_s`、双列 `theta_rad`、`omega_rad_s`、`alpha_rad_s2`。机械控制器宜直接求值连续 `control`；用 CSV 时不要跨绕转把角度强行折回 ±π。

页面用默认约 8 s 的演示周期，并允许 0.5×–3×播放速度。播放速度只调整屏幕展示，不替换导出 T，也不等价于实机安全速度。动画相位字段 `data-theta` 是 0–2π 的展示进度；DualDrive 状态接口使用物理时间 `t`。

## 7. 验证、工作空间和误差

训练教师及优化器检查可达距离、串联传动角裕量、并联 Jacobian 裕量、固定分支和运动能量。最终控制用 4097 个周期点及全部路径结点复核，再从 FK 得到实际轮廓。这里是数值密集检查，不是对两个采样时刻之间的形式化证明。

`min_serial_margin` 是两侧近端和远端杆夹角正弦绝对值的较小值；`min_parallel_margin` 是两根远端杆单位方向叉积绝对值。最终阈值为 0.10；教师候选采用更严格的 0.18 裕量。邻接检查点角度变化超过 0.45 rad 会拒绝，正向回算误差要求≤1e−8 个 AD。

`workspace()` 返回逐位置可达掩码和非奇异掩码，后者并不证明整个连通区域都能在固定分支内任意运动。实际路径要单独验证。`benchmarks/dual_drive/workspace.png` 显示真实候选的工作空间和初始装配。

轨迹质量采用实际位置上的双向点到闭合折线距离：

```text
RMS = sqrt((mean(distance(actual,target)²)+mean(distance(target,actual)²))/2)
max = max(双向全部局部距离)
```

距离除以目标标准化 RMS 半径，不再拟合旋转、缩放或平移。`SUCCESS` 要求 RMS≤0.01 且 max≤0.03，否则 `LOW_CONFIDENCE`；有效性另外报告。百分比是目标 RMS 半径的百分比，不是面积重合率或统计概率。Classic 原有有序采样指标在产品内保留；V2 消融报告对所有方案重新计算同一个轮廓指标。

## 8. HTTP 接口

```json
{
  "mode": "dual_drive",
  "points": [[500,300],[650,420],[520,580],[350,430]],
  "coordinate_system": "screen_y_down",
  "closed": true,
  "ground_length_mm": 100,
  "simulation_frames": 721
}
```

`POST /api/predict` 返回 `prediction`、`geometry`、`simulation`、`control`、`motor_data`、`cad` 和缓存 `design_id`。`simulation.frames` 的每一帧有物理时间、相位、双角、局部和屏幕铰点。前端自行评估连续控制并解真实 FK，服务帧可用于独立核对。

`GET /api/designs/<id>/state?t=2.5`：物理秒查询 DualDrive 真正状态。Classic 仍用 `?theta=<rad>`。`GET /api/designs/<id>/export`：完整 JSON；DualDrive 的 `?format=csv` 返回双电机时序。结果保留 1 小时，最多缓存 32 组；过期返回 404。

`docs/dual_drive.prediction.schema.json` 定义成功预测基本结构；完整响应、CAD 与 CSV 分别见 `examples/mechanical/dual-prediction.json`、`dual-cad.json`、`dual-motors.csv`。静态网站在浏览器内运行同一服务，使用本地文件下载；HTTP 状态与缓存接口只属于服务器版本。

## 9. 初始装配、CAD 和电机对接

1. 读取 `cad.manufacturing.links_mm`，按中心距建立 AD 和四根活动杆。
2. 固定 A、D，根据 `cad.joints_at_t0_mm` 放置 B、P、C。不要只从杆长猜测初始装配分支。
3. 用 revolute joints 连接 AB、BP、PC、CD，P 处两远端杆共轴并装笔；A、D 分别设置独立转动驱动。
4. 电机零位相对机构 +x，使用 `cad.motor_data.theta_rad[0]` 或连续 `control` 在 u=0 的值；实机编码器零位偏移由机械安装标定。
5. 正方向均 CCW；若驱动器或减速箱正方向相反，在驱动层统一设置符号和减速比，不更改几何模型。
6. 回放双电机同步角度，检查杆件闭合、分支、碰撞和实际描迹。关节应有足够分层空间，画笔公共轴不能把两根远端杆刚性锁死。
7. 根据实机力矩、载荷和机械限位重新确定 T；保持同一控制相位和双电机同步。后续的实机验收应单独记录。

```python
import json
import numpy as np
from sketch2link.dual_drive.control import evaluate_control
from sketch2link.dual_drive.kinematics import forward

cad = json.load(open("examples/mechanical/dual-cad.json"))
control = cad["control"]
t = np.linspace(0, control["duration_s"], 1001)
theta = evaluate_control(control, t/control["duration_s"])
omega = evaluate_control(control, t/control["duration_s"], 1)/control["duration_s"]
alpha = evaluate_control(control, t/control["duration_s"], 2)/control["duration_s"]**2
names = ["left_proximal","left_distal","right_proximal","right_distal"]
lengths = [cad["parameters_normalized"][key] for key in names]
pose = forward(lengths, theta, cad["assembly_branch"])
pen_mm = pose["P"]*cad["manufacturing"]["ground_length_mm"]
```

## 10. 异常状态与责任边界

| 状态 | 含义和动作 |
|---|---|
| `INVALID_INPUT` | 非有限坐标、点数不足、直线或退化轨迹；保留原图并重画 |
| `UNREACHABLE` | 目标超出至少一个二杆臂的环形区域；重新求几何 |
| `SERIAL_SINGULARITY` | 某侧近端与远端杆接近共线；拒绝当前候选 |
| `PARALLEL_SINGULARITY` | 两远端杆接近共线；拒绝当前候选 |
| `BRANCH_FLIP` | 整个运动不能维持同一圆交点分支；拒绝 |
| `ANGLE_DISCONTINUITY` | 采样间角度跳变过大；加密或重新设计 |
| `FK_MISMATCH` | IK 后正向回算不一致；拒绝 |
| `INVALID_CONTROL_RECONSTRUCTION` | 紧凑控制重建后运动无效；拒绝并重试几何 |
| `NO_FEASIBLE_GEOMETRY` / `SIMULATION_FAILURE` | 候选和回退仍失败；不播放无效机构 |
| `LOW_CONFIDENCE` | 实际轨迹误差超过阈值；只允许明确标记的候选预览 |

ML 预测八维几何初值，解析 IK 提供准确物理关系，优化器和控制重建负责最终验证。最终精度不能全部归功于网络；真实对比见 [验证记录](validation.md)。当前完成运动学、软件控制和 CAD 参数交付，尚未制造或实机验证。
