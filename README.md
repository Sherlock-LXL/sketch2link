# Sketch2Link

[中文](#中文) · [English](#english) · [在线使用](https://sherlock-lxl.github.io/sketch2link/)

## 中文

把手绘闭合轨迹转换为真实运动的连杆机构。支持单电机四杆 **Classic（简易模式）** 与双电机五杆 **DualDrive（复杂模式）**，共用画布、播放控制和机械参数导出。

默认简易模式；拟合误差较大时可切换复杂模式。蓝色原图始终保持位置、尺寸与方向，橙色描迹来自真实正向运动学。支持平滑镜头缩放、暂停、继续、重播、速度调整及完整 JSON 导出。

![双驱五杆与真实人类手绘轨迹对比](benchmarks/dual_drive/human_trajectory_comparisons.png)

### 本地运行

Python 3.9–3.11，推荐 3.11：

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements-web.txt
python -m sketch2link.web --port 8000
```

打开 `http://127.0.0.1:8000/`。已训练模型与候选库已包含在仓库，安装依赖后可离线推理。

GitHub Pages 静态版在浏览器后台运行同一 Python 物理算法。已训练 MLP 转换为 NumPy 权重，数值优化使用 SciPy；没有推理服务器。首次生成加载本站计算环境，后续生成复用已加载模型。构建与接口见 [Web 文档](docs/web-api.md)。

### 模型与物理

- Classic：128→256→256→128→5 MLP，训练集候选检索和真实四杆最小二乘优化。保留已验证模型、参数域和运动学。
- DualDrive：128→256→256→128→8 MLP 预测几何初值，解析 IK、几何优化、Fourier 或周期样条双电机控制，再用密集 FK 检查可达性、分支连续性、奇异裕量和描迹误差。
- 动画每帧评估同一个运动学状态，笔尖与描迹一致；显示速度与实机控制周期分别处理。

复杂模式支持单笔二维闭合路径，尚不支持多笔抬笔。`SUCCESS` 表示数值运动学和拟合验收，不代表完成碰撞、力矩、强度或制造验证。ML 的主要贡献是几何初始化和减少搜索计算，最终精度不能全部归功于网络。

### 训练与评测

Classic 已完成 50,000 条有效数据、100 轮训练；DualDrive 已完成 100,000 条有效数据、100 轮 CPU 训练。仓库保留 checkpoint、训练历史、数据生成统计和最终评测，不提交可重建的大型训练数据。

```bash
# Classic：生成、训练、建立匹配候选库、评测
python -m sketch2link.data --count 50000 --output data/fourbar_50000.npz
python -m sketch2link.train --data data/fourbar_50000.npz --epochs 100
python -c "from sketch2link.inference import build_bank; build_bank('data/fourbar_50000.npz', 'checkpoints/train_bank.npz')"
python -m sketch2link.evaluate --refinement-count 256

# DualDrive：生成、训练、配对消融与真实手绘评测
python -m sketch2link.dual_drive.data --count 100000 --output data/dual_drive/train_100000.npz
python -m sketch2link.dual_drive.train --data data/dual_drive/train_100000.npz --epochs 100
python -m sketch2link.dual_drive.evaluate --count 128
```

开始完整生成前可用 `--count 1000` 跑小样本。训练默认种子分别为 20261123 / 20261124；跨平台 BLAS 浮点差异可能影响末位数值。重新训练 Classic 后必须重建同源候选库。原模型若要保留，可为训练设置新的 `--output`。

真实人类测试笔画来自 Google [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)，CC BY 4.0；原始记录、来源和与训练集的排除距离见 `examples/hand_drawn_test.json`。它们不是合成手绘。

```bash
python -m pytest
node --test web/*.test.js

# 浏览器验收：安装后先启动对应网站
python -m pip install -r requirements-web-test.txt
python -m playwright install chromium  # 本机有 Chrome 时可直接使用
python -m web.e2e --url http://127.0.0.1:8000 --output results/browser/classic
python -m web.e2e_dual --url http://127.0.0.1:8000 --output results/browser/dual
python -m web.e2e_static --url http://127.0.0.1:8090/
```

### 机械组交接

[Classic 规范](docs/classic.md) · [DualDrive 规范](docs/dual-drive.md) · [JSON Schema](docs/dual_drive.prediction.schema.json)

`examples/mechanical/` 提供一组完整四杆交接和一组五杆 JSON/CAD/电机 CSV。复杂模式的导出包含四根活动杆与机架毫米长度、初始装配、旋转方向、连续控制及角度/速度/加速度序列。

```bash
python -m sketch2link.predict examples/target_trajectory.json --output results/classic.json
python -m sketch2link.export_cad results/classic.json --output results/classic_cad
python -m sketch2link.dual_drive.predict examples/dual_drive_target.json \
  --output results/dual.json --cad-dir results/dual_cad
```

### 项目结构

| 路径 | 内容 |
|---|---|
| `web/` | 共用 UI、JS 运动学、镜头、浏览器计算入口与验收测试 |
| `sketch2link/` | 标准化、四杆、数据生成、训练、推理与服务 |
| `sketch2link/dual_drive/` | 五杆运动学、几何设计、控制、训练与评测 |
| `checkpoints/` | 两个已训练模型、Classic 候选库与来源记录 |
| `benchmarks/` | 最终真实实验指标、对比图与验证结果 |
| `examples/` | 输入轨迹、真实人类笔画与机械交接实例 |
| `docs/` | 当前接口规范与验证说明 |
| `scripts/build_site.py` | 自托管静态版构建 |

推送 `main` 后 GitHub Actions 运行测试、构建静态站点并部署 Pages。训练数据、构建缓存和重复生成的结果由 `.gitignore` 排除。

## English

Convert a closed hand-drawn trajectory into a linkage with real motion. Classic (simple mode) uses a single-motor four-bar; DualDrive (complex mode) uses a two-motor five-bar. Both share the canvas, playback controls and mechanical exports.

Simple mode is the default; switch manually to complex mode when the fit is poor. The blue drawing retains its position, size and direction; the orange trace comes from actual forward kinematics. Controls include smooth zoom, pause/resume, replay, speed and full JSON export.

![DualDrive and real human trajectories](benchmarks/dual_drive/human_trajectory_comparisons.png)

### Run

Python 3.9–3.11; 3.11 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements-web.txt
python -m sketch2link.web --port 8000
```

Open `http://127.0.0.1:8000/`. Trained models and the candidate bank are included; local inference works offline after dependencies are installed.

The GitHub Pages edition runs the same Python physics in a browser worker: trained MLP weights are converted to NumPy and SciPy performs optimization. It loads the site's computation runtime on first generation and reuses models afterward. See [Web API and build](docs/web-api.md).

### Models and physics

- Classic: `128→256→256→128→5` MLP, training-candidate retrieval and actual four-bar least-squares refinement; validated model, parameter domain and kinematics are retained.
- DualDrive: `128→256→256→128→8` MLP geometry initialization, analytical IK, geometry optimization, Fourier or periodic-spline motor control, then dense FK checks for reachability, branch continuity, singularity margin and trajectory error.
- Every animation frame uses one kinematic state for both pen and trace. Display speed is independent of the physical control period.

Complex mode supports one closed planar stroke, without pen lifts. `SUCCESS` certifies numerical kinematics and fit; collision, torque, strength and manufacturing require separate validation. ML supplies geometry initialization and reduces search; final accuracy also depends on physics optimization.

### Training and evaluation

Classic used 50,000 valid samples and 100 epochs; DualDrive used 100,000 valid samples and 100 CPU epochs. Checkpoints, histories, generation statistics and final evaluations are retained; rebuildable large training datasets are excluded.

```bash
# Classic: data, training, candidate bank, evaluation
python -m sketch2link.data --count 50000 --output data/fourbar_50000.npz
python -m sketch2link.train --data data/fourbar_50000.npz --epochs 100
python -c "from sketch2link.inference import build_bank; build_bank('data/fourbar_50000.npz', 'checkpoints/train_bank.npz')"
python -m sketch2link.evaluate --refinement-count 256

# DualDrive: data, training, paired ablation and human-stroke evaluation
python -m sketch2link.dual_drive.data --count 100000 --output data/dual_drive/train_100000.npz
python -m sketch2link.dual_drive.train --data data/dual_drive/train_100000.npz --epochs 100
python -m sketch2link.dual_drive.evaluate --count 128
```

Start with `--count 1000` for a small data run. Default seeds are 20261123 / 20261124; cross-platform BLAS can affect final digits. Rebuild Classic's candidate bank after retraining. Set a new training `--output` to retain the original checkpoint.

Human test strokes come from Google [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0. Raw records, sources and separation from training data are in `examples/hand_drawn_test.json`.

```bash
python -m pytest
node --test web/*.test.js
python -m pip install -r requirements-web-test.txt
python -m playwright install chromium
python -m web.e2e --url http://127.0.0.1:8000 --output results/browser/classic
python -m web.e2e_dual --url http://127.0.0.1:8000 --output results/browser/dual
python -m web.e2e_static --url http://127.0.0.1:8090/
```

Start the relevant site before browser tests; an installed Chrome can be used directly.

### Mechanical handoff

[Classic](docs/classic.md) · [DualDrive](docs/dual-drive.md) · [JSON Schema](docs/dual_drive.prediction.schema.json) · [Validation](docs/validation.md)

`examples/mechanical/` contains complete four-bar and five-bar JSON/CAD/motor CSV handoffs. Complex exports include millimetre link/base lengths, initial assembly, rotation directions, continuous control, and angle/velocity/acceleration sequences.

```bash
python -m sketch2link.predict examples/target_trajectory.json --output results/classic.json
python -m sketch2link.export_cad results/classic.json --output results/classic_cad
python -m sketch2link.dual_drive.predict examples/dual_drive_target.json \
  --output results/dual.json --cad-dir results/dual_cad
```

### Structure

| Path | Contents |
|---|---|
| `web/` | Shared UI, JS kinematics, camera, browser compute entry and tests |
| `sketch2link/` | Normalization, four-bar physics, data, training, inference and service |
| `sketch2link/dual_drive/` | Five-bar kinematics, geometry, control, training and evaluation |
| `checkpoints/` | Two trained models, Classic candidate bank and provenance |
| `benchmarks/` | Experiment metrics, comparisons and validation |
| `examples/` | Inputs, real human strokes and mechanical examples |
| `docs/` | Current interfaces and validation |
| `scripts/build_site.py` | Self-hosted static build |

Pushes to `main` run GitHub Actions tests, build the static site and deploy Pages. `.gitignore` excludes training data, caches and repeated generated results.
