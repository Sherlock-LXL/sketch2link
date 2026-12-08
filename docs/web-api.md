# Web 运行与接口

Sketch2Link 使用同一个画布和两种模式：`classic` 单电机四杆，`dual_drive` 双电机五杆。默认简易模式，误差较大时可切换复杂模式。原始蓝色轨迹保持坐标、大小、方向，橙色轨迹由每帧实际 FK 的笔尖位置生成。机构超出画布时统一缩小镜头，一圈后恢复。

## 静态网站

GitHub Pages 在 Web Worker 中运行 Pyodide、NumPy 和 SciPy。模型来自仓库内已训练 checkpoint 的 float32 权重转换；SiLU、输出参数约束、候选检索、优化器、运动学和控制生成均实际执行。浏览器计算与 Flask 共用 `sketch2link/service.py`。页面只请求本站静态文件，没有预测后端、在线 AI 接口或外部字体。

首次生成需下载计算环境和当前模式模型。完整部署约 51 MiB；复杂模式不加载四杆候选库。计算不会阻塞画布交互，重新绘制或切换模式会终止未完成任务。页面导出完整 JSON，包含 `cad`；复杂模式附带 `control` 和 `motor_data`。

生成时保留已经通过运动学检查的最佳候选，搜索与回退共用 12 秒预算，
画布可见性由现有镜头处理。初始化限时 45 秒，模型加载连续 20 秒无下载进展
即终止，计算限时 25 秒，整体最多 90 秒；下载进展不会延长计算预算。
超时后下一次生成重新初始化 Worker。模型下载或构造失败可重新加载。
导出的 `performance` 记录各阶段毫秒耗时、`cold_runtime`、`model_cache_hit` 和搜索预算状态。
实测与低 CPU 复现方法见[性能验收](performance-audit.md)。

构建：

```bash
python -m pip install -r requirements-web.txt
python scripts/build_site.py
python -m http.server 8090 --directory .site
```

打开 `http://127.0.0.1:8090/`。构建输出 `.site/` 可部署到任意静态服务器的子目录；无需修改路径。首次构建需要网络，下载的运行库缓存到 `.runtime-cache/`。GitHub Actions 自动测试、构建和部署。

## Flask 服务

```bash
python -m sketch2link.web --port 8000
```

`GET /api/health` 返回模式与就绪状态。`POST /api/predict` 接收：

```json
{
  "mode": "classic",
  "points": [[400,300],[650,420],[520,580],[350,430]],
  "coordinate_system": "screen_y_down",
  "closed": true,
  "ground_length_mm": 100,
  "simulation_frames": 721
}
```

`mode` 缺省为 `classic`，`ground_length_mm` 缺省为 100，帧数为 2–2049。原始点不得预先排序、镜像或改形。

响应包含 `mode`、`prediction`、原始 `input.points_screen`、`geometry`、`simulation`、`cad`、`design_id`。复杂模式另外返回连续 `control` 与双电机 `motor_data`。

| 请求 | 用途 |
|---|---|
| `GET /api/designs/<id>/state?theta=0.5` | Classic 角度状态，rad |
| `GET /api/designs/<id>/state?t=2.5` | DualDrive 物理时间状态，s |
| `GET /api/designs/<id>/export` | 完整 JSON |
| `GET /api/designs/<id>/export?format=csv` | DualDrive 电机时序 CSV |

服务器缓存最多 32 组结果、保留 1 小时。无效请求返回 400；退化轨迹或求解失败返回 422；过期结果返回 404。`LOW_CONFIDENCE` 仍包含物理可行的候选，但界面明确提示质量不足，只在用户选择预览后播放。

毫米尺寸与显示坐标独立。`geometry.local_to_screen_matrix` 用于屏幕位置；`cad.manufacturing` 和初始铰点用于制造交接。播放速度是演示速度，实际控制周期以导出的 `duration_s` 为准。
