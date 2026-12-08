# Sketch2Link 性能验收 · 2026-12-08

横向椭圆的主要瓶颈是拟合成功后的可见性重选：扫描 2048 个训练候选，
再启动 6 次优化，占原生生成耗时约 93%。它还把已得到的 0.12% 拟合误差
替换成约 4.02%。现在保留最佳有效拟合，沿用现有镜头缩放显示完整机构。

基准版本：`408a902c391b25cb71b77ffec1a96fe1744c68e5`。
实测环境：Apple M4 Pro、macOS、Chrome 149 / Firefox 142 / WebKit 26。
以下为单次实测，
冷启动包含本地同源资源加载，不能直接代表公网下载耗时。

| 横向椭圆 | 修改前 | 修改后 |
| --- | ---: | ---: |
| 原生生成 | 3819 ms | 109 ms |
| Chrome 冷启动 | 9565 ms | 3487 ms |
| Chrome 热启动 | 6733 ms | 165 ms |
| 约 5.2 倍 Worker 降速，冷启动 | 58080 ms | 19035 ms |
| 约 5.2 倍 Worker 降速，热启动 | 30 秒时仍未返回 | 1005 ms |
| 可见性候选扫描 / 额外优化 | 2048 / 6 | 0 / 0 |
| 拟合 RMSE / 目标 RMS 半径 | 4.02% | 0.12% |

“30 秒时仍未返回”是验收脚本的截止时间；原静态网页本身的总超时是
300 秒，不能将这次测量描述成网页在 30 秒自动终止。

## 分阶段耗时

修改后 Chrome 横向椭圆，单位 ms。模型加载分为文件传输和模型构造。
各阶段不包含所有 Python/JS 调度与 JSON 传输开销，因此不会严格加和成 UI 总耗时。

| 阶段 | 冷启动 | 热启动 |
| --- | ---: | ---: |
| 浏览器计算环境初始化 | 871.2 | 0 |
| NumPy / SciPy 加载 | 884.6 | 0 |
| Python 源码加载与导入 | 1308.4 | 0 |
| 模型文件传输 | 47.2 | 0 |
| 模型构造与候选库索引 | 145.0 | 0 |
| MLP 推理 | 0.5 | 0.4 |
| 候选检索及初值检查 | 51.4 | 37.1 |
| 数值优化 | 107.5 | 85.7 |
| 可见性检查，无重选 | 0.1 | 0.1 |
| 最终运动学校验及帧生成 | 6.7 | 4.7 |
| UI 点击至结果返回 | 3486.6 | 165.2 |

## 实际修复

- 每次搜索共用 12 秒预算，回退不重新计时。有效候选先保存；
  数值优化超时、达到调用上限或失败时，保留已经校验的最佳结果。
- 简易模式检索 32 个近邻，至多优化 MLP 和 3 个训练候选；
  每次最多 64 次求解器评估和 512 次实际残差调用。达到原精度阈值后终止后续搜索。
- 复杂模式保留原有目标函数、28 / 65 次迭代上限；每个种子最多
  600 / 900 次实际目标函数调用，几何回退也使用同一预算。
- 最终校验独立执行。复杂模式仍检查至少 4097 个时间采样点及路径节点，
  原有奇异裕量、分支连续性和拟合阈值均保留。
- Worker 串行处理请求；模型文件下载和构造均成功后才设置缓存标记。
  失败后可重新下载，临时 Python 变量始终清理。
- 静态网页初始化 / 模型加载 / 计算阶段分别限时 45 / 20 / 25 秒；
  整体最多 90 秒，服务端请求仍为 30 秒。超时会终止 Worker，下一次重新初始化。
- 模型权重、归一化、运动学和误差度量未修改；没有新增 UI 配置。

## 验收与复现

每个完整矩阵覆盖简易 / 复杂模式及横向椭圆、纵向椭圆、非对称曲线、
自交曲线、五瓣花、蝴蝶曲线六个预设。简易模式五瓣花、蝴蝶曲线仍为 `LOW_CONFIDENCE`，
只是运动学有效的可预览候选，不能计为通过精度验收；复杂模式六项均达到原阈值。

| 修改后测试 | 有效结果返回 | 达到拟合阈值 | 横向椭圆首次冷启动 |
| --- | ---: | ---: | ---: |
| 原生 Python | 12 / 12 | 10 / 12 | 不含浏览器初始化 |
| Chrome 149，含两次椭圆热启动 | 14 / 14 | 12 / 14 | 3487 ms |
| Chrome，约 5.20 倍 Worker 降速 | 14 / 14 | 12 / 14 | 19035 ms |
| Firefox 142，独立临时配置 | 12 / 12 | 10 / 12 | 15175 ms |
| WebKit 26，桌面视口 | 12 / 12 | 10 / 12 | 3149 ms |
| WebKit 26，移动视口与触控模拟 | 12 / 12 | 10 / 12 | 3080 ms |

Python 回归 60 项、JavaScript 运动学及镜头回归 5 项通过。
真实浏览器运动 / 镜头 / 导出 / 手绘 / 移动布局验收 5 项通过，
无页面异常、外部资源请求或后端 API 请求；轨迹来自实际正运动学。
Firefox 使用 Playwright 独立临时配置，未访问个人 Firefox 数据目录，
未修改权限或系统安全配置。

恢复验收共 5 项通过：简易 / 复杂模型损坏、源码下载 503、
初始化超时、计算阶段超时。失败后均可直接重新生成并返回有效机构。
模型损坏对照中，修改前只下载一次，连续两次失败；修改后重新下载，
第二次返回有效机构。

实际证据支持可见性重选、实际函数调用缺少上限、失败缓存与 Worker
恢复问题；MLP 推理本身不是主要瓶颈。当前阶段数据单独保留冷启动下载
与环境初始化开销，不能把所有首次等待都归因于优化。

完整逐次数据与阶段指标：[results.json](../benchmarks/performance/results.json)、
[cases.csv](../benchmarks/performance/cases.csv)。每次导出 JSON 的 `performance`
也保留本次阶段耗时、冷启动和模型缓存状态。

实际页面截图：[修改前](../benchmarks/performance/images/ellipse-before.png)、
[修改后绘图视图](../benchmarks/performance/images/ellipse-after.png)、
[修改后全机构镜头](../benchmarks/performance/images/ellipse-after-full.png)。
播放阶段自动缩放显示全机构，绘制结束仍按原交互返回绘图视图；
点击已有“查看全机构”按钮可再次展开。

```bash
python -m pytest
node --test web/*.test.js
python scripts/build_site.py
python -m http.server 8090 --directory .site
python -m web.performance_audit --url http://127.0.0.1:8090/ --output results/performance --repeat-ellipse
python -m web.performance_audit --url http://127.0.0.1:8090/ --output results/cpu6 --cpu 6 --repeat-ellipse
python -m web.performance_audit --url http://127.0.0.1:8090/ --output results/mobile --engine webkit --mobile
python -m web.performance_audit --url http://127.0.0.1:8090/ --output results/firefox --engine firefox --firefox-profile results/firefox-profile
```

CPU 模拟仅暂停本脚本启动的 Chromium renderer，并在结束时恢复。
Chrome 的 CDP “6 倍 CPU 降速”对本次 Worker 探针仅产生约 1.02 倍减速；
实际采用进程占空比控制，修改前后探针分别测得 5.27 / 5.20 倍。
这是同一台 Mac 上的跨引擎、移动视口和低 CPU 模拟，不是 Windows、Android 或 iPhone 真机测试。
