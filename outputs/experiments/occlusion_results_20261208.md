# 案板遮挡研究成果 · 2026-12-08

这批材料汇总固定和移动机位的案板可见性、定位、出现与离开，以及冻结 YOLO 与 Qwen3-VL 的异步复核。样本来自已知开发素材。计数描述相应实验条件，独立厨房中的定位能力和真实错用事件准确率仍待验证。

| 实验 | 可复核结果 |
|---|---|
| 长视频单路同卡运行 | 固定、移动机位各 60 秒，两种运行模式共 1,200 个决策帧，全部在 200 ms 内完成。相同源帧的 YOLO 可用框 600/600 一致。 |
| 长视频定位抽查 | 14 个有板人工参考中，YOLO 合格定位 0/14，Qwen 源帧定位 8/14。6 个无可见板锚点，两者均无合格框误报。 |
| 源帧时间与异步状态 | 后台 Qwen 共完成 58 次请求，38 个有框答复均在源帧一秒之后抵达。移动机位回放中，2B 直接覆盖当前状态使误报达到 14/39。源帧时效和镜头检查仍留下 1/39。 |
| 固定机位移位 | 受控漏检中的一秒历史产生 3/14 个旧位置框。空台反证将本段降为 0/14，加入仿真遮挡后仍存在误清除。 |

## 实验报告

- [长视频并发与识别复核](occlusion_sustained_20261208/长视频并发与识别复核.md) · [延迟图](occlusion_sustained_20261208/长视频延迟实测.jpg)
- [异步复核与同卡并发](occlusion_async_20261207/案板异步复核与同卡并发.md)
- [在线时延与出画重入](occlusion_online_20261207/案板遮挡在线时延与重入复核.md)
- [关键帧定位与固定多区域对照](occlusion_anchor_20261206/固定与移动遮挡实验报告.md)
- [固定退出和移动配准对照](occlusion_rules_20261206/固定与移动机位遮挡对照.md)
- [真实事件核验与冻结回放](occlusion_events_20261205/阶段1事件回放与后续实验.md)
- [第一阶段素材与基线复核](occlusion_phase1_readonly/阶段1复核报告.md)

## 用已存数据复算

从仓库根目录运行以下命令。第一条用已存逐帧输出和人工框复算长视频锚点定位。第二条用已有标注及实测响应时长模拟串行队列。第三条复算异步安全反例。三个入口使用 Python 标准库。

```console
python outputs/experiments/occlusion_sustained_20261208/score_sustained_anchors.py --labels outputs/experiments/occlusion_sustained_20261208/label_review/sustained_anchor_labels.json
python outputs/experiments/occlusion_sustained_20261208/state/replay_archive_queue.py
python outputs/experiments/occlusion_async_20261207/review/check_async_invariants.py
```

使用真实视频重新推理时需在本地准备源视频和相应的冻结权重，按各实验报告配置 GPU 环境及路径。部分历史分析脚本引用原 Windows 工作目录。原始画面和证据截图由本地项目保存。发布数据为数值记录、近似标注和素材标识。延迟图由数值绘制。开发诊断未替换现役模型，也未用于自动认定错用。
