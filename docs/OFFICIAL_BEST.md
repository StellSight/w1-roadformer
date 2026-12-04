# 官方最高分版本记录

更新日期：2026-12-04

| 排名（我方历史） | 版本 | 权重 | 提交包 | 官方 mIoU | 说明 |
| --- | --- | --- | --- | ---: | --- |
| **当前最高** | Tanimoto + 四方向旋转 TTA | `outputs/exp_tanimoto_mit/best.pth` | `w1-roadformer-tanimoto-rot4.tar` | **0.8259** | 权重与 0.8135 相同；推理为 0/90/180/270 概率平均，阈值 0.5。Road IoU 0.6943；背景 IoU 0.9574；F1 0.8989。任务 `W1-RoadFormerv10_推理任务`，完成于 2026-12-03 17:02:55。勿覆盖该 tar 与 `docker_tanimoto_rot4_assets/` |
| 低于 Rot4 | Tanimoto + D4 八方向平均 | 同上 | `w1-roadformer-tanimoto-d4.tar` | **0.8251** | 同一权重。两次 4 视图：旋转四方向，再水平镜像后的四方向，概率等权平均，阈值 0.5。Road IoU 0.6930；背景 IoU 0.9573；F1 0.8984。任务 `W1-RoadFormerv11八方向平均_推理任务`，完成于 2026-12-04 08:56:03。比 Rot4 低 0.0008，不替换当前最高包 |
| 第三 | Tanimoto 单模 | 同上 | `w1-roadformer-tanimoto.tar` | **0.8135** | 无 TTA。Road IoU 0.6729；背景 IoU 0.9541；F1 0.8905。任务 `W1-RoadFormerv9_推理任务v2`。勿覆盖 |
| 第四 | RoadGIE / CE+Dice 线 | `outputs/roadgie/best.pth` | `w1-roadformer.tar` | **0.8111** | 长期基线；勿覆盖 |

相对单模，Rot4 的官方 mIoU **+0.0124**，道路 IoU **+0.0214**，背景 IoU **+0.0033**，F1 **+0.0084**。回执图在 `docker_tanimoto_rot4_assets/official_20261203_v10.png`。

D4 相对 Rot4：官方 mIoU **−0.0008**，道路 IoU **−0.0013**，背景 IoU **−0.0001**，F1 **−0.0005**。本地 132 张 mIoU 曾从 0.8635 到 0.8646，这个差没有带到官方测试。回执图在 `docker_tanimoto_d4_assets/official_20261204_v11.png`。
