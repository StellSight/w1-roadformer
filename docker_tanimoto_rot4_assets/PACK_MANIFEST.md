# Tanimoto 四方向旋转 TTA（当前官方最高分）

- 镜像: `w1-roadformer:tanimoto-rot4`
- 导出: `w1-roadformer-tanimoto-rot4.tar`
- 权重: `outputs/exp_tanimoto_mit/best.pth`，与 0.8135 单模是同一份，未改写
- 推理: 0/90/180/270 概率反变换后平均，阈值 0.5
- 入口: `python -m segmentation.inference --pretrained ./pretrained.pth`
- 不覆盖: `w1-roadformer.tar`、`w1-roadformer-tanimoto.tar`、两份 best 权重
- 本包已是官方最高分，不要再覆盖 `w1-roadformer-tanimoto-rot4.tar`

## 官方成绩（2026-12-03）

- 任务：`W1-RoadFormerv10_推理任务`
- 样本：赛道三-道路测试集
- 模型名：`W1-RoadFormerv10`
- 创建 2026-12-03 17:02:15，完成 2026-12-03 17:02:55，推理成功
- **官方 mIoU = 0.8259**
- F1 = 0.8989
- 类别 0（背景）IoU = 0.9574，分布占比 95.7%
- 类别 1（道路）IoU = 0.6943，分布占比 69.4%
- 相对上一版单模 0.8135：mIoU +0.0124，道路 IoU +0.0214，背景 IoU +0.0033，F1 +0.0084
- 回执图：`official_20261203_v10.png`
