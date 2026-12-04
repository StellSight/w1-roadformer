# W1-RoadFormer

武汉一号 0.5 米 RGB 影像的道路语义分割模型。编码器为 SegFormer MiT-B2，解码器把四个尺度的特征投影到同一通道后融合，输出与输入同尺寸的背景/道路两类 logits。

当前官方最高分是 **Rot4**：同一份 Tanimoto 权重，对 0°、90°、180°、270° 分别前向，把道路概率转回原方向后平均，再以 0.5 得到类别。不平均二值掩膜。本分支的 `segmentation/inference.py` 就是这个入口。

| 项目 | 结果 |
| --- | --- |
| 官方 mIoU | **0.8259** |
| 道路 IoU | 0.6943 |
| 背景 IoU | 0.9574 |
| F1 | 0.8989 |
| 任务 | `W1-RoadFormerv10_推理任务`，完成于 2026-12-03 |

权重与单模官方 0.8135 是同一份，在本地 `outputs/exp_tanimoto_mit/best.pth`。提交包是本地 `w1-roadformer-tanimoto-rot4.tar`。两份都超过 GitHub 单文件限制，没有放进仓库。不要覆盖这个 tar，也不要覆盖 `w1-roadformer.tar` 和 `w1-roadformer-tanimoto.tar`。

成绩说明在 `docs/OFFICIAL_BEST.md`，回执图在 `docker_tanimoto_rot4_assets/official_20261203_v10.png`。同一权重的八方向平均官方 mIoU 是 0.8251，低于 Rot4，不作为当前提交版本。

## 环境

Python 3.10 及以上。先装与 CUDA 匹配的 PyTorch，再装其余依赖。运行时镜像不能联网，依赖要在构建镜像时装好。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy pillow tifffile
```

CPU 机器只做流程验证时，把上面的索引换成 `https://download.pytorch.org/whl/cpu`。

## 数据

训练影像和掩膜按文件名（不含扩展名）配对。掩膜里大于 0 的像素视为道路。

```text
data/
  train/
    images/   # uint16 RGB，tif 或 png，官方切片为 512×512
    masks/
  val/
    images/
    masks/
  test/
    images/
```

有独立验证目录时用验证目录。没有时，程序会按文件名排序留出末尾 10% 做验证，并在日志里说明。正式训练请按场景划分，不要把相邻切片分到训练集和验证集两边。

官方权重使用检查点里的固定窗，再做 ImageNet 均值方差归一化。低值为 [363, 304, 179]，高值为 [1196, 1222, 821]。不要把 uint16 除以 65535。验证和推理使用检查点里的同一组参数。

## 训练

平台传入数据集根目录，影像在 `train/images`，掩膜在 `train/masks`。最佳权重写到 `--out_weights`。

```bash
python -m segmentation.train --sample_datasets /dir/to/dataset --out_weights /dir/to/best.pth --epochs 80 --batch-size 4
```

官方这版权重来自 RoadGIE 初始化后的纯 Tanimoto 训练，不是上面这条命令的默认损失。有 MiT-B2 编码器预训练权重时加上 `--encoder-weights weights/mit_b2.pth`。

确认入口能跑通，不使用赛题影像：

```bash
python -m segmentation.train --demo --epochs 1 --image-size 128 --batch-size 2 --num-workers 0
```

## 推理

平台传入的是数据集根目录，影像在 `test/images` 下。输出为同名 `.tif`，单波段 uint8，0 是背景，1 是道路。默认就是 Rot4。

```bash
python -m segmentation.inference --pretrained pretrained.pth --input_dataset /dir/to/dataset --output_dir /dir/to/output_dir
```

```bash
python -m segmentation.inference -h
```

## 提交镜像

当前要上传的是 `w1-roadformer-tanimoto-rot4.tar`，不是早期的 `w1-roadformer.tar`。打包脚本是 `tools/pack_tanimoto_rot4.ps1`。它使用本地 `outputs/exp_tanimoto_mit/best.pth`，把 Rot4 推理放进镜像 `w1-roadformer:tanimoto-rot4`，再导出 tar。容器离线运行，镜像需小于 20GB。

```powershell
.\tools\pack_tanimoto_rot4.ps1
```

本地确认：

```bash
docker run --rm --gpus all -v D:/data:/data w1-roadformer:tanimoto-rot4 --input_dataset /data/dataset --output_dir /data/output
```

其中 `/data/dataset/test/images` 下放测试影像。仓库里没有 `pretrained.pth`，不能用未训练的初始权重打榜。
