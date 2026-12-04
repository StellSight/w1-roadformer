# 打包四方向旋转 TTA。权重仍是 Tanimoto 0.8135。
# 不覆盖 w1-roadformer-tanimoto.tar、w1-roadformer.tar、best.pth。
# 不提交 OGE。
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$tag = "w1-roadformer:tanimoto-rot4"
$outTar = Join-Path (Get-Location) "w1-roadformer-tanimoto-rot4.tar"
$baseTar = Join-Path (Get-Location) "w1-roadformer.tar"
$keepTar = Join-Path (Get-Location) "w1-roadformer-tanimoto.tar"
$weightSrc = Join-Path (Get-Location) "outputs\exp_tanimoto_mit\best.pth"
$roadgie = Join-Path (Get-Location) "outputs\roadgie\best.pth"
$assets = Join-Path (Get-Location) "docker_tanimoto_rot4_assets"
$recipePath = Join-Path $assets "pretrained.pth"
$infSrc = Join-Path $assets "inference_rot4.py"
$py = Join-Path (Get-Location) ".venv5070\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

foreach ($p in @($weightSrc, $baseTar, $infSrc, $roadgie)) {
    if (-not (Test-Path $p)) { throw "缺少: $p" }
}
$baseBefore = (Get-Item $baseTar).LastWriteTime
$weightBefore = (Get-Item $weightSrc).LastWriteTime
$roadgieBefore = (Get-Item $roadgie).LastWriteTime
$keepBefore = $null
if (Test-Path $keepTar) { $keepBefore = (Get-Item $keepTar).LastWriteTime }

Write-Host "Sanitize checkpoint -> rot4 pretrained.pth"
& $py -c @"
from dataclasses import asdict, is_dataclass
from pathlib import Path
import torch
src = Path(r'$weightSrc')
dst = Path(r'$recipePath')
ckpt = torch.load(src, map_location='cpu', weights_only=False)
cfg = ckpt.get('config')
if is_dataclass(cfg):
    d = asdict(cfg)
elif isinstance(cfg, dict):
    d = dict(cfg)
else:
    d = dict(vars(cfg))
keep = {'in_channels','num_classes','arch','decoder_dim','dropout','image_size','imagenet_norm','norm_low','norm_high','norm_mode'}
clean = {}
for k, v in d.items():
    if k not in keep:
        continue
    if isinstance(v, Path):
        clean[k] = str(v)
    elif isinstance(v, tuple):
        clean[k] = list(v)
    else:
        clean[k] = v
clean['arch'] = 'mit_b2'
clean['num_classes'] = int(clean.get('num_classes', 2))
clean['decoder_dim'] = int(clean.get('decoder_dim', 768))
clean['image_size'] = int(clean.get('image_size', 512))
clean['imagenet_norm'] = True
clean['norm_mode'] = 'fixed'
if 'norm_low' not in clean or 'norm_high' not in clean:
    raise SystemExit('missing E0')
out = {'model_state_dict': ckpt['model_state_dict'], 'config': clean, 'epoch': ckpt.get('epoch'), 'best_iou': float(ckpt.get('best_iou', -1.0) or -1.0)}
torch.save(out, dst)
probe = torch.load(dst, map_location='cpu', weights_only=False)
assert 'optimizer_state_dict' not in probe and len(probe['model_state_dict']) == 348
print('saved', dst, 'MB', round(dst.stat().st_size/1e6, 1))
"@
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Ensure base image w1-roadformer:latest ..."
$has = docker images -q w1-roadformer:latest
if (-not $has) {
    Write-Host "docker load -i w1-roadformer.tar"
    docker load -i $baseTar
}

Write-Host "Build $tag"
docker rm -f tmp_tanimoto_rot4 2>$null | Out-Null
docker create --name tmp_tanimoto_rot4 w1-roadformer:latest | Out-Null
docker cp $recipePath tmp_tanimoto_rot4:/app/pretrained.pth
docker cp $infSrc tmp_tanimoto_rot4:/app/segmentation/inference.py
docker commit tmp_tanimoto_rot4 $tag
docker rm tmp_tanimoto_rot4 | Out-Null

$ep = docker image inspect $tag --format "{{json .Config.Entrypoint}}"
Write-Host "Entrypoint=$ep"
if ($ep -ne '["python","-m","segmentation.inference","--pretrained","./pretrained.pth"]') {
    throw "ENTRYPOINT 不正确: $ep"
}

$smokeRoot = Join-Path $assets "smoke_ds"
$smokeImg = Join-Path $smokeRoot "test\images"
New-Item -ItemType Directory -Force -Path $smokeImg | Out-Null
$srcImg = Get-ChildItem ".\6824946c06d447f59122cc75c18ae933_road\6824946c06d447f59122cc75c18ae933_road\train\images" -File |
    Where-Object { $_.Name -like "img471*" } | Select-Object -First 1
if (-not $srcImg) { throw "找不到冒烟影像 img471" }
Copy-Item $srcImg.FullName (Join-Path $smokeImg $srcImg.Name) -Force
$smokeOut = Join-Path $assets "smoke_out"
if (Test-Path $smokeOut) { Remove-Item $smokeOut -Recurse -Force }
New-Item -ItemType Directory -Force -Path $smokeOut | Out-Null

Write-Host "CPU docker rot4 smoke ..."
docker run --rm -v "${smokeRoot}:/data" -v "${smokeOut}:/out" $tag --input_dataset /data --output_dir /out --device cpu --batch_size 1
if ($LASTEXITCODE -ne 0) { throw "CPU 推理冒烟失败" }

Write-Host "Compare docker mask with local rot4 ..."
& $py -c @"
import sys
from pathlib import Path
sys.path.insert(0, r'$assets')
import importlib.util
spec = importlib.util.spec_from_file_location('rot4inf', r'$infSrc')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
import rasterio
import torch
device = torch.device('cpu')
model, cfg, norm, device = mod.load_model(Path(r'$recipePath'), device)
img = Path(r'$($srcImg.FullName)')
with rasterio.open(img) as src:
    chw = src.read()
    h, w = src.height, src.width
tensor, _ = mod.prepare_tensor(chw, norm, 512, True)
with torch.inference_mode():
    local = mod.class_map_rot4(model, tensor, h, w)
pred = next(Path(r'$smokeOut').glob('*.tif'))
with rasterio.open(pred) as src:
    got = src.read(1)
mismatch = int((local != got).sum())
print('mismatch', mismatch, 'road_local', int(local.sum()), 'road_docker', int(got.sum()))
if mismatch:
    raise SystemExit('docker mask differs from local rot4')
"@
if ($LASTEXITCODE -ne 0) { throw "本地与 Docker 掩膜不一致" }

Write-Host "docker save -> $outTar"
if (Test-Path $outTar) { Remove-Item $outTar -Force }
docker save $tag -o $outTar

if ((Get-Item $baseTar).LastWriteTime -ne $baseBefore) { throw "意外改动了 w1-roadformer.tar" }
if ((Get-Item $weightSrc).LastWriteTime -ne $weightBefore) { throw "意外改动了 Tanimoto best.pth" }
if ((Get-Item $roadgie).LastWriteTime -ne $roadgieBefore) { throw "意外改动了 roadgie best.pth" }
if ($null -ne $keepBefore -and (Get-Item $keepTar).LastWriteTime -ne $keepBefore) { throw "意外改动了 w1-roadformer-tanimoto.tar" }

@"
# Tanimoto 四方向旋转 TTA

- 镜像: ``$tag``
- 导出: ``w1-roadformer-tanimoto-rot4.tar``
- 权重: ``outputs/exp_tanimoto_mit/best.pth``，官方 0.8135，未覆盖
- 推理: 0/90/180/270 概率反变换后平均，阈值 0.5
- 不覆盖: ``w1-roadformer.tar``、``w1-roadformer-tanimoto.tar``
- 未提交 OGE
"@ | Set-Content -Path (Join-Path $assets "PACK_MANIFEST.md") -Encoding UTF8

Write-Host "PACK_OK tag=$tag tar=$outTar size=$((Get-Item $outTar).Length)"
