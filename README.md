# WinCLIP-DSTE | 少样本工业表面缺陷定位

在 MVTec AD 的地毯、网格、皮革、瓷砖和木材上，每类仅选取 4 张正常图像作为参考。WinCLIP 给出初始异常图，纹理分支 DSTE 提取多尺度局部二值模式和梯度方向直方图。融合时，根据每张 WinCLIP 异常图的第 90 和第 99 百分位数确定门控权重，只在高分区域加入纹理残差。

**数据入口**　[原始数据集 MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [目录与许可](data/README.md) · [20 张参考图清单](data/reference_manifest_seed_42.csv) · [离线复现数据](data/maps/) · [各方案结果](records/macro.csv)

## 实验结果

主实验固定种子 42，共 515 张测试图。表中每项指标先在材料类别内计算，再对五类等权平均。图像 AUROC 按热图中得分最高的 5% 像素的均值计算，和模型原生整图分数分开记录。

|方法|图像 AUROC|像素 AUROC|像素 AP|像素最大 F1|AUPRO@0.30|
|---|---:|---:|---:|---:|---:|
|WinCLIP|0.9836|0.9545|0.4650|0.4993|0.8835|
|等权平均|0.7229|0.8979|0.3177|0.3397|0.6905|
|引导残差融合|0.9688|0.9581|0.5264|0.5435|0.9004|

与 WinCLIP 相比，引导融合的像素 AP 提高了 0.0614，热图整图 AUROC 下降了 0.0148。融合方案在同一测试集上逐步调整，结果属于探索性比较。

## 快速复现 · CPU

下载并解压仓库。在能看到 README.md 和 run_xpu.py 的目录中打开 Windows 命令提示符（CMD），逐行执行。推荐 Python 3.12。安装依赖后可以离线运行，无需原图、模型权重或显卡。

```bat
py -3.12 -m venv .venv_cpu
.venv_cpu\Scripts\activate.bat
python -m pip install -r requirements.txt
python scripts\check_package.py
python scripts\replay.py --quick --out quick_check
```

检查通过后会显示 PASS。第一步核对清单、参考抽样、图像匹配、分支校验值和汇总结果。快速模式从浮点图重算基线和引导融合的逐图结果，在 quick_check 中生成 scores.csv、diagnostics.csv、normal_pairs.csv 和 bootstrap.json。请使用普通 Python 模式，避免用 -O 跳过断言。

## 完整重算与分析 · CPU

在同一个环境执行。完整重算需要对数百万像素排序，耗时高于快速检查。

```bat
python scripts\replay.py --out replay_out
python scripts\subsets.py --out replay_out/subset_ap.csv
python scripts\analyze_defects.py --out defect_out
python scripts\figures.py --records replay_out --out figures
```

- replay_out/macro.csv 和 by_category.csv 分别是 14 种方案的宏平均与 70 行分类结果。完整重算会自动与 records/macro.csv 比较，允许绝对误差 0.000002。
- subset_ap.csv 比较合并异常图像素和逐图平均两种口径。defect_out 包含 382 张异常图的逐图统计和 25 组缺陷分析。
- 只需绘图可运行 `python scripts/figures.py`，默认使用 records 下的记录。绘图会更新同名文件。
- 重跑时给各次计算指定新的输出目录，并同步修改后续输入路径。requirements-tested.txt 记录 CPU 复核的直接依赖版本。
- Linux 或 macOS 可用 `python3 -m venv .venv_cpu` 和 `source .venv_cpu/bin/activate`，后续路径使用正斜线。

## 从原图重新推理 · Intel XPU

按 [数据说明](data/README.md) 放好五类原始图像和掩膜。使用独立的 Python 3.11 环境，安装 requirements.txt 中的基础依赖、与显卡驱动兼容的 [PyTorch XPU 和 torchvision](https://pytorch.org/get-started/locally/)、[Anomalib](https://github.com/open-edge-platform/anomalib) 和 [OpenCLIP](https://github.com/mlfoundations/open_clip)。原实验记录的版本为 torch 2.15.0+xpu、anomalib 2.8.0、open_clip_torch 2.24.0，详见 [配置](records/winclip_config.json)。首次运行可能需要联网获取预训练权重。

```bat
python -c "import torch; print(torch.xpu.is_available())"
python run_xpu.py --dry-run
python run_xpu.py
```

第一条应输出 True，第二条预览命令，第三条在尚无 results 目录的干净副本中依次执行 scripts 下的 00 至 06。

|阶段|任务|
|---|---|
|00、01|检查数据和掩膜，生成参考清单|
|02、03|运行 WinCLIP 4-shot 和五类 DSTE 纹理匹配|
|04|重建并核对两条纹理分支的异常图|
|05、06|计算一致性门控、引导融合及相应对照|

新运行结果位于 `results/winclip_dste_winclip_guided_residual_v2/seed_42/`。CPU 脚本固定读取 data/maps 和 records 中的归档，包含额外的旋转和均值对照，不自动切换到新推理结果。records 内指向 results 的相对路径用于追溯原运行记录。整理版 XPU 入口经过命令预演，未在另一台 Intel 显卡上重新推理。
