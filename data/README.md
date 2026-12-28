# 数据来源和复核范围

本项目使用 MVTec Software GmbH 发布的 [MVTec AD 原版数据](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) 中的五类纹理。原始数据采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可。保留来源、注明修改，限非商业用途。分享改编数据时按相同许可发布。本包中的缩放掩膜及随附的改编数据沿用该许可。该许可说明适用于数据部分。

请引用 P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR, 2019, 9592–9600.

## 原始数据

从上面的官方页面获取 carpet、grid、leather、tile、wood。保持原有类别和缺陷子目录名称。使用原版 MVTec AD 数据，在项目根目录下按下面的路径放置文件。以地毯为例，其他四类与 carpet 同级。

- `data/mvtec_ad/carpet/train/good/012.png`
- `data/mvtec_ad/carpet/test/good/000.png`
- `data/mvtec_ad/carpet/test/color/000.png`
- `data/mvtec_ad/carpet/ground_truth/color/000_mask.png`

|材料|训练正常|测试正常|测试异常|
|---|---:|---:|---:|
|carpet|280|28|89|
|grid|264|21|57|
|leather|245|32|92|
|tile|230|33|84|
|wood|247|19|60|
|合计|1266|133|382|

- `dataset_manifest.csv` 保存 1781 张图像的路径、尺寸、颜色模式、标签与原检查摘要。`dataset_summary.csv` 和 `mask_summary.csv` 分别汇总数据划分与掩膜检查。图像清单不单列掩膜文件。
- `reference_manifest_seed_42.csv` 对应主实验中 20 张正常参考图。`reference_manifest_all.csv` 还保留种子 123 和 2025 的抽样清单。这里没有把不同种子当成重复实验。
- 原图与模型权重不随包分发。由项目根目录执行 `python scripts/00_check_dataset.py` 可以检查目录、尺寸、重复像素、382 张掩膜及 20 张参考图的文件摘要。它不对全部原图做逐文件的历史哈希核验。

## 离线复核数据

`data/maps/<材料>_winclip.npz` 包含 keys 和 winclip，`data/maps/<材料>_texture.npz` 包含 keys、dste_lbp、dste_direction 和 dste_combined。四路分数均按 [图像数,240,240] 存储，共 2060 张浮点图。组合分支在 15×15 单元层按 0.67 和 0.33 加权，随后双线性放大。保存的浮点图未经过显示用色阶变换。

`data/maps/<材料>_gt.npz` 包含 keys 和 masks。掩膜来自小组早期像素评价归档，按最近邻插值调整到 240×240，并转为 0 或 1，正常图用全零掩膜。515 张图的阳性像素数都与 4-shot 预测表一致。掩膜和类别标签只用于评价、校验与事后案例选择。

各归档内的 keys 是“缺陷类型/文件名”。跨归档匹配时同时使用材料和种子，避免重复的 000.png 混在一起。以下示例在根目录运行。

```python
import numpy as np
with np.load("data/maps/carpet_winclip.npz", allow_pickle=False) as a:
    i, = np.flatnonzero(a["keys"] == "color/000.png")
    print(a["keys"][i], a["winclip"][i].shape)
```
