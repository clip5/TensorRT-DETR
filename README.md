[English](README.en.md) | 简体中文

# TensorRT-DETR

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C++-17-00599C.svg)]()
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-76b900.svg)]()
[![TensorRT](https://img.shields.io/badge/TensorRT-8.x%20%7C%2010.x-76b900.svg)]()

TensorRT-DETR 是面向 NVIDIA GPU 的 C++/CUDA/TensorRT 推理部署库，提供 C++ 与 Python 两套接口，覆盖七类视觉任务：目标检测、实例分割、语义分割、图像分类、姿态估计、旋转目标检测、深度估计。

<div align="center">
  <img src="assets/detect_result.jpg" width="24%">
  <img src="assets/segment_result.jpg" width="24%">
  <img src="assets/pose_result.jpg" width="24%">
  <img src="assets/obb_result.jpg" width="24%">
  <p><em>检测 · 分割 · 姿态估计 · 旋转框</em></p>
</div>

## ✨ 特性

- 🚀 七类任务：`detect` / `segment` / `semseg` / `classify` / `pose` / `obb` / `depth`
- 🤖 主流模型开箱即用：EdgeCrafter、RT-DETR、D-FINE、DEIM / DEIMv2、LW-DETR、RF-DETR、YOLO26、RiO-DETR，以及基于 GLA 插件的 GTR
- ⚡ 高性能推理内核：CUDA Stream + CUDA Graph 加速、GPU 端 letterbox / stretch 预处理
- 🧠 多种内存策略：Device / Unified / Mapped 按需切换
- 🔗 C++ 与 Python 双接口，pybind11 wheel 一键安装
- 📦 检测 / 分割 / 姿态 / 旋转框结果直接对接 [supervision](https://github.com/roboflow/supervision)；语义分割与深度估计提供 `visualize_semseg` / `visualize_depth` 可视化函数
- 🔌 GTR 的 GLA 插件随构建自动编译（`BUILD_GLA_PLUGIN=ON`），Python 导入时自动注册，无需手动配置环境变量

## 🚀 快速开始（Python）

```bash
pip install dist/trtdetr-*.whl
```

```python
import cv2
from trtdetr import TRTDETR

model = TRTDETR("model.engine", task="detect", profile=True, swap_rb=True, conf_thresh=0.25)
image = cv2.imread("image.jpg")
result = model.predict(image)
print(result)
```

更多示例见 [examples/python](examples/python/)。

## 🧭 任务一览

| 任务 | `task` | C++ 模型类 | Python 返回 | 说明 |
| --- | --- | --- | --- | --- |
| 目标检测 | `detect` | `DetectModel` | `sv.Detections` | 自动识别 EdgeDETR / DETRDeploy / RF-DETR / YOLO 输出布局 |
| 实例分割 | `segment` | `SegmentModel` | `sv.Detections`（含 mask） | |
| 语义分割 | `semseg` | `SemSegModel` | `SemSegRes`（`labels[H, W]`） | 逐像素 argmax，GTR 为 Cityscapes 19 类 |
| 图像分类 | `classify` | `ClassifyModel` | `sv.Classifications` | |
| 姿态估计 | `pose` | `PoseModel` | `sv.KeyPoints` | |
| 旋转目标检测 | `obb` | `OBBModel` | `sv.Detections`（含旋转框） | 自动识别 3 输出 / 4 输出布局 |
| 深度估计 | `depth` | `DepthModel` | `DepthRes`（`depth[H, W]`，米） | 整图逐像素深度 |

> 语义分割与深度估计返回模型输入分辨率的原始结果；`visualize_semseg` 使用最近邻、`visualize_depth` 使用双线性插值映射回原图分辨率。

<details>
<summary>语义分割 / 深度估计（GTR）示例</summary>

```python
import cv2
from trtdetr import TRTDETR, visualize_depth, visualize_semseg

image = cv2.imread("image.jpg")

sem_model = TRTDETR("gtrsemseg_s.engine", task="semseg", stretch=True)
sem_res = sem_model.predict(image)          # SemSegRes：labels[H, W] 逐像素类别
overlay = visualize_semseg(sem_res, image)  # Cityscapes 19 类叠加可视化

depth_model = TRTDETR("gtrdepth_s.engine", task="depth", stretch=True)
depth_res = depth_model.predict(image)      # DepthRes：depth[H, W] 逐像素深度（米）
heatmap = visualize_depth(depth_res, image, overlay=True)
```

</details>

<details>
<summary>常用推理选项</summary>

- `detect_variant`：仅 `task="detect"` 生效，可选 `auto` / `detr` / `detrdeploy` / `rfdetr` / `yolo`；引擎张量命名不标准时可显式指定（官方 RT-DETR / D-FINE / DEIM / LW-DETR 用 `detrdeploy`）。
- `stretch=True`：直接拉伸到模型输入尺寸（不做 letterbox 填充），GTR 等训练时采用拉伸预处理的模型必须开启。
- `input_size=(w, h)`：强制固定预处理分辨率，仅适用于真实输入尺寸恒定的场景（如视频），不改变模型原生输入尺寸。
- `mean` / `std`：自定义归一化参数，必须成对传入。

</details>

## 🔨 编译安装

依赖 CUDA、TensorRT、CMake >= 3.18、C++17 编译器；Python 绑定还需要 Python Development、pybind11、pip。

仅编译 C++ 库：

```bash
cmake -S . -B build \
  -DTRT_PATH=/path/to/tensorrt \
  -DCMAKE_INSTALL_PREFIX=/path/to/install
cmake --build build -j$(nproc) --config Release --target install
```

编译 Python 绑定并生成 wheel：

<details>
<summary>编译 Python 绑定（wheel）</summary>

```bash
pip install "pybind11[global]"
cmake -S . -B build \
  -DTRT_PATH=/path/to/tensorrt \
  -DBUILD_PYTHON=ON \
  -DCMAKE_INSTALL_PREFIX=/path/to/install
cmake --build build -j$(nproc) --config Release
pip install dist/trtdetr-*.whl
```

</details>

> [GTR](https://github.com/Intellindust-AI-Lab/GTR) 的 GLA 插件随构建自动编译（`BUILD_GLA_PLUGIN=ON`，默认开启），插件编译与模型转换详见 [assets/export/gtr.md](assets/export/gtr.md)。

C++ 示例的编译与开关说明见 [examples/README.md](examples/README.md)。

## 📦 模型转换

完整的模型支持列表与转换步骤见 [assets/export/README.md](assets/export/README.md)：

- **单输入 ONNX（`images` → `labels/boxes/scores`）**：RF-DETR、YOLO26、RiO-DETR（OBB）等，导出后直接用 `trtexec` 构建 engine。
- **官方双输入 ONNX（`images` + `orig_target_sizes`）**：RT-DETR、D-FINE、DEIM / DEIMv2、LW-DETR、EdgeCrafter 等，后端自动填充每张原图宽高，预处理按官方方式直接拉伸，并直接输出原图像素坐标（`DetectVariant::DETRDeploy`，Auto 自动识别）。
- **EdgeCrafter 单输入导出**：可使用本仓库修改的 [assets/export/export_onnx.py](assets/export/export_onnx.py)，导出的 ONNX 仅保留 `images` 输入。
- **GTR**：覆盖检测 / 实例分割 / 姿态 / 旋转框 / 语义分割 / 深度估计，需要 GLA 插件；导出、构建 engine 及 `stretch=True` 推理说明见 [assets/export/gtr.md](assets/export/gtr.md)。

## 📊 性能

在 RTX 4070 Ti SUPER 上实测（batch=1，FP16 engine，输入 640×640）的数据已移至独立文档：[assets/performance.md](assets/performance.md)，其中也包含复现方法。

## 🔧 C++ 使用

```cpp
#include <iostream>
#include <opencv2/opencv.hpp>
#include "trtdetr.hpp"

int main() {
    trtdetr::InferOption option;
    option.enableSwapRB();
    option.setConfThresh(0.5f);

    trtdetr::DetectModel model("model.engine", option);
    cv::Mat image = cv::imread("image.jpg");
    trtdetr::Image input(image.data, image.cols, image.rows);

    auto result = model.predict(input);
    std::cout << result << std::endl;
    return 0;
}
```

C++ 示例见 [examples/cpp](examples/cpp/)。

## 🙏 致谢

- [TensorRT-YOLO](https://github.com/laugh12321/TensorRT-YOLO)（Copyright (c) 2025 laugh12321，GPL-3.0）：项目的工程结构、TensorRT 运行时封装、GPU 预处理与内存管理等部分基于该项目修改而来。
- [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter)：检测 / 实例分割 / 姿态 / 旋转目标检测模型及 ONNX 导出流程。
- [GTR](https://github.com/Intellindust-AI-Lab/GTR)：GTR 模型及 GLA 算子，`modules/trtdetr/plugins/gla/` 中的 GLA 插件源码 vendored 自该仓库，同时提供语义分割与深度估计支持。
- 模型与推理生态：[RT-DETR](https://github.com/lyuwenyu/RT-DETR)、[D-FINE](https://github.com/Peterande/D-FINE)、[DEIM / DEIMv2](https://github.com/ShihuaHuang95/DEIM)、[LW-DETR](https://github.com/Atten4Vis/LW-DETR)、[RF-DETR](https://github.com/roboflow/rf-detr)、[ultralytics](https://github.com/ultralytics/ultralytics)、[RiO-DETR](https://github.com/RicePasteM/RiO-DETR)。
- [supervision](https://github.com/roboflow/supervision)：检测 / 姿态 / 分类结果的数据结构与可视化支持。
