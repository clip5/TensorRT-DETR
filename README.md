[English](README.en.md) | 简体中文

# TensorRT-DETR

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C++-17-00599C.svg)]()
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-76b900.svg)]()
[![TensorRT](https://img.shields.io/badge/TensorRT-8.x%20%7C%2010.x-76b900.svg)]()

TensorRT-DETR 是面向 NVIDIA GPU 的 C++/CUDA/TensorRT 推理部署库，提供 C++ 与 Python 两套接口，当前覆盖目标检测、实例分割、语义分割、姿态估计、旋转目标检测、深度估计任务。

<div align="center">
  <img src="assets/detect_result.jpg" width="24%">
  <img src="assets/segment_result.jpg" width="24%">
  <img src="assets/pose_result.jpg" width="24%">
  <img src="assets/obb_result.jpg" width="24%">
  <p><em>检测 · 分割 · 姿态估计 · 旋转框</em></p>
</div>

## ✨ 特性

- 🚀 任务覆盖：检测 / 分割 / 语义分割 / 姿态 / 旋转框 / 深度估计
- ⚡ 高性能推理内核：CUDA Stream + CUDA Graph 加速、GPU 端 letterbox 预处理
- 🧠 多种内存策略：Device / Unified / Mapped 按需切换
- 🔗 C++ 与 Python 双接口，pybind11 wheel 一键安装
- 📦 输出直接对接 [supervision](https://github.com/roboflow/supervision)，可视化零样板代码
- 🎯 针对 DETR 系模型（[EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter) 导出）适配：ONNX 仅需 `images` 单输入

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

更多 Python 示例见 [examples/python](examples/python/)。

## 📊 性能

在 RTX 4070 Ti SUPER 上实测（batch=1，FP16 engine，输入 640×640）：

| 任务 | 模型 | 吞吐 (QPS) | CPU 延迟 | GPU 延迟 |
|------|------|-----------|---------|---------|
| 检测 | ecdet_s | 239 | 4.18 ms | 4.16 ms |
| 分割 | ecseg_s | 115 | 8.73 ms | 8.72 ms |
| 姿态 | ecpose_s | 255 | 3.92 ms | 3.91 ms |
| 旋转框 | rtdetrv2_obb_hgnetv2_s | 413 | 2.42 ms | 2.40 ms |

## 📑 目录

- [TensorRT-DETR](#tensorrt-detr)
  - [✨ 特性](#-特性)
  - [🚀 快速开始（Python）](#-快速开始python)
  - [📊 性能](#-性能)
  - [📑 目录](#-目录)
  - [依赖](#依赖)
  - [🔨 编译安装](#-编译安装)
  - [📦 模型转换](#-模型转换)
  - [🧩 C++ 示例](#-c-示例)
  - [🐍 Python 使用](#-python-使用)
  - [🔧 C++ 使用](#-c-使用)
  - [许可证](#许可证)
  - [🙏 致谢](#-致谢)

## 依赖

- CUDA
- TensorRT
- CMake >= 3.18
- C++17 编译器
- Python 绑定可选依赖：Python Development、pybind11、pip

## 🔨 编译安装

仅编译 C++ 库：

```bash
cmake -S . -B build \
  -DTRT_PATH=/path/to/tensorrt \
  -DCMAKE_INSTALL_PREFIX=/path/to/install
cmake --build build -j$(nproc) --config Release --target install
```

编译 Python 绑定并生成 wheel：

```bash
pip install "pybind11[global]"
cmake -S . -B build \
  -DTRT_PATH=/path/to/tensorrt \
  -DBUILD_PYTHON=ON \
  -DCMAKE_INSTALL_PREFIX=/path/to/install
cmake --build build -j$(nproc) --config Release
pip install dist/trtdetr-*.whl
```

启用 `BUILD_PYTHON=ON` 后，构建会生成 `dist/trtdetr-*.whl`

> [GTR](https://github.com/Intellindust-AI-Lab/GTR) 模型的 GLA 插件随构建自动编译（`BUILD_GLA_PLUGIN=ON`），插件编译与模型转换详见 [assets/export/gtr.md](assets/export/gtr.md)。

## 📦 模型转换

本项目支持的模型主要基于 [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter) 转换得到。转换模型时，对 EdgeCrafter 的 Python 导出流程做了部分修改，参考 [assets/export_onnx.py](assets/export_onnx.py) 脚本：导出的 ONNX 仅保留图像输入 `images`，不再额外输入原图尺寸等信息。

同时也原生支持官方 [RT-DETR](https://github.com/lyuwenyu/RT-DETR)、[D-FINE](https://github.com/Peterande/D-FINE)、[DEIM / DEIMv2](https://github.com/ShihuaHuang95/DEIM)、[LW-DETR](https://github.com/Atten4Vis/LW-DETR) 等导出的双输入引擎（`images` + `orig_target_sizes`）：后端会自动填充每张原图的宽高，预处理按官方方式直接拉伸（无填充），并直接使用模型输出的原图像素坐标（`DetectVariant::DETRDeploy`，Auto 自动识别）。RF-DETR 与 YOLO26 端到端输出同样支持。

此外，旋转目标检测基于 [RiO-DETR](https://github.com/RicePasteM/RiO-DETR)，其官方 ONNX 为单输入 `labels/boxes/scores` 三输出，可直接用 `trtexec` 构建 engine，转换说明见 [assets/export/README.md](assets/export/README.md)。

导出 ONNX 后，可继续使用 TensorRT 工具链构建 engine，再由本项目进行推理部署。

[GTR](https://github.com/Intellindust-AI-Lab/GTR)（检测 / 实例分割 / 姿态 / 旋转框 / 深度估计）的插件编译与完整转换流程见 [assets/export/gtr.md](assets/export/gtr.md)。

## 🧩 C++ 示例

从仓库根目录统一编译示例：

```bash
cmake -S . -B build \
  -DTRT_PATH=/path/to/tensorrt \
  -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc) --config Release --target detect segment pose obb mutli_thread
```

也可以按需关闭部分示例：

```bash
cmake -S . -B build \
  -DTRT_PATH=/path/to/tensorrt \
  -DBUILD_EXAMPLES=ON \
  -DBUILD_EXAMPLE_DETECT=ON \
  -DBUILD_EXAMPLE_SEGMENT=OFF \
  -DBUILD_EXAMPLE_POSE=OFF \
  -DBUILD_EXAMPLE_OBB=OFF \
  -DBUILD_EXAMPLE_MULTI_THREAD=OFF
```

更多说明见 [examples/README.md](examples/README.md)。

## 🐍 Python 使用

```python
import cv2
from trtdetr import TRTDETR

model = TRTDETR("model.engine", task="detect", profile=True, swap_rb=True, conf_thresh=0.25)
image = cv2.imread("image.jpg")
result = model.predict(image)
print(result)
```

Python 示例见 [examples/python](examples/python/)。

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

cpp示例见 [examples/cpp](examples/cpp/)。

## 许可证

本项目基于 [TensorRT-YOLO](https://github.com/laugh12321/TensorRT-YOLO)（GPL-3.0）修改而来，并遵循 **GPL-3.0** 许可证发布，详见 [LICENSE](LICENSE)。

## 🙏 致谢

项目的工程结构、TensorRT 运行时封装、GPU 预处理与内存管理等部分基于 [TensorRT-YOLO](https://github.com/laugh12321/TensorRT-YOLO)（Copyright (c) 2025 laugh12321，GPL-3.0）修改而来，在此致谢。

模型转换主要使用 [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter)。感谢相关开源项目对 TensorRT 部署生态的贡献。
