English | [简体中文](README.md)

# TensorRT-DETR

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C++-17-00599C.svg)]()
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-76b900.svg)]()
[![TensorRT](https://img.shields.io/badge/TensorRT-8.x%20%7C%2010.x-76b900.svg)]()

TensorRT-DETR is a C++/CUDA/TensorRT inference deployment library for NVIDIA GPUs. It provides C++ and Python APIs covering seven vision tasks: object detection, instance segmentation, semantic segmentation, image classification, pose estimation, oriented object detection (OBB), and depth estimation.

<div align="center">
  <img src="assets/detect_result.jpg" width="24%">
  <img src="assets/segment_result.jpg" width="24%">
  <img src="assets/pose_result.jpg" width="24%">
  <img src="assets/obb_result.jpg" width="24%">
  <p><em>Detection · Segmentation · Pose Estimation · OBB</em></p>
</div>

## ✨ Features

- 🚀 Seven tasks: `detect` / `segment` / `semseg` / `classify` / `pose` / `obb` / `depth`
- 🤖 Ready-to-use support for mainstream models: EdgeCrafter, RT-DETR, D-FINE, DEIM / DEIMv2, LW-DETR, RF-DETR, YOLO26, RiO-DETR, and GTR via the GLA plugin
- ⚡ High-performance inference kernel: CUDA Stream + CUDA Graph acceleration, GPU-side letterbox / stretch preprocessing
- 🧠 Multiple memory strategies: Device / Unified / Mapped
- 🔗 Both C++ and Python APIs, one-click pybind11 wheel install
- 📦 Detection / segmentation / pose / OBB outputs plug directly into [supervision](https://github.com/roboflow/supervision); semantic segmentation and depth estimation provide `visualize_semseg` / `visualize_depth` helpers
- 🔌 The GLA plugin for GTR is compiled automatically with the build (`BUILD_GLA_PLUGIN=ON`) and auto-registered on Python import — no environment variable setup required

## 🚀 Quick Start (Python)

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

More examples are available under [examples/python](examples/python/).

## 🧭 Task Overview

| Task | `task` | C++ model class | Python result | Notes |
| --- | --- | --- | --- | --- |
| Object detection | `detect` | `DetectModel` | `sv.Detections` | Auto-detects EdgeDETR / DETRDeploy / RF-DETR / YOLO output layouts |
| Instance segmentation | `segment` | `SegmentModel` | `sv.Detections` (with masks) | |
| Semantic segmentation | `semseg` | `SemSegModel` | `SemSegRes` (`labels[H, W]`) | Per-pixel argmax; GTR uses 19 Cityscapes classes |
| Image classification | `classify` | `ClassifyModel` | `sv.Classifications` | |
| Pose estimation | `pose` | `PoseModel` | `sv.KeyPoints` | |
| Oriented object detection | `obb` | `OBBModel` | `sv.Detections` (with rotated boxes) | Auto-detects 3-output / 4-output layouts |
| Depth estimation | `depth` | `DepthModel` | `DepthRes` (`depth[H, W]`, meters) | Dense per-pixel depth |

> Semantic segmentation and depth estimation return raw results at model input resolution; `visualize_semseg` resizes back with nearest-neighbor interpolation and `visualize_depth` with bilinear interpolation.

<details>
<summary>Semantic segmentation / depth estimation (GTR) example</summary>

```python
import cv2
from trtdetr import TRTDETR, visualize_depth, visualize_semseg

image = cv2.imread("image.jpg")

sem_model = TRTDETR("gtrsemseg_s.engine", task="semseg", stretch=True)
sem_res = sem_model.predict(image)          # SemSegRes: labels[H, W] per-pixel class ids
overlay = visualize_semseg(sem_res, image)  # Cityscapes 19-class overlay

depth_model = TRTDETR("gtrdepth_s.engine", task="depth", stretch=True)
depth_res = depth_model.predict(image)      # DepthRes: depth[H, W] in meters
heatmap = visualize_depth(depth_res, image, overlay=True)
```

</details>

<details>
<summary>Common inference options</summary>

- `detect_variant`: only applies to `task="detect"`; one of `auto` / `detr` / `detrdeploy` / `rfdetr` / `yolo`. Set explicitly when engine tensor names are non-standard (official RT-DETR / D-FINE / DEIM / LW-DETR use `detrdeploy`).
- `stretch=True`: stretch directly to the model input size with no letterbox padding. Required for models such as GTR that are trained/evaluated with stretching.
- `input_size=(w, h)`: force a fixed preprocessing resolution; useful only when the real input size is constant (e.g. video). Does not change the model's native input shape.
- `mean` / `std`: custom normalization parameters; must be passed as a pair.

</details>

## 🔨 Build and Install

Requires CUDA, TensorRT, CMake >= 3.18, and a C++17 compiler. Python bindings additionally require Python Development, pybind11, and pip.

Build the C++ library only:

```bash
cmake -S . -B build \
  -DTRT_PATH=/path/to/tensorrt \
  -DCMAKE_INSTALL_PREFIX=/path/to/install
cmake --build build -j$(nproc) --config Release --target install
```

Build Python bindings and generate a wheel:

<details>
<summary>Build Python bindings (wheel)</summary>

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

> The GLA plugin for [GTR](https://github.com/Intellindust-AI-Lab/GTR) is compiled automatically with the build (`BUILD_GLA_PLUGIN=ON`, enabled by default). See [assets/export/gtr.md](assets/export/gtr.md) for plugin build details and model conversion.

See [examples/README.md](examples/README.md) for C++ example build instructions and build switches.

## 📦 Model Conversion

Full model support matrix and conversion steps: [assets/export/README.md](assets/export/README.md).

- **Single-input ONNX (`images` → `labels/boxes/scores`)**: RF-DETR, YOLO26, RiO-DETR (OBB), etc. Build the engine directly with `trtexec` after export.
- **Official dual-input ONNX (`images` + `orig_target_sizes`)**: RT-DETR, D-FINE, DEIM / DEIMv2, LW-DETR, EdgeCrafter, etc. The backend fills each image's width/height automatically, stretches to the model input like the official pipeline, and consumes original-image pixel coordinates directly (`DetectVariant::DETRDeploy`, auto-detected).
- **EdgeCrafter single-input export**: use the modified [assets/export/export_onnx.py](assets/export/export_onnx.py) in this repo; the exported ONNX keeps only the `images` input.
- **GTR**: covers detection / instance segmentation / pose / oriented bounding box / semantic segmentation / depth estimation and requires the GLA plugin. See [assets/export/gtr.md](assets/export/gtr.md) for export, engine build, and `stretch=True` inference details.

## 📊 Performance

Benchmarks measured on an RTX 4070 Ti SUPER (batch=1, FP16 engine, 640×640 input) have moved to a separate document: [assets/performance.en.md](assets/performance.en.md), which also includes how to reproduce them.

## 🔧 C++ Usage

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

C++ examples: [examples/cpp](examples/cpp/).

## 🙏 Acknowledgements

- [TensorRT-YOLO](https://github.com/laugh12321/TensorRT-YOLO) (Copyright (c) 2025 laugh12321, GPL-3.0): project structure, TensorRT runtime wrappers, GPU preprocessing, and memory management are modified from this project.
- [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter): detection / instance segmentation / pose / OBB models and the ONNX export flow.
- [GTR](https://github.com/Intellindust-AI-Lab/GTR): GTR models and the GLA operator; the GLA plugin sources under `modules/trtdetr/plugins/gla/` are vendored from this repository, which also provides semantic segmentation and depth estimation support.
- Model and inference ecosystem: [RT-DETR](https://github.com/lyuwenyu/RT-DETR), [D-FINE](https://github.com/Peterande/D-FINE), [DEIM / DEIMv2](https://github.com/ShihuaHuang95/DEIM), [LW-DETR](https://github.com/Atten4Vis/LW-DETR), [RF-DETR](https://github.com/roboflow/rf-detr), [ultralytics](https://github.com/ultralytics/ultralytics), [RiO-DETR](https://github.com/RicePasteM/RiO-DETR).
- [supervision](https://github.com/roboflow/supervision): result data structures and visualization support for detection / pose / classification.
