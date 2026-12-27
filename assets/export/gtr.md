# GTR 模型转换与插件编译说明

[GTR](https://github.com/Intellindust-AI-Lab/GTR)（Gated Token Recurrence，ICLR 2027）是一个 softmax-free 循环视觉 backbone，支持检测 / 实例分割 / 姿态 / 旋转框 / 语义分割 / 深度估计等任务。其 backbone 中的 Gated Linear Attention（GLA）算子为自定义 CUDA 核，**fp16 推理必须加载对应的 TensorRT 插件**。

本目录的 GLA 插件源码已 vendored 到本仓库 `modules/trtdetr/plugins/gla/`，由 CMake 自动编译，无需克隆 GTR 源码或手动编译插件。

## 一、插件编译（本仓库内）

插件随标准构建流程自动编译，无需额外操作：

```bash
cmake -S . -B build -DTRT_PATH=/path/to/tensorrt -DBUILD_PYTHON=ON
cmake --build build -j$(nproc)
# 产物：trtdetr/libs/libgla_plugin.so
```

要点：

- 开关：`BUILD_GLA_PLUGIN=ON`（默认开启），关闭用 `-DBUILD_GLA_PLUGIN=OFF`。
- CUDA 架构跟随 `CMAKE_CUDA_ARCHITECTURES`，确保与目标 GPU 一致（如 RTX 40 系用 `89`，RTX 50 系用 `120`）。
- Python 包导入时自动把 `trtdetr/libs/` 下的插件 so 注册到 `TRTDETR_PLUGIN_PATH`，**用户无需设置任何环境变量**。
- C++ 侧同理：`TrtBackend` 构造时读取 `TRTDETR_PLUGIN_PATH`（冒号分隔多路径）在引擎反序列化前 dlopen 插件。

源码文件说明：

| 文件 | 来源（GTR 官方仓库） | 作用 |
| --- | --- | --- |
| `gla_plugin.cu` | `tensorrt_plugin/trt_plugin/gla_plugin.cu` | TensorRT IPluginV3 插件封装与序列化 |
| `gla_chunk.cuh` | `engine/gtr/backbone/csrc/gla_chunk.cuh` | chunk-GLA 递归 CUDA 核（与训练共用） |
| `gla_norm_gate.cuh` | `engine/gtr/backbone/csrc/gla_norm_gate.cuh` | 融合的 RMSNorm+gate 核 |

> 若 GTR 上游更新了 GLA 核实现，可用上述路径对照同步 vendored 源码。

## 二、ONNX 导出（需要 GTR 源码，仅导出时）

1. 安装 GTR 源码与依赖（最终部署不需要）：

   ```bash
   git clone https://github.com/Intellindust-AI-Lab/GTR.git && cd GTR
   pip install -r requirements.txt
   ```

2. 导出 ONNX（以检测 GTR-S 为例，其他任务替换 config 与权重路径）：

   ```bash
   python tensorrt_plugin/export_onnx.py \
     -c configs/det/coco_finetune/gtr_s.yml \
     --resume weights/det/gtr_s_coco.pth \
     -o gtr_s.onnx --gla plugin --dtype fp16 --postproc
   ```

   - `--gla plugin`：GLA 用插件节点表达（**fp16 必需**；`linear_attention`/`primitive` 路径仅支持 fp32，因为 GLA 输出在后续 RMSNorm 处 fp16 溢出，插件内融合了该 norm）。
   - `--postproc`：把任务后处理烧入 engine。检测输出 `labels/boxes/scores`，分割输出 `labels/boxes/scores/masks`，姿态输出 `scores/labels/keypoints`，OBB 输出 `labels/boxes/scores`。
   - 语义分割与深度估计**不使用 `--postproc`**（导出 raw 输出）：语义分割输出 `pred_sem_seg` logits `[B, C, H, W]`，深度估计输出 `pred_depth` `[B, H, W]`。导出时去掉 `--postproc` 即可：

     ```bash
     python tensorrt_plugin/export_onnx.py \
       -c configs/semseg/cityscapes_finetune/gtrsemseg_s.yml \
       --resume weights/semseg/gtrsemseg_s_cityscapes.pth \
       -o gtrsemseg_s.onnx --gla plugin --dtype fp16
     ```

   - 各任务 config / 权重对应关系（权重在 HF 仓库 `Phoenix8125/GTR`）：

   | 任务 | config | 权重 | 本项目 task |
   | --- | --- | --- | --- |
   | 检测 | `configs/det/coco_finetune/gtr_{s,m,l,x}.yml` | `det/gtr_{s,m,l,x}_coco.pth` | `detect` |
   | 实例分割 | `configs/seg/coco_seg_finetune/gtrseg_{s,m,l,x}.yml` | `seg/gtrseg_{s,m,l,x}_coco.pth` | `segment` |
   | 姿态 | `configs/pose/coco_pose_finetune/gtrpose_{s,m,l,x}.yml` | `pose/gtrpose_{s,m,l,x}_coco.pth` | `pose` |
   | 旋转框 | `configs/obb/dota_finetune/gtrobb_{s,m,l,x}.yml` | `obb/gtrobb_{s,m,l,x}_dota.pth` | `obb` |
   | 语义分割 | `configs/semseg/cityscapes_finetune/gtrsemseg_{s,m,l,x}.yml` | `semseg/gtrsemseg_{s,m,l,x}_cityscapes.pth` | `semseg` |
   | 深度 | `configs/depth/pretrain/gtrdepth_{s,m,l,x}.yml` | `depth/gtrdepth_{s,m,l,x}.pth` | `depth` |

## 三、构建 engine

构建时需加载 GLA 插件（用本仓库编译出的 `trtdetr/libs/libgla_plugin.so` 即可）：

```bash
trtexec \
  --onnx=gtr_s.onnx \
  --saveEngine=gtr_s.engine \
  --staticPlugins=/path/to/trtdetr/libs/libgla_plugin.so \
  --stronglyTyped --useCudaGraph
```

> engine 与 GPU 架构 / TRT 版本绑定，需在目标机器上构建；插件 so 也需按目标 GPU 的 `CMAKE_CUDA_ARCHITECTURES` 重新编译。

## 四、推理

本项目自动识别 GTR 引擎的输出布局（labels 为 float/int、boxes/scores 为 fp16 均可），无需额外配置。**注意 GTR 训练/评估时采用直接拉伸预处理（无 letterbox 填充），加载 engine 时必须加 `stretch=True`**，否则深度/语义分割等密集预测结果会偏移：

```python
from trtdetr import TRTDETR, visualize_depth, visualize_semseg

det = TRTDETR("gtr_s.engine", task="detect", stretch=True)
seg = TRTDETR("gtrseg_s.engine", task="segment", stretch=True)
pose = TRTDETR("gtrpose_s.engine", task="pose", stretch=True)
obb = TRTDETR("gtrobb_s.engine", task="obb", stretch=True)
sem = TRTDETR("gtrsemseg_s.engine", task="semseg", stretch=True)   # 返回 SemSegRes：labels[H,W] 逐像素类别
dep = TRTDETR("gtrdepth_s.engine", task="depth", stretch=True)     # 返回 DepthRes：depth[H,W] 逐像素深度（米）

import cv2

image = cv2.imread("assets/images/bus.jpg")
sem_res = sem.predict(image)
overlay = visualize_semseg(sem_res, image)        # Cityscapes 19 类叠加，最近邻映射回原图
depth_res = dep.predict(image)
heatmap = visualize_depth(depth_res, image, overlay=True)  # 深度热力图，可选叠加原图
```

语义分割（`semseg`）输出 `pred_sem_seg` logits `[1, C, H, W]`，库内 argmax 为类别标签图（Cityscapes 为 19 类，trainId 顺序）；深度估计（`depth`）输出 `pred_depth` `[1, H, W]`，单位为米。两者均为模型输入分辨率的整图结果；`visualize_semseg` / `visualize_depth` 会自动按最近邻 / 双线性插值映射回原图分辨率，自定义可视化时也需分别使用这两种插值方式 resize。

## 五、已知问题

- **TRT 10.16.1.11 + RTX 50 系（sm_120）**：decoder 中的 GridSample 在部分构建下输出错误结果（GTR issue #4，疑似 TRT bug）。遇到输出异常时优先检查 TRT 版本；GTR 仓库的 FP16 NaN 问题（issue #3）已在其 kernel 中修复，vendored 源码已包含修复。
