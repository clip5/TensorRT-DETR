# 模型转换说明

本目录提供 TensorRT-DETR 常用模型的 ONNX 导出与 TensorRT engine 构建流程。不同模型系列的导出方式略有差异，请先根据下表定位到自己使用的模型，再按对应章节操作。

## 转换方式速查表

| 模型系列 | 官方仓库 | 导出方式 | 是否需要 [`export_onnx.py`](export_onnx.py) |
| --- | --- | --- | --- |
| RF-DETR | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) | 直接使用官方脚本导出 ONNX，`trtexec` 构建 engine | 否，见[第一节](#一直接使用-trtexec-转换的模型) |
| YOLOv26 / YOLO26 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | 直接使用官方脚本导出 ONNX，`trtexec` 构建 engine | 否，见[第一节](#一直接使用-trtexec-转换的模型) |
| RT-DETR | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) | 官方双输入（`images` + `orig_target_sizes`）ONNX 可直接转换 | 否（可选），见[第二节](#二官方双输入模型推荐)与[第三节](#三可选转为单输入模型) |
| D-FINE | [Peterande/D-FINE](https://github.com/Peterande/D-FINE) | 同上 | 否（可选） |
| DEIM / DEIMv2 | [ShihuaHuang95/DEIM](https://github.com/ShihuaHuang95/DEIM) | 同上 | 否（可选） |
| LW-DETR | [Atten4Vis/LW-DETR](https://github.com/Atten4Vis/LW-DETR) | 同上 | 否（可选） |
| EdgeCrafter | [Intellindust-AI-Lab/EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter) | 官方导出可直接转换；也可用 `export_onnx.py` 固定尺寸 | 否（可选） |
| RiO-DETR (OBB) | [RicePasteM/RiO-DETR](https://github.com/RicePasteM/RiO-DETR) | 官方 ONNX 即单输入 `labels/boxes/scores` 三输出，`trtexec` 直接转换 | 否，见[第一节](#一直接使用-trtexec-转换的模型) |
| GTR | [Intellindust-AI-Lab/GTR](https://github.com/Intellindust-AI-Lab/GTR) | 官方 `export_onnx.py` 导出（需 GLA 插件）；检测/分割/姿态/旋转框用 `--postproc`，语义分割/深度估计为 raw 单输出，见 [gtr.md](gtr.md) | 是，见 [gtr.md](gtr.md) |

> 判定原则：**ONNX 只有 `images` 一个输入且输出为 `labels/boxes/scores`** 的模型属于第一类，可直接 `trtexec`；若官方导出脚本会额外把 `orig_target_sizes` 送进 postprocessor，则输出框已是**原图像素坐标**，本项目也能直接加载（`DetectVariant::DETRDeploy`，Auto 会自动识别），无需再裁剪输入。

## 一、直接使用 trtexec 转换的模型

**适用模型**：RF-DETR、YOLOv26 / YOLO26 等官方仓库已提供“单输入 ONNX”（输入只有图像，输出为 `labels/boxes/scores`，无需额外后处理输入）的模型。

这类模型无需本目录下的 `export_onnx.py`，导出 ONNX 后使用 TensorRT 自带的 `trtexec` 工具直接构建 engine 即可。

示例（以 FP16 为例）：

```bash
# ONNX -> TensorRT engine（静态 batch）
trtexec \
  --onnx=model.onnx \
  --saveEngine=model.engine \
  --fp16 \
  --memPoolSize=workspace:4096

# 若需要动态 batch，请在导出 ONNX 时开启动态维度，然后：
trtexec \
  --onnx=model.onnx \
  --saveEngine=model.engine \
  --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640
```

> RF-DETR / YOLO26 的 ONNX 导出方式请参考各自官方仓库的文档；本项目仅负责部署侧的 engine 构建与推理。

**OBB（旋转目标检测）示例**：[RiO-DETR](https://github.com/RicePasteM/RiO-DETR)（如 `rtdetrv2_obb_hgnetv2_s_dota_1_ss.onnx`）的官方 ONNX 输入只有 `images`（1x3x1024x1024），输出为 `labels[B,N]` / `boxes[B,N,5]`（归一化 `cx,cy,w,h,theta`）/ `scores[B,N]`，直接 `trtexec` 转换即可：

```bash
trtexec \
  --onnx=rtdetrv2_obb_hgnetv2_s_dota_1_ss.onnx \
  --saveEngine=rtdetrv2_obb_hgnetv2_s_dota_1_ss.trt \
  --fp16 \
  --memPoolSize=workspace:4096
```

推理时用 `OBBModel`（C++）或 `TRTDETR(task="obb")`（Python），标签文件使用 DOTA 的 15 类（本仓库 `assets/labels/DOTAv1.txt`），测试图 `assets/images/P0173.jpg`。

## 二、官方双输入模型（推荐）

**适用模型**：RT-DETR、D-FINE、DEIM / DEIMv2、LW-DETR、EdgeCrafter 等官方导出脚本会产生 `images` + `orig_target_sizes` 两个输入的模型。

本项目已原生支持这类引擎：后端会识别 4D 图像输入与 `orig_target_sizes` 辅助输入，每帧按图像实际宽高填充 `(W, H)`；预处理按官方方式直接拉伸到模型输入尺寸（无 letterbox 填充），因此后处理可直接使用模型输出的**原图像素坐标**，无需再做反变换。

```bash
trtexec \
  --onnx=model.onnx \
  --saveEngine=model.engine \
  --fp16 \
  --memPoolSize=workspace:4096
```

推理时 `DetectVariant::Auto` 会识别出 `DETRDeploy` 布局；若引擎的输入/输出命名不标准，也可显式指定：

```cpp
option.setDetectVariant(DetectVariant::DETRDeploy);  // C++
```

```python
TRTDETR(..., task="detect", detect_variant="detrdeploy")  # Python，亦可用 rtdetr/dfine/deim/deimv2/lwdetr
```

> 注意：静态 shape 的双输入引擎仍会录制 CUDA Graph，`orig_target_sizes` 的 H2D 拷贝也在图内，每帧只改写 host 端 `(W,H)`；只有动态 shape 引擎才走逐帧 `inferDirect`。预处理仍由 GPU 完成（拉伸，无填充）。

## 三、可选：转为单输入模型

如果希望复用固定分辨率/CUDA Graph 路径，也可以使用本目录的 [`export_onnx.py`](export_onnx.py) 把 postprocessor 中的 `orig_target_sizes` 固定为 `[1.0, 1.0]`（相当于不做原图坐标反变换），导出单输入 ONNX，再由本项目在推理时通过 letterbox 的 `Transform` 映射回原图坐标。

使用步骤：

1. 将 `export_onnx.py` 放到对应模型仓库根目录下（或按 `sys.path.insert` 的相对路径调整位置），保证脚本可以 `from engine.core import YAMLConfig`。
2. 使用官方权重进行导出：

   ```bash
   python export_onnx.py \
     -c configs/dfine/dfine_hgnetv2_l_coco.yml \
     -r path/to/checkpoint.pth \
     --check --simplify
   ```

   参数说明：
   - `-c/--config`：模型对应的 YAML 配置。
   - `-r/--resume`：训练得到的 `.pth` 权重；导出结果会保存为同名 `.onnx`。
   - `--opset`：ONNX opset，默认 18。
   - `--check`：使用 `onnx.checker` 校验模型。
   - `--simplify`：使用 `onnxsim` 简化模型（推荐开启）。

3. 得到 ONNX 后，同样使用 `trtexec` 构建 engine：

   ```bash
   trtexec \
     --onnx=model.onnx \
     --saveEngine=model.engine \
     --fp16 \
     --memPoolSize=workspace:4096
   ```
