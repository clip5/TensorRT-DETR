# 性能测试

## 内部 Profiler 延迟（EdgeCrafter）

测试环境：RTX 4070 Ti SUPER，batch = 1，FP16 TensorRT engine，模型输入 640×640。下表统计的是 C++ 库内部推理耗时，不包含 Python 端结果转换与可视化。

| 任务 | 模型 | 吞吐 (QPS) | CPU 延迟 | GPU 延迟 |
| --- | --- | --- | --- | --- |
| 检测 | ecdet_s | 239 | 4.18 ms | 4.16 ms |
| 分割 | ecseg_s | 115 | 8.73 ms | 8.72 ms |
| 姿态 | ecpose_s | 255 | 3.92 ms | 3.91 ms |
| 旋转框 | rtdetrv2_obb_hgnetv2_s | 413 | 2.42 ms | 2.40 ms |

## 全流程对比（GTR-S）

测试环境：RTX 4070 Ti SUPER，batch = 1，输入图 `assets/images/bus.jpg`（810×1080），GTR-S FP16 engine，预热 20 次、统计 100 次。统计范围为**从解码后的 BGR 图像到最终 CPU 结果**，包含预处理、H2D、推理、后处理与结果回传/转换，不包含可视化绘图。

原版 GTR 仓库的 TensorRT 示例使用 CPU OpenCV/numpy 预处理，本项目使用 GPU 预处理；为区分“端到端实现差异”和“推理/后处理本身差异”，下表同时列出原版的 CPU 预处理（原仓库实际实现）和统一的 GPU 预处理（上传原图 + CUDA 缩放归一化）两种口径：

| 任务 | 模型输入 | 本项目 (ms / QPS) | 原版 GTR TRT CPU 预处理 (ms) | 原版 GTR TRT GPU 预处理 (ms / QPS) | 原版 PyTorch FP16 CPU 预处理 (ms) | 原版 PyTorch FP16 GPU 预处理 (ms) | 原版 PyTorch FP32 GPU 预处理 (ms) | 加速（vs TRT GPU / PT FP16 GPU） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 检测 | 640×640 | 2.112 / 473.5 | 14.275 | 3.016 / 331.6 | 38.504 | 25.773 | 25.737 | 1.43× / 12.20× |
| 分割 | 640×640 | 5.366 / 186.4 | 14.865 | 5.919 / 168.9 | 40.724 | 30.810 | 31.495 | 1.10× / 5.74× |
| 姿态 | 640×640 | 2.296 / 435.5 | 12.667 | 3.303 / 302.8 | 37.236 | 27.126 | 27.362 | 1.44× / 11.82× |
| 旋转框 | 1024×1024 | 3.246 / 308.1 | 25.482 | 4.256 / 235.0 | 54.378 | 30.851 | 29.529 | 1.31× / 9.50× |
| 语义分割 | 1024×1024 | 3.880 / 257.7 | 24.139 | 3.810 / 262.5 | 37.910 | 17.568 | 18.299 | 0.98× / 4.53× |
| 深度估计 | 640×640 | 2.905 / 344.2 | 12.806 | 3.335 / 299.9 | 30.115 | 19.950 | 21.848 | 1.15× / 6.87× |

> - 预处理单独耗时（含 H2D）：原版 CPU 预处理约 9.5–21.7 ms；等效 GPU 预处理约 0.41–0.43 ms。因此 CPU 预处理口径反映真实端到端差距，GPU 预处理口径用于公平比较推理、后处理与结果转换。
> - 原版 GTR 的 TensorRT 目录仅提供 `TRTRunner` 和 semseg/depth demo，没有检测 / 分割 / 姿态 / 旋转框的完整部署入口；表中“原版 GTR TRT”按与本项目相同的流程边界补齐了预处理、结果回传和等价后处理转换。

## 复现方法（Profile 延迟）

初始化时开启 `profile=True`，连续推理后调用 `model.profile()` 获取吞吐与延迟统计：

```python
from trtdetr import TRTDETR

model = TRTDETR("model.engine", task="detect", profile=True)
for _ in range(200):
    model.predict("assets/images/bus.jpg")
print(model.profile())
```

`examples/python/*/*.py` 示例脚本同样开启了 `profile=True`，运行结束会打印吞吐与 CPU / GPU 延迟。
