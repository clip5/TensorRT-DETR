# Performance Benchmarks

## Internal Profiler Latency (EdgeCrafter)

Environment: RTX 4070 Ti SUPER, batch = 1, FP16 TensorRT engine, model input 640×640. The numbers below measure C++ library internals only; Python-side result conversion and visualization are excluded.

| Task | Model | Throughput (QPS) | CPU Latency | GPU Latency |
| --- | --- | --- | --- | --- |
| Detect | ecdet_s | 239 | 4.18 ms | 4.16 ms |
| Segment | ecseg_s | 115 | 8.73 ms | 8.72 ms |
| Pose | ecpose_s | 255 | 3.92 ms | 3.91 ms |
| OBB | rtdetrv2_obb_hgnetv2_s | 413 | 2.42 ms | 2.40 ms |

## Full-Process Comparison (GTR-S)

Environment: RTX 4070 Ti SUPER, batch = 1, input `assets/images/bus.jpg` (810×1080), GTR-S FP16 engine, 20 warmup runs and 100 measured runs. Each pipeline is measured **from the decoded BGR image to the final CPU result**, including preprocessing, H2D, inference, postprocessing, and result transfer/conversion; visualization rendering is excluded.

The original GTR TensorRT demos use CPU OpenCV/numpy preprocessing, while this project uses GPU preprocessing. To separate the end-to-end implementation gap from the inference/postprocessing difference, the table lists both the original CPU preprocessing (as shipped) and an equivalent GPU preprocessing path (upload raw image + CUDA resize/normalize):

| Task | Model input | This project (ms / QPS) | Original GTR TRT CPU preprocess (ms) | Original GTR TRT GPU preprocess (ms / QPS) | Original PyTorch FP16 CPU preprocess (ms) | Original PyTorch FP16 GPU preprocess (ms) | Original PyTorch FP32 GPU preprocess (ms) | Speedup (vs TRT GPU / PT FP16 GPU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Detect | 640×640 | 2.112 / 473.5 | 14.275 | 3.016 / 331.6 | 38.504 | 25.773 | 25.737 | 1.43× / 12.20× |
| Segment | 640×640 | 5.366 / 186.4 | 14.865 | 5.919 / 168.9 | 40.724 | 30.810 | 31.495 | 1.10× / 5.74× |
| Pose | 640×640 | 2.296 / 435.5 | 12.667 | 3.303 / 302.8 | 37.236 | 27.126 | 27.362 | 1.44× / 11.82× |
| OBB | 1024×1024 | 3.246 / 308.1 | 25.482 | 4.256 / 235.0 | 54.378 | 30.851 | 29.529 | 1.31× / 9.50× |
| Semseg | 1024×1024 | 3.880 / 257.7 | 24.139 | 3.810 / 262.5 | 37.910 | 17.568 | 18.299 | 0.98× / 4.53× |
| Depth | 640×640 | 2.905 / 344.2 | 12.806 | 3.335 / 299.9 | 30.115 | 19.950 | 21.848 | 1.15× / 6.87× |

> - Standalone preprocessing (including H2D): original CPU preprocessing takes about 9.5–21.7 ms; equivalent GPU preprocessing takes about 0.41–0.43 ms. The CPU-preprocess column reflects the real end-to-end gap, while the GPU-preprocess column compares inference, postprocessing, and result conversion on equal footing.
> - The original GTR TensorRT directory only ships `TRTRunner` and semseg/depth demos, without a complete deployment entry for detect / segment / pose / OBB. The "Original GTR TRT" columns therefore add equivalent preprocessing, result transfer, and postprocessing conversion so both sides share the same process boundary.

## Reproducing (Profile Latency)

Initialize with `profile=True`, run inference repeatedly, then call `model.profile()` to get throughput and latency statistics:

```python
from trtdetr import TRTDETR

model = TRTDETR("model.engine", task="detect", profile=True)
for _ in range(200):
    model.predict("assets/images/bus.jpg")
print(model.profile())
```

The `examples/python/*/*.py` scripts also enable `profile=True` and print throughput and CPU / GPU latency at the end of the run.
