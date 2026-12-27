# Examples

本目录包含 TensorRT-DETR 的示例资源和测试入口。

## 目录结构

```text
examples/
├── cpp/                 # C++ 示例源码
│   ├── detect/
│   ├── segment/
│   ├── pose/
│   ├── obb/
│   └── mutli_thread/
├── python/              # Python 示例源码
│   ├── detect/
│   ├── segment/
│   ├── pose/
│   ├── obb/
│   └── mutli_thread/
├── nndeploy/            # nndeploy 工作流示例
└── VideoPipe/           # VideoPipe 集成示例
```

任务目录保留模型、图片、标签和输出目录；源码统一放在 `examples/cpp` 和 `examples/python`。

> 目前示例覆盖 `detect` / `segment` / `pose` / `obb` / `mutli_thread`；`semseg` / `depth` / `classify` 暂无独立示例脚本，可直接使用 `TRTDETR` Python API（语义分割 / 深度估计用法见 [assets/export/gtr.md](../assets/export/gtr.md)）。

## C++ 示例编译

推荐从仓库根目录统一编译：

```bash
cmake -S . -B build -DTRT_PATH=/path/to/tensorrt -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc) --config Release --target detect segment pose obb mutli_thread
```

也可以只开启部分示例：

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


## Python 示例

需要先构建并安装 Python 包：

```bash
cmake -S . -B build -DTRT_PATH=/path/to/tensorrt -DBUILD_PYTHON=ON
cmake --build build -j$(nproc) --config Release
pip install dist/trtdetr-*.whl
```

然后在对应任务目录执行 Python 示例，例如：

```bash
cd examples/detect
python ../python/detect/detect.py -e models/model.engine -i images -o output -l labels.txt
```
