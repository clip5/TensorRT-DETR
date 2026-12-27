/**
 * @file backend.cpp
 * @brief TensorRT 推理后端实现
 * @date 2026-10-05
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <stdexcept>

#include "backend.hpp"

namespace trtdetr {

namespace {

/// 大小写不敏感的子串匹配，用于识别 images / orig_target_sizes 等张量名
bool containsNoCase(const std::string& s, const char* sub) {
    std::string lowered;
    lowered.reserve(s.size());
    for (char c : s) lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return lowered.find(sub) != std::string::npos;
}

bool looksLikeOrigSize(const std::string& name, const nvinfer1::Dims& dims) {
    if (containsNoCase(name, "orig") || containsNoCase(name, "size")) return true;
    return dims.nbDims == 2 && dims.d[1] == 2;
}

}  // namespace

TrtBackend::TrtBackend(const std::string& trt_engine_file, const InferConfig& infer_config)
    : infer_config(infer_config) {
    checkCuda(cudaSetDevice(infer_config.device_id), "cudaSetDevice");
    checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    zero_copy_ = SupportsIntegratedZeroCopy(infer_config.device_id);

    // staging 缓冲策略：统一内存 > 集成显卡映射内存 > 锁页内存
    staging_type_ = infer_config.enable_managed_memory ? MemoryType::Managed
                    : (zero_copy_ ? MemoryType::Mapped : MemoryType::Pinned);

    std::string engine_blob;
    ReadBinaryFromFile(trt_engine_file, &engine_blob);

    // 自定义插件库（如 GTR 的 libgla_plugin.so）必须在引擎反序列化前注册；
    // 多个路径用冒号分隔，由 TRTDETR_PLUGIN_PATH 环境变量提供。
    // Python 包导入时会自动把包内插件目录追加到该变量（见 trtdetr/__init__.py），
    // 因此 pip 安装 wheel 后用户无需任何额外配置即可加载 GTR 等自定义插件引擎。
    if (const char* plugin_paths = std::getenv("TRTDETR_PLUGIN_PATH")) {
        std::string paths(plugin_paths);
        size_t start = 0;
        while (start <= paths.size()) {
            size_t end = paths.find(':', start);
            std::string p = paths.substr(start, end == std::string::npos ? std::string::npos : end - start);
            if (!p.empty()) loadPluginLibrary(p);
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }

    manager_ = std::make_unique<TRTManager>();
    manager_->initialize(engine_blob.data(), engine_blob.size());

    queryTensors();
    setupBuffers();

    // 静态引擎（含 orig_target_sizes 等辅助输入）统一录图；动态 shape 无法固定图
    if (!dynamic) captureGraph();
}

std::unique_ptr<TrtBackend> TrtBackend::clone() {
    auto dup          = std::make_unique<TrtBackend>();
    dup->infer_config = infer_config;

    checkCuda(cudaSetDevice(infer_config.device_id), "cudaSetDevice");
    checkCuda(cudaStreamCreate(&dup->stream), "cudaStreamCreate");

    dup->zero_copy_    = zero_copy_;
    dup->staging_type_ = staging_type_;

    dup->manager_ = manager_->clone();

    dup->queryTensors();
    dup->setupBuffers();

    if (!dup->dynamic) dup->captureGraph();
    return dup;
}

TrtBackend::~TrtBackend() {
    if (stream) cudaStreamDestroy(stream);  // 析构中不抛异常
}

void TrtBackend::queryTensors() {
    tensor_infos.clear();
    aux_input_indices_.clear();
    output_indices_.clear();
    image_input_index_ = -1;
    has_orig_size_input_ = false;
    dynamic = false;
    min_shape = make_int4(0, 0, 0, 0);
    max_shape = make_int4(0, 0, 0, 0);

    struct IO {
        std::string        name;
        nvinfer1::Dims     shape;
        nvinfer1::DataType dtype;
        bool               input;
    };

    const int count = manager_->getNbIOTensors();
    std::vector<IO> ios;
    ios.reserve(count);
    for (int i = 0; i < count; ++i) {
        const std::string name = manager_->getIOTensorName(i);
        ios.push_back({name, manager_->getTensorShape(name.c_str()),
                       manager_->getTensorDataType(name.c_str()),
                       manager_->getTensorIOMode(name.c_str()) == nvinfer1::TensorIOMode::kINPUT});
    }

    // 图像输入：优先 4D 且通道为 3，其次名字含 image/input，最后第一个 4D 输入。
    // 官方 RT-DETR/D-FINE/DEIM 引擎还带有 orig_target_sizes 等辅助输入，不能假定输入都在 [0]。
    int first_input = -1, first_4d = -1, named_image = -1;
    for (int i = 0; i < count; ++i) {
        if (!ios[i].input) continue;
        if (first_input < 0) first_input = i;
        const nvinfer1::Dims& d = ios[i].shape;
        if (d.nbDims != 4) continue;
        if (first_4d < 0) first_4d = i;
        if (d.d[1] == 3) {
            image_input_index_ = i;
            break;
        }
        if (named_image < 0 &&
            (containsNoCase(ios[i].name, "image") || containsNoCase(ios[i].name, "input"))) {
            named_image = i;
        }
    }
    if (image_input_index_ < 0) {
        image_input_index_ = named_image >= 0 ? named_image : (first_4d >= 0 ? first_4d : first_input);
    }
    if (image_input_index_ < 0) {
        throw std::runtime_error("Engine has no input tensors");
    }
    if (ios[image_input_index_].shape.nbDims != 4) {
        throw std::runtime_error("Image input tensor must be 4D NCHW: " + ios[image_input_index_].name);
    }
    // 记录图像输入 dtype：fp16 引擎（如 GTR）需要预处理按 fp16 写出
    image_out_dtype_ = (ios[image_input_index_].dtype == nvinfer1::DataType::kHALF) ? 1 : 0;

    // 图像输入：任一维为 -1 即动态引擎，取 profile 的 MIN/MAX 作为运行范围
    nvinfer1::Dims image_shape = ios[image_input_index_].shape;
    if (std::any_of(image_shape.d, image_shape.d + image_shape.nbDims, [](int v) { return v == -1; })) {
        dynamic = true;
        const std::string& name = ios[image_input_index_].name;
        const nvinfer1::Dims min_dims =
            manager_->getProfileShape(name.c_str(), 0, nvinfer1::OptProfileSelector::kMIN);
        image_shape =
            manager_->getProfileShape(name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
        if (min_dims.nbDims == 4) {
            min_shape = make_int4(min_dims.d[0], min_dims.d[1], min_dims.d[2], min_dims.d[3]);
        }
    }
    max_shape = make_int4(image_shape.d[0], image_shape.d[1], image_shape.d[2], image_shape.d[3]);

    for (int i = 0; i < count; ++i) {
        const IO& io = ios[i];
        nvinfer1::Dims shape = io.shape;

        if (io.input && i != image_input_index_) {
            aux_input_indices_.push_back(static_cast<int>(tensor_infos.size()));
            // orig_target_sizes 等辅助输入：按图像批次广播
            if (looksLikeOrigSize(io.name, io.shape)) has_orig_size_input_ = true;
            if (std::any_of(shape.d, shape.d + shape.nbDims, [](int v) { return v == -1; })) {
                dynamic = true;
                shape = manager_->getProfileShape(io.name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
            }
            if (shape.nbDims >= 1 && max_shape.x > 0) shape.d[0] = max_shape.x;
        } else if (!io.input) {
            output_indices_.push_back(static_cast<int>(tensor_infos.size()));
            // 输出张量的 batch 维随输入变化，先按 MAX 预分配
            if (dynamic && shape.nbDims >= 1) shape.d[0] = max_shape.x;
        } else {
            shape = image_shape;
        }

        // 输入用 Device 显存（数据由 kernel 写入）；输出与辅助输入按 staging 策略，
        // 但 GPU 后处理任务（segment/semseg）需要输出常驻显存，跳过整张量 D2H
        const bool is_image_input = io.input && i == image_input_index_;
        const MemoryType mem_type = is_image_input ? MemoryType::Device
                                  : (io.input ? staging_type_
                                              : (infer_config.keep_outputs_on_device ? MemoryType::Device : staging_type_));
        tensor_infos.emplace_back(io.name, shape, io.dtype, io.input, mem_type);
    }

    if (output_indices_.empty()) {
        throw std::runtime_error("Engine has no output tensors");
    }
}

void TrtBackend::setupBuffers() {
    transforms.clear();
    plane_floats_ = max_shape.y * max_shape.z * max_shape.w;
    graph_has_memcpy_ = (staging_type_ == MemoryType::Pinned);
    // fp16 图像输入引擎：预处理按 fp16 写出（ProcessConfig 随 kernel 参数传入）
    infer_config.config.out_dtype = image_out_dtype_;

    if (infer_config.input_shape.has_value()) {
        // 用户固定了输入分辨率：所有图像同尺寸，单张字节数固定
        fixed_input_bytes_ =
            static_cast<size_t>(max_shape.y) * infer_config.input_shape->y * infer_config.input_shape->x;
        transforms.emplace_back();
        transforms.front().stretch = has_orig_size_input_ || infer_config.stretch_preprocess;
        transforms.front().update(infer_config.input_shape->y, infer_config.input_shape->x,
                                  max_shape.w, max_shape.z);
        staging_.allocate(max_shape.x * fixed_input_bytes_);
    } else {
        // 输入分辨率可变：每个批次位一个 Transform；动态引擎按需分配 staging
        transforms.resize(max_shape.x);
        for (auto& tf : transforms) tf.stretch = has_orig_size_input_ || infer_config.stretch_preprocess;
        fixed_input_bytes_ = static_cast<size_t>(plane_floats_);
        if (!dynamic) staging_.allocate(max_shape.x * fixed_input_bytes_);
    }
}

void TrtBackend::captureGraph() {
    // TRT 首次执行会触发内部资源的惰性初始化，必须先跑一遍再开始录图，
    // 否则这些初始化操作会被一并捕获进图中
    for (auto& info : tensor_infos) {
        manager_->setTensorAddress(info.name.c_str(), info.buffer().device());
    }
    if (!manager_->enqueueV3(stream)) {
        throw std::runtime_error("captureGraph: warmup enqueue failed");
    }
    checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(warmup)");

    const bool fixed_shape = infer_config.input_shape.has_value();
    const int src_w = fixed_shape ? infer_config.input_shape->y : max_shape.w;
    const int src_h = fixed_shape ? infer_config.input_shape->x : max_shape.z;

    // 录制一次完整流水线：上传 -> letterbox -> 推理 -> 回传，
    // 之后每帧推理只需改节点参数再重放整张图
    graph_.beginCapture(stream);

    // 上传段：Pinned 策略下产生真实的 memcpy 节点，Managed/Mapped 为空操作
    staging_.hostToDevice(stream);

    // 预处理段：固定分辨率走批量 kernel（单节点），否则逐张录一个 kernel 节点
    if (fixed_shape && !infer_config.cuda_mem) {
        cudaMultiLetterbox(staging_.device(), src_w, src_h, static_cast<size_t>(src_w) * max_shape.y,
                           imageInput().buffer().device(), max_shape.w, max_shape.z,
                           transforms.front().meta, infer_config.config, max_shape.x, stream);
    } else {
        for (int idx = 0; idx < max_shape.x; ++idx) {
            const void* src_ptr = infer_config.cuda_mem
                                      ? nullptr  // cuda_mem 时源指针留待每帧更新
                                      : static_cast<const uint8_t*>(staging_.device()) +
                                            idx * fixed_input_bytes_;
            // 可变分辨率下每张图有独立的 Transform；固定分辨率/显存输入共用一个
            const Transform& tf = (fixed_shape || infer_config.cuda_mem) ? transforms.front() : transforms[idx];
            letterboxOne(src_ptr, src_w, src_h, static_cast<size_t>(src_w) * max_shape.y,
                         idx, tf, stream);
        }
    }

    // 辅助输入段：Pinned 策略下录成 memcpy 节点（每帧改 host 内容即可），
    // Managed/Mapped 为空操作。放在推理段之前保证 TRT 节点读到本帧尺寸。
    for (int idx : aux_input_indices_) {
        tensor_infos[idx].buffer().hostToDevice(stream);
    }

    // 推理段
    if (!manager_->enqueueV3(stream)) {
        throw std::runtime_error("captureGraph: enqueue failed");
    }

    // 回传段：需要主机读取的输出拷回主机（GPU 后处理任务的输出常驻显存，此步为空操作）
    for (auto& info : tensor_infos) {
        if (!info.input) info.buffer().deviceToHost(stream);
    }

    graph_.endCapture(stream);

    // 只有每帧会变化的节点才需要缓存句柄：
    // - cuda_mem：kernel 的源指针逐帧不同
    // - 可变分辨率：memcpy 尺寸与 kernel 参数逐帧不同
    const bool params_vary = infer_config.cuda_mem || !fixed_shape;
    if (params_vary) graph_.initializeNodes();
}

void TrtBackend::inferWithGraph(const std::vector<Image>& inputs) {
    const int num = static_cast<int>(inputs.size());
    if (num < 1 || num > max_shape.x) {
        throw std::invalid_argument("Number of inputs out of range");
    }

    const bool fixed_shape = infer_config.input_shape.has_value();

    if (fixed_shape && !infer_config.cuda_mem) {
        // 同尺寸图像：打包 ->（图内）拷贝 ->（图内）批量 letterbox，节点参数不变
        const size_t row_bytes = static_cast<size_t>(infer_config.input_shape->y) * max_shape.y;
        for (int idx = 0; idx < num; ++idx) {
            std::memcpy(static_cast<uint8_t*>(staging_.host()) + idx * fixed_input_bytes_,
                        inputs[idx].ptr, row_bytes * inputs[idx].height);
        }
    } else if (infer_config.cuda_mem) {
        // 显存输入：逐张更新 letterbox kernel 的源指针参数
        const size_t dst_elem_bytes = (image_out_dtype_ == 1) ? sizeof(__half) : sizeof(float);
        for (int idx = 0; idx < num; ++idx) {
            transforms.front().update(inputs[idx].width, inputs[idx].height, max_shape.w, max_shape.z);
            uint8_t* dst = static_cast<uint8_t*>(imageInput().buffer().device()) + idx * plane_floats_ * dst_elem_bytes;
            // cudaGraphExecKernelNodeSetParams 要求参数地址可写，Image 字段为 const，拷贝到局部变量
            const void* src_ptr = inputs[idx].ptr;
            int src_w = inputs[idx].width;
            int src_h = inputs[idx].height;
            size_t src_pitch = inputs[idx].pitch;
            int dst_w = max_shape.w;
            int dst_h = max_shape.z;
            int4 meta = transforms.front().meta;
            ProcessConfig cfg = infer_config.config;
            void* kernelParams[] = {
                const_cast<void**>(&src_ptr), &src_w, &src_h, &src_pitch, &dst,
                &dst_w, &dst_h, &meta, &cfg};
            graph_.updateKernelNodeParams(idx, kernelParams);
        }
    } else {
        // 可变分辨率 CPU 输入：紧凑打包，更新 memcpy 节点与各 kernel 节点参数
        const std::vector<int> row_bytes = packImages(inputs);

        if (staging_type_ == MemoryType::Pinned) {
            size_t packed = 0;
            for (int idx = 0; idx < num; ++idx) packed += static_cast<size_t>(row_bytes[idx]) * inputs[idx].height;
            graph_.updateMemcpyNodeParams(0, staging_.host(), staging_.device(), packed);
        }

        // 有 memcpy 节点时 kernel 从节点 1 开始，否则从 0 开始
        const int kernel_offset = graph_has_memcpy_ ? 1 : 0;
        const size_t dst_elem_bytes = (image_out_dtype_ == 1) ? sizeof(__half) : sizeof(float);
        uint8_t* dev_base = static_cast<uint8_t*>(staging_.device());
        for (int idx = 0; idx < num; ++idx) {
            transforms[idx].update(inputs[idx].width, inputs[idx].height, max_shape.w, max_shape.z);
            uint8_t* dst = static_cast<uint8_t*>(imageInput().buffer().device()) + idx * plane_floats_ * dst_elem_bytes;
            void* src = dev_base;
            dev_base += static_cast<size_t>(row_bytes[idx]) * inputs[idx].height;

            // kernelParams 指向的地址需可写，Image 字段为 const，拷贝到局部变量
            int src_w = inputs[idx].width;
            int src_h = inputs[idx].height;
            size_t src_pitch = inputs[idx].pitch;
            int dst_w = max_shape.w;
            int dst_h = max_shape.z;
            int4 meta = transforms[idx].meta;
            ProcessConfig cfg = infer_config.config;

            void* kernelParams[] = {
                &src, &src_w, &src_h, &src_pitch, &dst, &dst_w, &dst_h, &meta, &cfg};
            graph_.updateKernelNodeParams(idx + kernel_offset, kernelParams);
        }
    }

    // 尺寸输入每帧不同，先写 host 缓冲；Pinned 策略由图中 memcpy 节点上传
    fillAuxInputs(inputs);

    graph_.launch(stream);
    checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(infer)");

}

void TrtBackend::inferDirect(const std::vector<Image>& inputs) {
    const int num = static_cast<int>(inputs.size());
    const int batch_min = dynamic ? std::max(1, min_shape.x) : max_shape.x;
    if (num < batch_min || num > max_shape.x) {
        throw std::invalid_argument("Number of inputs out of range");
    }

    // 动态引擎：按实际 batch 更新 shape / 地址；静态引擎（可能带辅助输入）只重设地址
    for (auto& info : tensor_infos) {
        if (dynamic) {
            info.shape.d[0] = num;
            info.update();
        }
        manager_->setTensorAddress(info.name.c_str(), info.buffer().device());
        if (dynamic && info.input) manager_->setInputShape(info.name.c_str(), info.shape);
    }

    // orig_target_sizes 等辅助输入按图像尺寸填充并上传
    fillAuxInputs(inputs);
    for (int idx : aux_input_indices_) {
        tensor_infos[idx].buffer().hostToDevice(stream);
    }

    const bool fixed_shape = infer_config.input_shape.has_value();

    if (fixed_shape && !infer_config.cuda_mem) {
        const size_t row_bytes = static_cast<size_t>(infer_config.input_shape->y) * max_shape.y;
        for (int idx = 0; idx < num; ++idx) {
            std::memcpy(static_cast<uint8_t*>(staging_.host()) + idx * fixed_input_bytes_,
                        inputs[idx].ptr, row_bytes * inputs[idx].height);
        }
        staging_.hostToDevice(stream);
        for (int idx = 0; idx < num; ++idx) {
            letterboxOne(static_cast<const uint8_t*>(staging_.device()) + idx * fixed_input_bytes_,
                         infer_config.input_shape->y, infer_config.input_shape->x,
                         row_bytes, idx, transforms.front(), stream);
        }
    } else if (!infer_config.cuda_mem) {
        const std::vector<int> row_bytes = packImages(inputs);
        staging_.hostToDevice(stream);
        uint8_t* dev_base = static_cast<uint8_t*>(staging_.device());
        for (int idx = 0; idx < num; ++idx) {
            letterboxOne(dev_base, inputs[idx].width, inputs[idx].height, inputs[idx].pitch,
                         idx, transforms[idx], stream);
            dev_base += static_cast<size_t>(row_bytes[idx]) * inputs[idx].height;
        }
    } else {
        for (int idx = 0; idx < num; ++idx) {
            letterboxOne(inputs[idx].ptr, inputs[idx].width, inputs[idx].height, inputs[idx].pitch,
                         idx, transforms.front(), stream);
        }
    }

    if (!manager_->enqueueV3(stream)) {
        throw std::runtime_error("inferDirect: enqueue failed");
    }

    for (auto& info : tensor_infos) {
        if (!info.input) info.buffer().deviceToHost(stream);
    }

    checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(infer)");
}

void TrtBackend::fillAuxInputs(const std::vector<Image>& inputs) {
    for (int idx : aux_input_indices_) {
        TensorInfo& info = tensor_infos[idx];
        const nvinfer1::Dims& shape = info.shape;
        // 只识别 (W,H) 形式的尺寸输入；其它辅助输入保持调用方写入的内容
        if (shape.nbDims != 2 || shape.d[1] != 2) continue;

        uint8_t* dst = static_cast<uint8_t*>(info.buffer().host());
        if (!dst) continue;
        const int batch = static_cast<int>(inputs.size());
        switch (info.dtype()) {
            case nvinfer1::DataType::kINT64:
                for (int b = 0; b < batch; ++b) {
                    reinterpret_cast<int64_t*>(dst)[b * 2 + 0] = inputs[b].width;
                    reinterpret_cast<int64_t*>(dst)[b * 2 + 1] = inputs[b].height;
                }
                break;
            case nvinfer1::DataType::kINT32:
                for (int b = 0; b < batch; ++b) {
                    reinterpret_cast<int32_t*>(dst)[b * 2 + 0] = inputs[b].width;
                    reinterpret_cast<int32_t*>(dst)[b * 2 + 1] = inputs[b].height;
                }
                break;
            case nvinfer1::DataType::kFLOAT:
                for (int b = 0; b < batch; ++b) {
                    reinterpret_cast<float*>(dst)[b * 2 + 0] = static_cast<float>(inputs[b].width);
                    reinterpret_cast<float*>(dst)[b * 2 + 1] = static_cast<float>(inputs[b].height);
                }
                break;
            default:
                break;
        }
    }
}

std::vector<int> TrtBackend::packImages(const std::vector<Image>& inputs) {
    // row_bytes 返回单行字节数；整图字节数 = row_bytes * height
    std::vector<int> row_bytes(inputs.size());
    size_t total = 0;
    for (size_t idx = 0; idx < inputs.size(); ++idx) {
        row_bytes[idx] = inputs[idx].pitch;
        total += static_cast<size_t>(row_bytes[idx]) * inputs[idx].height;
    }
    staging_.allocate(total);

    uint8_t* host = static_cast<uint8_t*>(staging_.host());
    for (size_t idx = 0; idx < inputs.size(); ++idx) {
        std::memcpy(host, inputs[idx].ptr, static_cast<size_t>(row_bytes[idx]) * inputs[idx].height);
        host += static_cast<size_t>(row_bytes[idx]) * inputs[idx].height;
    }
    return row_bytes;
}

/// fp16 输出主机视图：kHALF 逐元素转 fp32，每个张量独享一份缓冲（避免 boxes/scores 交错读取互相覆盖），
/// 生命周期挂在 backend 上自动释放。fp32 引擎直接返回原指针。GTR 等 fp16 导出依赖此视图。
float* TrtBackend::hostFloatView(TensorInfo& t) {
    if (t.dtype() != nvinfer1::DataType::kHALF) {
        return static_cast<float*>(t.buffer().host());
    }
    const size_t elems = std::accumulate(t.shape.d, t.shape.d + t.shape.nbDims, size_t{1}, std::multiplies<size_t>());
    // 每个张量独享一份缓冲：boxes/scores/masks 在后处理中交错读取，共享缓冲会互相覆盖
    auto buf = std::make_unique<std::vector<float>>(elems);
    const __half* src = static_cast<const __half*>(t.buffer().host());
    for (size_t i = 0; i < elems; ++i) (*buf)[i] = __half2float(src[i]);
    float* data = buf->data();
    fp16_views_.push_back(std::move(buf));
    return data;
}

void TrtBackend::letterboxOne(const void* src, int src_cols, int src_rows, size_t src_pitch,
                              int batch_idx, const Transform& tf, cudaStream_t cuda_stream) {
    const size_t dst_elem_bytes = (image_out_dtype_ == 1) ? sizeof(__half) : sizeof(float);
    uint8_t* dst = static_cast<uint8_t*>(imageInput().buffer().device()) + batch_idx * plane_floats_ * dst_elem_bytes;
    cudaLetterbox(src, src_cols, src_rows, src_pitch, dst, max_shape.w, max_shape.z,
                  tf.meta, infer_config.config, cuda_stream);
}

void TrtBackend::infer(const std::vector<Image>& inputs) {
    checkCuda(cudaSetDevice(infer_config.device_id), "cudaSetDevice");
    // 静态引擎（含辅助输入）走图重放；动态 shape 只能按帧设定 shape 后直接 enqueue
    if (dynamic) {
        inferDirect(inputs);
    } else {
        inferWithGraph(inputs);
    }
}

}  // namespace trtdetr
