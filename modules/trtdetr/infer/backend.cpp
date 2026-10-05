/**
 * @file backend.cpp
 * @brief TensorRT 推理后端实现
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 TensorRT-DETR Authors. All Rights Reserved.
 */

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backend.hpp"

namespace trtdetr {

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

    manager_ = std::make_unique<TRTManager>();
    manager_->initialize(engine_blob.data(), engine_blob.size());

    queryTensors();
    setupBuffers();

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
    if (stream) checkCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
}

void TrtBackend::queryTensors() {
    tensor_infos.clear();
    dynamic = false;

    const int count = manager_->getNbIOTensors();
    for (int i = 0; i < count; ++i) {
        const std::string name = manager_->getIOTensorName(i);
        nvinfer1::Dims shape = manager_->getTensorShape(name.c_str());
        const nvinfer1::DataType dtype = manager_->getTensorDataType(name.c_str());
        const bool is_input =
            manager_->getTensorIOMode(name.c_str()) == nvinfer1::TensorIOMode::kINPUT;

        if (is_input) {
            // 任一维为 -1 即动态引擎，取 profile 的 MIN/MAX 作为运行范围
            dynamic = std::any_of(shape.d, shape.d + shape.nbDims,
                                  [](int v) { return v == -1; });
            if (dynamic) {
                const nvinfer1::Dims min_dims =
                    manager_->getProfileShape(name.c_str(), 0, nvinfer1::OptProfileSelector::kMIN);
                min_shape = make_int4(min_dims.d[0], min_dims.d[1], min_dims.d[2], min_dims.d[3]);
                shape = manager_->getProfileShape(name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
            }
            max_shape = make_int4(shape.d[0], shape.d[1], shape.d[2], shape.d[3]);
        } else if (dynamic) {
            // 输出张量的 batch 维随输入变化，先按 MAX 预分配
            shape.d[0] = max_shape.x;
        }

        // 输入用 Device 显存（数据由 kernel 写入）；输出按 staging 策略
        tensor_infos.emplace_back(name, shape, dtype, is_input,
                                  is_input ? MemoryType::Device : staging_type_);
    }
}

void TrtBackend::setupBuffers() {
    transforms.clear();
    plane_floats_ = max_shape.y * max_shape.z * max_shape.w;

    if (infer_config.input_shape.has_value()) {
        // 用户固定了输入分辨率：所有图像同尺寸，单张字节数固定
        fixed_input_bytes_ =
            static_cast<size_t>(max_shape.y) * infer_config.input_shape->y * infer_config.input_shape->x;
        transforms.emplace_back();
        transforms.front().update(infer_config.input_shape->y, infer_config.input_shape->x,
                                  max_shape.w, max_shape.z);
        staging_.allocate(max_shape.x * fixed_input_bytes_);
    } else {
        // 输入分辨率可变：每个批次位一个 Transform；动态引擎按需分配 staging
        transforms.resize(max_shape.x);
        if (!dynamic) staging_.allocate(max_shape.x * static_cast<size_t>(max_shape.y) *
                                        max_shape.w * max_shape.z);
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
                           tensor_infos.front().buffer().device(), max_shape.w, max_shape.z,
                           transforms.front().meta, infer_config.config, max_shape.x, stream);
    } else {
        for (int idx = 0; idx < max_shape.x; ++idx) {
            const void* src_ptr = infer_config.cuda_mem
                                      ? nullptr  // cuda_mem 时源指针留待每帧更新
                                      : static_cast<const uint8_t*>(staging_.device()) +
                                            idx * fixed_input_bytes_;
            letterboxOne(src_ptr, src_w, src_h, static_cast<size_t>(src_w) * max_shape.y,
                         idx, transforms.front(), stream);
        }
    }

    // 推理段
    if (!manager_->enqueueV3(stream)) {
        throw std::runtime_error("captureGraph: enqueue failed");
    }

    // 回传段：所有输出张量拷回主机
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
        for (int idx = 0; idx < num; ++idx) {
            transforms.front().update(inputs[idx].width, inputs[idx].height, max_shape.w, max_shape.z);
            float* dst = static_cast<float*>(tensor_infos.front().buffer().device()) + idx * plane_floats_;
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

        uint8_t* dev_base = static_cast<uint8_t*>(staging_.device());
        for (int idx = 0; idx < num; ++idx) {
            transforms[idx].update(inputs[idx].width, inputs[idx].height, max_shape.w, max_shape.z);
            float* dst = static_cast<float*>(tensor_infos.front().buffer().device()) + idx * plane_floats_;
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
            graph_.updateKernelNodeParams(idx + 1, kernelParams);  // +1 跳过 memcpy 节点
        }
    }

    graph_.launch(stream);
    checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(infer)");
}

void TrtBackend::inferDirect(const std::vector<Image>& inputs) {
    const int num = static_cast<int>(inputs.size());
    if (num < min_shape.x || num > max_shape.x) {
        throw std::invalid_argument("Number of inputs out of range");
    }

    // 更新各张量 batch 维并重新设定 shape / 地址
    for (auto& info : tensor_infos) {
        info.shape.d[0] = num;
        info.update();
        manager_->setTensorAddress(info.name.c_str(), info.buffer().device());
        if (info.input) manager_->setInputShape(info.name.c_str(), info.shape);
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

void TrtBackend::letterboxOne(const void* src, int src_cols, int src_rows, size_t src_pitch,
                              int batch_idx, const Transform& tf, cudaStream_t cuda_stream) {
    float* dst = static_cast<float*>(tensor_infos.front().buffer().device()) + batch_idx * plane_floats_;
    cudaLetterbox(src, src_cols, src_rows, src_pitch, dst, max_shape.w, max_shape.z,
                  tf.meta, infer_config.config, cuda_stream);
}

void TrtBackend::infer(const std::vector<Image>& inputs) {
    checkCuda(cudaSetDevice(infer_config.device_id), "cudaSetDevice");
    if (dynamic) {
        inferDirect(inputs);
    } else {
        inferWithGraph(inputs);
    }
}

}  // namespace trtdetr
