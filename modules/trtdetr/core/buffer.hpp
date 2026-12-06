/**
 * @file buffer.hpp
 * @brief 推理用内存缓冲：统一 Buffer 按 MemoryType 选择分配策略
 * @date 2026-10-05
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#pragma once

#include <NvInferRuntime.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

#include "core/core.hpp"  // checkCuda

namespace trtdetr {

/**
 * @brief 内存策略
 *
 * - Device:   仅显存。输入张量使用（图像数据经 GPU kernel 写入）。
 * - Pinned:   锁页主机内存 + 独立显存，需要显式异步拷贝（默认输出策略）。
 * - Managed:  CUDA 统一内存，主机/设备同一指针，无需显式拷贝。
 * - Mapped:   锁页主机内存映射到设备地址空间（集成显卡零拷贝）。
 */
enum class MemoryType {
    Device,
    Pinned,
    Managed,
    Mapped,
};

/**
 * @brief 单一缓冲区类，构造/分配时按 MemoryType 选择 cuda API
 *
 * 与四类虚继承方案不同：一块缓冲只暴露 host()/device() 两个视图，
 * hostToDevice/deviceToHost 内部按策略决定是真正拷贝还是 no-op。
 */
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(MemoryType type) : type_(type) {}

    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept { steal(std::move(other)); }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            release();
            steal(std::move(other));
        }
        return *this;
    }

    ~Buffer() { release(); }

    /// 按 bytes_ 分配内存（重复调用会先释放旧内存）
    void allocate(size_t bytes) {
        if (bytes == 0) {
            release();
            return;
        }
        // Device 策略只有 device_ 视图（host_ 恒为空），这里必须同时判断 device_，
        // 否则动态推理每帧都会重复 cudaMalloc。
        if (bytes == bytes_ && (host_ != nullptr || device_ != nullptr)) return;
        release();
        bytes_ = bytes;
        switch (type_) {
            case MemoryType::Device:
                checkCuda(cudaMalloc(&device_, bytes_), "cudaMalloc");
                break;
            case MemoryType::Pinned:
                checkCuda(cudaMallocHost(&host_, bytes_), "cudaMallocHost");
                checkCuda(cudaMalloc(&device_, bytes_), "cudaMalloc");
                break;
            case MemoryType::Managed:
                checkCuda(cudaMallocManaged(&unified_, bytes_), "cudaMallocManaged");
                host_   = unified_;
                device_ = unified_;
                break;
            case MemoryType::Mapped:
                checkCuda(cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped), "cudaHostAlloc");
                checkCuda(cudaHostGetDevicePointer(&device_, host_, 0), "cudaHostGetDevicePointer");
                break;
        }
    }

    void free() { release(); }

    void* device() { return device_; }
    void* host() { return host_; }
    size_t size() const { return bytes_; }
    MemoryType type() const { return type_; }

    /// 主机 -> 设备；Managed/Mapped 无需拷贝
    void hostToDevice(cudaStream_t stream = nullptr) {
        if (type_ == MemoryType::Pinned) {
            checkCuda(cudaMemcpyAsync(device_, host_, bytes_, cudaMemcpyHostToDevice, stream), "hostToDevice");
        }
    }

    /// 设备 -> 主机；Managed/Mapped 无需拷贝
    void deviceToHost(cudaStream_t stream = nullptr) {
        if (type_ == MemoryType::Pinned) {
            checkCuda(cudaMemcpyAsync(host_, device_, bytes_, cudaMemcpyDeviceToHost, stream), "deviceToHost");
        }
    }

private:
    void release() {
        switch (type_) {
            case MemoryType::Device:
                if (device_) cudaFree(device_);
                break;
            case MemoryType::Pinned:
                if (host_) cudaFreeHost(host_);
                if (device_) cudaFree(device_);
                break;
            case MemoryType::Managed:
                if (unified_) cudaFree(unified_);
                break;
            case MemoryType::Mapped:
                if (host_) cudaFreeHost(host_);
                break;
        }
        host_ = device_ = unified_ = nullptr;
        bytes_ = 0;
    }

    void steal(Buffer&& other) noexcept {
        type_    = other.type_;
        host_    = other.host_;
        device_  = other.device_;
        unified_ = other.unified_;
        bytes_   = other.bytes_;
        other.host_ = other.device_ = other.unified_ = nullptr;
        other.bytes_ = 0;
    }

    MemoryType type_ = MemoryType::Pinned;
    void*  host_    = nullptr;  // Pinned/Mapped/Managed 的主机视图
    void*  device_  = nullptr;  // 全部策略的设备视图
    void*  unified_ = nullptr;  // Managed 的原始分配指针（只此一份，单独释放）
    size_t bytes_   = 0;
};

/**
 * @brief 张量元信息 + 关联缓冲区
 */
struct TensorInfo {
    std::string    name;    // < 张量名
    nvinfer1::Dims shape;  // < 形状
    bool           input;  // < 是否为输入张量

    nvinfer1::DataType dtype() const { return dtype_; }
    size_t bytes() const { return bytes_; }

    Buffer& buffer() { return buffer_; }
    const Buffer& buffer() const { return buffer_; }

    TensorInfo(std::string tensor_name, const nvinfer1::Dims& dims,
               nvinfer1::DataType dtype, bool is_input, MemoryType mem_type)
        : name(std::move(tensor_name)), shape(dims), input(is_input),
          dtype_(dtype), buffer_(Buffer(mem_type)) {
        update();
    }

    /// 形状变化后重算字节数并重新分配
    void update() {
        bytes_ = std::accumulate(shape.d, shape.d + shape.nbDims, size_t{1},
                                 std::multiplies<size_t>()) *
                 dtypeBytes(dtype_);
        buffer_.allocate(bytes_);
    }

private:
    static size_t dtypeBytes(nvinfer1::DataType dtype) {
        switch (dtype) {
            case nvinfer1::DataType::kINT64: return 8;
            case nvinfer1::DataType::kINT32:
            case nvinfer1::DataType::kFLOAT: return 4;
            case nvinfer1::DataType::kHALF:  return 2;
            case nvinfer1::DataType::kBOOL:
            case nvinfer1::DataType::kUINT8:
            case nvinfer1::DataType::kINT8:
            case nvinfer1::DataType::kFP8:   return 1;
            default:                         return 0;
        }
    }

    nvinfer1::DataType dtype_;
    size_t bytes_ = 0;
    Buffer buffer_;
};

}  // namespace trtdetr
