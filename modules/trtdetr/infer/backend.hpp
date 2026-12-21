/**
 * @file backend.hpp
 * @brief TensorRT 推理后端：引擎加载、预处理调度、动态 shape 处理与 CUDA Graph 重放
 * @date 2026-10-05
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#pragma once

#include <NvInferRuntime.h>

#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "core/buffer.hpp"
#include "core/core.hpp"
#include "letterbox.hpp"
#include "trtdetr.hpp"
#include "utils/common.hpp"

namespace trtdetr {

/**
 * @brief TensorRT 推理后端
 *
 * 生命周期：
 *   1. 构造时加载引擎并枚举 IO 张量，推断输入批次上限（max_shape.x）与
 *      模型输入分辨率（max_shape.w/z = 宽/高，y = 通道数）；
 *   2. 静态 shape 引擎额外做一次预热并捕获 CUDA Graph（letterbox -> 推理 -> 回传），
 *      后续推理仅更新图节点参数后重放；
 *   3. 动态 shape 引擎每次按实际 batch 重新设定 shape 并直接 enqueue。
 */
class TrtBackend {
public:
    TrtBackend(const std::string& trt_engine_file, const InferConfig& infer_config);
    TrtBackend() = default;
    ~TrtBackend();

    /// 共享引擎、新建 context 与 stream 的浅拷贝（多线程推理用）
    std::unique_ptr<TrtBackend> clone();

    /// 对一批图像执行预处理 + 推理 + 输出回传（异步，动态路径末尾同步）
    void infer(const std::vector<Image>& inputs);

    cudaStream_t            stream;        // < CUDA 流
    InferConfig             infer_config;  // < 推理选项
    std::vector<TensorInfo> tensor_infos;  // < IO 张量信息（按引擎枚举顺序，输入不保证在 [0]）
    std::vector<Transform>  transforms;    // < 每个批次位的坐标变换
    int4                    min_shape = make_int4(0, 0, 0, 0);  // < 动态引擎的最小 profile (batch, C, H, W)
    int4                    max_shape = make_int4(0, 0, 0, 0);  // < 最大 profile / 静态 shape (x=batch, y=C, z=H, w=W)
    bool                    dynamic = false;                    // < 引擎是否为动态 batch/shape

    // 多输入引擎（如 RT-DETR/D-FINE/DEIM 的 images + orig_target_sizes）：
    // image_input_index_ 指向 4D 图像输入，aux_input_indices_ 存放其余辅助输入，
    // output_indices_ 存放所有输出张量在 tensor_infos 中的下标。
    int              image_input_index_ = -1;
    std::vector<int> aux_input_indices_;
    std::vector<int> output_indices_;
    bool             has_orig_size_input_ = false;

    TensorInfo& imageInput() { return tensor_infos[image_input_index_]; }
    TensorInfo& outputAt(size_t i) { return tensor_infos[output_indices_[i]]; }
    size_t      numOutputs() const { return output_indices_.size(); }
    bool        hasAuxInputs() const { return !aux_input_indices_.empty(); }

    /// fp16 输出主机视图：kHALF 逐元素转 fp32（每张量独享缓冲，生命周期随 backend 析构）；
    /// 其余 dtype 直接返回原始 host 指针。GTR 等 fp16 导出的引擎依赖此视图读 boxes/scores。
    float* hostFloatView(TensorInfo& t);

private:
    /// 枚举 IO 张量，填充 tensor_infos 与 min/max_shape、dynamic 标志
    void queryTensors();

    /// 分配输入 staging 缓冲并准备 transforms
    void setupBuffers();

    /// 预热 + 捕获 CUDA Graph（仅静态引擎）
    void captureGraph();

    /// 静态引擎推理路径：更新图节点参数后重放
    void inferWithGraph(const std::vector<Image>& inputs);

    /// 动态引擎推理路径：setInputShape + 直接 enqueue
    void inferDirect(const std::vector<Image>& inputs);

    /// 把一批 CPU 图像打包进 staging 缓冲，返回各图行字节数
    std::vector<int> packImages(const std::vector<Image>& inputs);

    /// 对第 idx 批执行 letterbox kernel
    void letterboxOne(const void* src, int src_cols, int src_rows, size_t src_pitch,
                      int batch_idx, const Transform& tf, cudaStream_t stream);

    /// 把每张原图尺寸写入辅助输入（orig_target_sizes 等）的主机缓冲
    void fillAuxInputs(const std::vector<Image>& inputs);

    std::unique_ptr<TRTManager> manager_;  // < 引擎三件套
    CudaGraph        graph_;               // < 静态引擎的推理图
    Buffer           staging_;             // < CPU 输入 staging（Pinned/Mapped/Managed）
    MemoryType       staging_type_ = MemoryType::Pinned;  // < staging 缓冲策略
    bool             zero_copy_ = false;   // < 集成显卡零拷贝支持
    bool             graph_has_memcpy_ = false;  // < 捕获图中是否包含 staging->device 拷贝节点
    size_t           fixed_input_bytes_ = 0;     // < input_shape 固定时单张图像字节数
    int              plane_floats_ = 0;          // < 单批模型输入元素数 C*H*W
    int              image_out_dtype_ = 0;        // < 图像输入 dtype：0=fp32，1=fp16（GTR 等 fp16 引擎）
    std::vector<std::unique_ptr<std::vector<float>>> fp16_views_;  // < fp16 输出转 fp32 的视图（每张量一份，析构自动释放）
};

}  // namespace trtdetr
