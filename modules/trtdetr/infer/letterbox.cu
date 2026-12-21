/**
 * @file letterbox.cu
 * @brief GPU 端 letterbox 预处理 kernel：等比缩放 + 填充 + CHW 归一化
 * @date 2026-10-05
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#include <cstdint>
#include <cuda_fp16.h>

#include "letterbox.hpp"

namespace trtdetr {

inline __device__ __host__ int ceilDiv(int a, int b) {
    return (a + b - 1) / b;
}

/**
 * 单线程处理一个目标像素：
 * 1. 判断是否落在有效区域内，区域外直接填 border_value；
 * 2. 区域内将目标像素映射回源图做双线性插值；
 * 3. swap_rb 后按 plane 分离的 CHW 布局写出并做 alpha/beta 归一化。
 * Tout 为 float 或 __half：fp16 引擎（如 GTR）的图像输入需要 fp16 预处理输出。
 */
template <typename Tout>
__device__ void letterboxPixel(
    const uint8_t* __restrict__ src, int src_cols, int src_rows, size_t src_pitch,
    Tout* __restrict__ dst, int dst_cols, int dst_rows, int4 meta,
    const ProcessConfig& config, int px, int py) {
    if (px >= dst_cols || py >= dst_rows) return;

    const int valid_w  = meta.x;
    const int valid_h  = meta.y;
    const int offset_x = meta.z;
    const int offset_y = meta.w;

    const bool in_roi =
        px >= offset_x && px < offset_x + valid_w &&
        py >= offset_y && py < offset_y + valid_h;

    float3 pixel = make_float3(config.border_value, config.border_value, config.border_value);

    if (in_roi) {
        // 目标像素中心 -> 源图坐标（浮点）
        const float scale_x = static_cast<float>(src_cols) / valid_w;
        const float scale_y = static_cast<float>(src_rows) / valid_h;
        const float sx = (px - offset_x + 0.5f) * scale_x - 0.5f;
        const float sy = (py - offset_y + 0.5f) * scale_y - 0.5f;

        // 四邻域，夹到源图边界内
        const int x0 = max(0, min(__float2int_rd(sx), src_cols - 1));
        const int y0 = max(0, min(__float2int_rd(sy), src_rows - 1));
        const int x1 = min(x0 + 1, src_cols - 1);
        const int y1 = min(y0 + 1, src_rows - 1);

        const float fx = max(0.0f, min(sx - x0, 1.0f));
        const float fy = max(0.0f, min(sy - y0, 1.0f));

        const uint8_t* row0 = src + y0 * src_pitch;
        const uint8_t* row1 = src + y1 * src_pitch;

        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w10 = fx * (1.0f - fy);
        const float w01 = (1.0f - fx) * fy;
        const float w11 = fx * fy;

        const uint8_t* p00 = row0 + x0 * 3;
        const uint8_t* p10 = row0 + x1 * 3;
        const uint8_t* p01 = row1 + x0 * 3;
        const uint8_t* p11 = row1 + x1 * 3;

        pixel.x = w00 * __ldg(p00)     + w10 * __ldg(p10)     + w01 * __ldg(p01)     + w11 * __ldg(p11);
        pixel.y = w00 * __ldg(p00 + 1) + w10 * __ldg(p10 + 1) + w01 * __ldg(p01 + 1) + w11 * __ldg(p11 + 1);
        pixel.z = w00 * __ldg(p00 + 2) + w10 * __ldg(p10 + 2) + w01 * __ldg(p01 + 2) + w11 * __ldg(p11 + 2);
    }

    if (config.swap_rb) {
        float tmp = pixel.x;
        pixel.x   = pixel.z;
        pixel.z   = tmp;
    }

    const size_t plane = static_cast<size_t>(dst_cols) * dst_rows;
    Tout* out = dst + static_cast<size_t>(py) * dst_cols + px;
    out[0]           = static_cast<Tout>(pixel.x * config.alpha.x + config.beta.x);
    out[plane]       = static_cast<Tout>(pixel.y * config.alpha.y + config.beta.y);
    out[2 * plane]   = static_cast<Tout>(pixel.z * config.alpha.z + config.beta.z);
}

/// 按 config.out_dtype 分发到 fp32 / fp16 实例（0=fp32，1=fp16）。
/// dst_batch_offset 为第 batch 张图在 dst 中的字节偏移（调用方按 dtype 算好）。
__device__ void letterboxDispatch(
    const uint8_t* __restrict__ src, int src_cols, int src_rows, size_t src_pitch,
    uint8_t* __restrict__ dst, size_t dst_batch_offset, int dst_cols, int dst_rows, int4 meta,
    const ProcessConfig& config, int px, int py) {
    if (config.out_dtype == 1) {
        letterboxPixel<__half>(src, src_cols, src_rows, src_pitch,
                              reinterpret_cast<__half*>(dst + dst_batch_offset),
                              dst_cols, dst_rows, meta, config, px, py);
    } else {
        letterboxPixel<float>(src, src_cols, src_rows, src_pitch,
                              reinterpret_cast<float*>(dst + dst_batch_offset),
                              dst_cols, dst_rows, meta, config, px, py);
    }
}

__global__ void letterboxKernel(
    const uint8_t* __restrict__ src, int src_cols, int src_rows, size_t src_pitch,
    uint8_t* __restrict__ dst, int dst_cols, int dst_rows, int4 meta,
    const ProcessConfig config) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    letterboxDispatch(src, src_cols, src_rows, src_pitch, dst, 0, dst_cols, dst_rows, meta, config, px, py);
}

__global__ void letterboxBatchKernel(
    const uint8_t* __restrict__ src, int src_cols, int src_rows, size_t src_pitch,
    uint8_t* __restrict__ dst, int dst_cols, int dst_rows, int4 meta,
    const ProcessConfig config, int num_images) {
    const int batch = blockIdx.z;
    if (batch >= num_images) return;
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;

    const size_t src_image_bytes = static_cast<size_t>(src_rows) * src_pitch;
    const size_t dst_image_elems = static_cast<size_t>(dst_rows) * dst_cols * 3;
    const size_t elem_bytes     = (config.out_dtype == 1) ? sizeof(__half) : sizeof(float);
    letterboxDispatch(src + batch * src_image_bytes, src_cols, src_rows, src_pitch, dst,
                     batch * dst_image_elems * elem_bytes, dst_cols, dst_rows, meta, config, px, py);
}

void Transform::update(int src_width, int src_height, int dst_width, int dst_height) {
    // 尺寸未变化时直接复用上次结果，避免每帧重复计算
    if (src_width == last_src_width_ && src_height == last_src_height_) return;
    last_src_width_  = src_width;
    last_src_height_ = src_height;

    // 官方 DETR 双输入导出（images + orig_target_sizes）使用直接拉伸，
    // 无填充；模型输出的原图像素坐标才与预处理保持一致。
    if (stretch) {
        meta  = make_int4(dst_width, dst_height, 0, 0);
        scale = 0.0f;
        return;
    }

    // 取宽高缩放比中较小者以保持纵横比；居中放置，四周均匀填充
    scale = std::min(static_cast<float>(dst_width) / src_width,
                     static_cast<float>(dst_height) / src_height);
    const int valid_w  = static_cast<int>(roundf(scale * src_width));
    const int valid_h  = static_cast<int>(roundf(scale * src_height));
    const int offset_x = (dst_width - valid_w) / 2;
    const int offset_y = (dst_height - valid_h) / 2;
    meta = make_int4(valid_w, valid_h, offset_x, offset_y);
}

void Transform::apply(float x, float y, float* transformed_x, float* transformed_y) const {
    // 逆变换：先减去填充偏移，再除以缩放比例，还原到原始图像坐标系
    *transformed_x = (x - meta.z) / scale;
    *transformed_y = (y - meta.w) / scale;
}

void cudaLetterbox(const void* src, int src_cols, int src_rows, size_t src_pitch,
                   void* dst, int dst_cols, int dst_rows, int4 meta,
                   ProcessConfig config, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(ceilDiv(dst_cols, block.x), ceilDiv(dst_rows, block.y));
    letterboxKernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t*>(src), src_cols, src_rows, src_pitch,
        static_cast<uint8_t*>(dst), dst_cols, dst_rows, meta, config);
}

void cudaMultiLetterbox(const void* src, int src_cols, int src_rows, size_t src_pitch,
                        void* dst, int dst_cols, int dst_rows, int4 meta,
                        ProcessConfig config, int num_images, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(ceilDiv(dst_cols, block.x), ceilDiv(dst_rows, block.y), num_images);
    letterboxBatchKernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t*>(src), src_cols, src_rows, src_pitch,
        static_cast<uint8_t*>(dst), dst_cols, dst_rows, meta, config, num_images);
}

}  // namespace trtdetr
