/**
 * @file postprocess.cu
 * @brief GPU 后处理 kernel：语义分割 argmax 与实例分割 mask 行筛选
 * @date 2026-12-27
 *
 * @copyright Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#include <cstdint>
#include <cuda_fp16.h>

#include "core/core.hpp"
#include "postprocess.hpp"

namespace trtdetr {

namespace {

template <typename T>
__device__ __forceinline__ float loadAsFloat(const T* ptr) {
    return static_cast<float>(*ptr);
}

template <>
__device__ __forceinline__ float loadAsFloat<__half>(const __half* ptr) {
    return __half2float(*ptr);
}

template <typename T>
__global__ void semSegArgmaxKernel(const T* __restrict__ logits,
                                   int* __restrict__ labels,
                                   int num_classes, int pixels) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels) return;

    float best_value = loadAsFloat(logits + p);
    int   best_class = 0;
    for (int c = 1; c < num_classes; ++c) {
        const float value = loadAsFloat(logits + static_cast<size_t>(c) * pixels + p);
        if (value > best_value) {
            best_value = value;
            best_class = c;
        }
    }
    labels[p] = best_class;
}

template <typename T>
__global__ void selectMasksKernel(const T* __restrict__ masks,
                                  const int* __restrict__ selected_indices,
                                  int total, int plane, float* __restrict__ dst) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int row = tid / plane;
    const int pixel = tid - row * plane;
    const int src_row = selected_indices[row];
    dst[tid] = loadAsFloat(masks + static_cast<size_t>(src_row) * plane + pixel);
}

__global__ void halfToFloatKernel(const __half* __restrict__ src,
                                  float* __restrict__ dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __half2float(src[i]);
}

__global__ void resizeBinaryMasksKernel(const float* __restrict__ masks,
                                        int64_t total, int64_t dst_plane,
                                        int mask_height, int mask_width,
                                        int crop_x, int crop_y,
                                        int crop_width, int crop_height,
                                        int dst_height, int dst_width,
                                        uint8_t* __restrict__ dst) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int64_t row = tid / dst_plane;
    const int64_t rem = tid - row * dst_plane;
    const int y = static_cast<int>(rem / dst_width);
    const int x = static_cast<int>(rem - static_cast<int64_t>(y) * dst_width);

    // OpenCV INTER_LINEAR 的半像素中心映射
    const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(crop_width) /
                         static_cast<float>(dst_width) - 0.5f;
    const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(crop_height) /
                         static_cast<float>(dst_height) - 0.5f;

    const int   fx_floor = static_cast<int>(floorf(sx));
    const int   fy_floor = static_cast<int>(floorf(sy));
    const float fx = sx - static_cast<float>(fx_floor);
    const float fy = sy - static_cast<float>(fy_floor);

    const int x0 = min(max(fx_floor, 0), crop_width - 1);
    const int x1 = min(max(fx_floor + 1, 0), crop_width - 1);
    const int y0 = min(max(fy_floor, 0), crop_height - 1);
    const int y1 = min(max(fy_floor + 1, 0), crop_height - 1);

    const float* plane = masks + row * static_cast<int64_t>(mask_height) * mask_width;
    const float v00 = plane[static_cast<size_t>(crop_y + y0) * mask_width + (crop_x + x0)];
    const float v10 = plane[static_cast<size_t>(crop_y + y0) * mask_width + (crop_x + x1)];
    const float v01 = plane[static_cast<size_t>(crop_y + y1) * mask_width + (crop_x + x0)];
    const float v11 = plane[static_cast<size_t>(crop_y + y1) * mask_width + (crop_x + x1)];

    const float top = v00 + (v10 - v00) * fx;
    const float bot = v01 + (v11 - v01) * fx;
    const float val = top + (bot - top) * fy;
    dst[tid] = val >= 0.5f ? 1 : 0;
}

}  // namespace

void cudaSemSegArgmax(const void* logits, bool is_half, int num_classes, int pixels,
                      int* labels, cudaStream_t stream) {
    constexpr int block = 256;
    const int grid = (pixels + block - 1) / block;
    if (is_half) {
        semSegArgmaxKernel<__half><<<grid, block, 0, stream>>>(
            static_cast<const __half*>(logits), labels, num_classes, pixels);
    } else {
        semSegArgmaxKernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(logits), labels, num_classes, pixels);
    }
    checkCuda(cudaGetLastError(), "cudaSemSegArgmax");
}

void cudaSelectMasks(const void* masks, bool is_half, const int* selected_indices,
                     int selected_count, int plane, float* dst, cudaStream_t stream) {
    const int64_t total64 = static_cast<int64_t>(selected_count) * plane;
    if (total64 <= 0) return;
    const int total = static_cast<int>(total64);
    constexpr int block = 256;
    const int grid = (total + block - 1) / block;
    if (is_half) {
        selectMasksKernel<__half><<<grid, block, 0, stream>>>(
            static_cast<const __half*>(masks), selected_indices, total, plane, dst);
    } else {
        selectMasksKernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(masks), selected_indices, total, plane, dst);
    }
    checkCuda(cudaGetLastError(), "cudaSelectMasks");
}

void cudaHalfToFloat(const void* src, float* dst, int count, cudaStream_t stream) {
    if (count <= 0) return;
    constexpr int block = 256;
    const int grid = (count + block - 1) / block;
    halfToFloatKernel<<<grid, block, 0, stream>>>(
        static_cast<const __half*>(src), dst, count);
    checkCuda(cudaGetLastError(), "cudaHalfToFloat");
}

void cudaResizeBinaryMasks(const float* masks, int mask_count, int mask_height, int mask_width,
                           int crop_x, int crop_y, int crop_width, int crop_height,
                           uint8_t* dst, int dst_height, int dst_width, cudaStream_t stream) {
    if (mask_count <= 0 || crop_width <= 0 || crop_height <= 0 || dst_height <= 0 || dst_width <= 0) {
        return;
    }
    const int64_t dst_plane = static_cast<int64_t>(dst_height) * dst_width;
    const int64_t total = static_cast<int64_t>(mask_count) * dst_plane;
    if (total <= 0) return;
    constexpr int block = 256;
    const int64_t grid64 = (total + block - 1) / block;
    const int grid = static_cast<int>(grid64);
    resizeBinaryMasksKernel<<<grid, block, 0, stream>>>(
        masks, total, dst_plane, mask_height, mask_width,
        crop_x, crop_y, crop_width, crop_height,
        dst_height, dst_width, dst);
    checkCuda(cudaGetLastError(), "cudaResizeBinaryMasks");
}

}  // namespace trtdetr
