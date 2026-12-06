/**
 * @file letterbox.hpp
 * @brief GPU 端 letterbox 预处理：等比缩放 + 填充 + 归一化，以及坐标反变换
 * @date 2026-10-05
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#pragma once

#include <cuda_runtime_api.h>

#include "utils/common.hpp"

namespace trtdetr {

/**
 * @brief 仿射变换元数据，描述源图到模型输入的缩放/填充关系
 *
 * valid_w/valid_h 为缩放后有效区域大小，offset_x/offset_y 为填充偏移。
 */
struct Transform {
    int4  meta;              // < (valid_w, valid_h, offset_x, offset_y)
    float scale;             // < 缩放比例
    bool  stretch = false;   // < 非等比拉伸铺满、无填充（官方 DETR 双输入引擎）
    int   last_src_width_ = -1;   // < 上次处理的源图宽（缓存避免重复计算）
    int   last_src_height_ = -1;  // < 上次处理的源图高

    void update(int src_width, int src_height, int dst_width, int dst_height);

    /// 模型输出坐标 -> 原图坐标
    void apply(float x, float y, float* transformed_x, float* transformed_y) const;
};

/**
 * @brief 对单张 BGR/RGB 图像执行 letterbox 缩放 + CHW 归一化
 *
 * @param src 输入图像指针（uint8, 3 通道, pitch 以字节计）
 * @param dst 输出 CHW float 缓冲（3 x dst_rows x dst_cols）
 */
void cudaLetterbox(const void* src, int src_cols, int src_rows, size_t src_pitch,
                   void* dst, int dst_cols, int dst_rows, int4 meta,
                   ProcessConfig config, cudaStream_t stream);

/**
 * @brief 批量版本：连续存放的多张图像一次性处理
 */
void cudaMultiLetterbox(const void* src, int src_cols, int src_rows, size_t src_pitch,
                        void* dst, int dst_cols, int dst_rows, int4 meta,
                        ProcessConfig config, int num_images, cudaStream_t stream);

}  // namespace trtdetr
