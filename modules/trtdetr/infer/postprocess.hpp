/**
 * @file postprocess.hpp
 * @brief GPU 后处理：语义分割 argmax 与实例分割 mask 行筛选
 * @date 2026-12-27
 *
 * @copyright Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace trtdetr {

/**
 * @brief 对 [C, H, W] logits 做逐像素 argmax，输出行主序 [H*W] 类别标签
 *
 * @param logits   单张图的 logits 显存指针（连续布局 [C, H*W]）
 * @param is_half  logits 元素是否为 fp16
 * @param num_classes 类别数 C
 * @param pixels   H*W
 * @param labels   输出标签显存指针（int32，长度 pixels）
 */
void cudaSemSegArgmax(const void* logits, bool is_half, int num_classes, int pixels,
                      int* labels, cudaStream_t stream);

/**
 * @brief 从 [N, mask_h, mask_w] 掩码中按索引筛选若干行并转为 fp32
 *
 * @param masks            单张图的掩码显存指针（连续布局 [N, plane]）
 * @param is_half          掩码元素是否为 fp16
 * @param selected_indices 选中的掩码行索引（显存指针，长度 selected_count）
 * @param selected_count   选中的掩码行数
 * @param plane            mask_h * mask_w
 * @param dst              输出紧凑掩码（fp32，布局 [selected_count, plane]）
 */
void cudaSelectMasks(const void* masks, bool is_half, const int* selected_indices,
                     int selected_count, int plane, float* dst, cudaStream_t stream);

/**
 * @brief fp16 向量转 fp32（深度图输出转换）
 *
 * @param src    fp16 源显存指针
 * @param dst    fp32 目标显存指针
 * @param count  元素个数
 */
void cudaHalfToFloat(const void* src, float* dst, int count, cudaStream_t stream);

/**
 * @brief 将紧凑掩码裁剪后双线性缩放到原图尺寸，并按 >= 0.5 阈值二值化
 *
 * 输入布局 [mask_count, mask_height, mask_width]，输出 uint8 0/1 布局
 * [mask_count, dst_height, dst_width]，语义与 cv2.resize(INTER_LINEAR) + >= 0.5 一致。
 *
 * @param masks        fp32 紧凑掩码显存指针
 * @param mask_count   掩码数量
 * @param mask_height  掩码高度
 * @param mask_width   掩码宽度
 * @param crop_x       裁剪起点 x（相对掩码左上角）
 * @param crop_y       裁剪起点 y
 * @param crop_width   裁剪宽度
 * @param crop_height  裁剪高度
 * @param dst          输出二值掩码显存指针（uint8，0/1）
 * @param dst_height   输出高度（原图高）
 * @param dst_width    输出宽度（原图宽）
 */
void cudaResizeBinaryMasks(const float* masks, int mask_count, int mask_height, int mask_width,
                           int crop_x, int crop_y, int crop_width, int crop_height,
                           uint8_t* dst, int dst_height, int dst_width, cudaStream_t stream);

}  // namespace trtdetr
