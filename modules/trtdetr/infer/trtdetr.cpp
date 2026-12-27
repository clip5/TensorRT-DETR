/**
 * @file trtdetr.cpp
 * @brief TensorRT-DETR 模型推理相关类和结构体的实现
 * @date 2025-06-02
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 *
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <memory>
#include <sstream>
#include <vector_functions.hpp>

#include "backend.hpp"
#include "postprocess.hpp"
#include "utils/common.hpp"

namespace trtdetr {

namespace {

/// 标签张量可能是 int64 / int32 / float，统一读出为 int
int labelAt(TensorInfo& tensor, int batch, int i) {
    const size_t offset = static_cast<size_t>(batch) * tensor.shape.d[1] + i;
    switch (tensor.dtype()) {
        case nvinfer1::DataType::kINT32:
            return static_cast<const int32_t*>(tensor.buffer().host())[offset];
        case nvinfer1::DataType::kINT64:
            return static_cast<int>(static_cast<const int64_t*>(tensor.buffer().host())[offset]);
        case nvinfer1::DataType::kFLOAT:
            return static_cast<int>(static_cast<const float*>(tensor.buffer().host())[offset]);
        default:
            throw std::runtime_error(MAKE_ERROR_MESSAGE("unsupported labels dtype"));
    }
}

size_t dataTypeByteSize(nvinfer1::DataType dtype) {
    switch (dtype) {
        case nvinfer1::DataType::kINT64: return sizeof(int64_t);
        case nvinfer1::DataType::kINT32:
        case nvinfer1::DataType::kFLOAT: return sizeof(float);
        case nvinfer1::DataType::kHALF: return sizeof(__half);
        default:
            throw std::runtime_error(MAKE_ERROR_MESSAGE("unsupported tensor dtype for device postprocess"));
    }
}

/// 从显存输出切片拷贝浮点数据到主机（fp16 仅在主机侧做小规模转换，避免整张量转换）
void copyDeviceFloatSlice(TensorInfo& tensor, size_t offset_elems, size_t count,
                          std::vector<float>& dst, cudaStream_t stream) {
    dst.resize(count);
    const uint8_t* src = static_cast<const uint8_t*>(tensor.buffer().device()) +
                         offset_elems * dataTypeByteSize(tensor.dtype());
    if (tensor.dtype() == nvinfer1::DataType::kFLOAT) {
        checkCuda(cudaMemcpyAsync(dst.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync(device float slice)");
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(device float slice)");
    } else if (tensor.dtype() == nvinfer1::DataType::kHALF) {
        std::vector<__half> tmp(count);
        checkCuda(cudaMemcpyAsync(tmp.data(), src, count * sizeof(__half), cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync(device half slice)");
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(device half slice)");
        for (size_t i = 0; i < count; ++i) dst[i] = __half2float(tmp[i]);
    } else {
        throw std::runtime_error(MAKE_ERROR_MESSAGE("unsupported float tensor dtype"));
    }
}

/// 从显存输出切片拷贝标签到主机（int64 / int32 / float 统一转 int）
void copyDeviceLabelSlice(TensorInfo& tensor, size_t offset_elems, size_t count,
                          std::vector<int>& dst, cudaStream_t stream) {
    dst.resize(count);
    const uint8_t* src = static_cast<const uint8_t*>(tensor.buffer().device()) +
                         offset_elems * dataTypeByteSize(tensor.dtype());
    switch (tensor.dtype()) {
        case nvinfer1::DataType::kINT32: {
            checkCuda(cudaMemcpyAsync(dst.data(), src, count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(device int32 labels)");
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(device int32 labels)");
            break;
        }
        case nvinfer1::DataType::kINT64: {
            std::vector<int64_t> tmp(count);
            checkCuda(cudaMemcpyAsync(tmp.data(), src, count * sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(device int64 labels)");
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(device int64 labels)");
            for (size_t i = 0; i < count; ++i) dst[i] = static_cast<int>(tmp[i]);
            break;
        }
        case nvinfer1::DataType::kFLOAT: {
            std::vector<float> tmp(count);
            checkCuda(cudaMemcpyAsync(tmp.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(device float labels)");
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(device float labels)");
            for (size_t i = 0; i < count; ++i) dst[i] = static_cast<int>(tmp[i]);
            break;
        }
        default:
            throw std::runtime_error(MAKE_ERROR_MESSAGE("unsupported labels dtype"));
    }
}

}  // namespace

Image::Image(void* data, int width, int height) : ptr(data), width(width), height(height), channels(3), pitch(width * sizeof(uint8_t) * 3) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument(MAKE_ERROR_MESSAGE("Image: width and height must be positive"));
    }
}

Image::Image(void* data, int width, int height, size_t pitch)
    : ptr(data), width(width), height(height), channels(3), pitch(pitch) {
    if (width <= 0 || height <= 0 || channels <= 0) {
        throw std::invalid_argument(MAKE_ERROR_MESSAGE("Image: width, height and channels must be positive"));
    }
    if (pitch < static_cast<size_t>(width * sizeof(uint8_t) * channels)) {
        throw std::invalid_argument(MAKE_ERROR_MESSAGE("Image: pitch must >= width * channels"));
    }
}

Image::Image(void* data, int width, int height, int channels, size_t pitch)
    : ptr(data), width(width), height(height), channels(channels), pitch(pitch) {
    if (width <= 0 || height <= 0 || channels <= 0) {
        throw std::invalid_argument(MAKE_ERROR_MESSAGE("Image: width, height and channels must be positive"));
    }
    if (pitch < static_cast<size_t>(width * sizeof(uint8_t) * channels)) {
        throw std::invalid_argument(MAKE_ERROR_MESSAGE("Image: pitch must >= width * channels"));
    }
}

Mask::Mask(int width, int height) : width(width), height(height) {
    if (width < 0 || height < 0) {
        throw std::invalid_argument(MAKE_ERROR_MESSAGE("Mask: width and height must be positive"));
    }
    data.resize(width * height);
}

std::array<int, 4> Box::xyxy() const {
    return {static_cast<int>(left), static_cast<int>(top), static_cast<int>(right), static_cast<int>(bottom)};
}

std::array<int, 8> RotatedBox::xyxyxyxy() const {
    float cx   = (left + right) * 0.5f;
    float cy   = (top + bottom) * 0.5f;
    float dx   = (right - left) * 0.5f;
    float dy   = (bottom - top) * 0.5f;
    float cosa = std::cos(theta);
    float sina = std::sin(theta);

    auto rot = [&](float px, float py) -> std::pair<int, int> {
        int x = static_cast<int>(std::round(px * cosa - py * sina + cx));
        int y = static_cast<int>(std::round(px * sina + py * cosa + cy));
        return {x, y};
    };

    auto [x1, y1] = rot(-dx, -dy);  // 左上
    auto [x2, y2] = rot(dx, -dy);   // 右上
    auto [x3, y3] = rot(dx, dy);    // 右下
    auto [x4, y4] = rot(-dx, dy);   // 左下

    return {x1, y1, x2, y2, x3, y3, x4, y4};
}

class InferOption::Impl {
public:
    InferConfig getInferConfig() const { return infer_config; }
    void        setDeviceId(int id) { infer_config.device_id = id; }
    void        enableCudaMem() { infer_config.cuda_mem = true; }
    void        enableManagedMemory() { infer_config.enable_managed_memory = true; }
    void        enablePerformanceReport() { infer_config.enable_performance_report = true; }
    void        setInputDimensions(int width, int height) { infer_config.input_shape = make_int2(height, width); }
    void        setDetectVariant(DetectVariant variant) { infer_config.detect_variant = variant; }
    void        enableStretchPreprocess() { infer_config.stretch_preprocess = true; }
    void        enableSwapRB() { infer_config.config.swap_rb = true; }
    void        setBorderValue(float value) { infer_config.config.border_value = value; }
    void        setConfThresh(float thresh) { infer_config.config.conf_thresh = thresh; };
    void        setNormalizeParams(const std::vector<float>& mean, const std::vector<float>& std) {
        if (mean.size() != 3 || std.size() != 3) {
            throw std::invalid_argument(MAKE_ERROR_MESSAGE("ProcessConfig: requires the size of mean and std to be 3."));
        }
        for (float s : std) {
            if (s == 0.0f) throw std::invalid_argument(MAKE_ERROR_MESSAGE("ProcessConfig: std must be non-zero"));
        }

        infer_config.config.alpha.x = 1.0 / 255.0f / std[0];
        infer_config.config.alpha.y = 1.0 / 255.0f / std[1];
        infer_config.config.alpha.z = 1.0 / 255.0f / std[2];
        infer_config.config.beta.x  = -mean[0] / std[0];
        infer_config.config.beta.y  = -mean[1] / std[1];
        infer_config.config.beta.z  = -mean[2] / std[2];
    }

private:
    InferConfig infer_config;  // < 推理选项配置
};

InferOption::InferOption() : impl_(std::make_unique<InferOption::Impl>()) {}
InferOption::~InferOption() = default;

void InferOption::setDeviceId(int id) { impl_->setDeviceId(id); }
void InferOption::enableCudaMem() { impl_->enableCudaMem(); }
void InferOption::enableManagedMemory() { impl_->enableManagedMemory(); }
void InferOption::enablePerformanceReport() { impl_->enablePerformanceReport(); }
void InferOption::enableSwapRB() { impl_->enableSwapRB(); }
void InferOption::setBorderValue(float border_value) { impl_->setBorderValue(border_value); }
void InferOption::setConfThresh(float thresh) { impl_->setConfThresh(thresh); }
void InferOption::setNormalizeParams(const std::vector<float>& mean, const std::vector<float>& std) { impl_->setNormalizeParams(mean, std); }
void InferOption::setInputDimensions(int width, int height) { impl_->setInputDimensions(height, width); }
void InferOption::setDetectVariant(DetectVariant variant) { impl_->setDetectVariant(variant); }
void InferOption::enableStretchPreprocess() { impl_->enableStretchPreprocess(); }

class BaseModel::Impl {
public:
    // 私有的无参构造函数，仅在 clone 方法中使用
    Impl()  = default;
    ~Impl() = default;

    Impl(const std::string& trt_engine_file, const InferOption& infer_option, bool keep_outputs_on_device = false)
        : backend_(std::make_unique<TrtBackend>(trt_engine_file, [&] {
              InferConfig config               = infer_option.impl_->getInferConfig();
              config.keep_outputs_on_device    = keep_outputs_on_device;
              return config;
          }())) {
        if (backend_->infer_config.enable_performance_report) {
            infer_gpu_trace_ = std::make_unique<GpuTimer>(backend_->stream);
            infer_cpu_trace_ = std::make_unique<CpuTimer>();
        }
    }

    std::unique_ptr<Impl> clone() const {
        auto clone_impl              = std::make_unique<Impl>();
        clone_impl->backend_         = backend_->clone();
        clone_impl->infer_gpu_trace_ = std::make_unique<GpuTimer>(clone_impl->backend_->stream);
        clone_impl->infer_cpu_trace_ = std::make_unique<CpuTimer>();
        // 继承已解析的变体与输出槽位
        clone_impl->detect_variant_resolved_ = detect_variant_resolved_;
        clone_impl->det_label_slot_          = det_label_slot_;
        clone_impl->det_box_slot_            = det_box_slot_;
        clone_impl->det_score_slot_          = det_score_slot_;
        clone_impl->det_logit_slot_          = det_logit_slot_;
        clone_impl->obb_slots_resolved_      = obb_slots_resolved_;
        clone_impl->obb_box_slot_            = obb_box_slot_;
        clone_impl->obb_score_slot_          = obb_score_slot_;
        clone_impl->obb_num_slot_            = obb_num_slot_;
        clone_impl->obb_class_slot_          = obb_class_slot_;
        clone_impl->seg_slots_resolved_      = seg_slots_resolved_;
        clone_impl->seg_label_slot_          = seg_label_slot_;
        clone_impl->seg_box_slot_            = seg_box_slot_;
        clone_impl->seg_score_slot_          = seg_score_slot_;
        clone_impl->seg_mask_slot_           = seg_mask_slot_;
        clone_impl->pose_slots_resolved_     = pose_slots_resolved_;
        clone_impl->pose_score_slot_         = pose_score_slot_;
        clone_impl->pose_class_slot_         = pose_class_slot_;
        clone_impl->pose_kpt_slot_           = pose_kpt_slot_;
        clone_impl->semseg_slot_resolved_    = semseg_slot_resolved_;
        clone_impl->semseg_logits_slot_     = semseg_logits_slot_;
        clone_impl->depth_slot_resolved_     = depth_slot_resolved_;
        clone_impl->depth_map_slot_         = depth_map_slot_;
        return clone_impl;
    }

    std::tuple<std::string, std::string, std::string> performanceReport() {
        if (backend_->infer_config.enable_performance_report) {
            float             throughput = total_request_ / infer_cpu_trace_->totalMilliseconds() * 1000;
            std::stringstream ss;

            // 构建吞吐量字符串
            ss << "Throughput: " << throughput << " qps";
            std::string throughputStr = ss.str();
            ss.str("");  // 清空 stringstream

            auto percentiles = std::vector<float>{90, 95, 99};

            auto getLatencyStr = [&](const auto& trace, const std::string& device) {
                auto result = getPerformanceResult(trace->milliseconds(), {0.90, 0.95, 0.99});
                ss << device << " Latency: min = " << result.min << " ms, max = " << result.max
                   << " ms, mean = " << result.mean << " ms, median = " << result.median << " ms";
                for (int32_t i = 0, n = percentiles.size(); i < n; ++i) {
                    ss << ", percentile(" << percentiles[i] << "%) = " << result.percentiles[i] << " ms";
                }
                std::string output = ss.str();
                ss.str("");  // 清空 stringstream
                return output;
            };

            std::string cpuLatencyStr = getLatencyStr(infer_cpu_trace_, "CPU");
            std::string gpuLatencyStr = getLatencyStr(infer_gpu_trace_, "GPU");

            total_request_ = 0;
            infer_cpu_trace_->reset();
            infer_gpu_trace_->reset();

            return std::make_tuple(throughputStr, cpuLatencyStr, gpuLatencyStr);
        }
        // 性能报告未启用时返回空字符串
        return std::make_tuple("", "", "");
    }

    size_t batch() const {
        return backend_->max_shape.x;
    }

    // 装饰器函数
    template <typename Func, typename ReturnType>
    ReturnType withPerformanceReport(const std::vector<Image>& images, Func func) {
        if (backend_->infer_config.enable_performance_report) {
            total_request_ += (backend_->dynamic ? images.size() : backend_->max_shape.x);
            infer_cpu_trace_->start();
            infer_gpu_trace_->start();
        }

        backend_->infer(images);  // 调用推理方法
        ReturnType result = func(images.size());

        if (backend_->infer_config.enable_performance_report) {
            infer_gpu_trace_->stop();
            infer_cpu_trace_->stop();
        }

        return result;
    }

    // 按变体解析出的输出槽位访问张量（输出不保证从 tensor_infos[1] 开始）
    TensorInfo& out(int slot) { return backend_->outputAt(static_cast<size_t>(slot)); }

    Transform& transformAt(int idx) {
        return backend_->infer_config.input_shape.has_value() ? backend_->transforms.front()
                                                             : backend_->transforms[idx];
    }

    // 引擎带 orig_target_sizes 时，后处理输出的框/关键点已在原图像素坐标系
    bool outputsInPixels() const { return backend_->has_orig_size_input_; }

    // ClassifyModel 的后处理方法实现
    ClassifyRes postProcessClassify(int idx) {
        auto&  tensor_info = out(0);
        float* topk        = static_cast<float*>(tensor_info.buffer().host()) + idx * tensor_info.shape.d[1] * tensor_info.shape.d[2];

        ClassifyRes result;
        result.num = tensor_info.shape.d[1];
        result.scores.reserve(result.num);
        result.classes.reserve(result.num);

        for (int i = 0; i < result.num; ++i) {
            result.scores.push_back(topk[i * tensor_info.shape.d[2]]);
            result.classes.push_back(topk[i * tensor_info.shape.d[2] + 1]);
        }

        return result;
    }

    // DetectModel 的后处理方法实现
    DetectRes postProcessDetect(int idx) {
        // 首次调用时解析变体（缓存到成员）
        if (detect_variant_resolved_ == DetectVariant::Auto) {
            detect_variant_resolved_ = resolveDetectVariant();
        }

        switch (detect_variant_resolved_) {
            case DetectVariant::DETRDeploy:  return postProcessDetectDETRDeploy(idx);
            case DetectVariant::RFDETR:      return postProcessDetectRFDETR(idx);
            case DetectVariant::YoloEnd2End: return postProcessDetectYoloE2E(idx);
            case DetectVariant::EdgeDETR:
            default:                         return postProcessDetectEdgeDETR(idx);
        }
    }

    // EdgeCrafter / 单输入 RT-DETR 风格：3 个输出（labels / boxes / scores，boxes 为归一化 xyxy）
    DetectRes postProcessDetectEdgeDETR(int idx) {
        auto& class_tensor = out(det_label_slot_);
        auto& box_tensor   = out(det_box_slot_);
        auto& score_tensor = out(det_score_slot_);

        int      max_num   = box_tensor.shape.d[1];
        float*   boxes     = backend_->hostFloatView(box_tensor) + idx * box_tensor.shape.d[1] * box_tensor.shape.d[2];
        float*   scores    = backend_->hostFloatView(score_tensor) + idx * score_tensor.shape.d[1];

        DetectRes result;
        result.num        = 0;
        int   box_size    = box_tensor.shape.d[2];
        int   height      = backend_->imageInput().shape.d[2];
        int   width       = backend_->imageInput().shape.d[3];
        float conf_thresh = backend_->infer_config.config.conf_thresh;
        auto& transform   = transformAt(idx);

        result.boxes.reserve(max_num);
        result.scores.reserve(max_num);
        result.classes.reserve(max_num);

        for (int i = 0; i < max_num; ++i) {
            if (scores[i] <= conf_thresh) continue;

            int   base_index = i * box_size;
            float left = boxes[base_index] * width, top = boxes[base_index + 1] * height;
            float right = boxes[base_index + 2] * width, bottom = boxes[base_index + 3] * height;

            transform.apply(left, top, &left, &top);
            transform.apply(right, bottom, &right, &bottom);

            result.boxes.emplace_back(Box{left, top, right, bottom});
            result.scores.push_back(scores[i]);
            result.classes.push_back(labelAt(class_tensor, idx, i));
            ++result.num;
        }

        return result;
    }

    // 官方 RT-DETR / D-FINE / DEIM / DEIMv2 导出：images + orig_target_sizes，
    // 3 个输出（labels / boxes / scores），boxes 已是原图像素 xyxy，无需缩放与反变换
    DetectRes postProcessDetectDETRDeploy(int idx) {
        auto& class_tensor = out(det_label_slot_);
        auto& box_tensor   = out(det_box_slot_);
        auto& score_tensor = out(det_score_slot_);

        int    max_num = box_tensor.shape.d[1];
        int    box_size = box_tensor.shape.d[2];
        float* boxes   = backend_->hostFloatView(box_tensor) + idx * max_num * box_size;
        float* scores  = backend_->hostFloatView(score_tensor) + idx * score_tensor.shape.d[1];
        float  conf_thresh = backend_->infer_config.config.conf_thresh;

        DetectRes result;
        result.num = 0;
        result.boxes.reserve(max_num);
        result.scores.reserve(max_num);
        result.classes.reserve(max_num);

        for (int i = 0; i < max_num; ++i) {
            if (scores[i] <= conf_thresh) continue;
            const int base_index = i * box_size;
            result.boxes.emplace_back(Box{boxes[base_index], boxes[base_index + 1],
                                          boxes[base_index + 2], boxes[base_index + 3]});
            result.scores.push_back(scores[i]);
            result.classes.push_back(labelAt(class_tensor, idx, i));
            ++result.num;
        }

        return result;
    }

    // RF-DETR 风格：2 个输出（pred_boxes 归一化 cxcywh + logits 原始 logit，需要 sigmoid + argmax）
    DetectRes postProcessDetectRFDETR(int idx) {
        auto& box_tensor    = out(det_box_slot_);
        auto& logit_tensor  = out(det_logit_slot_);

        int    max_num     = box_tensor.shape.d[1];
        int    num_classes = logit_tensor.shape.d[2];
        float* boxes       = backend_->hostFloatView(box_tensor) + idx * max_num * box_tensor.shape.d[2];
        float* logits      = backend_->hostFloatView(logit_tensor) + idx * max_num * num_classes;

        DetectRes result;
        result.num        = 0;
        int   height      = backend_->imageInput().shape.d[2];
        int   width       = backend_->imageInput().shape.d[3];
        float conf_thresh = backend_->infer_config.config.conf_thresh;
        auto& transform   = transformAt(idx);

        result.boxes.reserve(max_num);
        result.scores.reserve(max_num);
        result.classes.reserve(max_num);

        // RF-DETR 的 logits 通道对应训练时的完整类别空间：
        //   - 对于 COCO 预训练权重，num_classes==91 表示原始 COCO category id (0..90，带 gap)，
        //     此时 index 32 = "tie"（领带），并非 80-class 连续序号中的 "sports ball"。
        //     若使用 80-class 的 labels.txt，需要在上层做 91→80 的映射，或改用 91-class 的 labels.txt。
        //   - 自定义训练时，num_classes 等于训练类别数，类别索引直接与用户的 labels.txt 对应。
        // 我们不在这里做任何类别偏移，避免二次错位。
        for (int i = 0; i < max_num; ++i) {
            float* logit_row = logits + i * num_classes;
            int    best_c    = 0;
            float  best_l    = logit_row[0];
            for (int c = 1; c < num_classes; ++c) {
                if (logit_row[c] > best_l) {
                    best_l = logit_row[c];
                    best_c = c;
                }
            }
            float score = 1.0f / (1.0f + std::exp(-best_l));
            if (score <= conf_thresh) continue;

            float cx = boxes[i * 4 + 0] * width;
            float cy = boxes[i * 4 + 1] * height;
            float w  = boxes[i * 4 + 2] * width;
            float h  = boxes[i * 4 + 3] * height;
            float left = cx - w * 0.5f, top = cy - h * 0.5f;
            float right = cx + w * 0.5f, bottom = cy + h * 0.5f;

            transform.apply(left, top, &left, &top);
            transform.apply(right, bottom, &right, &bottom);

            result.boxes.emplace_back(Box{left, top, right, bottom});
            result.scores.push_back(score);
            result.classes.push_back(best_c);
            ++result.num;
        }

        return result;
    }

    // YOLO end-to-end 风格：1 个输出 [B, N, 6]（xyxy 已在模型输入空间像素、score、class）
    DetectRes postProcessDetectYoloE2E(int idx) {
        auto& out_tensor = out(det_box_slot_);

        int    max_num = out_tensor.shape.d[1];
        int    stride  = out_tensor.shape.d[2];  // 通常为 6
        float* data    = backend_->hostFloatView(out_tensor) + idx * max_num * stride;

        DetectRes result;
        result.num        = 0;
        float conf_thresh = backend_->infer_config.config.conf_thresh;
        auto& transform   = transformAt(idx);

        result.boxes.reserve(max_num);
        result.scores.reserve(max_num);
        result.classes.reserve(max_num);

        for (int i = 0; i < max_num; ++i) {
            float* row   = data + i * stride;
            float  score = row[4];
            if (score <= conf_thresh) continue;

            float left   = row[0];  // 已经是模型输入空间像素坐标，不再乘 (W, H)
            float top    = row[1];
            float right  = row[2];
            float bottom = row[3];
            int   cls    = static_cast<int>(row[5]);

            transform.apply(left, top, &left, &top);
            transform.apply(right, bottom, &right, &bottom);

            result.boxes.emplace_back(Box{left, top, right, bottom});
            result.scores.push_back(score);
            result.classes.push_back(cls);
            ++result.num;
        }

        return result;
    }

    // 根据输出张量数量与形状嗅探检测输出变体（不依赖 tensor 名称，兼容不同导出脚本）
    DetectVariant resolveDetectVariant() {
        const int           num_outputs = static_cast<int>(backend_->numOutputs());
        const DetectVariant requested   = backend_->infer_config.detect_variant;

        DetectVariant variant = requested;
        if (variant == DetectVariant::Auto) {
            if (num_outputs == 1) {
                // 1 个输出 & 最后一维为 6  ->  YOLO end-to-end [B, N, 6]
                auto& ti = backend_->outputAt(0);
                if (ti.shape.nbDims >= 3 && ti.shape.d[ti.shape.nbDims - 1] == 6) {
                    variant = DetectVariant::YoloEnd2End;
                } else {
                    throw std::runtime_error(MAKE_ERROR_MESSAGE(
                        "DetectModel: single-output engine but shape is not [B,N,6]; please setDetectVariant explicitly. outputs=" + shapeSummary()));
                }
            } else if (num_outputs == 2) {
                // RF-DETR：一路 [B,N,4](boxes)，一路 [B,N,C>4](logits)
                variant = DetectVariant::RFDETR;
            } else if (num_outputs == 3) {
                // 带 orig_target_sizes 的官方导出：boxes 已是原图像素；否则为归一化坐标
                variant = backend_->has_orig_size_input_ ? DetectVariant::DETRDeploy : DetectVariant::EdgeDETR;
            } else {
                throw std::runtime_error(MAKE_ERROR_MESSAGE(
                    "DetectModel: unsupported number of output tensors=" + std::to_string(num_outputs) + "; outputs=" + shapeSummary()));
            }
        }

        resolveDetectSlots(variant);
        return variant;
    }

    // 按 shape/dtype 识别 labels / boxes / scores（或 RF-DETR 的 boxes / logits）所在槽位
    void resolveDetectSlots(DetectVariant variant) {
        det_label_slot_ = det_box_slot_ = det_score_slot_ = det_logit_slot_ = -1;
        const int num_outputs = static_cast<int>(backend_->numOutputs());

        auto is_integer = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kINT32 || dt == nvinfer1::DataType::kINT64;
        };
        // fp16 引擎（如 GTR）的 boxes/scores 为 kHALF，与 fp32 的 kFLOAT 同等视为浮点
        auto is_float = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kFLOAT || dt == nvinfer1::DataType::kHALF;
        };

        if (variant == DetectVariant::YoloEnd2End) {
            det_box_slot_ = 0;
        } else if (variant == DetectVariant::RFDETR) {
            for (int s = 0; s < num_outputs; ++s) {
                const auto& ti = backend_->outputAt(s);
                if (ti.shape.nbDims != 3) continue;
                if (ti.shape.d[2] == 4) {
                    det_box_slot_ = s;
                } else if (ti.shape.d[2] > 4) {
                    det_logit_slot_ = s;
                }
            }
        } else {
            for (int s = 0; s < num_outputs; ++s) {
                const auto& ti = backend_->outputAt(s);
                const auto& d  = ti.shape;
                if (d.nbDims == 3 && d.d[2] >= 4) {
                    det_box_slot_ = s;
                } else if (d.nbDims == 2 && is_integer(ti.dtype())) {
                    det_label_slot_ = s;
                } else if (d.nbDims == 2 && is_float(ti.dtype())) {
                    det_score_slot_ = s;
                }
            }
        }

        if (variant == DetectVariant::RFDETR) {
            if (det_box_slot_ < 0 || det_logit_slot_ < 0) {
                throw std::runtime_error(MAKE_ERROR_MESSAGE(
                    "DetectModel: two-output engine but shapes do not match RF-DETR (expect [B,N,4] + [B,N,C>4]); outputs=" + shapeSummary()));
            }
        } else if (variant == DetectVariant::YoloEnd2End) {
            if (det_box_slot_ < 0) {
                throw std::runtime_error(MAKE_ERROR_MESSAGE("DetectModel: unsupported single-output layout; outputs=" + shapeSummary()));
            }
        } else if (det_box_slot_ < 0 || det_score_slot_ < 0 || det_label_slot_ < 0) {
            throw std::runtime_error(MAKE_ERROR_MESSAGE("DetectModel: unsupported output layout; outputs=" + shapeSummary()));
        }
    }

    std::string shapeSummary() {
        std::stringstream ss;
        for (size_t i = 0; i < backend_->numOutputs(); ++i) {
            auto& ti = backend_->outputAt(i);
            ss << ti.name << "[";
            for (int d = 0; d < ti.shape.nbDims; ++d) {
                if (d) ss << ",";
                ss << ti.shape.d[d];
            }
            ss << "] ";
        }
        return ss.str();
    }

    // OBBModel 的后处理方法实现：EdgeCrafter / RT-DETRv2-OBB / RiO-DETR 风格
    // 3 个输出：labels[B,N]、boxes[B,N,5](cx,cy,w,h,theta)、scores[B,N]
    OBBRes postProcessOBBOBB(int idx) {
        auto& class_tensor = out(obb_class_slot_);
        auto& box_tensor   = out(obb_box_slot_);
        auto& score_tensor = out(obb_score_slot_);

        int    max_num = box_tensor.shape.d[1];
        int    box_size = box_tensor.shape.d[2];
        float* boxes   = backend_->hostFloatView(box_tensor) + idx * max_num * box_size;
        float* scores  = backend_->hostFloatView(score_tensor) + idx * score_tensor.shape.d[1];
        float  conf_thresh = backend_->infer_config.config.conf_thresh;

        OBBRes result;
        result.num = 0;

        // 带 orig_target_sizes 时 boxes 已是原图像素坐标
        const bool pixels    = outputsInPixels();
        int        height    = backend_->imageInput().shape.d[2];
        int        width     = backend_->imageInput().shape.d[3];
        auto&      transform = transformAt(idx);

        result.boxes.reserve(max_num);
        result.scores.reserve(max_num);
        result.classes.reserve(max_num);

        for (int i = 0; i < max_num; ++i) {
            if (scores[i] <= conf_thresh) continue;

            int   base_index = i * box_size;
            float cx = boxes[base_index + 0], cy = boxes[base_index + 1];
            float w  = boxes[base_index + 2], h  = boxes[base_index + 3];
            float theta = boxes[base_index + 4];
            if (!pixels) {
                cx *= width;
                cy *= height;
                w *= width;
                h *= height;
            }
            float left = cx - w * 0.5f, top = cy - h * 0.5f;
            float right = cx + w * 0.5f, bottom = cy + h * 0.5f;

            if (!pixels) {
                transform.apply(left, top, &left, &top);
                transform.apply(right, bottom, &right, &bottom);
            }

            result.boxes.emplace_back(RotatedBox{left, top, right, bottom, theta});
            result.scores.push_back(scores[i]);
            result.classes.push_back(labelAt(class_tensor, idx, i));
            ++result.num;
        }

        return result;
    }

    // OBBModel 的后处理方法实现：TopK 风格
    // 4 个输出：nums[B]、boxes[B,N,5]（像素坐标 l,t,r,b + theta）、scores[B,N]、classes[B,N]
    OBBRes postProcessOBBOBBTopK(int idx) {
        auto& num_tensor   = out(obb_num_slot_);
        auto& box_tensor   = out(obb_box_slot_);
        auto& score_tensor = out(obb_score_slot_);
        auto& class_tensor = out(obb_class_slot_);

        auto num_at = [&](int b) -> int {
            switch (num_tensor.dtype()) {
                case nvinfer1::DataType::kINT32:
                    return static_cast<int32_t*>(num_tensor.buffer().host())[b];
                case nvinfer1::DataType::kINT64:
                    return static_cast<int>(static_cast<int64_t*>(num_tensor.buffer().host())[b]);
                case nvinfer1::DataType::kFLOAT:
                    return static_cast<int>(static_cast<float*>(num_tensor.buffer().host())[b]);
                default:
                    throw std::runtime_error(MAKE_ERROR_MESSAGE("OBBModel: unsupported nums dtype"));
            }
        };

        int    num      = num_at(idx);
        int    box_size = box_tensor.shape.d[2];
        float* boxes    = backend_->hostFloatView(box_tensor) + idx * box_tensor.shape.d[1] * box_size;
        float* scores   = backend_->hostFloatView(score_tensor) + idx * score_tensor.shape.d[1];

        OBBRes result;
        result.num = num;

        const bool pixels    = outputsInPixels();
        auto&      transform = transformAt(idx);

        result.boxes.reserve(num);
        result.scores.reserve(num);
        result.classes.reserve(num);

        for (int i = 0; i < num; ++i) {
            int   base_index = i * box_size;
            float left = boxes[base_index], top = boxes[base_index + 1];
            float right = boxes[base_index + 2], bottom = boxes[base_index + 3];
            float theta = boxes[base_index + 4];

            if (!pixels) {
                transform.apply(left, top, &left, &top);
                transform.apply(right, bottom, &right, &bottom);
            }

            result.boxes.emplace_back(RotatedBox{left, top, right, bottom, theta});
            result.scores.push_back(scores[i]);
            result.classes.push_back(labelAt(class_tensor, idx, i));
        }

        return result;
    }

    // 按输出张量数量/形状选择 OBB 变体：3 输出 -> 归一化/像素 cxcywh+theta，4 输出 -> TopK 风格
    OBBRes postProcessOBB(int idx) {
        resolveObbSlots();
        if (obb_num_slot_ < 0) return postProcessOBBOBB(idx);
        return postProcessOBBOBBTopK(idx);
    }

    void resolveObbSlots() {
        if (obb_slots_resolved_) return;
        const int num_outputs = static_cast<int>(backend_->numOutputs());
        auto is_integer = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kINT32 || dt == nvinfer1::DataType::kINT64;
        };
        auto is_float = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kFLOAT || dt == nvinfer1::DataType::kHALF;
        };

        for (int s = 0; s < num_outputs; ++s) {
            const auto& ti = backend_->outputAt(s);
            const auto& d  = ti.shape;
            if (d.nbDims == 3 && d.d[2] >= 5) {
                obb_box_slot_ = s;
            } else if (d.nbDims == 1 || (d.nbDims == 2 && d.d[1] == 1 && is_integer(ti.dtype()))) {
                obb_num_slot_ = s;
            } else if (d.nbDims == 2 && is_integer(ti.dtype())) {
                obb_class_slot_ = s;
            } else if (d.nbDims == 2 && is_float(ti.dtype())) {
                obb_score_slot_ = s;
            }
        }

        if (obb_box_slot_ < 0 || obb_score_slot_ < 0 || obb_class_slot_ < 0) {
            throw std::runtime_error(MAKE_ERROR_MESSAGE("OBBModel: unsupported output layout; outputs=" + shapeSummary()));
        }
        obb_slots_resolved_ = true;
    }

    // SegmentModel 的后处理方法实现：小张量回传主机筛选，mask 由 GPU 筛选并在原图尺寸上恢复
    SegmentRes postProcessSegment(int idx, int image_width, int image_height) {
        resolveSegmentSlots();
        auto& class_tensor = out(seg_label_slot_);
        auto& box_tensor   = out(seg_box_slot_);
        auto& score_tensor = out(seg_score_slot_);
        auto& mask_tensor  = out(seg_mask_slot_);
        int   mask_height  = mask_tensor.shape.d[2];
        int   mask_width   = mask_tensor.shape.d[3];
        const size_t plane = static_cast<size_t>(mask_height) * mask_width;

        int    max_num    = box_tensor.shape.d[1];
        int    box_size   = box_tensor.shape.d[2];
        float  conf_thresh = backend_->infer_config.config.conf_thresh;

        std::vector<float> boxes;
        std::vector<float> scores;
        std::vector<int>   classes;
        copyDeviceFloatSlice(box_tensor, static_cast<size_t>(idx) * max_num * box_size,
                             static_cast<size_t>(max_num) * box_size, boxes, backend_->stream);
        copyDeviceFloatSlice(score_tensor, static_cast<size_t>(idx) * score_tensor.shape.d[1],
                             max_num, scores, backend_->stream);
        copyDeviceLabelSlice(class_tensor, static_cast<size_t>(idx) * class_tensor.shape.d[1],
                             max_num, classes, backend_->stream);

        // 带 orig_target_sizes 时 boxes 已是原图像素坐标
        const bool pixels    = outputsInPixels();
        int        height    = backend_->imageInput().shape.d[2];
        int        width     = backend_->imageInput().shape.d[3];
        auto&      transform = transformAt(idx);

        SegmentRes result;
        result.num = 0;
        result.image_mask_width  = image_width;
        result.image_mask_height = image_height;
        result.boxes.reserve(max_num);
        result.scores.reserve(max_num);
        result.classes.reserve(max_num);
        result.masks.reserve(max_num);
        std::vector<int> selected_indices;
        selected_indices.reserve(max_num);

        for (int i = 0; i < max_num; ++i) {
            if (scores[i] <= conf_thresh) continue;

            int   base_index = i * box_size;
            float left = boxes[base_index], top = boxes[base_index + 1];
            float right = boxes[base_index + 2], bottom = boxes[base_index + 3];
            if (!pixels) {
                left *= width;
                top *= height;
                right *= width;
                bottom *= height;
                transform.apply(left, top, &left, &top);
                transform.apply(right, bottom, &right, &bottom);
            }

            result.boxes.emplace_back(Box{left, top, right, bottom});
            result.scores.push_back(scores[i]);
            result.classes.push_back(classes[i]);
            selected_indices.push_back(i);
            ++result.num;
        }

        if (!selected_indices.empty()) {
            const size_t selected_count = selected_indices.size();
            const size_t total_elems    = selected_count * plane;
            seg_index_scratch_.allocate(selected_count * sizeof(int));
            seg_mask_scratch_.allocate(total_elems * sizeof(float));

            checkCuda(cudaMemcpyAsync(seg_index_scratch_.device(), selected_indices.data(),
                                      selected_count * sizeof(int), cudaMemcpyHostToDevice, backend_->stream),
                      "cudaMemcpyAsync(selected mask indices)");

            const bool   masks_half      = mask_tensor.dtype() == nvinfer1::DataType::kHALF;
            const size_t mask_elem_bytes = masks_half ? sizeof(__half) : sizeof(float);
            const uint8_t* masks = static_cast<const uint8_t*>(mask_tensor.buffer().device()) +
                                   static_cast<size_t>(idx) * mask_tensor.shape.d[1] * plane * mask_elem_bytes;
            cudaSelectMasks(masks, masks_half,
                            static_cast<const int*>(seg_index_scratch_.device()),
                            static_cast<int>(selected_count), static_cast<int>(plane),
                            static_cast<float*>(seg_mask_scratch_.device()), backend_->stream);

            // 按实际预处理几何将低分辨率掩码映射回原图：stretch 直接缩放整张掩码，
            // letterbox 则先裁剪出有效内容区域再缩放
            const bool stretch = backend_->has_orig_size_input_ || backend_->infer_config.stretch_preprocess;
            int        crop_x = 0, crop_y = 0, crop_w = mask_width, crop_h = mask_height;
            if (!stretch) {
                const float scale = std::min(static_cast<float>(width) / image_width,
                                             static_cast<float>(height) / image_height);
                const int valid_w = static_cast<int>(std::round(scale * image_width));
                const int valid_h = static_cast<int>(std::round(scale * image_height));
                const int offset_x = (width - valid_w) / 2;
                const int offset_y = (height - valid_h) / 2;
                crop_x = static_cast<int>(std::round(static_cast<float>(offset_x) * mask_width / width));
                crop_y = static_cast<int>(std::round(static_cast<float>(offset_y) * mask_height / height));
                crop_w = static_cast<int>(std::round(static_cast<float>(valid_w) * mask_width / width));
                crop_h = static_cast<int>(std::round(static_cast<float>(valid_h) * mask_height / height));
                crop_x = std::clamp(crop_x, 0, mask_width - 1);
                crop_y = std::clamp(crop_y, 0, mask_height - 1);
                crop_w = std::clamp(crop_w, 1, mask_width - crop_x);
                crop_h = std::clamp(crop_h, 1, mask_height - crop_y);
            }

            const size_t image_elems = selected_count * static_cast<size_t>(image_width) * image_height;
            seg_image_mask_scratch_.allocate(image_elems * sizeof(uint8_t));
            cudaResizeBinaryMasks(static_cast<const float*>(seg_mask_scratch_.device()),
                                  static_cast<int>(selected_count), mask_height, mask_width,
                                  crop_x, crop_y, crop_w, crop_h,
                                  static_cast<uint8_t*>(seg_image_mask_scratch_.device()),
                                  image_height, image_width, backend_->stream);

            std::vector<uint8_t> host_image_masks(image_elems);
            checkCuda(cudaMemcpyAsync(host_image_masks.data(), seg_image_mask_scratch_.device(),
                                      image_elems * sizeof(uint8_t), cudaMemcpyDeviceToHost, backend_->stream),
                      "cudaMemcpyAsync(restored masks)");

            std::vector<float> host_masks(total_elems);
            checkCuda(cudaMemcpyAsync(host_masks.data(), seg_mask_scratch_.device(),
                                      total_elems * sizeof(float), cudaMemcpyDeviceToHost, backend_->stream),
                      "cudaMemcpyAsync(selected masks)");
            checkCuda(cudaStreamSynchronize(backend_->stream), "cudaStreamSynchronize(selected masks)");

            for (size_t i = 0; i < selected_count; ++i) {
                Mask mask(mask_width, mask_height);
                std::memcpy(mask.data.data(), host_masks.data() + i * plane, plane * sizeof(float));
                result.masks.emplace_back(std::move(mask));
            }
            result.image_masks = std::move(host_image_masks);
        }

        return result;
    }

    void resolveSegmentSlots() {
        if (seg_slots_resolved_) return;
        const int num_outputs = static_cast<int>(backend_->numOutputs());
        auto is_integer = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kINT32 || dt == nvinfer1::DataType::kINT64;
        };
        auto is_float = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kFLOAT || dt == nvinfer1::DataType::kHALF;
        };

        for (int s = 0; s < num_outputs; ++s) {
            const auto& ti = backend_->outputAt(s);
            const auto& d  = ti.shape;
            if (d.nbDims == 4) {
                seg_mask_slot_ = s;
            } else if (d.nbDims == 3 && d.d[2] >= 4) {
                seg_box_slot_ = s;
            } else if (d.nbDims == 2 && is_integer(ti.dtype())) {
                seg_label_slot_ = s;
            } else if (d.nbDims == 2 && is_float(ti.dtype())) {
                seg_score_slot_ = s;
            }
        }

        if (seg_mask_slot_ < 0 || seg_box_slot_ < 0 || seg_label_slot_ < 0 || seg_score_slot_ < 0) {
            throw std::runtime_error(MAKE_ERROR_MESSAGE("SegmentModel: unsupported output layout; outputs=" + shapeSummary()));
        }
        seg_slots_resolved_ = true;
    }

    // PoseModel 的后处理方法实现
    PoseRes postProcessPose(int idx) {
        resolvePoseSlots();
        auto& score_tensor = out(pose_score_slot_);
        auto& class_tensor = out(pose_class_slot_);
        auto& kpt_tensor   = out(pose_kpt_slot_);
        int   nkpt         = kpt_tensor.shape.d[2];
        int   ndim         = kpt_tensor.shape.d[3];

        int    max_num = score_tensor.shape.d[1];
        float* scores  = backend_->hostFloatView(score_tensor) + idx * score_tensor.shape.d[1];
        float* kpts    = backend_->hostFloatView(kpt_tensor) + idx * kpt_tensor.shape.d[1] * nkpt * ndim;
        float  conf_thresh = backend_->infer_config.config.conf_thresh;

        // 带 orig_target_sizes 时关键点已是原图像素坐标
        const bool pixels    = outputsInPixels();
        int        height    = backend_->imageInput().shape.d[2];
        int        width     = backend_->imageInput().shape.d[3];
        auto&      transform = transformAt(idx);

        PoseRes result;
        result.num = 0;
        result.boxes.reserve(max_num);
        result.scores.reserve(max_num);
        result.classes.reserve(max_num);
        result.kpts.reserve(max_num);

        for (int i = 0; i < max_num; ++i) {
            if (scores[i] <= conf_thresh) continue;
            std::vector<KeyPoint> keypoints;
            keypoints.reserve(nkpt);
            float left = 0.0f, top = 0.0f, right = 0.0f, bottom = 0.0f;
            for (int j = 0; j < nkpt; ++j) {
                float x = kpts[i * nkpt * ndim + j * ndim];
                float y = kpts[i * nkpt * ndim + j * ndim + 1];
                if (!pixels) {
                    x *= width;
                    y *= height;
                    transform.apply(x, y, &x, &y);
                }

                if (j == 0) {
                    left = right = x;
                    top = bottom = y;
                } else {
                    left   = std::min(left, x);
                    top    = std::min(top, y);
                    right  = std::max(right, x);
                    bottom = std::max(bottom, y);
                }
                keypoints.emplace_back((ndim == 2) ? KeyPoint(x, y) : KeyPoint(x, y, kpts[i * nkpt * ndim + j * ndim + 2]));
            }

            result.boxes.emplace_back(Box{left, top, right, bottom});
            result.scores.push_back(scores[i]);
            result.classes.push_back(labelAt(class_tensor, idx, i));
            result.kpts.emplace_back(std::move(keypoints));
            ++result.num;
        }
        return result;
    }

    void resolvePoseSlots() {
        if (pose_slots_resolved_) return;
        const int num_outputs = static_cast<int>(backend_->numOutputs());
        auto is_integer = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kINT32 || dt == nvinfer1::DataType::kINT64;
        };
        auto is_float = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kFLOAT || dt == nvinfer1::DataType::kHALF;
        };

        for (int s = 0; s < num_outputs; ++s) {
            const auto& ti = backend_->outputAt(s);
            const auto& d  = ti.shape;
            if (d.nbDims == 4) {
                pose_kpt_slot_ = s;
            } else if (d.nbDims == 2 && is_integer(ti.dtype())) {
                pose_class_slot_ = s;
            } else if (d.nbDims == 2 && is_float(ti.dtype())) {
                pose_score_slot_ = s;
            }
        }

        if (pose_kpt_slot_ < 0 || pose_class_slot_ < 0 || pose_score_slot_ < 0) {
            throw std::runtime_error(MAKE_ERROR_MESSAGE("PoseModel: unsupported output layout; outputs=" + shapeSummary()));
        }
        pose_slots_resolved_ = true;
    }

    // SemSegModel 的后处理方法实现：GPU 对 logits [B, C, H, W] 逐像素 argmax，仅回传标签图
    SemSegRes postProcessSemSeg(int idx) {
        resolveSemSegSlot();
        auto& logits_tensor = out(semseg_logits_slot_);
        const auto& d       = logits_tensor.shape;

        const int    num_classes = d.d[1];
        const int    h           = d.d[2];
        const int    w           = d.d[3];
        const size_t pixels      = static_cast<size_t>(h) * w;

        semseg_label_scratch_.allocate(pixels * sizeof(int));

        const bool   logits_half      = logits_tensor.dtype() == nvinfer1::DataType::kHALF;
        const size_t logits_elem_bytes = logits_half ? sizeof(__half) : sizeof(float);
        const uint8_t* logits = static_cast<const uint8_t*>(logits_tensor.buffer().device()) +
                                static_cast<size_t>(idx) * num_classes * pixels * logits_elem_bytes;
        cudaSemSegArgmax(logits, logits_half, num_classes, static_cast<int>(pixels),
                         static_cast<int*>(semseg_label_scratch_.device()), backend_->stream);

        std::vector<int> labels(pixels);
        checkCuda(cudaMemcpyAsync(labels.data(), semseg_label_scratch_.device(),
                                  pixels * sizeof(int), cudaMemcpyDeviceToHost, backend_->stream),
                  "cudaMemcpyAsync(semseg labels)");
        checkCuda(cudaStreamSynchronize(backend_->stream), "cudaStreamSynchronize(semseg labels)");

        return SemSegRes(num_classes, w, h, std::move(labels));
    }

    void resolveSemSegSlot() {
        if (semseg_slot_resolved_) return;
        const int num_outputs = static_cast<int>(backend_->numOutputs());
        auto is_float = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kFLOAT || dt == nvinfer1::DataType::kHALF;
        };

        // 语义分割引擎通常只有 1 个 4D 浮点输出 [B, C, H, W]
        for (int s = 0; s < num_outputs; ++s) {
            const auto& ti = backend_->outputAt(s);
            const auto& d  = ti.shape;
            if (d.nbDims == 4 && is_float(ti.dtype())) {
                semseg_logits_slot_ = s;
                break;
            }
        }

        if (semseg_logits_slot_ < 0) {
            throw std::runtime_error(MAKE_ERROR_MESSAGE("SemSegModel: unsupported output layout; outputs=" + shapeSummary()));
        }
        semseg_slot_resolved_ = true;
    }

    // DepthModel 的后处理方法实现：GPU 完成 fp16->fp32 转换，仅回传最终深度图
    DepthRes postProcessDepth(int idx) {
        resolveDepthSlot();
        auto& depth_tensor = out(depth_map_slot_);
        const auto& d       = depth_tensor.shape;

        const int    h       = d.d[1];
        const int    w       = d.d[2];
        const size_t pixels  = static_cast<size_t>(h) * w;

        std::vector<float> depth(pixels);
        const bool   is_half       = depth_tensor.dtype() == nvinfer1::DataType::kHALF;
        const size_t elem_bytes    = is_half ? sizeof(__half) : sizeof(float);
        const uint8_t* src = static_cast<const uint8_t*>(depth_tensor.buffer().device()) +
                             static_cast<size_t>(idx) * pixels * elem_bytes;
        const void* host_src = src;
        if (is_half) {
            depth_scratch_.allocate(pixels * sizeof(float));
            cudaHalfToFloat(src, static_cast<float*>(depth_scratch_.device()),
                            static_cast<int>(pixels), backend_->stream);
            host_src = depth_scratch_.device();
        }
        checkCuda(cudaMemcpyAsync(depth.data(), host_src, pixels * sizeof(float),
                                  cudaMemcpyDeviceToHost, backend_->stream),
                  "cudaMemcpyAsync(depth map)");
        checkCuda(cudaStreamSynchronize(backend_->stream), "cudaStreamSynchronize(depth map)");
        return DepthRes(w, h, std::move(depth));
    }

    void resolveDepthSlot() {
        if (depth_slot_resolved_) return;
        const int num_outputs = static_cast<int>(backend_->numOutputs());
        auto is_float = [](nvinfer1::DataType dt) {
            return dt == nvinfer1::DataType::kFLOAT || dt == nvinfer1::DataType::kHALF;
        };

        // 深度引擎通常只有 1 个 3D 浮点输出 [B, H, W]
        for (int s = 0; s < num_outputs; ++s) {
            const auto& ti = backend_->outputAt(s);
            const auto& d  = ti.shape;
            if (d.nbDims == 3 && is_float(ti.dtype())) {
                depth_map_slot_ = s;
                break;
            }
        }

        if (depth_map_slot_ < 0) {
            throw std::runtime_error(MAKE_ERROR_MESSAGE("DepthModel: unsupported output layout; outputs=" + shapeSummary()));
        }
        depth_slot_resolved_ = true;
    }

private:
    std::unique_ptr<TrtBackend> backend_;           // < TensorRT 后端
    unsigned long long          total_request_{0};  // < 总请求数
    std::unique_ptr<GpuTimer>   infer_gpu_trace_;   // < GPU推理计时器
    std::unique_ptr<CpuTimer>   infer_cpu_trace_;   // < CPU推理计时器
    DetectVariant               detect_variant_resolved_{DetectVariant::Auto};  // < 缓存的检测变体（Auto 表示尚未解析）

    // 输出槽位（相对 backend_->outputAt()，引擎输出顺序不保证固定）
    int det_label_slot_{-1}, det_box_slot_{-1}, det_score_slot_{-1}, det_logit_slot_{-1};

    bool obb_slots_resolved_{false};
    int  obb_box_slot_{-1}, obb_score_slot_{-1}, obb_num_slot_{-1}, obb_class_slot_{-1};

    bool seg_slots_resolved_{false};
    int  seg_label_slot_{-1}, seg_box_slot_{-1}, seg_score_slot_{-1}, seg_mask_slot_{-1};

    bool pose_slots_resolved_{false};
    int  pose_score_slot_{-1}, pose_class_slot_{-1}, pose_kpt_slot_{-1};

    bool semseg_slot_resolved_{false};
    int  semseg_logits_slot_{-1};

    bool depth_slot_resolved_{false};
    int  depth_map_slot_{-1};

    // GPU 后处理临时显存（独立于输出缓冲，按需复用）
    Buffer seg_index_scratch_{MemoryType::Device};
    Buffer seg_mask_scratch_{MemoryType::Device};
    Buffer seg_image_mask_scratch_{MemoryType::Device};
    Buffer semseg_label_scratch_{MemoryType::Device};
    Buffer depth_scratch_{MemoryType::Device};
};

BaseModel::BaseModel()  = default;
BaseModel::~BaseModel() = default;

BaseModel::BaseModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : impl_(std::make_unique<Impl>(trt_engine_file, infer_option)) {}

BaseModel::BaseModel(const std::string& trt_engine_file, const InferOption& infer_option, bool keep_outputs_on_device)
    : impl_(std::make_unique<Impl>(trt_engine_file, infer_option, keep_outputs_on_device)) {}

int BaseModel::batch() const {
    return impl_->batch();
}

std::tuple<std::string, std::string, std::string> BaseModel::performanceReport() {
    return impl_->performanceReport();
}

ClassifyModel::ClassifyModel()  = default;
ClassifyModel::~ClassifyModel() = default;

ClassifyModel::ClassifyModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : BaseModel(trt_engine_file, infer_option) {}

std::unique_ptr<ClassifyModel> ClassifyModel::clone() const {
    auto clone_model   = std::make_unique<ClassifyModel>();
    clone_model->impl_ = impl_->clone();
    return clone_model;
}

std::vector<ClassifyRes> ClassifyModel::predict(const std::vector<Image>& images) {
    auto processImages = [this](size_t num) -> std::vector<ClassifyRes> {
        std::vector<ClassifyRes> results(num);
        for (size_t idx = 0; idx < num; ++idx) {
            results[idx] = this->impl_->postProcessClassify(idx);
        }
        return results;
    };

    // withPerformanceReport
    return impl_->withPerformanceReport<decltype(processImages), std::vector<ClassifyRes>>(images, processImages);
}

ClassifyRes ClassifyModel::predict(const Image& image) {
    return predict(std::vector<Image>{image}).front();
}

DetectModel::DetectModel()  = default;
DetectModel::~DetectModel() = default;

DetectModel::DetectModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : BaseModel(trt_engine_file, infer_option) {}

std::unique_ptr<DetectModel> DetectModel::clone() const {
    auto clone_model   = std::make_unique<DetectModel>();
    clone_model->impl_ = impl_->clone();
    return clone_model;
}

std::vector<DetectRes> DetectModel::predict(const std::vector<Image>& images) {
    auto processImages = [this](size_t num) -> std::vector<DetectRes> {
        std::vector<DetectRes> results(num);
        for (size_t idx = 0; idx < num; ++idx) {
            results[idx] = this->impl_->postProcessDetect(idx);
        }
        return results;
    };

    // withPerformanceReport
    return impl_->withPerformanceReport<decltype(processImages), std::vector<DetectRes>>(images, processImages);
}

DetectRes DetectModel::predict(const Image& image) {
    return predict(std::vector<Image>{image}).front();
}

OBBModel::OBBModel()  = default;
OBBModel::~OBBModel() = default;

OBBModel::OBBModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : BaseModel(trt_engine_file, infer_option) {}

std::unique_ptr<OBBModel> OBBModel::clone() const {
    auto clone_model   = std::make_unique<OBBModel>();
    clone_model->impl_ = impl_->clone();
    return clone_model;
}

std::vector<OBBRes> OBBModel::predict(const std::vector<Image>& images) {
    auto processImages = [this](size_t num) -> std::vector<OBBRes> {
        std::vector<OBBRes> results(num);
        for (size_t idx = 0; idx < num; ++idx) {
            results[idx] = this->impl_->postProcessOBB(idx);
        }
        return results;
    };

    // withPerformanceReport
    return impl_->withPerformanceReport<decltype(processImages), std::vector<OBBRes>>(images, processImages);
}

OBBRes OBBModel::predict(const Image& image) {
    return predict(std::vector<Image>{image}).front();
}

SegmentModel::SegmentModel()  = default;
SegmentModel::~SegmentModel() = default;

SegmentModel::SegmentModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : BaseModel(trt_engine_file, infer_option, true) {}

std::unique_ptr<SegmentModel> SegmentModel::clone() const {
    auto clone_model   = std::make_unique<SegmentModel>();
    clone_model->impl_ = impl_->clone();
    return clone_model;
}

std::vector<SegmentRes> SegmentModel::predict(const std::vector<Image>& images) {
    auto processImages = [this, &images](size_t num) -> std::vector<SegmentRes> {
        std::vector<SegmentRes> results(num);
        for (size_t idx = 0; idx < num; ++idx) {
            results[idx] = this->impl_->postProcessSegment(idx, images[idx].width, images[idx].height);
        }
        return results;
    };

    // withPerformanceReport
    return impl_->withPerformanceReport<decltype(processImages), std::vector<SegmentRes>>(images, processImages);
}

SegmentRes SegmentModel::predict(const Image& image) {
    return predict(std::vector<Image>{image}).front();
}

PoseModel::PoseModel()  = default;
PoseModel::~PoseModel() = default;

PoseModel::PoseModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : BaseModel(trt_engine_file, infer_option) {}

std::unique_ptr<PoseModel> PoseModel::clone() const {
    auto clone_model   = std::make_unique<PoseModel>();
    clone_model->impl_ = impl_->clone();
    return clone_model;
}

std::vector<PoseRes> PoseModel::predict(const std::vector<Image>& images) {
    auto processImages = [this](size_t num) -> std::vector<PoseRes> {
        std::vector<PoseRes> results(num);
        for (size_t idx = 0; idx < num; ++idx) {
            results[idx] = this->impl_->postProcessPose(idx);
        }
        return results;
    };

    // withPerformanceReport
    return impl_->withPerformanceReport<decltype(processImages), std::vector<PoseRes>>(images, processImages);
}

PoseRes PoseModel::predict(const Image& image) {
    return predict(std::vector<Image>{image}).front();
}

SemSegModel::SemSegModel()  = default;
SemSegModel::~SemSegModel() = default;

SemSegModel::SemSegModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : BaseModel(trt_engine_file, infer_option, true) {}

std::unique_ptr<SemSegModel> SemSegModel::clone() const {
    auto clone_model   = std::make_unique<SemSegModel>();
    clone_model->impl_ = impl_->clone();
    return clone_model;
}

std::vector<SemSegRes> SemSegModel::predict(const std::vector<Image>& images) {
    auto processImages = [this](size_t num) -> std::vector<SemSegRes> {
        std::vector<SemSegRes> results(num);
        for (size_t idx = 0; idx < num; ++idx) {
            results[idx] = this->impl_->postProcessSemSeg(idx);
        }
        return results;
    };

    // withPerformanceReport
    return impl_->withPerformanceReport<decltype(processImages), std::vector<SemSegRes>>(images, processImages);
}

SemSegRes SemSegModel::predict(const Image& image) {
    return predict(std::vector<Image>{image}).front();
}

DepthModel::DepthModel()  = default;
DepthModel::~DepthModel() = default;

DepthModel::DepthModel(const std::string& trt_engine_file, const InferOption& infer_option)
    : BaseModel(trt_engine_file, infer_option, true) {}

std::unique_ptr<DepthModel> DepthModel::clone() const {
    auto clone_model   = std::make_unique<DepthModel>();
    clone_model->impl_ = impl_->clone();
    return clone_model;
}

std::vector<DepthRes> DepthModel::predict(const std::vector<Image>& images) {
    auto processImages = [this](size_t num) -> std::vector<DepthRes> {
        std::vector<DepthRes> results(num);
        for (size_t idx = 0; idx < num; ++idx) {
            results[idx] = this->impl_->postProcessDepth(idx);
        }
        return results;
    };

    // withPerformanceReport
    return impl_->withPerformanceReport<decltype(processImages), std::vector<DepthRes>>(images, processImages);
}

DepthRes DepthModel::predict(const Image& image) {
    return predict(std::vector<Image>{image}).front();
}

}  // namespace trtdetr
