/**
 * @file trtdetr.cpp
 * @brief pybind11 绑定：将 TensorRT-DETR C++ API 暴露为 Python 模块
 * @date 2026-10-05
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#include <pybind11/cast.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "infer/trtdetr.hpp"

namespace py = pybind11;

namespace {

/**
 * @brief NumPy HWC uint8 数组 -> trtdetr::Image
 *
 * 要求三维数组且通道数为 3，pitch 取第一行的字节跨度。
 */
trtdetr::Image numpyToImage(const py::array_t<uint8_t>& src) {
    py::buffer_info buf = src.request();
    if (buf.ndim != 3 || buf.shape[2] != 3) {
        throw std::invalid_argument("Require rank of array to be 3 with HWC format while converting it to trtdetr::Image.");
    }
    return trtdetr::Image(buf.ptr, buf.shape[1], buf.shape[0], buf.shape[2], buf.strides[0]);
}

/**
 * @brief 一维数组导出辅助：把连续内存包装成只读 NumPy 数组
 *
 * owner 持有底层存储，保证数组生命周期安全。
 */
template <typename T>
py::array wrapArray1D(const T* data, size_t n) {
    auto* owner = new std::vector<T>(data, data + n);
    return py::array(
        py::buffer_info(
            owner->data(), sizeof(T), py::format_descriptor<T>::format(),
            1, std::vector<size_t>{n}, std::vector<size_t>{sizeof(T)}),
        py::cast(owner));
}

// ---------------------------------------------------------------------------
// result 子模块
// ---------------------------------------------------------------------------

/// 各结果类型的英文说明
template <typename ResultType>
const char* resultDoc() {
    if constexpr (std::is_same_v<ResultType, trtdetr::DetectRes>) {
        return "A class representing object detection results containing bounding boxes, predicted classes and their confidence scores.";
    } else if constexpr (std::is_same_v<ResultType, trtdetr::OBBRes>) {
        return "A class representing oriented object detection results containing rotated bounding boxes, predicted classes and their confidence scores.";
    } else if constexpr (std::is_same_v<ResultType, trtdetr::SegmentRes>) {
        return "A class representing instance segmentation results containing bounding boxes, segmentation masks, predicted classes and their confidence scores.";
    } else if constexpr (std::is_same_v<ResultType, trtdetr::PoseRes>) {
        return "A class representing pose estimation results containing bounding boxes, keypoints, predicted classes and their confidence scores.";
    } else if constexpr (std::is_same_v<ResultType, trtdetr::SemSegRes>) {
        return "A class representing semantic segmentation results containing a per-pixel class label map.";
    } else if constexpr (std::is_same_v<ResultType, trtdetr::DepthRes>) {
        return "A class representing depth estimation results containing a per-pixel depth map (meters).";
    } else {
        return "A class representing classification results containing predicted classes and their confidence scores.";
    }
}

/// 带矩形框的结果类型导出 xyxy（及 OBB 的四角点）数组
template <typename ResultType>
void bindBoxAccessors(py::class_<ResultType, trtdetr::BaseRes>& cls) {
    if constexpr (std::is_same_v<ResultType, trtdetr::DetectRes> ||
                  std::is_same_v<ResultType, trtdetr::OBBRes> ||
                  std::is_same_v<ResultType, trtdetr::SegmentRes> ||
                  std::is_same_v<ResultType, trtdetr::PoseRes>) {
        cls.def_property_readonly(
            "xyxy",
            [](const ResultType& r) -> py::array {
                auto* owner = new std::vector<int>;
                owner->reserve(r.boxes.size() * 4);
                for (const auto& b : r.boxes) {
                    const auto& arr = b.xyxy();
                    owner->insert(owner->end(), arr.begin(), arr.end());
                }
                return py::array(
                    py::buffer_info(
                        owner->data(), sizeof(int), py::format_descriptor<int>::format(),
                        2, std::vector<size_t>{r.boxes.size(), 4},
                        std::vector<size_t>{sizeof(int) * 4, sizeof(int)}),
                    py::cast(owner));
            },
            "An array of shape (n, 4) containing the bounding boxes "
            "coordinates in format [x1, y1, x2, y2].");

        if constexpr (std::is_same_v<ResultType, trtdetr::OBBRes>) {
            cls.def_property_readonly(
                "xyxyxyxy",
                [](const ResultType& r) -> py::array {
                    auto* owner = new std::vector<int>;
                    owner->reserve(r.boxes.size() * 8);
                    for (const auto& b : r.boxes) {
                        const std::array<int, 8>& arr = b.xyxyxyxy();
                        owner->insert(owner->end(), arr.begin(), arr.end());
                    }
                    return py::array(
                        py::buffer_info(
                            owner->data(), sizeof(int), py::format_descriptor<int>::format(),
                            3, std::vector<size_t>{r.boxes.size(), 4, 2},
                            std::vector<size_t>{sizeof(int) * 8, sizeof(int) * 2, sizeof(int)}),
                        py::cast(owner));
                },
                "An array of shape (n, 4, 2) containing the bounding boxes "
                "coordinates in format [[x1, y1], [x2, y2], [x3, y3], [x4, y4]].");
        }
    }
}

/// 分割结果导出 (n, H, W) 掩码数组
void bindMaskAccessor(py::class_<trtdetr::SegmentRes, trtdetr::BaseRes>& cls) {
    cls.def_property_readonly(
        "masks",
        [](const trtdetr::SegmentRes& r) -> py::array {
            if (r.masks.empty()) return py::array_t<float>();
            const size_t n = r.masks.size();
            const size_t h = r.masks[0].height;
            const size_t w = r.masks[0].width;

            auto* owner = new std::vector<float>;
            owner->reserve(n * h * w);
            for (const auto& mask : r.masks) owner->insert(owner->end(), mask.data.begin(), mask.data.end());
            return py::array(
                py::buffer_info(
                    owner->data(), sizeof(float), py::format_descriptor<float>::format(),
                    3, {n, h, w}, {sizeof(float) * h * w, sizeof(float) * w, sizeof(float)}),
                py::cast(owner));
        },
        "An array of shape (n, H, W) containing the segmentation masks.");

    cls.def_property_readonly(
        "image_masks",
        [](const trtdetr::SegmentRes& r) -> py::array {
            const size_t h = static_cast<size_t>(r.image_mask_height);
            const size_t w = static_cast<size_t>(r.image_mask_width);
            if (h == 0 || w == 0) return py::array_t<uint8_t>();
            const size_t n = r.image_masks.size() / (h * w);
            py::array_t<uint8_t> array({static_cast<py::ssize_t>(n),
                                        static_cast<py::ssize_t>(h),
                                        static_cast<py::ssize_t>(w)});
            if (!r.image_masks.empty()) {
                std::memcpy(array.mutable_data(), r.image_masks.data(), r.image_masks.size());
            }
            return array;
        },
        "Binary masks restored to the original image size, shape (n, H, W), values 0/1.");
}

/// 姿态结果导出 (n, m, c) 关键点数组
void bindKeypointAccessor(py::class_<trtdetr::PoseRes, trtdetr::BaseRes>& cls) {
    cls.def_property_readonly(
        "kpts",
        [](const trtdetr::PoseRes& r) -> py::array {
            const size_t n = r.kpts.size();
            const size_t m = r.kpts.empty() ? 0 : r.kpts[0].size();
            const size_t c = r.kpts.empty() || r.kpts[0].empty() ? 0 : r.kpts[0][0].conf ? 3 : 2;

            py::array_t<float> array({n, m, c});
            auto rptr = array.mutable_unchecked<3>();
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < m; ++j) {
                    rptr(i, j, 0) = r.kpts[i][j].x;
                    rptr(i, j, 1) = r.kpts[i][j].y;
                    if (c == 3) rptr(i, j, 2) = r.kpts[i][j].conf.value_or(0.0f);
                }
            }
            return array;
        },
        "An array of shape (n, m, c) containing n detected objects, "
        "each composed of m equally-sized sets of keypoints and confidence scores of each keypoint. "
        "Where each point is [x, y] if c is 2, or [x, y, conf] if c is 3.");
}

/// 语义分割结果导出逐像素标签图 (H, W)
void bindSemSegAccessor(py::class_<trtdetr::SemSegRes>& cls) {
    cls.def_property_readonly(
        "labels",
        [](const trtdetr::SemSegRes& r) -> py::array {
            auto* owner = new std::vector<int>(r.labels);
            return py::array(
                py::buffer_info(
                    owner->data(), sizeof(int), py::format_descriptor<int>::format(),
                    2, {static_cast<size_t>(r.height), static_cast<size_t>(r.width)},
                    {sizeof(int) * static_cast<size_t>(r.width), sizeof(int)}),
                py::cast(owner));
        },
        "An array of shape (H, W) containing the per-pixel class label map "
        "(in model input resolution).");
}

/// 深度估计结果导出逐像素深度图 (H, W)
void bindDepthAccessor(py::class_<trtdetr::DepthRes>& cls) {
    cls.def_property_readonly(
        "depth",
        [](const trtdetr::DepthRes& r) -> py::array {
            auto* owner = new std::vector<float>(r.depth);
            return py::array(
                py::buffer_info(
                    owner->data(), sizeof(float), py::format_descriptor<float>::format(),
                    2, {static_cast<size_t>(r.height), static_cast<size_t>(r.width)},
                    {sizeof(float) * static_cast<size_t>(r.width), sizeof(float)}),
                py::cast(owner));
        },
        "An array of shape (H, W) containing the per-pixel depth map in meters "
        "(in model input resolution).");
}

template <typename ResultType>
void bindResult(py::module& m, const std::string& name) {
    py::class_<ResultType, trtdetr::BaseRes> cls(m, name.c_str(), resultDoc<ResultType>());
    bindBoxAccessors(cls);
    if constexpr (std::is_same_v<ResultType, trtdetr::SegmentRes>) bindMaskAccessor(cls);
    if constexpr (std::is_same_v<ResultType, trtdetr::PoseRes>) bindKeypointAccessor(cls);
}

void bindResultModule(py::module& m) {
    m.doc() = "Result module of trtdetr, providing Python bindings for various computer vision result types including classification, object detection, rotated object detection, instance segmentation, semantic segmentation, depth estimation and pose estimation.";

    // 基类：数量 / 类别 / 置信度等公共字段
    py::class_<trtdetr::BaseRes>(m, "BaseRes",
                                 "A base class for all result types, providing common properties like number of results, class IDs, and confidence scores.")
        .def("__len__", [](const trtdetr::BaseRes& r) { return r.num; },
             "Return the number of detected objects via Python's len() function.")
        .def_property_readonly(
            "class_id",
            [](const trtdetr::BaseRes& r) -> py::array {
                return wrapArray1D(r.classes.data(), r.classes.size());
            },
            "An array of shape (n,) containing the class IDs of the detections.")
        .def_property_readonly(
            "confidence",
            [](const trtdetr::BaseRes& r) -> py::array {
                return wrapArray1D(r.scores.data(), r.scores.size());
            },
            "An array of shape (n,) containing the confidence scores of the detections.");

    bindResult<trtdetr::DetectRes>(m, "DetectRes");
    bindResult<trtdetr::OBBRes>(m, "OBBRes");
    bindResult<trtdetr::SegmentRes>(m, "SegmentRes");
    bindResult<trtdetr::PoseRes>(m, "PoseRes");
    bindResult<trtdetr::ClassifyRes>(m, "ClassifyRes");

    // 语义分割 / 深度估计结果不继承 BaseRes（无检测框概念），单独绑定
    {
        py::class_<trtdetr::SemSegRes> cls(m, "SemSegRes", resultDoc<trtdetr::SemSegRes>());
        cls.def(py::init<>())
            .def_property_readonly("num_classes", [](const trtdetr::SemSegRes& r) { return r.num_classes; },
                                  "Number of semantic classes (channel count of the engine output).")
            .def_property_readonly("width", [](const trtdetr::SemSegRes& r) { return r.width; }, "Label map width.")
            .def_property_readonly("height", [](const trtdetr::SemSegRes& r) { return r.height; }, "Label map height.");
        bindSemSegAccessor(cls);
    }
    {
        py::class_<trtdetr::DepthRes> cls(m, "DepthRes", resultDoc<trtdetr::DepthRes>());
        cls.def(py::init<>())
            .def_property_readonly("width", [](const trtdetr::DepthRes& r) { return r.width; }, "Depth map width.")
            .def_property_readonly("height", [](const trtdetr::DepthRes& r) { return r.height; }, "Depth map height.");
        bindDepthAccessor(cls);
    }
}

// ---------------------------------------------------------------------------
// option 子模块
// ---------------------------------------------------------------------------

void bindOptionModule(py::module& m) {
    m.doc() = "Option module of trtdetr, providing comprehensive configuration options for inference including device selection, performance monitoring, and image preprocessing.";

    py::enum_<trtdetr::DetectVariant>(m, "DetectVariant",
        "Output layout variant used by DetectModel. Use Auto to let the library infer from the "
        "TensorRT engine output tensors; specify explicitly when the engine uses non-standard names.")
        .value("Auto",        trtdetr::DetectVariant::Auto,        "Auto-detect (default).")
        .value("EdgeDETR",    trtdetr::DetectVariant::EdgeDETR,    "3 outputs: labels/boxes/scores, boxes are normalized xyxy.")
        .value("RFDETR",      trtdetr::DetectVariant::RFDETR,      "2 outputs: pred_boxes (normalized cxcywh) + logits (raw logits).")
        .value("YoloEnd2End", trtdetr::DetectVariant::YoloEnd2End, "1 output [B,N,6] with xyxy (model input pixels) + score + class.")
        .value("DETRDeploy",  trtdetr::DetectVariant::DETRDeploy,  "3 outputs (labels/boxes/scores) from official RT-DETR/D-FINE/DEIM exports; boxes are original-image pixels (images + orig_target_sizes input).");

    py::class_<trtdetr::InferOption>(m, "InferOption",
        "A class to configure advanced inference options for trtdetr models, controlling device selection, performance monitoring, and image preprocessing.")
        .def(py::init<>())
        .def("set_device_id", &trtdetr::InferOption::setDeviceId, "Set the device ID (GPU) for inference.")
        .def("enable_profile", &trtdetr::InferOption::enablePerformanceReport, "Enable performance profile for inference.")
        .def("enable_swap_rb", &trtdetr::InferOption::enableSwapRB, "Enable RGB-to-BGR swap for image input.")
        .def("set_border_value", &trtdetr::InferOption::setBorderValue, "Set border value for image resizing (used for padding).")
        .def("set_conf_thresh", &trtdetr::InferOption::setConfThresh, "Set confidence threshold for post-processing.")
        .def("set_normalize_params", &trtdetr::InferOption::setNormalizeParams, "Set normalization parameters for image preprocessing.")
        .def("set_input_dimensions", &trtdetr::InferOption::setInputDimensions, "Set the input dimensions (height, width) for the model.")
        .def("set_detect_variant", &trtdetr::InferOption::setDetectVariant,
             "Set the DetectModel output variant. Default DetectVariant.Auto lets the library sniff it from the engine outputs.")
        .def("enable_stretch_preprocess", &trtdetr::InferOption::enableStretchPreprocess,
             "Use direct stretching (no letterbox padding) for preprocessing. Required by models like GTR that were trained/evaluated with stretching.");
}

// ---------------------------------------------------------------------------
// model 子模块
// ---------------------------------------------------------------------------

template <typename ModelType>
void bindModel(py::module& m, const std::string& name) {
    py::class_<ModelType, std::unique_ptr<ModelType>>(m, name.c_str(),
        "A trtdetr model class for performing computer vision inference tasks with TensorRT acceleration.")
        .def(py::init<const std::string&, const trtdetr::InferOption&>(),
             "Initialize the model with a TensorRT engine file path and inference configuration options.")
        .def("clone", &ModelType::clone,
             "Create a clone of the current model instance with the same configuration (shared engine, create a new context).")
        .def("predict",
             [](ModelType& self, py::array& input) { return self.predict(numpyToImage(input)); },
             "Run inference on a single image represented as a HWC-format numpy array (height, width, channels).")
        .def("predict",
             [](ModelType& self, std::vector<py::array>& inputs) {
                 std::vector<trtdetr::Image> images;
                 images.reserve(inputs.size());
                 for (auto& arr : inputs) images.push_back(numpyToImage(arr));
                 return self.predict(images);
             },
             "Run batch inference on a list of images, each represented as a HWC-format numpy array.")
        .def("profile",
             [](ModelType& self) {
                 auto report = self.performanceReport();
                 return std::make_tuple(py::str(std::get<0>(report)),
                                        py::str(std::get<1>(report)),
                                        py::str(std::get<2>(report)));
             },
             "Get the performance profile of the model as a tuple of (preprocess_time, inference_time, postprocess_time).")
        .def_property_readonly("batch", &ModelType::batch,
                               "Get the maximum batch size supported by the model for batch inference.");
}

void bindModelModule(py::module& m) {
    m.doc() =
        "Model module of trtdetr, providing TensorRT-accelerated inference for computer vision tasks, "
        "including ClassifyModel, DetectModel, OBBModel, SegmentModel, SemSegModel, DepthModel, and PoseModel.";

    bindModel<trtdetr::DetectModel>(m, "DetectModel");
    bindModel<trtdetr::OBBModel>(m, "OBBModel");
    bindModel<trtdetr::SegmentModel>(m, "SegmentModel");
    bindModel<trtdetr::PoseModel>(m, "PoseModel");
    bindModel<trtdetr::ClassifyModel>(m, "ClassifyModel");
    bindModel<trtdetr::SemSegModel>(m, "SemSegModel");
    bindModel<trtdetr::DepthModel>(m, "DepthModel");
}

}  // namespace

PYBIND11_MODULE(py_trtdetr, m) {
    m.doc() = "Python bindings for trtdetr, providing TensorRT-accelerated inference for computer vision tasks.";

    py::module option_module = m.def_submodule("option");
    bindOptionModule(option_module);

    py::module result_module = m.def_submodule("result");
    bindResultModule(result_module);

    py::module model_module = m.def_submodule("model");
    bindModelModule(model_module);
}
