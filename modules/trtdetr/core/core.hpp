/**
 * @file core.hpp
 * @brief TensorRT 运行时封装：日志器、引擎管理器与 CUDA 图
 * @date 2026-10-05
 *
 * @copyright 基于 TensorRT-YOLO (https://github.com/laugh12321/TensorRT-YOLO) 修改而来，
 *            Copyright (c) 2025 laugh12321，GPL-3.0。
 *            Copyright (c) 2026 TensorRT-DETR Authors，GPL-3.0。
 */

#pragma once

#include <NvInferPlugin.h>

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtdetr {

// ---------------------------------------------------------------------------
// TRTLogger: TensorRT 日志器，将 TRT 日志按级别过滤后输出到 stderr
// ---------------------------------------------------------------------------
class TRTLogger : public nvinfer1::ILogger {
public:
    explicit TRTLogger(Severity level = Severity::kINFO) : level_(level) {}

    TRTLogger(const TRTLogger&)            = delete;
    TRTLogger& operator=(const TRTLogger&) = delete;

    void log(Severity severity, const char* msg) noexcept override {
        if (severity > level_) return;
        const char* tag = "[TRT] ";
        switch (severity) {
            case Severity::kINTERNAL_ERROR: tag = "[TRT][FATAL] "; break;
            case Severity::kERROR:          tag = "[TRT][ERROR] "; break;
            case Severity::kWARNING:        tag = "[TRT][WARN ] "; break;
            case Severity::kINFO:           tag = "[TRT][INFO ] "; break;
            case Severity::kVERBOSE:        tag = "[TRT][DEBUG] "; break;
        }
        std::fprintf(stderr, "%s%s\n", tag, msg);
    }

private:
    Severity level_;
};

// ---------------------------------------------------------------------------
// checkCuda: CUDA 调用失败时抛出异常的辅助函数
// ---------------------------------------------------------------------------
inline void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(err));
    }
}

// ---------------------------------------------------------------------------
// CudaGraph: 流捕获 / 实例化 / 重放封装
//
// 典型流程：
//   1. 预热后 beginCapture(stream)；
//   2. 在 stream 上执行需要捕获的操作（memcpy、kernel、enqueueV3 等）；
//   3. endCapture(stream) 完成捕获并实例化；
//   4. 如需在重放间修改节点参数，先 initializeNodes() 拿到节点句柄，
//      再用 updateKernelNodeParams / updateMemcpyNodeParams 修改；
//   5. 每次重放调用 launch(stream)。
// ---------------------------------------------------------------------------
class CudaGraph {
public:
    CudaGraph() = default;
    ~CudaGraph() { destroy(); }

    CudaGraph(const CudaGraph&)            = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;

    /// 释放图与执行实例
    void destroy() {
        if (exec_) {
            cudaGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
        if (graph_) {
            cudaGraphDestroy(graph_);
            graph_ = nullptr;
        }
        nodes_.clear();
    }

    void beginCapture(cudaStream_t stream) {
        checkCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    }

    void endCapture(cudaStream_t stream) {
        cudaError_t err = cudaStreamEndCapture(stream, &graph_);
        if (err != cudaSuccess) {
            graph_ = nullptr;
            checkCuda(err, "cudaStreamEndCapture");
        }
        err = cudaGraphInstantiate(&exec_, graph_, 0);
        if (err != cudaSuccess) {
            cudaGraphDestroy(graph_);
            graph_ = nullptr;
            checkCuda(err, "cudaGraphInstantiate");
        }
    }

    void launch(cudaStream_t stream) {
        checkCuda(cudaGraphLaunch(exec_, stream), "cudaGraphLaunch");
    }

    bool valid() const { return exec_ != nullptr; }

    /// 获取节点句柄；count 为 0 时自动枚举全部节点
    void initializeNodes(size_t count = 0) {
        if (graph_ == nullptr) {
            throw std::runtime_error("CudaGraph: graph not captured yet");
        }
        size_t n = count;
        if (n == 0) {
            checkCuda(cudaGraphGetNodes(graph_, nullptr, &n), "cudaGraphGetNodes");
        }
        if (n == 0) {
            throw std::runtime_error("CudaGraph: captured graph is empty");
        }
        std::vector<cudaGraphNode_t> tmp(n);
        checkCuda(cudaGraphGetNodes(graph_, tmp.data(), &n), "cudaGraphGetNodes");
        nodes_.assign(tmp.begin(), tmp.begin() + n);
    }

    /// 修改第 index 个 kernel 节点的启动参数
    void updateKernelNodeParams(size_t index, void** kernelParams) {
        cudaKernelNodeParams params{};
        checkCuda(cudaGraphKernelNodeGetParams(nodes_.at(index), &params), "cudaGraphKernelNodeGetParams");
        params.kernelParams = kernelParams;
        checkCuda(cudaGraphExecKernelNodeSetParams(exec_, nodes_[index], &params), "cudaGraphExecKernelNodeSetParams");
    }

    /// 修改第 index 个 memcpy 节点的源/目的地址与大小
    void updateMemcpyNodeParams(size_t index, void* src, void* dst, size_t bytes) {
        cudaMemcpy3DParms params{};
        checkCuda(cudaGraphMemcpyNodeGetParams(nodes_.at(index), &params), "cudaGraphMemcpyNodeGetParams");
        params.srcPtr = make_cudaPitchedPtr(src, bytes, bytes, 1);
        params.dstPtr = make_cudaPitchedPtr(dst, bytes, bytes, 1);
        params.extent = make_cudaExtent(bytes, 1, 1);
        checkCuda(cudaGraphExecMemcpyNodeSetParams(exec_, nodes_[index], &params), "cudaGraphExecMemcpyNodeSetParams");
    }

private:
    cudaGraph_t                graph_ = nullptr;
    cudaGraphExec_t            exec_  = nullptr;
    std::vector<cudaGraphNode_t> nodes_;
};

// ---------------------------------------------------------------------------
// loadPluginLibrary: 加载自定义 TRT 插件动态库（如 GTR 的 libgla_plugin.so）
//
// dlopen 后库内的 REGISTER_TENSORRT_CREATOR 静态注册逻辑会把插件 Creator
// 注册到全局 PluginRegistry，必须在反序列化引用该插件的 engine 之前调用。
// 重复加载同一 so 是安全的（dlopen 引用计数幂等）。
// ---------------------------------------------------------------------------
inline void loadPluginLibrary(const std::string& path) {
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
        const char* err = dlerror();
        throw std::runtime_error("loadPluginLibrary: dlopen failed for " + path +
                                 (err ? std::string(": ") + err : std::string()));
    }
}

// ---------------------------------------------------------------------------
// TRTManager: 持有 runtime / engine / context 三件套，封装推理调用
// ---------------------------------------------------------------------------
class TRTManager {
public:
    TRTManager() = default;
    ~TRTManager() = default;

    TRTManager(const TRTManager&)            = delete;
    TRTManager& operator=(const TRTManager&) = delete;

    /// 反序列化引擎并创建执行上下文；runtime 必须活得比 engine 久，故按此顺序声明成员
    void initialize(const void* blob, std::size_t size) {
        logger_ = std::make_unique<TRTLogger>(nvinfer1::ILogger::Severity::kWARNING);
        runtime_.reset(nvinfer1::createInferRuntime(*logger_));
        if (!runtime_) throw std::runtime_error("createInferRuntime failed");

        engine_.reset(runtime_->deserializeCudaEngine(blob, size));
        if (!engine_) throw std::runtime_error("deserializeCudaEngine failed");

        context_.reset(engine_->createExecutionContext());
        if (!context_) throw std::runtime_error("createExecutionContext failed");

        initPluginOnce();
    }

    /// 共享 engine/runtime/logger，仅新建一份 context（用于多线程克隆）
    std::unique_ptr<TRTManager> clone() const {
        if (!engine_) throw std::runtime_error("TRTManager::clone before initialize");
        auto dup = std::make_unique<TRTManager>();
        dup->logger_  = logger_;
        dup->runtime_ = runtime_;
        dup->engine_  = engine_;
        dup->context_.reset(engine_->createExecutionContext());
        if (!dup->context_) throw std::runtime_error("clone: createExecutionContext failed");
        return dup;
    }

    bool setTensorAddress(const char* name, void* data) {
        return context_->setTensorAddress(name, data);
    }

    bool setInputShape(const char* name, const nvinfer1::Dims& dims) {
        return context_->setInputShape(name, dims);
    }

    bool enqueueV3(cudaStream_t stream) {
        return context_->enqueueV3(stream);
    }

    nvinfer1::Dims getTensorShape(const char* name) const noexcept {
        return engine_->getTensorShape(name);
    }

    nvinfer1::DataType getTensorDataType(const char* name) const noexcept {
        return engine_->getTensorDataType(name);
    }

    nvinfer1::TensorIOMode getTensorIOMode(const char* name) const noexcept {
        return engine_->getTensorIOMode(name);
    }

    nvinfer1::Dims getProfileShape(const char* name, int profile, nvinfer1::OptProfileSelector sel) const noexcept {
        return engine_->getProfileShape(name, profile, sel);
    }

    int32_t getNbIOTensors() const noexcept {
        return engine_->getNbIOTensors();
    }

    const char* getIOTensorName(int32_t index) const noexcept {
        return engine_->getIOTensorName(index);
    }

private:
    /// initLibNvInferPlugins 只需调用一次
    static void initPluginOnce() {
        static bool done = []() {
            return initLibNvInferPlugins(nullptr, "");
        }();
        (void)done;
    }

    std::shared_ptr<nvinfer1::IRuntime>          runtime_;  // 共享持有，clone 后仍需存活
    std::shared_ptr<nvinfer1::ICudaEngine>       engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::shared_ptr<TRTLogger>                   logger_;
};

}  // namespace trtdetr
