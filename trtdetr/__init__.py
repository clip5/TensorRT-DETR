from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import supervision as sv

from . import c_lib_wrap as C

__all__ = ["TRTDETR", "visualize_semseg", "visualize_depth"]

# 自动注册包内自定义插件（如 GTR 的 libgla_plugin.so）：
# 扫描 trtdetr/libs/ 下匹配 *plugin*.so / *gla*.so 的文件，追加到 TRTDETR_PLUGIN_PATH，
# C++ 后端在引擎反序列化前 dlopen 它们。pip 安装 wheel 后用户无需任何额外配置。
def _register_bundled_plugins() -> None:
    libs_dir = Path(__file__).parent / "libs"
    if not libs_dir.is_dir():
        return
    bundled = sorted(
        p for p in libs_dir.glob("*.so")
        if ("plugin" in p.name.lower() or "gla" in p.name.lower())
    )
    if not bundled:
        return
    import os
    existing = os.environ.get("TRTDETR_PLUGIN_PATH", "")
    existing_parts = [p for p in existing.split(":") if p]
    for p in bundled:
        sp = str(p.resolve())
        if sp not in existing_parts:
            existing_parts.append(sp)
    os.environ["TRTDETR_PLUGIN_PATH"] = ":".join(existing_parts)


_register_bundled_plugins()


class TRTDETR:
    """
    TensorRT-DETR unified interface

    One-stop gateway to TensorRT-accelerated vision models for seven tasks:

        * detect    - Object Detection
        * segment   - Instance Segmentation
        * semseg    - Semantic Segmentation (per-pixel class label map)
        * classify  - Image Classification
        * pose     - Pose Estimation
        * obb      - Oriented Bounding-Box
        * depth     - Depth Estimation (per-pixel depth map in meters)

    Attributes:
        task_map (Dict[str, Type[C.model.BaseModel]]): Task-to-model mapping.
        _model (C.model.BaseModel): Underlying TensorRT model instance.
        _task (str): Current task name.

    Examples:
        >>> from trtdetr import TRTDETR
        >>> det = TRTDETR("yolo11n.engine", task="detect")
        >>> seg = TRTDETR("yolo11n-seg.engine", task="segment", device=1)
        >>> sem = TRTDETR("gtrsemseg_s.engine", task="semseg")
        >>> dep = TRTDETR("gtrdepth_s.engine", task="depth")
        >>> cls = TRTDETR("yolo11n-cls.engine", task="classify",
        ...               mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    """

    def __init__(
        self,
        model: Union[str, Path],
        task: str,
        device: Optional[int] = 0,
        swap_rb: Optional[bool] = True,
        profile: Optional[bool] = False,
        border_value: Optional[float] = None,
        conf_thresh: Optional[float] = None,
        mean: Optional[Tuple[float, float, float]] = None,
        std: Optional[Tuple[float, float, float]] = None,
        input_size: Optional[Tuple[int, int]] = None,
        detect_variant: Optional[str] = None,
        stretch: Optional[bool] = None,
    ) -> None:
        """
        Initialize TRTDETR model

        Args:
            model (str | Path): Path to TensorRT engine (*.engine).
            task (str): Task in {'detect', 'segment', 'semseg', 'classify', 'pose', 'obb', 'depth'}.
            device (int, optional): GPU device id. Default 0.
            swap_rb (bool, optional): Swap R<->B during preprocessing. Default True.
            profile (bool, optional): Enable latency profiler. Default False.
            border_value (float, optional): Pad value for letterbox. Default None (114).
            conf_thresh (float, optional): Confidence threshold used by post-processing. Default None (0.25).
            mean (Tuple[float, float, float], optional): Normalization mean. Must pair with `std`.
            std (Tuple[float, float, float], optional): Normalization std. Must pair with `mean`.
            input_size (Tuple[int, int], optional): Force **fixed input resolution** (width, height)
                                                   for preprocessing to avoid dynamic-shape overhead.
                                                   Only useful when **real input size is constant**
                                                   (e.g. video analysis). Does **not** change model
                                                   native shape. Default None (dynamic).
            detect_variant (str, optional): Output layout for `task='detect'`. One of
                                            {'auto', 'detr', 'detrdeploy', 'rfdetr', 'yolo'}. Default
                                            'auto', which sniffs the layout from engine outputs. Use
                                            'detrdeploy' for official RT-DETR/D-FINE/DEIM engines with
                                            `images` + `orig_target_sizes` inputs. Set explicitly when
                                            the engine uses non-standard tensor names.
            stretch (bool, optional): Preprocess by direct stretching to model input size (no letterbox
                                    padding). Required by models like GTR that were trained/evaluated
                                    with stretching. Default None (letterbox; dual-input DETR engines
                                    always stretch regardless).
        """
        option = C.option.InferOption()
        option.set_device_id(device)
        if swap_rb:
            option.enable_swap_rb()
        if profile:
            option.enable_profile()
        if border_value is not None:
            option.set_border_value(border_value)
        if conf_thresh is not None:
            option.set_conf_thresh(conf_thresh)
        if mean is not None and std is not None:
            option.set_normalize_params(mean, std)
        if input_size is not None:
            option.set_input_dimensions(input_size[0], input_size[1])
        if detect_variant is not None:
            option.set_detect_variant(self._resolve_detect_variant(detect_variant))
        if stretch:
            option.enable_stretch_preprocess()

        self._task = task
        self._model = self.task_map[task](model, option)

    @staticmethod
    def _resolve_detect_variant(name: str) -> "C.option.DetectVariant":
        """Map a friendly string to the C++ DetectVariant enum."""
        key = name.lower()
        mapping = {
            "auto":        C.option.DetectVariant.Auto,
            "detr":        C.option.DetectVariant.EdgeDETR,
            "edge":        C.option.DetectVariant.EdgeDETR,
            "edgedetr":    C.option.DetectVariant.EdgeDETR,
            "detrdeploy":  C.option.DetectVariant.DETRDeploy,
            "deploy":      C.option.DetectVariant.DETRDeploy,
            "rtdetr":      C.option.DetectVariant.DETRDeploy,
            "dfine":       C.option.DetectVariant.DETRDeploy,
            "deim":        C.option.DetectVariant.DETRDeploy,
            "deimv2":      C.option.DetectVariant.DETRDeploy,
            "lwdetr":      C.option.DetectVariant.DETRDeploy,
            "rfdetr":      C.option.DetectVariant.RFDETR,
            "rf-detr":     C.option.DetectVariant.RFDETR,
            "yolo":        C.option.DetectVariant.YoloEnd2End,
            "yoloend2end": C.option.DetectVariant.YoloEnd2End,
        }
        if key not in mapping:
            raise ValueError(
                f"Unknown detect_variant '{name}'. "
                f"Expected one of: {sorted(set(mapping.keys()))}."
            )
        return mapping[key]

    @property
    def task_map(self) -> Dict[str, Any]:
        """Map head to model classes."""
        return {
            "classify": C.model.ClassifyModel,
            "detect": C.model.DetectModel,
            "segment": C.model.SegmentModel,
            "semseg": C.model.SemSegModel,
            "pose": C.model.PoseModel,
            "obb": C.model.OBBModel,
            "depth": C.model.DepthModel,
        }

    @property
    def batch(self) -> int:
        """Get model batch size."""
        return self._model.batch

    def __copy__(self) -> None:
        cls = self.__class__.__name__
        raise NotImplementedError(f"Model '{cls}' does not support copy, use clone() instead.")

    def __deepcopy__(self, memo: dict) -> None:
        cls = self.__class__.__name__
        raise NotImplementedError(f"Model '{cls}' does not support deepcopy, create a new instance instead.")

    def __call__(
        self,
        source: Union[str, Path, np.ndarray, List[Union[str, Path, np.ndarray]]],
    ) -> Union[List[C.result.BaseRes], List[List[C.result.BaseRes]]]:
        """
        Predict on an image or batch of images.

        Args:
            source (str | Path | np.ndarray | List[str | Path | np.ndarray]): Source image or batch of images.

        Returns:
            List[C.result.BaseRes] | List[List[C.result.BaseRes]]: Prediction results for the input image(s).
        """
        return self.predict(source)

    def clone(self) -> "TRTDETR":
        """Return a shallow-copy model instance that shares the same TensorRT engine."""
        new_obj = self.__class__.__new__(self.__class__)
        new_obj._task = self._task
        new_obj._model = self._model.clone()
        return new_obj

    def predict(
        self,
        source: Union[str, Path, np.ndarray, List[Union[str, Path, np.ndarray]]],
    ) -> Union[
        Union[sv.Detections, sv.KeyPoints, sv.Classifications, "C.result.SemSegRes", "C.result.DepthRes"],
        List[Union[sv.Detections, sv.KeyPoints, sv.Classifications, "C.result.SemSegRes", "C.result.DepthRes"]],
    ]:
        """
        Predict on an image or batch of images.

        Args:
            source (str | Path | np.ndarray | List[str | Path | np.ndarray]): Source image or batch of images.

        Returns:
            Union[sv.Detections, sv.KeyPoints, sv.Classifications] | List[Union[sv.Detections, sv.KeyPoints, sv.Classifications]]: Prediction results for the input image(s).
        """
        if isinstance(source, list):
            if all(isinstance(s, (str, Path)) for s in source):
                source = [cv2.imread(str(s)) for s in source]
                if any(img is None for img in source):
                    raise ValueError("failed to read one or more image paths")
            elif all(isinstance(s, np.ndarray) for s in source):
                pass
            else:
                raise ValueError("source must be a list of str, Path, or np.ndarray")
            batches = [source[i : i + self._model.batch] for i in range(0, len(source), self._model.batch)]
            results = [r for batch in batches for r in self._model.predict(batch)]
            assert len(results) == len(source)
            return [convert_to_sv(res, img.shape[:2]) for res, img in zip(results, source)]
        else:
            if isinstance(source, (str, Path)):
                img = cv2.imread(str(Path(source)))
                if img is None:
                    raise ValueError(f"failed to read image: {source}")
            elif isinstance(source, np.ndarray):
                img = source
            else:
                raise ValueError("source must be str, Path, np.ndarray, or a list of them")
            return convert_to_sv(self._model.predict(img), img.shape[:2])

    def profile(self) -> Tuple[str, str, str]:
        """
        Get latency statistics.

        Requires `profile=True` during initialization.

        Returns:
            Tuple[str, str, str]: (throughput, cpu_latency, gpu_latency)
                throughput  - 'Throughput: 120.14 qps'
                cpu_latency - 'CPU Latency: min = 8.32 ms, max = 8.35 ms, mean = 8.33 ms, ...'
                gpu_latency - 'GPU Latency: min = 8.12 ms, max = 8.15 ms, mean = 8.13 ms, ...'

        Note:
            Returns three empty strings if profiler was disabled.
        """
        return self._model.profile()


def convert_to_sv(result, img_shape: Tuple[int, int]):
    """
    Convert C.result.* -> supervision format where applicable.

    Args:
        result: The C++ result object to convert.
        img_shape: Original image shape (H, W).

    Returns:
        sv.Detections / sv.KeyPoints / sv.Classifications for detection-style results,
        or the raw C++ result (SemSegRes / DepthRes) for dense-prediction tasks that
        have no supervision equivalent.
    """

    if isinstance(result, C.result.DetectRes):
        return sv.Detections(
            xyxy=result.xyxy,
            confidence=result.confidence,
            class_id=result.class_id,
        )
    elif isinstance(result, C.result.OBBRes):
        return sv.Detections(
            xyxy=result.xyxy,
            confidence=result.confidence,
            class_id=result.class_id,
            data={
                sv.config.ORIENTED_BOX_COORDINATES: result.xyxyxyxy,
            },
        )
    elif isinstance(result, C.result.SegmentRes):
        restored = getattr(result, "image_masks", None)
        if restored is not None and restored.size:
            mask = restored.view(np.bool_)
        else:
            mask = paste_masks_in_image(result.masks, result.xyxy, img_shape)
        return sv.Detections(
            xyxy=result.xyxy,
            confidence=result.confidence,
            class_id=result.class_id,
            mask=mask,
        )
    elif isinstance(result, C.result.PoseRes):
        xy, conf = split_xy_conf(result.kpts)

        kwargs = dict(xy=xy, class_id=result.class_id)
        try:
            return sv.KeyPoints(keypoint_confidence=conf, **kwargs)
        except TypeError:
            # supervision < 0.32 used `confidence`
            return sv.KeyPoints(confidence=conf, **kwargs)
    elif isinstance(result, C.result.ClassifyRes):
        return sv.Classifications(
            class_id=result.class_id,
            confidence=result.confidence,
        )
    elif isinstance(result, (C.result.SemSegRes, C.result.DepthRes)):
        # 语义分割 / 深度估计为整图密集预测，无 supervision 对应类型，直接返回原始结果
        return result
    else:
        raise ValueError(f"Unknown result type: {type(result)}")


def split_xy_conf(arr: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Split the input array into two parts: coordinates and confidence.

    When the last dimension is 2 -> xy=arr,       conf=None
    When the last dimension is 3 -> xy=arr[...,:2], conf=arr[...,2]
    Convert all values to int type.

    Args:
        arr (np.ndarray): Input array where the last dimension is either 2 or 3.

    Returns:
        Tuple[np.ndarray, Optional[np.ndarray]]: A tuple containing the coordinate array and the confidence array (may be None).
    """
    if arr.shape[-1] == 3:
        xy, conf = np.split(arr, [2], axis=-1)  # xy:(...,2)  conf:(...,1)
        return xy.astype(int), conf.squeeze(-1).astype(float)
    elif arr.shape[-1] == 2:  # shape[-1] == 2
        return arr.astype(int), None
    else:
        return np.empty((0, 0, 2), dtype=int), None


def paste_masks_in_image(masks: np.ndarray, boxes: np.ndarray, img_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Restore DETR-style low-resolution whole-image masks to the original image shape.

    The C++ segment post-processing returns masks in the low-resolution model input
    space, for example [N, 160, 160] for a 640x640 model input. These masks are not
    bbox-local masks, so they must be de-letterboxed before resizing to the original
    image.
    """
    if masks.size == 0:
        return None

    im_h, im_w = img_shape
    mask_h, mask_w = masks.shape[-2:]
    model_w = mask_w * 4
    model_h = mask_h * 4

    scale = min(model_w / im_w, model_h / im_h)
    valid_w = round(scale * im_w)
    valid_h = round(scale * im_h)
    offset_x = (model_w - valid_w) // 2
    offset_y = (model_h - valid_h) // 2

    crop_x = round(offset_x * mask_w / model_w)
    crop_y = round(offset_y * mask_h / model_h)
    crop_w = round(valid_w * mask_w / model_w)
    crop_h = round(valid_h * mask_h / model_h)

    crop_x = max(0, min(crop_x, mask_w - 1))
    crop_y = max(0, min(crop_y, mask_h - 1))
    crop_w = max(1, min(crop_w, mask_w - crop_x))
    crop_h = max(1, min(crop_h, mask_h - crop_y))

    restored_masks = []
    for mask in masks:
        valid_mask = mask[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
        restored = cv2.resize(valid_mask, (im_w, im_h), interpolation=cv2.INTER_LINEAR) >= 0.5
        restored_masks.append(restored)
    return np.array(restored_masks, dtype=bool)


# Cityscapes 19-class BGR colormap (trainId order), used by GTR semseg and similar models
_CITYSCAPES_COLORMAP = np.array(
    [
        [128, 64, 128], [244, 35, 235], [70, 70, 70], [102, 102, 156], [190, 153, 153],
        [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
        [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70],
        [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 110, 110],
    ],
    dtype=np.uint8,
)


def visualize_semseg(
    result: "C.result.SemSegRes",
    img: np.ndarray,
    alpha: float = 0.5,
    colormap: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Visualize a semantic segmentation result as a colored overlay on the original image.

    The label map is produced at the model input resolution and is resized back to
    the original image size with nearest-neighbor interpolation (labels must not
    be interpolated).

    Args:
        result: SemSegRes returned by `TRTDETR(..., task="semseg").predict()`.
        img: Original BGR image (HWC uint8) the prediction was made from.
        alpha: Overlay blend factor; 0 = pure original, 1 = pure segmentation colors.
        colormap: Optional (num_classes, 3) BGR colormap; defaults to the
            Cityscapes 19-class colormap. Labels beyond the colormap length are
            rendered black.

    Returns:
        np.ndarray: Blended BGR overlay image with the original resolution.
    """
    labels = np.asarray(result.labels).reshape(result.height, result.width)
    im_h, im_w = img.shape[:2]
    if (labels.shape[0], labels.shape[1]) != (im_h, im_w):
        labels = cv2.resize(labels, (im_w, im_h), interpolation=cv2.INTER_NEAREST)

    cmap = _CITYSCAPES_COLORMAP if colormap is None else np.asarray(colormap, dtype=np.uint8)
    n_classes = cmap.shape[0]
    safe_labels = np.clip(labels, 0, max(n_classes - 1, 0))
    colored = cmap[safe_labels]
    # Labels outside the colormap (e.g. more classes than colormap rows) render black
    colored[labels >= n_classes] = 0

    overlay = cv2.addWeighted(img, 1.0 - alpha, colored, alpha, 0)
    return overlay


def visualize_depth(
    result: "C.result.DepthRes",
    img: Optional[np.ndarray] = None,
    colormap: int = cv2.COLORMAP_INFERNO,
    percentile: Tuple[float, float] = (2.0, 98.0),
    overlay: bool = False,
    alpha: float = 0.6,
) -> np.ndarray:
    """
    Visualize a depth estimation result as a colormap image (optionally blended
    with the original image).

    The depth map is produced at the model input resolution and is resized back
    to the original image size with linear interpolation. Values are normalized
    with the given percentile range for robust contrast.

    Args:
        result: DepthRes returned by `TRTDETR(..., task="depth").predict()`.
        img: Optional original BGR image (HWC uint8); when given and `overlay`
            is True, the colormap is blended onto it.
        colormap: OpenCV colormap id, default COLORMAP_INFERNO (near = dark,
            far = bright). Use COLORMAP_TURBO etc. as needed.
        percentile: (low, high) percentile range used to normalize depth values.
        overlay: Blend the depth colormap onto the original image instead of
            returning a standalone depth visualization.
        alpha: Overlay blend factor when `overlay` is True.

    Returns:
        np.ndarray: BGR visualization image (original resolution).
    """
    depth = np.asarray(result.depth).reshape(result.height, result.width).astype(np.float32)
    im_h, im_w = (img.shape[:2] if img is not None else (result.height, result.width))
    if depth.shape != (im_h, im_w):
        depth = cv2.resize(depth, (im_w, im_h), interpolation=cv2.INTER_LINEAR)

    dmin, dmax = np.percentile(depth, percentile)
    depth_norm = np.clip((depth - dmin) / (dmax - dmin + 1e-6), 0.0, 1.0)
    colored = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), colormap)

    if overlay and img is not None:
        return cv2.addWeighted(img, 1.0 - alpha, colored, alpha, 0)
    return colored
