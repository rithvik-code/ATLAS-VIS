"""YOLO detector through ONNX Runtime (no torch).

The full Ultralytics stack pulls in torch: roughly 250 MB of wheels and several
hundred MB of RAM per process, which does not fit a 512 MB host. The same
YOLOv8 weights exported to ONNX run under onnxruntime in ~10 MB of dependency
and far less memory, so a small deployment can still detect real classes
(person, cup, chair, sink, oven, ...) instead of falling back to the classical
background-subtraction baseline.

The model is a standard Ultralytics export: input ``1x3xHxW`` float32 RGB in
0..1, letterboxed with value 114, output ``1x(4+classes)xN`` in input pixels.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from atlas.config import PROJECT_ROOT, Settings
from atlas.schemas import Detection

logger = logging.getLogger(__name__)

_COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


def _letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to a square with grey (114)."""
    height, width = frame.shape[:2]
    ratio = min(size / width, size / height)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, ratio, (pad_x, pad_y)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    kept: list[int] = []
    while order.size > 0:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_current = (boxes[current, 2] - boxes[current, 0]) * (boxes[current, 3] - boxes[current, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        union = np.maximum(area_current + area_rest - inter, 1e-9)
        iou = inter / union
        order = rest[iou <= iou_threshold]
    return kept


class OnnxYoloDetector:
    """YOLOv8 (COCO classes) via onnxruntime, CPU only."""

    name = "yolo-onnx"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._session = None
        self._input_name: str | None = None
        self._classes: set[int] | None = None
        self._size = int(settings.yolo_imgsz or 640)

    # -- model -----------------------------------------------------------
    def model_path(self) -> Path:
        configured = Path(self.settings.onnx_model)
        if not configured.is_absolute():
            configured = PROJECT_ROOT / configured
        if configured.exists():
            return configured
        candidate = Path(self.settings.models_dir) / "yolov8n.onnx"
        return candidate if candidate.exists() else configured

    def available(self) -> bool:
        if not self.model_path().exists():
            return False
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def _load(self):
        if self._session is not None:
            return self._session
        import onnxruntime as ort

        path = self.model_path()
        if not path.exists():
            raise FileNotFoundError(
                f"ONNX weights not found at {path}; export them with "
                "`yolo export model=yolov8n.pt format=onnx imgsz=640` (see README)"
            )
        logger.info("Loading ONNX YOLO model %s", path)
        options = ort.SessionOptions()
        # One thread per inference: the deployment may have a fraction of a core,
        # and extra threads only add contention there.
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        # A fixed-shape export only accepts the size it was exported at, so trust
        # the model over the setting; otherwise every frame fails with
        # "Got: 480 Expected: 640" and the live page just shows a 500.
        shape = list(input_meta.shape)
        if len(shape) == 4 and all(isinstance(dim, int) for dim in shape[2:4]):
            model_size = int(shape[2])
            if model_size != self._size:
                logger.warning(
                    "ONNX model has a fixed %d px input; ignoring ATLAS_YOLO_IMGSZ=%d",
                    model_size,
                    self._size,
                )
            self._size = model_size
        else:
            self._size = int(self._size)
        logger.info("YOLO input size %d px (dynamic=%s)", self._size, len(shape) == 4 and not all(
            isinstance(dim, int) for dim in shape
        ))
        allow = set(self.settings.class_allowlist)
        resolved = {index for index, label in enumerate(_COCO_NAMES) if label in allow}
        self._classes = resolved or None
        return self._session

    # -- detector interface ----------------------------------------------
    def detect(self, frame: np.ndarray) -> list[Detection]:
        session = self._load()
        image, ratio, (pad_x, pad_y) = _letterbox(frame, self._size)
        blob = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        outputs = session.run(None, {self._input_name: np.ascontiguousarray(blob)})
        prediction = np.asarray(outputs[0])
        if prediction.ndim == 3:
            prediction = prediction[0]
        # Ultralytics exports as (4 + classes, anchors); some exporters transpose.
        if prediction.shape[0] < prediction.shape[1]:
            prediction = prediction.T
        if prediction.size == 0:
            return []

        boxes_cxcywh = prediction[:, :4]
        class_scores = prediction[:, 4:]
        if class_scores.size == 0:
            return []
        scores = class_scores.max(axis=1)
        class_ids = class_scores.argmax(axis=1)
        keep = scores >= float(self.settings.yolo_conf)
        if not keep.any():
            return []
        boxes_cxcywh = boxes_cxcywh[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]
        if self._classes is not None:
            allowed = np.isin(class_ids, sorted(self._classes))
            boxes_cxcywh, scores, class_ids = boxes_cxcywh[allowed], scores[allowed], class_ids[allowed]
        if boxes_cxcywh.shape[0] == 0:
            return []

        cx, cy, bw, bh = boxes_cxcywh.T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        # Back to original frame coordinates.
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / ratio
        height, width = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)

        detections: list[Detection] = []
        iou_threshold = 0.45
        for cls in np.unique(class_ids):
            indices = np.flatnonzero(class_ids == cls)
            for picked in _nms(boxes[indices], scores[indices], iou_threshold):
                index = indices[picked]
                x1, y1, x2, y2 = (float(v) for v in boxes[index])
                if x2 <= x1 or y2 <= y1:
                    continue
                class_id = int(cls)
                label = _COCO_NAMES[class_id] if class_id < len(_COCO_NAMES) else f"class_{class_id}"
                detections.append(
                    Detection(
                        label=label,
                        confidence=float(scores[index]),
                        box=(x1, y1, x2, y2),
                        class_id=class_id,
                        source="yolo-onnx",
                    )
                )
        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections

    def reset(self) -> None:  # stateless
        return None
