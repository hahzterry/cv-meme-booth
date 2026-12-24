"""Fast CPU YOLO11n / YOLOv8n ONNX detector specialized for held cups & mugs (COCO classes 40, 41)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Standard COCO 80-class indices
COCO_WINE_GLASS = 40
COCO_CUP = 41
CUP_CLASS_IDS = {COCO_WINE_GLASS: "wine glass", COCO_CUP: "cup"}


@dataclass
class YoloCupBox:
    """Normalized [0..1] bounding box for a detected cup/mug."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str = "cup"
    is_held: bool = False

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


def _letterbox(
    bgr: np.ndarray,
    target: int = 640,
) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect-ratio padding (standard Ultralytics letterbox)."""
    h, w = bgr.shape[:2]
    scale = min(target / max(w, 1), target / max(h, 1))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (target - nw) // 2
    pad_y = (target - nh) // 2
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


class YoloCupDetector:
    """ONNXRuntime YOLO11n/v8n detector filtering exclusively for COCO cup & wine glass."""

    def __init__(
        self,
        model_path: Path | str,
        score_threshold: float = 0.42,
        iou_threshold: float = 0.45,
        num_threads: int = 4,
    ):
        self.model_path = Path(model_path)
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640

    def detect(self, bgr: np.ndarray) -> list[YoloCupBox]:
        h_orig, w_orig = bgr.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(bgr, self.input_size)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...]

        out = self.session.run(None, {self.input_name: blob})[0]
        # Ultralytics YOLO output: [1, 84, 8400] -> transpose to [8400, 84]
        preds = out[0].T

        # Only inspect COCO cup (41) and wine glass (40) scores
        cup_scores = preds[:, 4 + COCO_CUP]
        glass_scores = preds[:, 4 + COCO_WINE_GLASS]
        best_scores = np.maximum(cup_scores, glass_scores)
        is_cup = cup_scores >= glass_scores

        mask = best_scores >= self.score_threshold
        if not np.any(mask):
            return []

        sel_preds = preds[mask]
        sel_scores = best_scores[mask]
        sel_is_cup = is_cup[mask]

        cx = sel_preds[:, 0]
        cy = sel_preds[:, 1]
        bw = sel_preds[:, 2]
        bh = sel_preds[:, 3]

        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh,
            sel_scores.tolist(),
            self.score_threshold,
            self.iou_threshold,
        )
        if len(indices) == 0:
            return []

        results: list[YoloCupBox] = []
        for idx in np.asarray(indices).flatten():
            nx1 = float(np.clip(x1[idx] / max(w_orig, 1), 0.0, 1.0))
            ny1 = float(np.clip(y1[idx] / max(h_orig, 1), 0.0, 1.0))
            nx2 = float(np.clip(x2[idx] / max(w_orig, 1), 0.0, 1.0))
            ny2 = float(np.clip(y2[idx] / max(h_orig, 1), 0.0, 1.0))
            if (nx2 - nx1) < 0.03 or (ny2 - ny1) < 0.04:
                continue
            results.append(
                YoloCupBox(
                    x1=nx1,
                    y1=ny1,
                    x2=nx2,
                    y2=ny2,
                    score=float(sel_scores[idx]),
                    label="cup" if sel_is_cup[idx] else "wine glass",
                )
            )
        results.sort(key=lambda b: b.score, reverse=True)
        return results[:3]

    def close(self):
        # ONNXRuntime session releases cleanly on GC
        self.session = None
