"""YOLO detector wrapper optimized for lightweight CPU inference."""

from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    DETECT_CLASSES,
    DETECTION_CONFIDENCE,
    DETECTION_FRAME_SKIP,
    MODEL_INPUT_SIZE,
    MODEL_PATH,
)


class YoloDetector:
    """Minimal YOLO wrapper. Threading/caching is handled by `main.py`."""

    def __init__(self, model_path: str = MODEL_PATH) -> None:
        self.model = YOLO(model_path)
        self.class_names = self.model.names
        self.frame_skip = max(1, DETECTION_FRAME_SKIP)
        # Fuse layers when supported to reduce CPU overhead.
        try:
            self.model.fuse()
        except Exception:
            pass

    def infer(self, frame: np.ndarray) -> List[Dict]:
        """Run one inference pass and return a list of detection dicts."""

        resized = cv2.resize(frame, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        results = self.model.predict(
            source=resized,
            imgsz=MODEL_INPUT_SIZE,
            classes=DETECT_CLASSES,
            conf=DETECTION_CONFIDENCE,
            max_det=20,
            verbose=False,
            device="cpu",
        )
        return self._convert_results(results[0], frame.shape[:2])

    def _convert_results(self, result, original_shape) -> List[Dict]:
        """Scale bbox coordinates from model space back to original frame size."""

        original_height, original_width = original_shape
        scale_x = original_width / float(MODEL_INPUT_SIZE)
        scale_y = original_height / float(MODEL_INPUT_SIZE)

        detections: List[Dict] = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            detections.append(
                {
                    "bbox": (
                        int(x1 * scale_x),
                        int(y1 * scale_y),
                        int(x2 * scale_x),
                        int(y2 * scale_y),
                    ),
                    "confidence": confidence,
                    "class_id": class_id,
                    "label": str(self.class_names[class_id]),
                }
            )

        return detections
