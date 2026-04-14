"""ROI utilities: draw ROI and test whether detections are inside it."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[int, int]
BBox = Tuple[int, int, int, int]


def to_contour(roi_polygon: Sequence[Point]) -> np.ndarray:
    """Convert an ROI polygon to an OpenCV contour array."""

    return np.array(roi_polygon, dtype=np.int32).reshape((-1, 1, 2))


def draw_roi(frame: np.ndarray, roi_polygon: Sequence[Point]) -> None:
    """Draw the ROI polygon on the frame."""

    contour = to_contour(roi_polygon)
    cv2.polylines(frame, [contour], isClosed=True, color=(255, 255, 0), thickness=2)


def get_reference_point(bbox: BBox) -> Point:
    """Use the bottom-center of a bbox as a reference point."""

    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, y2)


def is_bbox_in_roi(bbox: BBox, roi_polygon: Sequence[Point]) -> bool:
    """Return True if the bbox reference point lies inside the ROI."""

    point = get_reference_point(bbox)
    contour = to_contour(roi_polygon)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def any_detection_in_roi(detections: Iterable[dict], roi_polygon: Sequence[Point]) -> bool:
    """Return True if any detection is inside the ROI."""

    for detection in detections:
        if is_bbox_in_roi(detection["bbox"], roi_polygon):
            return True
    return False


def mark_roi_membership(detections: List[dict], roi_polygon: Sequence[Point]) -> List[dict]:
    """Add an `in_roi` boolean field to each detection dict."""

    updated = []
    for detection in detections:
        copied = dict(detection)
        copied["in_roi"] = is_bbox_in_roi(copied["bbox"], roi_polygon)
        updated.append(copied)
    return updated
