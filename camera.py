"""Camera capture in a background thread (keeps only the latest frame)."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from config import CAMERA_FPS, CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH


class CameraStream:
    """Continuously reads from the camera in a daemon thread."""

    def __init__(self, camera_index: int = CAMERA_INDEX) -> None:
        self.camera_index = camera_index
        self.capture = cv2.VideoCapture(self.camera_index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.capture.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False

        if not self.capture.isOpened():
            raise RuntimeError("Failed to open camera. Check USB camera connection.")

    def start(self) -> "CameraStream":
        """Start the background capture thread."""

        if self._started:
            return self

        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
        self._started = True
        return self

    def _update(self) -> None:
        """Worker loop that continuously overwrites the latest frame."""

        while not self._stop_event.is_set():
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.01)
                continue

            with self._lock:
                self._frame = frame

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return a copy of the latest frame (thread-safe)."""

        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self) -> None:
        """Stop the worker and release the camera device."""

        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.capture.isOpened():
            self.capture.release()
