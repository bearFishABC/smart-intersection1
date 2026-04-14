"""Main loop for the smart intersection warning system."""

from __future__ import annotations

import os
import threading
import time
from typing import List, Optional, Tuple

import cv2

from camera import CameraStream
from config import (
    DIST_THRESHOLD_HIGH,
    DIST_THRESHOLD_LOW,
    HEADLESS,
    MAIN_LOOP_DELAY,
    ROI_POLYGON,
    STATUS_PRINT_INTERVAL,
    TEXT_FONT_SCALE,
    TEXT_THICKNESS,
    WINDOW_NAME,
)
from detector import YoloDetector
from gpio_controller import GPIOController
from roi import draw_roi, get_reference_point, mark_roi_membership
from ultrasonic import UltrasonicSensor
from utils import FPSCounter, format_distance

SAFE = "SAFE"
WARNING = "WARNING"


def decide_state(previous_state: str, object_in_roi: bool, distance_cm: Optional[float]) -> str:
    """Fuse ROI + ultrasonic distance into the next SAFE/WARNING state."""

    # Logic:
    # - Any object in ROI => WARNING
    # - Distance below low threshold => WARNING
    # - Distance above/equal high threshold AND no ROI object => SAFE
    # - Otherwise keep previous state (hysteresis / missing data)
    if object_in_roi:
        return WARNING

    if distance_cm is None:
        return previous_state

    if distance_cm < DIST_THRESHOLD_LOW:
        return WARNING

    if distance_cm >= DIST_THRESHOLD_HIGH and not object_in_roi:
        return SAFE

    return previous_state


def draw_detections(frame, detections: List[dict], current_state: str) -> None:
    """Draw bounding boxes and labels onto the frame."""

    box_color = (0, 0, 255) if current_state == WARNING else (0, 255, 0)
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        label = detection["label"]
        confidence = detection["confidence"]
        in_roi = detection.get("in_roi", False)
        reference_point = get_reference_point(detection["bbox"])

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(frame, reference_point, 4, (255, 255, 255), -1)

        roi_tag = "ROI" if in_roi else "OUT"
        text = f"{label} {confidence:.2f} {roi_tag}"
        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            box_color,
            2,
        )


def draw_overlay(frame, state: str, distance_cm: Optional[float], object_in_roi: bool, fps: float) -> None:
    """Overlay status text (state, distance, ROI, FPS)."""

    status_color = (0, 0, 255) if state == WARNING else (0, 255, 0)
    cv2.putText(
        frame,
        f"STATUS: {state}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        TEXT_FONT_SCALE,
        status_color,
        TEXT_THICKNESS,
    )
    cv2.putText(
        frame,
        f"DIST: {format_distance(distance_cm)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"ROI: {'YES' if object_in_roi else 'NO'} | FPS: {fps:.1f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


def print_status(state: str, distance_cm: Optional[float], object_in_roi: bool) -> None:
    """Print a compact status line to stdout."""

    roi_text = "ROI=YES" if object_in_roi else "ROI=NO"
    print(f"STATE={state} | DIST={format_distance(distance_cm)} | {roi_text}")


def initialize_system() -> Tuple[CameraStream, YoloDetector, UltrasonicSensor, GPIOController]:
    """Create and initialize camera, detector, ultrasonic sensor, and GPIO."""

    camera = CameraStream().start()
    detector = YoloDetector()
    gpio = GPIOController()
    ultrasonic = UltrasonicSensor()
    gpio.set_safe()
    return camera, detector, ultrasonic, gpio


def run() -> None:
    """Run the main loop until 'q' is pressed or interrupted."""

    camera = detector = ultrasonic = gpio = None
    state = SAFE
    fps_counter = FPSCounter()
    last_print_time = 0.0
    last_printed_state = None

    # Headless mode:
    # - Config HEADLESS=True
    # - Or env var HEADLESS=1
    # - Or auto-detect missing DISPLAY (common on Pi without X)
    env_headless = os.environ.get("HEADLESS", "").strip().lower() in {"1", "true", "yes", "y", "on"}
    auto_headless = os.environ.get("DISPLAY") in (None, "")
    headless = bool(HEADLESS or env_headless or auto_headless)

    # YOLO inference worker (separate thread): keep only latest frame + latest detections
    yolo_lock = threading.Lock()
    yolo_new_frame = threading.Event()
    yolo_stop = threading.Event()
    latest_frame = None
    latest_detections: List[dict] = []
    yolo_counter = 0

    def yolo_worker() -> None:
        nonlocal latest_frame, latest_detections, yolo_counter
        while not yolo_stop.is_set():
            yolo_new_frame.wait(timeout=0.2)
            yolo_new_frame.clear()
            if yolo_stop.is_set():
                break

            with yolo_lock:
                frame = latest_frame
                latest_frame = None

            if frame is None:
                continue

            yolo_counter += 1
            if (yolo_counter - 1) % max(1, detector.frame_skip) != 0:
                continue

            try:
                detections = detector.infer(frame)
            except Exception:
                # Keep last detections if inference fails transiently
                continue

            with yolo_lock:
                latest_detections = detections

    try:
        camera, detector, ultrasonic, gpio = initialize_system()
        print("System started. Press 'q' to quit (if display is available).")

        worker_thread = threading.Thread(target=yolo_worker, name="YoloWorker", daemon=True)
        worker_thread.start()

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                time.sleep(MAIN_LOOP_DELAY)
                continue

            # Submit latest frame to YOLO worker (non-blocking).
            with yolo_lock:
                latest_frame = frame
            yolo_new_frame.set()

            # Fetch latest detections (non-blocking).
            with yolo_lock:
                detections = [dict(item) for item in latest_detections]
            detections = mark_roi_membership(detections, ROI_POLYGON)
            object_in_roi = any(detection.get("in_roi", False) for detection in detections)
            distance_cm = ultrasonic.read_distance()

            state = decide_state(state, object_in_roi, distance_cm)

            # Apply desired state each loop so buzzer timing remains consistent.
            state = gpio.apply_state(state)

            draw_roi(frame, ROI_POLYGON)
            draw_detections(frame, detections, state)
            fps = fps_counter.update()
            draw_overlay(frame, state, distance_cm, object_in_roi, fps)

            current_time = time.monotonic()
            if state != last_printed_state or (current_time - last_print_time) >= STATUS_PRINT_INTERVAL:
                print_status(state, distance_cm, object_in_roi)
                last_printed_state = state
                last_print_time = current_time

            if not headless:
                try:
                    cv2.imshow(WINDOW_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        print("Quit requested. Shutting down...")
                        break
                except cv2.error:
                    # If OpenCV window backend isn't available (no monitor / no X), fall back to headless.
                    headless = True

            time.sleep(MAIN_LOOP_DELAY)

    finally:
        yolo_stop.set()
        yolo_new_frame.set()
        if camera is not None:
            camera.stop()
        if gpio is not None:
            gpio.cleanup()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        print("GPIO and window resources released. Shutdown complete.")


if __name__ == "__main__":
    run()
