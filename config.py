"""Global configuration for the Raspberry Pi smart warning system."""

# GPIO Pins
TRIGGER_PIN = 23
ECHO_PIN = 24
LED_RED = 17
LED_GREEN = 27
BUZZER = 22

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
CAMERA_FPS = 30

# YOLO / Detection
MODEL_PATH = "yolov8n.pt"
# Raspberry Pi 3B performance default (lower = faster)
MODEL_INPUT_SIZE = 160
DETECT_CLASSES = [0, 2]  # person, car
DETECTION_CONFIDENCE = 0.25
DETECTION_FRAME_SKIP = 5

# Thresholds
DIST_THRESHOLD_LOW = 50.0  # warning threshold (cm)
DIST_THRESHOLD_HIGH = 100.0  # back-to-safe threshold (cm)
ULTRASONIC_SAMPLES = 3
ULTRASONIC_TIMEOUT = 0.02

# ROI Coordinates
ROI_POLYGON = [(100, 100), (540, 100), (600, 400), (40, 400)]

# Display / Runtime
WINDOW_NAME = "Smart Intersection Warning System"
MAIN_LOOP_DELAY = 0.01
TEXT_FONT_SCALE = 0.8
TEXT_THICKNESS = 2

# Headless mode (no monitor / no X server): skip OpenCV window calls.
# You can also override at runtime with env var HEADLESS=1.
HEADLESS = False

# GPIO anti-flicker: keep WARNING at least this long (seconds)
MIN_WARNING_HOLD_S = 1.5

# Buzzer
BUZZER_BEEP_INTERVAL = 0.25

# Terminal message throttle
STATUS_PRINT_INTERVAL = 1.0
