"""GPIO output controller for LEDs and a buzzer."""

from __future__ import annotations

import time

import RPi.GPIO as GPIO

from config import BUZZER, BUZZER_BEEP_INTERVAL, LED_GREEN, LED_RED, MIN_WARNING_HOLD_S


class GPIOController:
    """Initialize GPIO pins and drive SAFE/WARNING outputs."""

    def __init__(self) -> None:
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)

        GPIO.setup(LED_RED, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(LED_GREEN, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(BUZZER, GPIO.OUT, initial=GPIO.LOW)

        self._buzzer_state = False
        self._last_buzzer_toggle = 0.0
        self._state = "SAFE"
        self._warning_hold_until = 0.0

    def apply_state(self, desired_state: str) -> str:
        """
        Apply a desired state while enforcing a minimum WARNING hold time.

        Returns the effective state actually applied.
        """

        now = time.monotonic()
        desired_state = "WARNING" if desired_state == "WARNING" else "SAFE"

        if self._state == "WARNING" and now < self._warning_hold_until and desired_state == "SAFE":
            desired_state = "WARNING"

        if desired_state == "WARNING":
            self._warning_hold_until = max(self._warning_hold_until, now + float(MIN_WARNING_HOLD_S))

        self._state = desired_state
        if desired_state == "WARNING":
            self._apply_warning(now)
        else:
            self._apply_safe()
        return desired_state

    def set_safe(self) -> None:
        """Backward-compatible alias: request SAFE."""
        self.apply_state("SAFE")

    def _apply_safe(self) -> None:
        GPIO.output(LED_GREEN, GPIO.HIGH)
        GPIO.output(LED_RED, GPIO.LOW)
        GPIO.output(BUZZER, GPIO.LOW)
        self._buzzer_state = False

    def set_warning(self) -> None:
        """Backward-compatible alias: request WARNING."""
        self.apply_state("WARNING")

    def _apply_warning(self, now: float) -> None:
        GPIO.output(LED_GREEN, GPIO.LOW)
        GPIO.output(LED_RED, GPIO.HIGH)

        if now - self._last_buzzer_toggle >= BUZZER_BEEP_INTERVAL:
            self._buzzer_state = not self._buzzer_state
            GPIO.output(BUZZER, GPIO.HIGH if self._buzzer_state else GPIO.LOW)
            self._last_buzzer_toggle = now

    def cleanup(self) -> None:
        """Turn off outputs and release GPIO resources."""

        GPIO.output(BUZZER, GPIO.LOW)
        GPIO.output(LED_RED, GPIO.LOW)
        GPIO.output(LED_GREEN, GPIO.LOW)
        GPIO.cleanup()
