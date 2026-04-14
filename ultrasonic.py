"""HC-SR04 ultrasonic distance sensor with median filtering."""

from __future__ import annotations

import statistics
import time
from typing import List, Optional

import RPi.GPIO as GPIO

from config import ECHO_PIN, TRIGGER_PIN, ULTRASONIC_SAMPLES, ULTRASONIC_TIMEOUT


class UltrasonicSensor:
    """HC-SR04 wrapper with timeout protection and median filtering."""

    def __init__(self) -> None:
        GPIO.setup(TRIGGER_PIN, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(ECHO_PIN, GPIO.IN)
        time.sleep(0.05)

    def _read_single_distance(self) -> Optional[float]:
        """Return one distance measurement in cm, or None on timeout."""

        GPIO.output(TRIGGER_PIN, GPIO.LOW)
        time.sleep(0.000002)

        GPIO.output(TRIGGER_PIN, GPIO.HIGH)
        time.sleep(0.00001)
        GPIO.output(TRIGGER_PIN, GPIO.LOW)

        start_wait = time.monotonic()
        while GPIO.input(ECHO_PIN) == 0:
            if time.monotonic() - start_wait > ULTRASONIC_TIMEOUT:
                return None
        pulse_start = time.monotonic()

        while GPIO.input(ECHO_PIN) == 1:
            if time.monotonic() - pulse_start > ULTRASONIC_TIMEOUT:
                return None
        pulse_end = time.monotonic()

        pulse_duration = pulse_end - pulse_start
        distance_cm = (pulse_duration * 34300.0) / 2.0
        return round(distance_cm, 2)

    def read_distance(self) -> Optional[float]:
        """Read multiple samples and return the median distance in cm."""

        samples: List[float] = []
        for _ in range(ULTRASONIC_SAMPLES):
            measurement = self._read_single_distance()
            if measurement is not None and 2.0 <= measurement <= 400.0:
                samples.append(measurement)
            time.sleep(0.01)

        if not samples:
            return None

        return float(statistics.median(samples))
