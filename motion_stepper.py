#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
motion_stepper.py

Purpose:
- Provide a simple blocking stepper control layer for rail motion.
- Support:
    * finite movement in mm
    * continuous scan mode
    * software position tracking in mm

Phase 1 notes:
- This is a practical Python pulse generator, not a hard real-time motion controller.
- Pulse timing is based on time.sleep(), so high-PPS precision is limited.
- Position tracking is software-based and depends on commanded pulses.
- Software HOME is represented by pos_mm = 0.0.
"""

import threading
import time


class Stepper:
    def __init__(
        self,
        steps_per_mm,
        ena_pin,
        dir_pin,
        pul_pin,
        dir_fwd_is=0,
        invert_enable=False,
        dry_run=False,
    ):
        self.steps_per_mm = float(steps_per_mm)

        self.ENA_PIN = int(ena_pin)
        self.DIR_PIN = int(dir_pin)
        self.PUL_PIN = int(pul_pin)

        self.dir_fwd_is = 1 if int(dir_fwd_is) else 0
        self.invert_enable = bool(invert_enable)
        self.dry_run = bool(dry_run)

        self.enabled = False

        self._scan_thread = None
        self._scan_stop_evt = threading.Event()
        self._scan_running = False

        self._pos_lock = threading.Lock()
        self._pos_mm = 0.0

        if not self.dry_run:
            import RPi.GPIO as GPIO
            self.GPIO = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)

            GPIO.setup(self.ENA_PIN, GPIO.OUT)
            GPIO.setup(self.DIR_PIN, GPIO.OUT)
            GPIO.setup(self.PUL_PIN, GPIO.OUT)

            GPIO.output(self.PUL_PIN, GPIO.LOW)
            GPIO.output(self.DIR_PIN, self.dir_fwd_is)
            self._write_enable(False)

            print(
                f"[STEPPER] GPIO initialized: "
                f"ENA={self.ENA_PIN}, DIR={self.DIR_PIN}, PUL={self.PUL_PIN}"
            )
        else:
            self.GPIO = None
            print("[STEPPER] DRY-RUN mode enabled.")

    # Internal helpers

    def _write_enable(self, active: bool):
        """
        active=True means motor driver enabled.
        """
        if self.dry_run:
            return

        if self.invert_enable:
            self.GPIO.output(self.ENA_PIN, self.GPIO.HIGH if active else self.GPIO.LOW)
        else:
            self.GPIO.output(self.ENA_PIN, self.GPIO.LOW if active else self.GPIO.HIGH)

    def _set_dir(self, forward: bool):
        level = self.dir_fwd_is if forward else (1 - self.dir_fwd_is)

        if self.dry_run:
            return

        self.GPIO.output(self.DIR_PIN, level)

    def _pulse_once(self, half_period_s: float):
        if self.dry_run:
            time.sleep(half_period_s * 2.0)
            return

        self.GPIO.output(self.PUL_PIN, self.GPIO.HIGH)
        time.sleep(half_period_s)
        self.GPIO.output(self.PUL_PIN, self.GPIO.LOW)
        time.sleep(half_period_s)

    def _pulse_block(self, pulses: int, pps: float, forward: bool):
        if pulses <= 0:
            return

        if pps <= 0:
            raise ValueError("pps must be > 0")

        self._set_dir(forward)
        half_period_s = 0.5 / float(pps)

        for _ in range(pulses):
            self._pulse_once(half_period_s)

    def _require_enabled(self):
        if not self.enabled:
            raise RuntimeError("Stepper motor is not enabled.")

    # Public state helpers

    def get_pos_mm(self) -> float:
        with self._pos_lock:
            return float(self._pos_mm)

    def set_pos_mm(self, value_mm: float):
        with self._pos_lock:
            self._pos_mm = float(value_mm)
        print(f"[STEPPER] Position set to {self._pos_mm:.3f} mm")

    # Enable / disable

    def enable(self):
        self._write_enable(True)
        self.enabled = True
        print("[STEPPER] Driver enabled.")

    def disable(self):
        if self._scan_running:
            print("[STEPPER] disable() called during active scan -> stopping scan first.")
            self.scan_stop()

        self._write_enable(False)
        self.enabled = False
        print("[STEPPER] Driver disabled.")

    # Finite move

    def move_mm(self, dy_mm: float, pps: float = 400.0):
        """
        Blocking relative movement in mm.
        Positive dy_mm means forward, negative means reverse.
        """
        self._require_enabled()

        if abs(dy_mm) < 1e-9:
            return

        if self._scan_running:
            print("[STEPPER] move_mm() requested during scan -> stopping scan first.")
            self.scan_stop()

        pulses = int(round(abs(dy_mm) * self.steps_per_mm))
        if pulses <= 0:
            print(f"[STEPPER] move_mm({dy_mm:+.4f}) rounded to 0 pulses -> skipped.")
            return

        forward = dy_mm > 0

        print(
            f"[STEPPER] move_mm: dy={dy_mm:+.3f} mm, "
            f"pulses={pulses}, pps={pps:.1f}, forward={forward}"
        )

        self._pulse_block(pulses, pps, forward)

        signed_mm = pulses / self.steps_per_mm
        if not forward:
            signed_mm = -signed_mm

        with self._pos_lock:
            self._pos_mm += signed_mm

        print(f"[STEPPER] New position: {self.get_pos_mm():+.3f} mm")

    # Continuous scan

    def scan_start(self, pps: float = 200.0, forward: bool = True):
        """
        Start continuous scan in the selected direction.
        Does nothing if scan is already running.
        """
        self._require_enabled()

        if self._scan_running:
            print("[STEPPER] scan_start() ignored: scan already running.")
            return

        if pps <= 0:
            raise ValueError("pps must be > 0")

        self._scan_stop_evt.clear()

        def _worker():
            self._scan_running = True
            print(f"[STEPPER] Continuous scan started. pps={pps:.1f}, forward={forward}")

            half_period_s = 0.5 / float(pps)

            while not self._scan_stop_evt.is_set():
                self._set_dir(forward)
                self._pulse_once(half_period_s)

                signed_mm = 1.0 / self.steps_per_mm
                if not forward:
                    signed_mm = -signed_mm

                with self._pos_lock:
                    self._pos_mm += signed_mm

            self._scan_running = False
            print("[STEPPER] Continuous scan stopped.")

        self._scan_thread = threading.Thread(target=_worker, daemon=True)
        self._scan_thread.start()

    def scan_stop(self):
        """
        Stop continuous scan and wait for the worker thread to exit.
        """
        if not self._scan_running:
            return

        self._scan_stop_evt.set()

        if self._scan_thread is not None:
            self._scan_thread.join()
            self._scan_thread = None

    # Cleanup

    def cleanup(self):
        """
        Safe cleanup sequence:
        1) stop active scan
        2) disable driver
        3) cleanup GPIO
        """
        try:
            self.scan_stop()
        except Exception as exc:
            print(f"[STEPPER][WARN] scan_stop() during cleanup failed: {exc}")

        try:
            if self.enabled:
                self.disable()
        except Exception as exc:
            print(f"[STEPPER][WARN] disable() during cleanup failed: {exc}")

        if not self.dry_run and self.GPIO is not None:
            try:
                self.GPIO.cleanup()
                print("[STEPPER] GPIO cleanup completed.")
            except Exception as exc:
                print(f"[STEPPER][WARN] GPIO cleanup failed: {exc}")