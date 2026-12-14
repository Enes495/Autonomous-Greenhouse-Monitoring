#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
arm.py

Purpose:
- Provide a simple serial-controlled arm interface.
- Support preset poses, direct pulse commands, and small motion nudges.

Important semantics:
- last_pulses stores the last commanded pulse value for each channel.
- It is NOT a confirmed hardware feedback position.
- This class assumes open-loop actuation.

Phase 1 notes:
- Shoulder and forward mm conversions are approximate calibration mappings.
- nudge_forward_mm() is an approximate pair-motion helper, not exact Cartesian motion.
- Clamp information is surfaced to the caller to improve observability.
"""

import time
from typing import Dict, Optional

import serial

# CONFIGURATION / CONSTANTS

# Channel map:
# 0 = base
# 1 = shoulder
# 2 = elbow
# 3 = wrist pitch
# 4 = wrist rotate

HOME_POSITIONS = {
    0: 1500,
    1: 2360,
    2: 1500,
    3: 700,
    4: 1500,
}

PLANT_POSITIONS = {
    0: 700,
    1: 2350,
    2: 1400,
    3: 1650,
    4: 1250,
}

MIN_US = {
    0: 500,
    1: 500,
    2: 500,
    3: 500,
    4: 500,
}

MAX_US = {
    0: 2500,
    1: 2500,
    2: 2500,
    3: 2500,
    4: 2500,
}

# Approximate calibration parameters used by the higher-level acquisition logic.
# These remain configurable assumptions, not kinematic guarantees.
SHOULDER_US_PER_MM = 10.0
FORWARD_PAIR_US_PER_MM = 8.0


class Arm:
    def __init__(self, port: str, baud: int = 9600, dry_run: bool = False):
        self.port = port
        self.baud = int(baud)
        self.dry_run = bool(dry_run)

        self.ser: Optional[serial.Serial] = None

        # Important:
        # last_pulses means last commanded pulse values, not hardware-confirmed state.
        self.last_pulses: Dict[int, int] = dict(HOME_POSITIONS)

        if self.dry_run:
            print("[ARM] DRY-RUN mode enabled.")
        else:
            try:
                self.ser = serial.Serial(self.port, self.baud, timeout=1)
                time.sleep(2.0)
                print(f"[ARM] Serial opened on {self.port} @ {self.baud}.")
            except Exception as exc:
                raise RuntimeError(f"Failed to open arm serial port {self.port}: {exc}")

    # Serial lifecycle

    def open(self):
        """
        Compatibility helper.
        If serial is already open, do nothing.
        """
        if self.dry_run:
            print("[ARM] open() skipped in DRY-RUN mode.")
            return

        if self.ser is not None and self.ser.is_open:
            print("[ARM] Serial already open.")
            return

        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(2.0)
            print(f"[ARM] Serial opened on {self.port} @ {self.baud}.")
        except Exception as exc:
            raise RuntimeError(f"Failed to open arm serial port {self.port}: {exc}")

    def close(self):
        if self.dry_run:
            print("[ARM] close() skipped in DRY-RUN mode.")
            return

        if self.ser is not None and self.ser.is_open:
            try:
                self.ser.close()
                self.ser = None
                print("[ARM] Serial closed.")
            except Exception as exc:
                print(f"[ARM][WARN] Serial close failed: {exc}")

    # Internal helpers

    def _safe_us(self, ch: int, us: int) -> int:
        return max(MIN_US[ch], min(MAX_US[ch], int(us)))

    def _send(self, cmd: str):
        """
        Send a raw command string to the arm controller.

        Raises:
            RuntimeError if serial is not available or write fails.
        """
        if self.dry_run:
            print(f"[ARM][DRY] {cmd.strip()}")
            return

        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("Arm serial port is not open.")

        try:
            self.ser.write(cmd.encode("utf-8"))
            self.ser.flush()
        except Exception as exc:
            raise RuntimeError(f"Arm serial write failed: {exc}")

    # State helpers

    def get_last_pulse(self, ch: int) -> Optional[int]:
        return self.last_pulses.get(int(ch))

    def set_pulse(self, ch: int, us: int, time_ms: int = 500):
        """
        Command a single channel to a pulse value.

        Important:
        - This updates last_pulses as last commanded state.
        - It does not confirm physical arrival.
        - This method is blocking for approximately time_ms.
        """
        ch = int(ch)
        safe = self._safe_us(ch, us)
        self.last_pulses[ch] = safe

        cmd = f"#{ch}P{safe}T{int(time_ms)}\r\n"
        self._send(cmd)
        time.sleep(max(0.0, float(time_ms) / 1000.0))

    def goto_us(self, pulses: Dict[int, int], time_ms: int = 500):
        """
        Command multiple channels at once.

        Important:
        - This updates last_pulses as last commanded state.
        - It does not confirm physical arrival.
        - This method is blocking for approximately time_ms.
        """
        if not pulses:
            return

        parts = []
        for ch, us in pulses.items():
            ch_i = int(ch)
            safe = self._safe_us(ch_i, us)
            self.last_pulses[ch_i] = safe
            parts.append(f"#{ch_i}P{safe}")

        cmd = "".join(parts) + f"T{int(time_ms)}\r\n"
        self._send(cmd)
        time.sleep(max(0.0, float(time_ms) / 1000.0))

    # Preset poses

    def goto_home(self, time_ms: int = 800):
        print("[ARM] -> HOME")
        self.goto_us(HOME_POSITIONS, time_ms=time_ms)

    def goto_plant(self, time_ms: int = 800):
        print("[ARM] -> PLANT")
        self.goto_us(PLANT_POSITIONS, time_ms=time_ms)

    def goto_plant_pose(self, time_ms: int = 800):
        """
        Alias used by some higher-level code.
        """
        self.goto_plant(time_ms=time_ms)

    # Small motion nudges

    def nudge_shoulder_mm(self, step_mm: float, t_ms: int = 1200, wait: bool = True):
        """
        Approximate shoulder-only mm nudge using a linear pulse mapping.

        Returns:
            {
              "requested_mm": ...,
              "requested_delta_us": ...,
              "actual_delta_us": ...,
              "requested_target_us": ...,
              "applied_target_us": ...,
              "clamped": ...,
            }

        Note:
        - set_pulse() is already blocking.
        - wait is kept for API compatibility but does not add extra delay.
        """
        current = self.get_last_pulse(1)
        if current is None:
            current = HOME_POSITIONS[1]

        requested_delta_us = float(step_mm) * SHOULDER_US_PER_MM
        requested_target_us = int(round(current + requested_delta_us))
        applied_target_us = self._safe_us(1, requested_target_us)

        actual_delta_us = applied_target_us - current
        clamped = (applied_target_us != requested_target_us)

        print(
            "[ARM] nudge_shoulder_mm: "
            f"step_mm={step_mm:+.3f}, "
            f"requested_target={requested_target_us}, "
            f"applied_target={applied_target_us}, "
            f"clamped={clamped}"
        )

        self.set_pulse(1, applied_target_us, time_ms=t_ms)

        result = {
            "requested_mm": float(step_mm),
            "requested_delta_us": float(requested_delta_us),
            "actual_delta_us": int(actual_delta_us),
            "requested_target_us": int(requested_target_us),
            "applied_target_us": int(applied_target_us),
            "clamped": bool(clamped),
        }

        return result

    def nudge_center_framing_pair(
        self,
        shoulder_delta_us: int,
        elbow_ratio: float = 0.67,
        t_ms: int = 1000,
        wait: bool = True,
    ):
        """
        Small coupled shoulder + elbow movement for centre-image framing.

        Positive shoulder_delta_us:
            shoulder pulse increases
            elbow pulse decreases by elbow_ratio * shoulder_delta_us

        Negative shoulder_delta_us:
            shoulder pulse decreases
            elbow pulse increases by elbow_ratio * abs(shoulder_delta_us)

        Important:
        - Base, wrist pitch, and wrist rotate are not changed.
        - This is intended only for small centre-capture framing correction.
        - It uses open-loop last commanded pulses, not hardware feedback.
        """
        sh = self.get_last_pulse(1)
        el = self.get_last_pulse(2)

        if sh is None:
            sh = PLANT_POSITIONS[1]
        if el is None:
            el = PLANT_POSITIONS[2]

        shoulder_delta_us = int(round(float(shoulder_delta_us)))
        elbow_delta_us = int(round(-float(elbow_ratio) * float(shoulder_delta_us)))

        requested_sh = int(sh + shoulder_delta_us)
        requested_el = int(el + elbow_delta_us)

        applied_sh = self._safe_us(1, requested_sh)
        applied_el = self._safe_us(2, requested_el)

        sh_clamped = applied_sh != requested_sh
        el_clamped = applied_el != requested_el

        print(
            "[ARM] nudge_center_framing_pair: "
            f"shoulder={sh}->{applied_sh} "
            f"(delta {applied_sh - sh:+d}, requested {requested_sh}), "
            f"elbow={el}->{applied_el} "
            f"(delta {applied_el - el:+d}, requested {requested_el}), "
            f"ratio={float(elbow_ratio):.3f}, "
            f"pair_clamped={sh_clamped or el_clamped}"
        )

        self.goto_us(
            {
                1: applied_sh,
                2: applied_el,
            },
            time_ms=t_ms,
        )

        result = {
            "requested_shoulder_delta_us": int(shoulder_delta_us),
            "requested_elbow_delta_us": int(elbow_delta_us),
            "elbow_ratio": float(elbow_ratio),
            "shoulder": {
                "current_us": int(sh),
                "requested_target_us": int(requested_sh),
                "applied_target_us": int(applied_sh),
                "actual_delta_us": int(applied_sh - sh),
                "clamped": bool(sh_clamped),
            },
            "elbow": {
                "current_us": int(el),
                "requested_target_us": int(requested_el),
                "applied_target_us": int(applied_el),
                "actual_delta_us": int(applied_el - el),
                "clamped": bool(el_clamped),
            },
            "pair_clamped": bool(sh_clamped or el_clamped),
        }

        return result


    def nudge_forward_mm(self, step_mm: float, t_ms: int = 800, wait: bool = True):
        """
        Approximate forward/back motion using paired shoulder + elbow movement.

        Important:
        - This is an approximate pair-motion helper.
        - It is NOT exact Cartesian motion.
        - Both joints are commanded with the same pulse delta.
        - Either joint may clamp independently.

        Returns:
            {
              "requested_mm": ...,
              "requested_delta_us": ...,
              "shoulder": {...},
              "elbow": {...},
              "pair_clamped": ...,
            }

        Note:
        - goto_us() is already blocking.
        - wait is kept for API compatibility but does not add extra delay.
        """
        sh = self.get_last_pulse(1)
        el = self.get_last_pulse(2)

        if sh is None:
            sh = HOME_POSITIONS[1]
        if el is None:
            el = HOME_POSITIONS[2]

        requested_delta_us = float(step_mm) * FORWARD_PAIR_US_PER_MM

        requested_sh = int(round(sh + requested_delta_us))
        requested_el = int(round(el + requested_delta_us))

        applied_sh = self._safe_us(1, requested_sh)
        applied_el = self._safe_us(2, requested_el)

        sh_clamped = (applied_sh != requested_sh)
        el_clamped = (applied_el != requested_el)

        print(
            "[ARM] nudge_forward_mm: "
            f"step_mm={step_mm:+.3f}, "
            f"shoulder={sh}->{applied_sh} (requested {requested_sh}), "
            f"elbow={el}->{applied_el} (requested {requested_el}), "
            f"pair_clamped={sh_clamped or el_clamped}"
        )

        self.goto_us(
            {
                1: applied_sh,
                2: applied_el,
            },
            time_ms=t_ms,
        )

        result = {
            "requested_mm": float(step_mm),
            "requested_delta_us": float(requested_delta_us),
            "shoulder": {
                "current_us": int(sh),
                "requested_target_us": int(requested_sh),
                "applied_target_us": int(applied_sh),
                "actual_delta_us": int(applied_sh - sh),
                "clamped": bool(sh_clamped),
            },
            "elbow": {
                "current_us": int(el),
                "requested_target_us": int(requested_el),
                "applied_target_us": int(applied_el),
                "actual_delta_us": int(applied_el - el),
                "clamped": bool(el_clamped),
            },
            "pair_clamped": bool(sh_clamped or el_clamped),
        }

        return result