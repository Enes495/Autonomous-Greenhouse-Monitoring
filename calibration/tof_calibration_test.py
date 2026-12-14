#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tof_arm_calibration_test.py

Interactive VL53L1X + robot-arm distance calibration and repeatability test.

Workflow for each commanded target distance:
1. The robot arm automatically adjusts the ToF distance to the requested target.
2. Every alignment iteration is logged, including all raw ToF samples, median,
   target error, commanded arm movement, and arm pulse states.
3. After alignment, several independent verification measurements are taken.
4. The operator measures the physical distance from the SAME sensor datum point
   and enters the value in millimetres.
5. ToF-versus-operator errors and target-versus-operator errors are calculated.

Default target sequence:
    300, 325, 350, 375, 400, 425, 450 mm

Output files:
    *_records.json              complete nested session record
    *_records.csv               one row per target attempt
    *_alignment_iterations.csv  one row per arm-control iteration
    *_verification_reads.csv    one row per final verification median
    *_summary.csv               per-target and overall statistics

Safety and interpretation:
- This is an open-loop arm test. Arm pulse values are commanded values, not
  encoder-confirmed joint positions.
- The calibration target must be a large, flat, matte surface normal to the ToF
  optical axis. Do not use a leaf as the calibration reference.
- The operator measurement must use the same fixed sensor datum point every time.
- Negative shoulder movement is configured as movement TOWARD the target, matching
  the current greenhouse robot calibration.

Place this file in the same directory as arm.py and tof_sensor.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from settings import DATA_ROOT, SETTINGS
from arm import Arm, PLANT_POSITIONS
from tof_sensor import ToFSensor

# VERSION / DEFAULT PROTOCOL

SCRIPT_VERSION = "TOF_ARM_CALIBRATION_TEST_V1"
SCHEMA_VERSION = "TOF_ARM_CALIBRATION_RESULTS_V1"

DEFAULT_TARGETS_MM = [300.0, 325.0, 350.0, 375.0, 400.0, 425.0, 450.0]
DEFAULT_CYCLES = 1
DEFAULT_TOLERANCE_MM = 8.0
DEFAULT_MAX_ITERS = 30
DEFAULT_VERIFY_REPEATS = 5
DEFAULT_SAMPLES = 7
DEFAULT_WARMUP_READS = 10
DEFAULT_SETTLE_S = 0.80
DEFAULT_VERIFY_DELAY_S = 0.25
DEFAULT_OUTPUT_DIR = (
    DATA_ROOT
    / "validation"
    / "tof_arm_calibration"
)

# Recommended normal Section 1 plant pose used in the latest validation work.
RECOMMENDED_REFERENCE_POSE = {
    0: 700,
    1: 2350,
    2: 1400,
    3: 1650,
    4: 1250,
}

ARM_PORT = SETTINGS["arm_port"]
ARM_BAUD = SETTINGS["arm_baud"]
REFERENCE_POSE_TIME_MS = 1800
HOME_TIME_MS = 1800

# TOF CONTROL PARAMETERS

# On this robot, negative shoulder movement moves the sensor closer.
TOF_SHOULDER_FORWARD_SIGN = -1.0

# Proportional control in approximate shoulder-motion millimetres.
TOF_KP = 0.10
TOF_MIN_STEP_MM = 1.0
TOF_MAX_STEP_MM = 6.0
TOF_MAX_STEP_AFTER_FIRST_MM = 3.0
TOF_TOTAL_MOVE_LIMIT_MM = 180.0

# Hard ToF read safety bounds.
TOF_MIN_SAFE_MM = 120.0
TOF_MAX_SAFE_MM = 650.0

# If a movement makes the distance substantially worse, undo it and stop the
# current target attempt rather than continuing blindly.
TOF_WORSE_MARGIN_MM = 25.0

# Small elbow compensation copied from the active greenhouse ToF logic.
TOF_USE_ELBOW_COMPENSATION = True
TOF_ELBOW_COMP_US_PER_MM = 4.0
TOF_ELBOW_COMP_MAX_US = 20
TOF_ELBOW_MIN_US = 500
TOF_ELBOW_MAX_US = 2500

# DATA STRUCTURES

@dataclass
class AlignmentIteration:
    session_id: str
    cycle_index: int
    sweep_direction: str
    target_index: int
    target_distance_mm: float
    iteration_index: int
    timestamp_utc: str
    success: bool
    tof_median_mm: Optional[float]
    target_error_mm: Optional[float]
    absolute_target_error_mm: Optional[float]
    classification: Optional[str]
    samples_requested: int
    samples_valid: int
    samples_invalid: int
    raw_samples_mm: List[Optional[float]]
    sample_errors: List[Optional[str]]
    step_mm: float
    total_move_mm: float
    arm_pose_before_us: Dict[str, Optional[int]]
    arm_pose_after_us: Dict[str, Optional[int]]
    move_result: Optional[Dict[str, Any]]
    duration_s: float
    error: Optional[str]


@dataclass
class VerificationRead:
    session_id: str
    cycle_index: int
    sweep_direction: str
    target_index: int
    target_distance_mm: float
    verification_index: int
    timestamp_utc: str
    success: bool
    tof_median_mm: Optional[float]
    samples_requested: int
    samples_valid: int
    samples_invalid: int
    raw_samples_mm: List[Optional[float]]
    sample_errors: List[Optional[str]]
    duration_s: float
    error: Optional[str]


@dataclass
class TargetRecord:
    session_id: str
    cycle_index: int
    sweep_direction: str
    target_index: int
    target_distance_mm: float
    started_at_utc: str
    completed_at_utc: Optional[str]
    alignment_success: bool
    alignment_status: str
    alignment_reason: Optional[str]
    alignment_iterations: int
    total_arm_move_mm: float
    aligned_tof_mm: Optional[float]
    verification_median_mm: Optional[float]
    result_tof_mm: Optional[float]
    operator_measured_mm: Optional[float]
    tof_error_vs_operator_mm: Optional[float]
    tof_absolute_error_vs_operator_mm: Optional[float]
    tof_squared_error_vs_operator_mm2: Optional[float]
    target_error_vs_operator_mm: Optional[float]
    target_absolute_error_vs_operator_mm: Optional[float]
    operator_measurement_note: str
    arm_pose_start_us: Dict[str, Optional[int]]
    arm_pose_end_us: Dict[str, Optional[int]]
    duration_s: float
    verification_successful: int
    verification_failed: int
    error: Optional[str]
    alignment_history: List[Dict[str, Any]] = field(default_factory=list)
    verification_history: List[Dict[str, Any]] = field(default_factory=list)

# GENERIC HELPERS

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_targets(text: str) -> List[float]:
    values: List[float] = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("All target distances must be finite and positive.")
        values.append(value)
    if not values:
        raise ValueError("At least one target distance is required.")
    return values


def safe_mean(values: Sequence[float]) -> Optional[float]:
    return float(statistics.fmean(values)) if values else None


def sample_std(values: Sequence[float]) -> Optional[float]:
    return float(statistics.stdev(values)) if len(values) >= 2 else None


def mae(errors: Sequence[float]) -> Optional[float]:
    return float(statistics.fmean(abs(v) for v in errors)) if errors else None


def rmse(errors: Sequence[float]) -> Optional[float]:
    if not errors:
        return None
    return float(math.sqrt(statistics.fmean(v * v for v in errors)))


def classify_target_error(error_mm: float, tolerance_mm: float) -> str:
    if abs(float(error_mm)) <= float(tolerance_mm):
        return "TARGET_REACHED"
    if error_mm > 0:
        return "TOO_FAR"
    return "TOO_CLOSE"


def arm_pose_snapshot(arm: Arm) -> Dict[str, Optional[int]]:
    names = {
        "base": 0,
        "shoulder": 1,
        "elbow": 2,
        "wrist_pitch": 3,
        "wrist_rotate": 4,
    }
    result: Dict[str, Optional[int]] = {}
    for name, channel in names.items():
        try:
            value = arm.get_last_pulse(channel)
            result[name] = int(value) if value is not None else None
        except Exception:
            result[name] = None
    return result


def flatten_pose(pose: Dict[str, Optional[int]], prefix: str) -> Dict[str, Optional[int]]:
    return {
        f"{prefix}_base_us": pose.get("base"),
        f"{prefix}_shoulder_us": pose.get("shoulder"),
        f"{prefix}_elbow_us": pose.get("elbow"),
        f"{prefix}_wrist_pitch_us": pose.get("wrist_pitch"),
        f"{prefix}_wrist_rotate_us": pose.get("wrist_rotate"),
    }


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
    tmp.replace(path)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def prompt_float_or_skip(prompt: str) -> Optional[float]:
    while True:
        text = input(prompt).strip().replace(",", ".")
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            print("[INPUT] Numeric millimetre value required, or press ENTER to skip.")
            continue
        if not math.isfinite(value) or value <= 0:
            print("[INPUT] Value must be finite and greater than zero.")
            continue
        return value


def choose_reference_pose() -> Dict[int, int]:
    print("\nSelect robot-arm reference pose:")
    print(
        "1) Recommended Section 1 plant pose "
        f"{[RECOMMENDED_REFERENCE_POSE[i] for i in range(5)]}"
    )
    print(
        "2) PLANT_POSITIONS imported from arm.py "
        f"{[PLANT_POSITIONS[i] for i in range(5)]}"
    )
    print("3) Enter a custom pose as five pulse values")

    choice = input("Select pose [1-3, default 1]: ").strip() or "1"

    if choice == "2":
        return {int(k): int(v) for k, v in PLANT_POSITIONS.items()}

    if choice == "3":
        while True:
            text = input(
                "Enter base,shoulder,elbow,wrist_pitch,wrist_rotate pulses: "
            ).strip()
            try:
                values = [int(v.strip()) for v in text.split(",")]
                if len(values) != 5:
                    raise ValueError
                if any(v < 500 or v > 2500 for v in values):
                    raise ValueError
                return {idx: value for idx, value in enumerate(values)}
            except ValueError:
                print("[INPUT] Enter exactly five integers between 500 and 2500.")

    return dict(RECOMMENDED_REFERENCE_POSE)

# ARM MOVEMENT / CONTROL

def calculate_step_mm(
    current_mm: float,
    target_mm: float,
    iteration_index: int,
) -> float:
    error_mm = float(current_mm) - float(target_mm)
    magnitude = abs(error_mm) * TOF_KP
    max_step = TOF_MAX_STEP_MM if iteration_index == 1 else TOF_MAX_STEP_AFTER_FIRST_MM
    magnitude = min(max_step, max(TOF_MIN_STEP_MM, magnitude))

    if error_mm > 0:
        # Sensor is too far: move toward the target.
        return float(TOF_SHOULDER_FORWARD_SIGN * magnitude)

    # Sensor is too close: move away from the target.
    return float(-TOF_SHOULDER_FORWARD_SIGN * magnitude)


def apply_shoulder_move_with_elbow_comp(
    arm: Arm,
    step_mm: float,
    time_ms: int = 1200,
) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "shoulder_step_mm": float(step_mm),
        "shoulder_result": None,
        "elbow_comp_enabled": bool(TOF_USE_ELBOW_COMPENSATION),
        "elbow_before_us": None,
        "elbow_after_us": None,
        "elbow_delta_us": 0,
        "elbow_target_us": None,
        "elbow_clamped": False,
        "elbow_error": None,
    }

    shoulder_result = arm.nudge_shoulder_mm(step_mm, t_ms=time_ms, wait=True)
    info["shoulder_result"] = shoulder_result if isinstance(shoulder_result, dict) else None

    if not TOF_USE_ELBOW_COMPENSATION:
        return info

    try:
        elbow_before = arm.get_last_pulse(2)
        info["elbow_before_us"] = elbow_before
        if elbow_before is None:
            info["elbow_error"] = "elbow_last_pulse_missing"
            return info

        raw_delta = -float(step_mm) * TOF_ELBOW_COMP_US_PER_MM
        delta_us = int(
            round(max(-TOF_ELBOW_COMP_MAX_US, min(TOF_ELBOW_COMP_MAX_US, raw_delta)))
        )

        requested_target = int(elbow_before + delta_us)
        target = max(TOF_ELBOW_MIN_US, min(TOF_ELBOW_MAX_US, requested_target))

        info["elbow_delta_us"] = int(target - elbow_before)
        info["elbow_target_us"] = int(target)
        info["elbow_clamped"] = bool(target != requested_target)

        if target != elbow_before:
            print(
                f"[TOF][ELBOW-COMP] {elbow_before} -> {target} us "
                f"(delta={target - elbow_before:+d} us)"
            )
            arm.goto_us({2: target}, time_ms=500)
            time.sleep(0.15)

        info["elbow_after_us"] = arm.get_last_pulse(2)

    except Exception as exc:
        info["elbow_error"] = str(exc)
        print(f"[TOF][ELBOW-COMP-WARN] {exc}")

    return info

# SENSOR HELPERS

def warm_up(sensor: ToFSensor, count: int) -> Dict[str, Any]:
    valid = 0
    errors: List[str] = []
    values: List[float] = []

    for index in range(1, max(0, int(count)) + 1):
        try:
            value, _meta = sensor.read_mm_synced_with_meta()
            valid += 1
            values.append(float(value))
            print(f"[WARMUP] {index:02d}/{count}: {value:.1f} mm")
        except Exception as exc:
            errors.append(str(exc))
            print(f"[WARMUP][WARN] {index:02d}/{count}: {exc}")

    return {
        "requested": int(count),
        "valid": int(valid),
        "values_mm": values,
        "errors": errors,
    }


def verify_final_position(
    *,
    sensor: ToFSensor,
    session_id: str,
    cycle_index: int,
    sweep_direction: str,
    target_index: int,
    target_mm: float,
    repeats: int,
    delay_s: float,
    all_verifications: List[VerificationRead],
    persist_callback,
) -> List[VerificationRead]:
    rows: List[VerificationRead] = []

    for index in range(1, int(repeats) + 1):
        t0 = time.monotonic()
        try:
            median_mm, meta = sensor.read_mm_median_with_meta()
            row = VerificationRead(
                session_id=session_id,
                cycle_index=cycle_index,
                sweep_direction=sweep_direction,
                target_index=target_index,
                target_distance_mm=float(target_mm),
                verification_index=index,
                timestamp_utc=utc_now_iso(),
                success=True,
                tof_median_mm=float(median_mm),
                samples_requested=int(meta.get("samples_requested", sensor.samples)),
                samples_valid=int(meta.get("samples_valid", 0)),
                samples_invalid=int(meta.get("samples_invalid", 0)),
                raw_samples_mm=list(meta.get("raw_samples_mm", [])),
                sample_errors=list(meta.get("sample_errors", [])),
                duration_s=float(time.monotonic() - t0),
                error=None,
            )
            print(
                f"[VERIFY] {index:02d}/{repeats} median={median_mm:.1f} mm "
                f"valid={row.samples_valid}/{row.samples_requested}"
            )
        except Exception as exc:
            row = VerificationRead(
                session_id=session_id,
                cycle_index=cycle_index,
                sweep_direction=sweep_direction,
                target_index=target_index,
                target_distance_mm=float(target_mm),
                verification_index=index,
                timestamp_utc=utc_now_iso(),
                success=False,
                tof_median_mm=None,
                samples_requested=int(sensor.samples),
                samples_valid=0,
                samples_invalid=int(sensor.samples),
                raw_samples_mm=[],
                sample_errors=[],
                duration_s=float(time.monotonic() - t0),
                error=str(exc),
            )
            print(f"[VERIFY][FAIL] {index:02d}/{repeats}: {exc}")

        rows.append(row)
        all_verifications.append(row)
        persist_callback()
        if index < repeats:
            time.sleep(max(0.0, float(delay_s)))

    return rows

# ALIGNMENT

def align_to_target(
    *,
    arm: Arm,
    sensor: ToFSensor,
    session_id: str,
    cycle_index: int,
    sweep_direction: str,
    target_index: int,
    target_mm: float,
    tolerance_mm: float,
    max_iters: int,
    settle_s: float,
    all_iterations: List[AlignmentIteration],
    persist_callback,
) -> Dict[str, Any]:
    started = time.monotonic()
    history: List[AlignmentIteration] = []
    total_move_mm = 0.0
    last_move_mm = 0.0
    last_distance_before_move: Optional[float] = None
    last_classification: Optional[str] = None
    aligned_tof_mm: Optional[float] = None
    status = "FAILED"
    reason: Optional[str] = None
    error_text: Optional[str] = None

    for iteration_index in range(1, int(max_iters) + 1):
        iteration_started = time.monotonic()
        pose_before = arm_pose_snapshot(arm)

        try:
            median_mm, meta = sensor.read_mm_median_with_meta()
            median_mm = float(median_mm)
            target_error = median_mm - float(target_mm)
            classification = classify_target_error(target_error, tolerance_mm)

            print(
                f"[ALIGN] target={target_mm:.1f} mm "
                f"iter={iteration_index:02d}/{max_iters} "
                f"median={median_mm:.1f} mm "
                f"error={target_error:+.1f} mm -> {classification}"
            )

            # Hard measurement safety bounds.
            if median_mm < TOF_MIN_SAFE_MM:
                status = "SAFETY_STOP_TOO_CLOSE"
                reason = f"tof_below_min_safe_mm:{median_mm:.1f}"
                row = AlignmentIteration(
                    session_id=session_id,
                    cycle_index=cycle_index,
                    sweep_direction=sweep_direction,
                    target_index=target_index,
                    target_distance_mm=float(target_mm),
                    iteration_index=iteration_index,
                    timestamp_utc=utc_now_iso(),
                    success=False,
                    tof_median_mm=median_mm,
                    target_error_mm=target_error,
                    absolute_target_error_mm=abs(target_error),
                    classification=classification,
                    samples_requested=int(meta.get("samples_requested", sensor.samples)),
                    samples_valid=int(meta.get("samples_valid", 0)),
                    samples_invalid=int(meta.get("samples_invalid", 0)),
                    raw_samples_mm=list(meta.get("raw_samples_mm", [])),
                    sample_errors=list(meta.get("sample_errors", [])),
                    step_mm=0.0,
                    total_move_mm=total_move_mm,
                    arm_pose_before_us=pose_before,
                    arm_pose_after_us=arm_pose_snapshot(arm),
                    move_result=None,
                    duration_s=float(time.monotonic() - iteration_started),
                    error=reason,
                )
                history.append(row)
                all_iterations.append(row)
                persist_callback()
                break

            if median_mm > TOF_MAX_SAFE_MM:
                status = "SAFETY_STOP_TOO_FAR_OR_BACKGROUND"
                reason = f"tof_above_max_safe_mm:{median_mm:.1f}"
                row = AlignmentIteration(
                    session_id=session_id,
                    cycle_index=cycle_index,
                    sweep_direction=sweep_direction,
                    target_index=target_index,
                    target_distance_mm=float(target_mm),
                    iteration_index=iteration_index,
                    timestamp_utc=utc_now_iso(),
                    success=False,
                    tof_median_mm=median_mm,
                    target_error_mm=target_error,
                    absolute_target_error_mm=abs(target_error),
                    classification=classification,
                    samples_requested=int(meta.get("samples_requested", sensor.samples)),
                    samples_valid=int(meta.get("samples_valid", 0)),
                    samples_invalid=int(meta.get("samples_invalid", 0)),
                    raw_samples_mm=list(meta.get("raw_samples_mm", [])),
                    sample_errors=list(meta.get("sample_errors", [])),
                    step_mm=0.0,
                    total_move_mm=total_move_mm,
                    arm_pose_before_us=pose_before,
                    arm_pose_after_us=arm_pose_snapshot(arm),
                    move_result=None,
                    duration_s=float(time.monotonic() - iteration_started),
                    error=reason,
                )
                history.append(row)
                all_iterations.append(row)
                persist_callback()
                break

            # Detect a clearly worsened result after the previous movement.
            if (
                last_distance_before_move is not None
                and abs(last_move_mm) > 0.0
                and last_classification is not None
            ):
                worsened = False
                if (
                    last_classification == "TOO_FAR"
                    and median_mm > last_distance_before_move + TOF_WORSE_MARGIN_MM
                ):
                    worsened = True
                elif (
                    last_classification == "TOO_CLOSE"
                    and median_mm < last_distance_before_move - TOF_WORSE_MARGIN_MM
                ):
                    worsened = True

                if worsened:
                    undo_mm = -last_move_mm
                    print(
                        f"[ALIGN][WORSE] {last_distance_before_move:.1f} -> "
                        f"{median_mm:.1f} mm. Undoing {undo_mm:+.1f} mm."
                    )
                    move_result = apply_shoulder_move_with_elbow_comp(
                        arm, undo_mm, time_ms=1200
                    )
                    total_move_mm += abs(undo_mm)
                    status = "DISTANCE_WORSENED_UNDONE"
                    reason = "last_arm_move_made_tof_distance_worse"
                    row = AlignmentIteration(
                        session_id=session_id,
                        cycle_index=cycle_index,
                        sweep_direction=sweep_direction,
                        target_index=target_index,
                        target_distance_mm=float(target_mm),
                        iteration_index=iteration_index,
                        timestamp_utc=utc_now_iso(),
                        success=False,
                        tof_median_mm=median_mm,
                        target_error_mm=target_error,
                        absolute_target_error_mm=abs(target_error),
                        classification="UNDO_AFTER_WORSENED_DISTANCE",
                        samples_requested=int(meta.get("samples_requested", sensor.samples)),
                        samples_valid=int(meta.get("samples_valid", 0)),
                        samples_invalid=int(meta.get("samples_invalid", 0)),
                        raw_samples_mm=list(meta.get("raw_samples_mm", [])),
                        sample_errors=list(meta.get("sample_errors", [])),
                        step_mm=float(undo_mm),
                        total_move_mm=float(total_move_mm),
                        arm_pose_before_us=pose_before,
                        arm_pose_after_us=arm_pose_snapshot(arm),
                        move_result=move_result,
                        duration_s=float(time.monotonic() - iteration_started),
                        error=reason,
                    )
                    history.append(row)
                    all_iterations.append(row)
                    persist_callback()
                    break

            if classification == "TARGET_REACHED":
                aligned_tof_mm = median_mm
                status = "TARGET_REACHED"
                reason = "tof_within_target_tolerance"
                row = AlignmentIteration(
                    session_id=session_id,
                    cycle_index=cycle_index,
                    sweep_direction=sweep_direction,
                    target_index=target_index,
                    target_distance_mm=float(target_mm),
                    iteration_index=iteration_index,
                    timestamp_utc=utc_now_iso(),
                    success=True,
                    tof_median_mm=median_mm,
                    target_error_mm=target_error,
                    absolute_target_error_mm=abs(target_error),
                    classification=classification,
                    samples_requested=int(meta.get("samples_requested", sensor.samples)),
                    samples_valid=int(meta.get("samples_valid", 0)),
                    samples_invalid=int(meta.get("samples_invalid", 0)),
                    raw_samples_mm=list(meta.get("raw_samples_mm", [])),
                    sample_errors=list(meta.get("sample_errors", [])),
                    step_mm=0.0,
                    total_move_mm=float(total_move_mm),
                    arm_pose_before_us=pose_before,
                    arm_pose_after_us=arm_pose_snapshot(arm),
                    move_result=None,
                    duration_s=float(time.monotonic() - iteration_started),
                    error=None,
                )
                history.append(row)
                all_iterations.append(row)
                persist_callback()
                break

            step_mm = calculate_step_mm(median_mm, target_mm, iteration_index)
            if total_move_mm + abs(step_mm) > TOF_TOTAL_MOVE_LIMIT_MM:
                status = "TOTAL_MOVE_LIMIT_REACHED"
                reason = "commanded_arm_movement_limit_reached"
                row = AlignmentIteration(
                    session_id=session_id,
                    cycle_index=cycle_index,
                    sweep_direction=sweep_direction,
                    target_index=target_index,
                    target_distance_mm=float(target_mm),
                    iteration_index=iteration_index,
                    timestamp_utc=utc_now_iso(),
                    success=False,
                    tof_median_mm=median_mm,
                    target_error_mm=target_error,
                    absolute_target_error_mm=abs(target_error),
                    classification=classification,
                    samples_requested=int(meta.get("samples_requested", sensor.samples)),
                    samples_valid=int(meta.get("samples_valid", 0)),
                    samples_invalid=int(meta.get("samples_invalid", 0)),
                    raw_samples_mm=list(meta.get("raw_samples_mm", [])),
                    sample_errors=list(meta.get("sample_errors", [])),
                    step_mm=0.0,
                    total_move_mm=float(total_move_mm),
                    arm_pose_before_us=pose_before,
                    arm_pose_after_us=arm_pose_snapshot(arm),
                    move_result=None,
                    duration_s=float(time.monotonic() - iteration_started),
                    error=reason,
                )
                history.append(row)
                all_iterations.append(row)
                persist_callback()
                break

            print(
                f"[ALIGN] {classification} -> shoulder move {step_mm:+.2f} mm "
                f"(total before={total_move_mm:+.2f} mm)"
            )
            move_result = apply_shoulder_move_with_elbow_comp(
                arm, step_mm, time_ms=1200
            )
            total_move_mm += abs(step_mm)

            row = AlignmentIteration(
                session_id=session_id,
                cycle_index=cycle_index,
                sweep_direction=sweep_direction,
                target_index=target_index,
                target_distance_mm=float(target_mm),
                iteration_index=iteration_index,
                timestamp_utc=utc_now_iso(),
                success=True,
                tof_median_mm=median_mm,
                target_error_mm=target_error,
                absolute_target_error_mm=abs(target_error),
                classification=classification,
                samples_requested=int(meta.get("samples_requested", sensor.samples)),
                samples_valid=int(meta.get("samples_valid", 0)),
                samples_invalid=int(meta.get("samples_invalid", 0)),
                raw_samples_mm=list(meta.get("raw_samples_mm", [])),
                sample_errors=list(meta.get("sample_errors", [])),
                step_mm=float(step_mm),
                total_move_mm=float(total_move_mm),
                arm_pose_before_us=pose_before,
                arm_pose_after_us=arm_pose_snapshot(arm),
                move_result=move_result,
                duration_s=float(time.monotonic() - iteration_started),
                error=None,
            )
            history.append(row)
            all_iterations.append(row)
            persist_callback()

            last_move_mm = float(step_mm)
            last_distance_before_move = float(median_mm)
            last_classification = classification
            time.sleep(max(0.0, float(settle_s)))

        except Exception as exc:
            error_text = str(exc)
            status = "READ_OR_MOVE_FAILED"
            reason = "exception_during_alignment"
            row = AlignmentIteration(
                session_id=session_id,
                cycle_index=cycle_index,
                sweep_direction=sweep_direction,
                target_index=target_index,
                target_distance_mm=float(target_mm),
                iteration_index=iteration_index,
                timestamp_utc=utc_now_iso(),
                success=False,
                tof_median_mm=None,
                target_error_mm=None,
                absolute_target_error_mm=None,
                classification=None,
                samples_requested=int(sensor.samples),
                samples_valid=0,
                samples_invalid=int(sensor.samples),
                raw_samples_mm=[],
                sample_errors=[],
                step_mm=0.0,
                total_move_mm=float(total_move_mm),
                arm_pose_before_us=pose_before,
                arm_pose_after_us=arm_pose_snapshot(arm),
                move_result=None,
                duration_s=float(time.monotonic() - iteration_started),
                error=error_text,
            )
            history.append(row)
            all_iterations.append(row)
            persist_callback()
            print(f"[ALIGN][FAIL] {exc}")
            break
    else:
        status = "MAX_ITERATIONS_REACHED"
        reason = "target_not_reached_within_iteration_limit"

    return {
        "success": status == "TARGET_REACHED",
        "status": status,
        "reason": reason,
        "error": error_text,
        "aligned_tof_mm": aligned_tof_mm,
        "iterations": len(history),
        "total_move_mm": float(total_move_mm),
        "duration_s": float(time.monotonic() - started),
        "history": history,
    }

# OUTPUT SERIALISATION / STATISTICS

def target_record_to_csv(record: TargetRecord) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "session_id": record.session_id,
        "cycle_index": record.cycle_index,
        "sweep_direction": record.sweep_direction,
        "target_index": record.target_index,
        "target_distance_mm": record.target_distance_mm,
        "started_at_utc": record.started_at_utc,
        "completed_at_utc": record.completed_at_utc,
        "alignment_success": record.alignment_success,
        "alignment_status": record.alignment_status,
        "alignment_reason": record.alignment_reason,
        "alignment_iterations": record.alignment_iterations,
        "total_arm_move_mm": record.total_arm_move_mm,
        "aligned_tof_mm": record.aligned_tof_mm,
        "verification_median_mm": record.verification_median_mm,
        "result_tof_mm": record.result_tof_mm,
        "operator_measured_mm": record.operator_measured_mm,
        "tof_error_vs_operator_mm": record.tof_error_vs_operator_mm,
        "tof_absolute_error_vs_operator_mm": record.tof_absolute_error_vs_operator_mm,
        "tof_squared_error_vs_operator_mm2": record.tof_squared_error_vs_operator_mm2,
        "target_error_vs_operator_mm": record.target_error_vs_operator_mm,
        "target_absolute_error_vs_operator_mm": record.target_absolute_error_vs_operator_mm,
        "operator_measurement_note": record.operator_measurement_note,
        "duration_s": record.duration_s,
        "verification_successful": record.verification_successful,
        "verification_failed": record.verification_failed,
        "error": record.error,
    }
    row.update(flatten_pose(record.arm_pose_start_us, "arm_start"))
    row.update(flatten_pose(record.arm_pose_end_us, "arm_end"))
    return row


def iteration_to_csv(row: AlignmentIteration) -> Dict[str, Any]:
    result: Dict[str, Any] = asdict(row)
    result["raw_samples_mm"] = json.dumps(row.raw_samples_mm, ensure_ascii=False)
    result["sample_errors"] = json.dumps(row.sample_errors, ensure_ascii=False)
    result["move_result"] = json.dumps(row.move_result, ensure_ascii=False)
    result.pop("arm_pose_before_us", None)
    result.pop("arm_pose_after_us", None)
    result.update(flatten_pose(row.arm_pose_before_us, "arm_before"))
    result.update(flatten_pose(row.arm_pose_after_us, "arm_after"))
    return result


def verification_to_csv(row: VerificationRead) -> Dict[str, Any]:
    result = asdict(row)
    result["raw_samples_mm"] = json.dumps(row.raw_samples_mm, ensure_ascii=False)
    result["sample_errors"] = json.dumps(row.sample_errors, ensure_ascii=False)
    return result


def summarise_target_group(target_mm: float, records: Sequence[TargetRecord]) -> Dict[str, Any]:
    completed = [r for r in records if r.result_tof_mm is not None]
    paired = [
        r
        for r in completed
        if r.operator_measured_mm is not None
        and r.tof_error_vs_operator_mm is not None
    ]

    tof_values = [float(r.result_tof_mm) for r in completed if r.result_tof_mm is not None]
    operator_values = [float(r.operator_measured_mm) for r in paired if r.operator_measured_mm is not None]
    tof_errors = [float(r.tof_error_vs_operator_mm) for r in paired if r.tof_error_vs_operator_mm is not None]
    target_errors = [
        float(r.target_error_vs_operator_mm)
        for r in paired
        if r.target_error_vs_operator_mm is not None
    ]

    return {
        "summary_scope": "TARGET",
        "target_distance_mm": float(target_mm),
        "attempts": len(records),
        "alignment_successes": sum(1 for r in records if r.alignment_success),
        "alignment_success_rate": (
            sum(1 for r in records if r.alignment_success) / len(records)
            if records
            else None
        ),
        "paired_operator_measurements": len(paired),
        "mean_result_tof_mm": safe_mean(tof_values),
        "result_tof_repeatability_std_mm": sample_std(tof_values),
        "mean_operator_measured_mm": safe_mean(operator_values),
        "tof_bias_vs_operator_mm": safe_mean(tof_errors),
        "tof_mae_vs_operator_mm": mae(tof_errors),
        "tof_rmse_vs_operator_mm": rmse(tof_errors),
        "tof_error_std_vs_operator_mm": sample_std(tof_errors),
        "target_bias_vs_operator_mm": safe_mean(target_errors),
        "target_mae_vs_operator_mm": mae(target_errors),
        "mean_alignment_iterations": safe_mean(
            [float(r.alignment_iterations) for r in records]
        ),
        "mean_absolute_arm_move_mm": safe_mean(
            [abs(float(r.total_arm_move_mm)) for r in records]
        ),
    }


def summarise_overall(records: Sequence[TargetRecord]) -> Dict[str, Any]:
    paired = [
        r
        for r in records
        if r.result_tof_mm is not None
        and r.operator_measured_mm is not None
        and r.tof_error_vs_operator_mm is not None
    ]
    tof_errors = [float(r.tof_error_vs_operator_mm) for r in paired]
    target_errors = [
        float(r.target_error_vs_operator_mm)
        for r in paired
        if r.target_error_vs_operator_mm is not None
    ]

    return {
        "summary_scope": "OVERALL",
        "target_distance_mm": None,
        "attempts": len(records),
        "alignment_successes": sum(1 for r in records if r.alignment_success),
        "alignment_success_rate": (
            sum(1 for r in records if r.alignment_success) / len(records)
            if records
            else None
        ),
        "paired_operator_measurements": len(paired),
        "mean_result_tof_mm": safe_mean(
            [float(r.result_tof_mm) for r in paired if r.result_tof_mm is not None]
        ),
        "result_tof_repeatability_std_mm": None,
        "mean_operator_measured_mm": safe_mean(
            [float(r.operator_measured_mm) for r in paired if r.operator_measured_mm is not None]
        ),
        "tof_bias_vs_operator_mm": safe_mean(tof_errors),
        "tof_mae_vs_operator_mm": mae(tof_errors),
        "tof_rmse_vs_operator_mm": rmse(tof_errors),
        "tof_error_std_vs_operator_mm": sample_std(tof_errors),
        "target_bias_vs_operator_mm": safe_mean(target_errors),
        "target_mae_vs_operator_mm": mae(target_errors),
        "mean_alignment_iterations": safe_mean(
            [float(r.alignment_iterations) for r in records]
        ),
        "mean_absolute_arm_move_mm": safe_mean(
            [abs(float(r.total_arm_move_mm)) for r in records]
        ),
    }


TARGET_CSV_FIELDS = [
    "session_id", "cycle_index", "sweep_direction", "target_index",
    "target_distance_mm", "started_at_utc", "completed_at_utc",
    "alignment_success", "alignment_status", "alignment_reason",
    "alignment_iterations", "total_arm_move_mm", "aligned_tof_mm",
    "verification_median_mm", "result_tof_mm", "operator_measured_mm",
    "tof_error_vs_operator_mm", "tof_absolute_error_vs_operator_mm",
    "tof_squared_error_vs_operator_mm2", "target_error_vs_operator_mm",
    "target_absolute_error_vs_operator_mm", "operator_measurement_note",
    "duration_s", "verification_successful", "verification_failed", "error",
    "arm_start_base_us", "arm_start_shoulder_us", "arm_start_elbow_us",
    "arm_start_wrist_pitch_us", "arm_start_wrist_rotate_us",
    "arm_end_base_us", "arm_end_shoulder_us", "arm_end_elbow_us",
    "arm_end_wrist_pitch_us", "arm_end_wrist_rotate_us",
]

ITERATION_CSV_FIELDS = [
    "session_id", "cycle_index", "sweep_direction", "target_index",
    "target_distance_mm", "iteration_index", "timestamp_utc", "success",
    "tof_median_mm", "target_error_mm", "absolute_target_error_mm",
    "classification", "samples_requested", "samples_valid", "samples_invalid",
    "raw_samples_mm", "sample_errors", "step_mm", "total_move_mm",
    "duration_s", "error", "move_result",
    "arm_before_base_us", "arm_before_shoulder_us", "arm_before_elbow_us",
    "arm_before_wrist_pitch_us", "arm_before_wrist_rotate_us",
    "arm_after_base_us", "arm_after_shoulder_us", "arm_after_elbow_us",
    "arm_after_wrist_pitch_us", "arm_after_wrist_rotate_us",
]

VERIFICATION_CSV_FIELDS = [
    "session_id", "cycle_index", "sweep_direction", "target_index",
    "target_distance_mm", "verification_index", "timestamp_utc", "success",
    "tof_median_mm", "samples_requested", "samples_valid", "samples_invalid",
    "raw_samples_mm", "sample_errors", "duration_s", "error",
]

SUMMARY_CSV_FIELDS = [
    "summary_scope", "target_distance_mm", "attempts", "alignment_successes",
    "alignment_success_rate", "paired_operator_measurements",
    "mean_result_tof_mm", "result_tof_repeatability_std_mm",
    "mean_operator_measured_mm", "tof_bias_vs_operator_mm",
    "tof_mae_vs_operator_mm", "tof_rmse_vs_operator_mm",
    "tof_error_std_vs_operator_mm", "target_bias_vs_operator_mm",
    "target_mae_vs_operator_mm", "mean_alignment_iterations",
    "mean_absolute_arm_move_mm",
]

# TEST ORCHESTRATION

def run_test(args: argparse.Namespace) -> Dict[str, Path]:
    targets = parse_targets(args.targets)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = local_tag()
    session_id = f"TOF_ARM_CAL_{tag}"

    paths = {
        "json": output_dir / f"{session_id}_records.json",
        "records_csv": output_dir / f"{session_id}_records.csv",
        "iterations_csv": output_dir / f"{session_id}_alignment_iterations.csv",
        "verification_csv": output_dir / f"{session_id}_verification_reads.csv",
        "summary_csv": output_dir / f"{session_id}_summary.csv",
    }

    reference_pose = choose_reference_pose()

    print("\n========== TOF + ARM CALIBRATION TEST ==========")
    print(f"Session:              {session_id}")
    print(f"Targets:              {targets}")
    print(f"Cycles:               {args.cycles}")
    print(f"Target tolerance:     ±{args.tolerance_mm:.1f} mm")
    print(f"Maximum iterations:   {args.max_iters}")
    print(f"Verification repeats: {args.verify_repeats}")
    print(f"Raw samples/median:   {args.samples}")
    print(f"Reference pose:       {[reference_pose[i] for i in range(5)]}")
    print(f"Output directory:     {output_dir}")
    print("================================================\n")

    print("Use a large flat matte target. Remove all tools from the arm path.")
    input("Press ENTER to initialise the arm and ToF sensor: ")

    records: List[TargetRecord] = []
    all_iterations: List[AlignmentIteration] = []
    all_verifications: List[VerificationRead] = []

    session_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "session_id": session_id,
        "status": "INITIALISING",
        "created_at_utc": utc_now_iso(),
        "completed_at_utc": None,
        "protocol": {
            "targets_mm": targets,
            "cycles": int(args.cycles),
            "alternate_sweep_direction": True,
            "tolerance_mm": float(args.tolerance_mm),
            "max_iterations_per_target": int(args.max_iters),
            "verification_repeats": int(args.verify_repeats),
            "samples_per_median": int(args.samples),
            "warmup_reads": int(args.warmup_reads),
            "settle_s": float(args.settle_s),
            "verification_delay_s": float(args.verify_delay_s),
            "distance_mode": str(args.distance_mode),
            "timing_budget_ms": int(args.timing_budget_ms),
            "intermeas_ms": int(args.intermeas_ms),
            "sample_delay_s": float(args.sample_delay_s),
            "ready_timeout_s": float(args.ready_timeout_s),
            "arm_port": str(args.arm_port),
            "arm_baud": int(args.arm_baud),
            "reference_pose_us": reference_pose,
            "tof_shoulder_forward_sign": float(TOF_SHOULDER_FORWARD_SIGN),
            "tof_kp": float(TOF_KP),
            "tof_min_step_mm": float(TOF_MIN_STEP_MM),
            "tof_max_step_mm": float(TOF_MAX_STEP_MM),
            "tof_total_move_limit_mm": float(TOF_TOTAL_MOVE_LIMIT_MM),
            "tof_min_safe_mm": float(TOF_MIN_SAFE_MM),
            "tof_max_safe_mm": float(TOF_MAX_SAFE_MM),
            "elbow_compensation_enabled": bool(TOF_USE_ELBOW_COMPENSATION),
            "operator_measurement_datum": str(args.measurement_datum),
            "target_material": str(args.target_material),
            "target_angle_deg": float(args.target_angle_deg),
            "operator_note": str(args.operator_note),
        },
        "warmup": None,
        "arm_initial_pose_us": None,
        "arm_final_pose_us": None,
        "records": [],
        "alignment_iterations": [],
        "verification_reads": [],
        "target_summaries": [],
        "overall_summary": {},
        "fatal_error": None,
    }

    def persist() -> None:
        target_summaries = [
            summarise_target_group(
                target,
                [r for r in records if r.target_distance_mm == float(target)],
            )
            for target in targets
            if any(r.target_distance_mm == float(target) for r in records)
        ]
        overall = summarise_overall(records)

        session_payload["records"] = [asdict(r) for r in records]
        session_payload["alignment_iterations"] = [asdict(r) for r in all_iterations]
        session_payload["verification_reads"] = [asdict(r) for r in all_verifications]
        session_payload["target_summaries"] = target_summaries
        session_payload["overall_summary"] = overall

        atomic_write_json(paths["json"], session_payload)
        write_csv(
            paths["records_csv"],
            [target_record_to_csv(r) for r in records],
            TARGET_CSV_FIELDS,
        )
        write_csv(
            paths["iterations_csv"],
            [iteration_to_csv(r) for r in all_iterations],
            ITERATION_CSV_FIELDS,
        )
        write_csv(
            paths["verification_csv"],
            [verification_to_csv(r) for r in all_verifications],
            VERIFICATION_CSV_FIELDS,
        )
        write_csv(
            paths["summary_csv"],
            target_summaries + [overall],
            SUMMARY_CSV_FIELDS,
        )

    arm: Optional[Arm] = None
    sensor: Optional[ToFSensor] = None

    try:
        arm = Arm(port=args.arm_port, baud=args.arm_baud, dry_run=False)
        arm.open()
        print(f"[ARM] Moving to selected reference pose: {reference_pose}")
        arm.goto_us(reference_pose, time_ms=REFERENCE_POSE_TIME_MS)
        time.sleep(1.0)
        session_payload["arm_initial_pose_us"] = arm_pose_snapshot(arm)

        sensor = ToFSensor(
            distance_mode=args.distance_mode,
            timing_budget_ms=args.timing_budget_ms,
            intermeas_ms=args.intermeas_ms,
            samples=args.samples,
            sample_delay_s=args.sample_delay_s,
            ready_timeout_s=args.ready_timeout_s,
        )

        session_payload["status"] = "RUNNING"
        session_payload["warmup"] = warm_up(sensor, args.warmup_reads)
        persist()

        for cycle_index in range(1, int(args.cycles) + 1):
            if cycle_index % 2 == 1:
                cycle_targets = list(targets)
                sweep_direction = "ASCENDING"
            else:
                cycle_targets = list(reversed(targets))
                sweep_direction = "DESCENDING"

            print(
                f"\n========== CYCLE {cycle_index}/{args.cycles} "
                f"({sweep_direction}) =========="
            )

            for target_index, target_mm in enumerate(cycle_targets, start=1):
                target_started = time.monotonic()
                started_at = utc_now_iso()
                pose_start = arm_pose_snapshot(arm)

                print("\n----------------------------------------------")
                print(
                    f"[TARGET] cycle={cycle_index}/{args.cycles} "
                    f"target={target_mm:.1f} mm"
                )
                print("Keep the calibration board fixed during arm alignment.")

                alignment = align_to_target(
                    arm=arm,
                    sensor=sensor,
                    session_id=session_id,
                    cycle_index=cycle_index,
                    sweep_direction=sweep_direction,
                    target_index=target_index,
                    target_mm=target_mm,
                    tolerance_mm=args.tolerance_mm,
                    max_iters=args.max_iters,
                    settle_s=args.settle_s,
                    all_iterations=all_iterations,
                    persist_callback=persist,
                )

                verification_rows: List[VerificationRead] = []
                if alignment["aligned_tof_mm"] is not None:
                    print(
                        f"[TARGET] Alignment status={alignment['status']}; "
                        "collecting final verification measurements."
                    )
                    verification_rows = verify_final_position(
                        sensor=sensor,
                        session_id=session_id,
                        cycle_index=cycle_index,
                        sweep_direction=sweep_direction,
                        target_index=target_index,
                        target_mm=target_mm,
                        repeats=args.verify_repeats,
                        delay_s=args.verify_delay_s,
                        all_verifications=all_verifications,
                        persist_callback=persist,
                    )

                valid_verify = [
                    float(r.tof_median_mm)
                    for r in verification_rows
                    if r.success and r.tof_median_mm is not None
                ]
                verification_median = (
                    float(statistics.median(valid_verify)) if valid_verify else None
                )
                result_tof = (
                    verification_median
                    if verification_median is not None
                    else alignment["aligned_tof_mm"]
                )

                print("\n[OPERATOR MEASUREMENT]")
                print(
                    "Measure the physical sensor-to-target distance from the same "
                    f"datum: {args.measurement_datum}"
                )
                print(
                    f"Commanded target={target_mm:.1f} mm; "
                    f"final ToF result={result_tof if result_tof is not None else 'N/A'}"
                )
                operator_mm = prompt_float_or_skip(
                    "Enter your physical measurement in mm "
                    "(or press ENTER to leave it missing): "
                )
                measurement_note = input(
                    "Optional note for this measurement [ENTER to skip]: "
                ).strip()

                tof_error = (
                    float(result_tof - operator_mm)
                    if result_tof is not None and operator_mm is not None
                    else None
                )
                target_operator_error = (
                    float(target_mm - operator_mm)
                    if operator_mm is not None
                    else None
                )

                record = TargetRecord(
                    session_id=session_id,
                    cycle_index=cycle_index,
                    sweep_direction=sweep_direction,
                    target_index=target_index,
                    target_distance_mm=float(target_mm),
                    started_at_utc=started_at,
                    completed_at_utc=utc_now_iso(),
                    alignment_success=bool(alignment["success"]),
                    alignment_status=str(alignment["status"]),
                    alignment_reason=alignment["reason"],
                    alignment_iterations=int(alignment["iterations"]),
                    total_arm_move_mm=float(alignment["total_move_mm"]),
                    aligned_tof_mm=alignment["aligned_tof_mm"],
                    verification_median_mm=verification_median,
                    result_tof_mm=result_tof,
                    operator_measured_mm=operator_mm,
                    tof_error_vs_operator_mm=tof_error,
                    tof_absolute_error_vs_operator_mm=(
                        abs(tof_error) if tof_error is not None else None
                    ),
                    tof_squared_error_vs_operator_mm2=(
                        tof_error * tof_error if tof_error is not None else None
                    ),
                    target_error_vs_operator_mm=target_operator_error,
                    target_absolute_error_vs_operator_mm=(
                        abs(target_operator_error)
                        if target_operator_error is not None
                        else None
                    ),
                    operator_measurement_note=measurement_note,
                    arm_pose_start_us=pose_start,
                    arm_pose_end_us=arm_pose_snapshot(arm),
                    duration_s=float(time.monotonic() - target_started),
                    verification_successful=len(valid_verify),
                    verification_failed=len(verification_rows) - len(valid_verify),
                    error=alignment["error"],
                    alignment_history=[asdict(r) for r in alignment["history"]],
                    verification_history=[asdict(r) for r in verification_rows],
                )
                records.append(record)
                persist()

                if operator_mm is not None and result_tof is not None:
                    print(
                        f"[RESULT] target={target_mm:.1f} mm | "
                        f"ToF={result_tof:.1f} mm | "
                        f"operator={operator_mm:.1f} mm | "
                        f"ToF error={tof_error:+.1f} mm"
                    )
                else:
                    print(
                        f"[RESULT] target={target_mm:.1f} mm | "
                        f"ToF={result_tof} | operator measurement missing"
                    )

        session_payload["status"] = "COMPLETE"
        session_payload["completed_at_utc"] = utc_now_iso()

    except KeyboardInterrupt:
        session_payload["status"] = "INTERRUPTED"
        session_payload["completed_at_utc"] = utc_now_iso()
        print("\n[STOP] Test interrupted by operator. Existing data will be retained.")

    except Exception as exc:
        session_payload["status"] = "FAILED"
        session_payload["fatal_error"] = str(exc)
        session_payload["completed_at_utc"] = utc_now_iso()
        print(f"\n[FATAL] {exc}", file=sys.stderr)

    finally:
        if arm is not None:
            session_payload["arm_final_pose_us"] = arm_pose_snapshot(arm)

        try:
            persist()
        except Exception as exc:
            print(f"[SAVE][WARN] Final persistence failed: {exc}")

        if sensor is not None:
            try:
                sensor.close()
            except Exception as exc:
                print(f"[TOF][WARN] Close failed: {exc}")

        if arm is not None:
            try:
                print("\nRemove the ruler and clear the arm path before HOME.")
                answer = input("Return arm to HOME now? [Y/n]: ").strip().lower()
                if answer in ("", "y", "yes"):
                    arm.goto_home(time_ms=HOME_TIME_MS)
            except Exception as exc:
                print(f"[ARM][WARN] HOME command failed or skipped: {exc}")
            finally:
                try:
                    arm.close()
                except Exception as exc:
                    print(f"[ARM][WARN] Close failed: {exc}")

    print("\n========== TEST FINISHED ==========")
    print(f"Status:       {session_payload['status']}")
    print(f"JSON:         {paths['json']}")
    print(f"Records CSV:  {paths['records_csv']}")
    print(f"Iterations:   {paths['iterations_csv']}")
    print(f"Verification: {paths['verification_csv']}")
    print(f"Summary:      {paths['summary_csv']}")
    print("===================================")

    return paths

# CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomously position the robot arm at ToF targets and compare against operator measurements."
    )
    parser.add_argument(
        "--targets",
        default=",".join(str(int(v)) for v in DEFAULT_TARGETS_MM),
        help="Comma-separated ToF target distances in mm.",
    )
    parser.add_argument("--cycles", type=int, default=DEFAULT_CYCLES)
    parser.add_argument("--tolerance-mm", type=float, default=DEFAULT_TOLERANCE_MM)
    parser.add_argument("--max-iters", type=int, default=DEFAULT_MAX_ITERS)
    parser.add_argument("--verify-repeats", type=int, default=DEFAULT_VERIFY_REPEATS)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--warmup-reads", type=int, default=DEFAULT_WARMUP_READS)
    parser.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
    parser.add_argument("--verify-delay-s", type=float, default=DEFAULT_VERIFY_DELAY_S)

    parser.add_argument(
        "--distance-mode",
        choices=["short", "medium", "long"],
        default="short",
    )
    parser.add_argument("--timing-budget-ms", type=int, default=50)
    parser.add_argument("--intermeas-ms", type=int, default=60)
    parser.add_argument("--sample-delay-s", type=float, default=0.03)
    parser.add_argument("--ready-timeout-s", type=float, default=1.5)

    parser.add_argument("--arm-port", default=ARM_PORT)
    parser.add_argument("--arm-baud", type=int, default=ARM_BAUD)
    parser.add_argument("--target-material", default="flat_matte_target")
    parser.add_argument("--target-angle-deg", type=float, default=0.0)
    parser.add_argument(
        "--measurement-datum",
        default="front optical face of the ToF sensor housing",
    )
    parser.add_argument("--operator-note", default="")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.cycles < 1:
        parser.error("--cycles must be at least 1")
    if args.tolerance_mm <= 0:
        parser.error("--tolerance-mm must be greater than 0")
    if args.max_iters < 1:
        parser.error("--max-iters must be at least 1")
    if args.verify_repeats < 1:
        parser.error("--verify-repeats must be at least 1")
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.warmup_reads < 0:
        parser.error("--warmup-reads cannot be negative")
    if args.settle_s < 0 or args.verify_delay_s < 0:
        parser.error("Delay values cannot be negative")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)

    paths = run_test(args)
    return 0 if paths["json"].exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
