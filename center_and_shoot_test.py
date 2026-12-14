#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
center_and_shoot.py

Phase 1 refactor:
- Plant-level acquisition flow with compact state logging.
- Structured PlantEventContext dataclass.
- Result schema:
    {
        "ctx": PlantEventContext,
        "artifacts": {...},
        "capture_summary": {...}
    }

Important Phase 1 rules:
- This module does NOT write the final *_event.json file.
- Final immutable event record must be written by greenhouse_main.py.
- Preview/quality gate is intentionally not implemented yet.
- Existing acquisition behavior is preserved as much as possible.

Artifact schema note:
- preview_images are reserved for Phase 2 preview/quality gate.
- per-view masks (center/right/left) are reserved for later phases.
- only roi_debug mask is currently produced in Phase 1.

Capture-phase code note:
- capture_phase_code is a provisional mixed-family field in Phase 1.
- It may contain:
    * MV_Sxx status codes
    * ACQ_Exx acquisition failure codes
    * PL_E06 for no usable multiview output
- greenhouse_main.py owns the true final plant decision.
"""

import os
import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from settings import SETTINGS
from arm import Arm, PLANT_POSITIONS
from motion_stepper import Stepper
from plant_catcher import (
    catch_next_plant,
    green_mask_strict,
    is_shadowy,
    mean_green_ratio,
    ROI_Y0_FRAC,
    ROI_Y1_FRAC,
)
from tof_sensor import ToFSensor
from quality_gate import evaluate_multiview_quality
from side_view_controller import capture_adaptive_side_views
from carriage_targeting import center_locked_plant_with_carriage
from error_codes import (
    ACQ_E01,
    ACQ_E02,
    ACQ_E03,
    CV_R01,
    CV_R05,
    MV_S01,
    MV_S02,
    MV_S03,
    PL_E01,
    PL_E02,
    PL_E06,
)

# CONFIGURATION / CONSTANTS

HEADLESS = not bool(os.environ.get("DISPLAY"))

ARM_DRY_RUN = False
STEPPER_DRY_RUN = False
USE_TOF = True

STEPS_PER_MM = SETTINGS["steps_per_mm"]
SCAN_PPS = SETTINGS["scan_pps"]
ALIGN_PPS = 120

EXTRA_AFTER_HIT_S = 5.0
EXTRA_AFTER_HIT_MM = (SCAN_PPS / STEPS_PER_MM) * EXTRA_AFTER_HIT_S

PIXEL_TO_MM_X = 0.35
PIXEL_TO_MM_Y = 0.35

BASE_US_PER_MM = 8.0

TOL_MM_X = 30.0
TOL_MM_Y = 10.0

MAX_STEP_MM_X = 15.0
MAX_STEP_MM_Y = 15.0
MIN_STEP_MM = 2.0

VIEW_MAX_STEP_MM_X = 10.0
VIEW_MAX_STEP_MM_Y = 10.0
RAY_LIMIT_MM_MULTI = 50.0

MAIN_MAX_STEP_MM_Y = 5.0
RAY_LIMIT_MM_MAIN = 30.0

MAX_ALIGN_ITERS_MAIN = 15
MAX_ALIGN_ITERS_VIEW = 6

SETTLE_S = 0.25

# Section 2 arm movement is deliberately slower when entering PLANT pose.
DEFAULT_PLANT_POSE_TIME_MS = 900
SECTION2_PLANT_POSE_TIME_MS = 1800

ALIGN_MIN_VF = 0.01
ALIGN_MIN_PIX = 300
ALIGN_MIN_AREA = 2500
ALIGN_MIN_SOLIDITY = 0.45
SHADOW_GR_THR = 1.18

# Added safety guards
ALIGN_MAX_LOST_FRAMES = 2
ALIGN_MAX_CENTER_JUMP_PX = 180.0

TOF_REQUIRE_PLANT_VISIBLE = True
TOF_GUARD_MAX_CENTER_JUMP_PX = 220.0

BASE_MIN_US = 500
BASE_MAX_US = 2500
BASE_SOFT_MARGIN_US = 80

WRIST_CENTER_US = PLANT_POSITIONS[4]

VIEW2_JOINTS = {
    0: 600,
    1: 1400,
    2: 1400,
    3: 2300,
    4: 1700,
}

VIEW3_JOINTS = {
    0: 800,
    1: 1400,
    2: 1400,
    3: 2250,
    4: 650,
}

TOF_TARGET_MM = 300.0
TOF_TOL_MM = 30.0

TOF_MAX_ITERS = 10
TOF_KP = 0.10
TOF_MAX_STEP_MM = 5.0
TOF_MAX_STEP_AFTER_FIRST_MM = 2.5
TOF_MIN_STEP_MM = 1.5
TOF_SETTLE_S = 0.8
TOF_FLUSH_FRAMES = 15

# Final stored image settings.
# Detection, lock, targeting, alignment, release and side-view scoring continue
# at the camera's existing analysis resolution. Only accepted final images are
# recaptured at high resolution.
FINAL_CAPTURE_HIGHRES_ENABLED = True
FINAL_CAPTURE_WIDTH = 1920
FINAL_CAPTURE_HEIGHT = 1080
FINAL_CAPTURE_FPS = 15
FINAL_CAPTURE_USE_MJPG = True
FINAL_CAPTURE_FLUSH_FRAMES = 12
FINAL_CAPTURE_FLUSH_DELAY_S = 0.03
FINAL_CAPTURE_JPEG_QUALITY = 95
FINAL_PREVIEW_JPEG_QUALITY = 92

TOF_MIN_SAFE_MM = 120.0
TOF_MAX_SAFE_MM = 550.0
TOF_TOTAL_LIMIT_MM = 90.0

TOF_TIMEOUT_S = 30.0
TOF_GUARD_MAX_DX_MM = 35.0
TOF_GUARD_MIN_SCORE = 0.45
TOF_WORSE_SCORE_DROP = 0.12
TOF_RECOVERY_MAX_BASE_STEP_MM = 8.0

# TOF shoulder direction calibration:
# On this robot, negative shoulder nudge moves the sensor/camera closer to the plant.
# Therefore:
#   TOO_FAR   -> negative shoulder movement
#   TOO_CLOSE -> positive shoulder movement
TOF_SHOULDER_FORWARD_SIGN = -1.0
TOF_DISTANCE_WORSE_MARGIN_MM = 40.0
TOF_RESTORE_BEST_ON_POST_GUARD_FAIL = True

# Tiny elbow compensation during TOF shoulder moves.
# Physical rule used here:
#   shoulder negative = closer to plant
#   elbow receives a very small opposite-plane correction to reduce view-plane loss
# Example: first shoulder -5 mm -> elbow +20 us when TOF_ELBOW_COMP_US_PER_MM=4.0
# Later steps are smaller, so elbow compensation is also smaller.
TOF_USE_ELBOW_COMPENSATION = True
TOF_ELBOW_COMP_US_PER_MM = 4.0
TOF_ELBOW_COMP_MAX_US = 20
TOF_ELBOW_MIN_US = 500
TOF_ELBOW_MAX_US = 2500

def read_stepper_position_mm(stepper) -> Optional[float]:
    """Read the Stepper software position without assuming one exact API name."""
    method_names = (
        "get_pos_mm",
        "get_position_mm",
        "position_mm",
        "current_position_mm",
    )
    for name in method_names:
        attr = getattr(stepper, name, None)
        try:
            value = attr() if callable(attr) else attr
            if value is not None:
                return float(value)
        except Exception:
            continue

    for name in ("pos_mm", "_pos_mm", "position", "_position_mm"):
        try:
            value = getattr(stepper, name, None)
            if value is not None:
                return float(value)
        except Exception:
            continue

    return None


def read_arm_pose_us(arm) -> Dict[str, Optional[int]]:
    """Return the latest commanded SSC-32U pulse for all five arm channels."""
    channel_map = {
        "base": 0,
        "shoulder": 1,
        "elbow": 2,
        "wrist_pitch": 3,
        "wrist_rotate": 4,
    }
    pose = {}
    for joint_name, channel in channel_map.items():
        try:
            value = arm.get_last_pulse(channel)
            pose[joint_name] = int(value) if value is not None else None
        except Exception:
            pose[joint_name] = None
    return pose


def make_position_snapshot(stepper, arm, stage: str, image_path=None) -> Dict[str, Any]:
    return {
        "stage": stage,
        "timestamp": utc_now_iso(),
        "rail_position_mm": read_stepper_position_mm(stepper),
        "arm_pose_us": read_arm_pose_us(arm),
        "image_path": str(image_path) if image_path else None,
    }

# STATE NAMES

STATE_PLANT_EVENT_START = "PLANT_EVENT_START"
STATE_SCAN_ACTIVE = "SCAN_ACTIVE"
STATE_CANDIDATE_VERIFICATION = "CANDIDATE_VERIFICATION"
STATE_VISUAL_ALIGNMENT = "VISUAL_ALIGNMENT"
STATE_CENTER_DISTANCE_ALIGNMENT = "CENTER_DISTANCE_ALIGNMENT"
STATE_MULTI_VIEW_CAPTURE = "MULTI_VIEW_CAPTURE"

if HEADLESS:
    print("[INFO] HEADLESS mode: GUI disabled.")

# DATA STRUCTURES

@dataclass
class PlantEventContext:
    event_id: str
    session_id: str
    session_type: str
    section_id: int
    plant_id: str
    plant_index: int
    ts_tag: str
    start_time: str

    linked_previous_session_id: Optional[str] = None
    linked_previous_plant_record_id: Optional[str] = None
    expected_zone: Optional[str] = None

    end_time: str = ""

    state_history: List[Dict[str, Any]] = field(default_factory=list)

    candidate_metrics: Dict[str, Any] = field(default_factory=dict)
    alignment_summary: Dict[str, Any] = field(default_factory=dict)
    tof_summary: Dict[str, Any] = field(default_factory=dict)
    preview_metrics: Dict[str, Any] = field(default_factory=dict)
    multiview_summary: Dict[str, Any] = field(default_factory=dict)
    sensor_binding: Dict[str, Any] = field(default_factory=dict)
    recovery_summary: Dict[str, Any] = field(default_factory=dict)

    # Session-relative physical position records.
    # rail_position_mm is measured from the software zero established by
    # stepper.set_pos_mm(0.0) at session start.
    position_summary: Dict[str, Any] = field(default_factory=dict)

    final_status: Dict[str, Any] = field(default_factory=dict)

# SMALL HELPERS

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ts_tag_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_plant_id(section_id: int, plant_index: int) -> str:
    return f"S{section_id}P{plant_index}"


def make_event_id(plant_id: str, ts_tag: str) -> str:
    return f"EV_{plant_id}_{ts_tag}"


def build_event_context(
    session_id: str,
    session_type: str,
    section_id: int,
    plant_index: int,
    ts_tag: str,
    linked_previous_session_id: Optional[str] = None,
    linked_previous_plant_record_id: Optional[str] = None,
    expected_zone: Optional[str] = None,
) -> PlantEventContext:
    plant_id = make_plant_id(section_id, plant_index)

    ctx = PlantEventContext(
        event_id=make_event_id(plant_id, ts_tag),
        session_id=session_id,
        session_type=session_type,
        section_id=section_id,
        plant_id=plant_id,
        plant_index=plant_index,
        ts_tag=ts_tag,
        start_time=utc_now_iso(),
        linked_previous_session_id=linked_previous_session_id,
        linked_previous_plant_record_id=linked_previous_plant_record_id,
        expected_zone=expected_zone,
    )

    ctx.preview_metrics = {
        "phase": "PHASE_2_RULE_BASED_QUALITY_GATE",
        "preview_gate_enabled": True,
        "center_preview_used": False,
        "side_preview_used": False,
        "quality_decision_mode": "RULE_BASED_LOGGING_ONLY",
        "quality_gate_enabled": True,
        "quality_gate_version": None,
        "final_decision": "PENDING_CAPTURE",
        "notes": {
            "logging_only": True,
            "recapture_enabled": False,
        },
    }

    ctx.sensor_binding = {
        "status": "PENDING_MAIN",
        "code": None,
        "details": {},
    }

    ctx.recovery_summary = {
        "recovery_used": False,
        "recovery_type": None,
        "rescan_attempts": 0,
        "reverse_distance_mm": None,
        "result": None,
    }

    ctx.position_summary = {
        "coordinate_reference": {
            "rail_reference": "SESSION_SOFTWARE_ZERO",
            "rail_zero_definition": "stepper.set_pos_mm(0.0) at session initialisation",
            "absolute_physical_home_confirmed": False,
            "units": {
                "rail": "mm",
                "arm_joints": "microseconds",
            },
        },
        "scan_start": None,
        "candidate_hit": None,
        "post_hit_lock": None,
        "center_capture": None,
    }

    return ctx


def start_state(ctx: PlantEventContext, state_name: str) -> int:
    entry = {
        "state": state_name,
        "enter_time": utc_now_iso(),
        "exit_time": None,
        "status": None,
        "code": None,
        "details": {},
    }
    ctx.state_history.append(entry)
    return len(ctx.state_history) - 1


def end_state(
    ctx: PlantEventContext,
    entry_index: int,
    status: str,
    code: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    ctx.state_history[entry_index]["exit_time"] = utc_now_iso()
    ctx.state_history[entry_index]["status"] = status
    ctx.state_history[entry_index]["code"] = code
    ctx.state_history[entry_index]["details"] = details or {}

# VISION: FIND PLANT CENTER

def _find_plant_center_internal(
    frame,
    debug=False,
    preferred_center=None,
    max_track_jump_px=220.0,
):
    h, w = frame.shape[:2]
    y0 = int(h * ROI_Y0_FRAC)
    y1 = int(h * ROI_Y1_FRAC)
    roi = frame[y0:y1, :]

    mask = green_mask_strict(roi)
    fg = mask > 0
    fg_count = int(fg.sum())
    vf = fg_count / float(mask.size)

    if debug:
        print(f"[find_plant_center] vf={vf*100:.1f}% fg={fg_count}")

    vis = frame.copy()
    cv2.rectangle(vis, (0, y0), (w - 1, y1 - 1), (0, 255, 255), 1)

    if vf < ALIGN_MIN_VF or fg_count < ALIGN_MIN_PIX:
        return None, 0.0, vf, vis

    contours_ret = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_ret) == 2:
        cnts, _ = contours_ret
    else:
        _, cnts, _ = contours_ret

    if not cnts:
        return None, 0.0, vf, vis

    valid_candidates = []

    for cnt in cnts:
        area = cv2.contourArea(cnt)

        if area < ALIGN_MIN_AREA:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = (area / hull_area) if hull_area > 1e-6 else 0.0

        if solidity < ALIGN_MIN_SOLIDITY:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue

        cx_roi = int(M["m10"] / M["m00"])
        cy_roi = int(M["m01"] / M["m00"])
        cx = cx_roi
        cy = cy_roi + y0

        valid_candidates.append(
            {
                "cnt": cnt,
                "area": float(area),
                "solidity": float(solidity),
                "center": (cx, cy),
                "center_roi": (cx_roi, cy_roi),
            }
        )

    if not valid_candidates:
        if debug:
            print("[find_plant_center] no valid candidates after area/solidity filtering")
        return None, 0.0, vf, vis

    selected = None

    if preferred_center is not None:
        px, py = preferred_center

        for item in valid_candidates:
            cx, cy = item["center"]
            item["track_dist_px"] = float(np.hypot(cx - px, cy - py))

        close_candidates = [
            item for item in valid_candidates
            if item["track_dist_px"] <= max_track_jump_px
        ]

        if close_candidates:
            selected = min(close_candidates, key=lambda item: item["track_dist_px"])

            if debug:
                print(
                    "[find_plant_center] tracking candidate selected "
                    f"dist={selected['track_dist_px']:.1f}px "
                    f"area={selected['area']:.1f}"
                )
        else:
            if debug:
                nearest = min(valid_candidates, key=lambda item: item["track_dist_px"])
                print(
                    "[find_plant_center] no candidate close to previous target; "
                    f"nearest_dist={nearest['track_dist_px']:.1f}px"
                )
            return None, 0.0, vf, vis

    if selected is None:
        selected = max(valid_candidates, key=lambda item: item["area"])

    c = selected["cnt"]
    area = selected["area"]
    solidity = selected["solidity"]
    cx, cy = selected["center"]
    cx_roi, cy_roi = selected["center_roi"]

    if debug:
        print(f"[find_plant_center] area={area:.1f}, solidity={solidity:.3f}")

    shadow = is_shadowy(mask, roi)
    gr = mean_green_ratio(roi, mask)

    if debug:
        print(f"[find_plant_center] shadow={shadow}, GR={gr:.3f}")

    if shadow and (gr < SHADOW_GR_THR):
        return None, 0.0, vf, vis

    m_close = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        1,
    )
    dist = cv2.distanceTransform(m_close, cv2.DIST_L2, 5)
    r_ins = float(dist[cy_roi, cx_roi])

    cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)
    cv2.circle(vis, (cx, cy), int(max(r_ins, 5)), (0, 255, 0), 2)

    return (cx, cy), r_ins, vf, vis


def save_roi_mask_debug(frame, plant_dir: Path, plant_id: str, ts_tag: str):
    h, w = frame.shape[:2]
    y0 = int(h * ROI_Y0_FRAC)
    y1 = int(h * ROI_Y1_FRAC)
    roi = frame[y0:y1, :]

    mask = green_mask_strict(roi)
    fg = mask > 0
    fg_count = int(fg.sum())

    if fg_count == 0:
        print("[ROI] Mask empty, debug image not saved.")
        return None

    vf = fg_count / float(mask.size)
    gr = mean_green_ratio(roi, mask)

    mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    text = f"VF={vf*100:.1f}%, GR={gr:.2f}"

    cv2.putText(
        mask_color,
        text,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    dbg = np.zeros_like(frame)
    dbg[y0:y1, :] = mask_color

    out_path = plant_dir / f"{plant_id}_{ts_tag}_roi_mask.jpg"
    cv2.imwrite(str(out_path), dbg)
    print(f"[ROI] ROI mask debug saved: {out_path}")
    return out_path

# HARDWARE HELPERS

def move_ray_mm(stepper, dy_mm, pps):
    if abs(dy_mm) < MIN_STEP_MM:
        return

    print(f"[RAY] move {dy_mm:+.1f} mm")
    stepper.move_mm(dy_mm, pps=pps)


def move_arm_base_mm(arm, arm_state, dx_mm, stepper=None, ray_state=None, ray_limit_mm=None):
    if abs(dx_mm) < MIN_STEP_MM:
        return False

    old_us = arm_state["base"]
    fallback_used = False

    kp = 0.3 if dx_mm > 0 else 0.5
    delta_us_desired = -dx_mm * BASE_US_PER_MM * kp
    target_us = int(round(old_us + delta_us_desired))

    hard_min = BASE_MIN_US
    hard_max = BASE_MAX_US
    soft_min = BASE_MIN_US + BASE_SOFT_MARGIN_US
    soft_max = BASE_MAX_US - BASE_SOFT_MARGIN_US

    if soft_min <= target_us <= soft_max:
        new_us = target_us
        print(f"[ALIGN-X] base {old_us} -> {new_us} us")
        arm.goto_us({0: new_us}, time_ms=500)
        arm_state["base"] = new_us
        return fallback_used

    target_us_clamped = max(hard_min, min(hard_max, target_us))
    actual_delta_us = target_us_clamped - old_us

    if abs(BASE_US_PER_MM * kp) > 1e-6:
        corrected_mm = -actual_delta_us / (BASE_US_PER_MM * kp)
    else:
        corrected_mm = 0.0

    residual_mm = dx_mm - corrected_mm

    print(
        f"[ALIGN-X] base limit region. requested={dx_mm:+.1f} mm, "
        f"servo_corrected={corrected_mm:+.1f} mm, residual={residual_mm:+.1f} mm"
    )

    if target_us_clamped != old_us:
        arm.goto_us({0: target_us_clamped}, time_ms=500)
        arm_state["base"] = target_us_clamped

    if stepper is not None and ray_limit_mm is not None and abs(residual_mm) >= MIN_STEP_MM:
        rail_correction_mm = -residual_mm
        current_off = 0.0 if ray_state is None else ray_state.get("offset_mm", 0.0)

        desired_off = current_off + rail_correction_mm
        clipped_off = float(np.clip(desired_off, -ray_limit_mm, ray_limit_mm))
        delta_mm = clipped_off - current_off

        if abs(delta_mm) >= MIN_STEP_MM:
            print(f"[ALIGN-X] rail fallback used: delta={delta_mm:+.1f} mm")
            move_ray_mm(stepper, delta_mm, pps=ALIGN_PPS)

            if ray_state is not None:
                ray_state["offset_mm"] = clipped_off

            fallback_used = True

    return fallback_used


def move_arm_forward_mm(arm, arm_state, dy_mm):
    if abs(dy_mm) < MIN_STEP_MM:
        return False

    current_shoulder = arm.get_last_pulse(1)
    current_elbow = arm.get_last_pulse(2)

    if current_shoulder is not None and dy_mm > 0 and current_shoulder >= 2480:
        print(
            f"[ALIGN-Y][STOP] shoulder already near upper limit "
            f"({current_shoulder}); forward move blocked."
        )
        return False

    if current_shoulder is not None and dy_mm < 0 and current_shoulder <= 520:
        print(
            f"[ALIGN-Y][STOP] shoulder already near lower limit "
            f"({current_shoulder}); backward move blocked."
        )
        return False

    try:
        move_result = arm.nudge_forward_mm(dy_mm, t_ms=800, wait=True)

        sh = arm.get_last_pulse(1)
        el = arm.get_last_pulse(2)

        if sh is not None:
            arm_state["shoulder"] = sh
        if el is not None:
            arm_state["elbow"] = el

        if sh is not None and dy_mm > 0 and sh >= 2480:
            print(
                f"[ALIGN-Y][WARN] shoulder reached upper limit after move "
                f"({sh}); stop further forward approach."
            )
            return False

        if isinstance(move_result, dict) and move_result.get("pair_clamped"):
            print("[ALIGN-Y][WARN] arm pair clamped; stop further Y approach.")
            return False

        return True

    except RuntimeError as exc:
        print("[ALIGN-Y][ERR] forward motion failed:", exc)
        return False

# MOTION VISUAL SAFETY GUARD

def check_plant_visible_for_motion(
    cap,
    previous_center=None,
    max_center_jump_px=180.0,
    label="MOTION-GUARD",
    plant_lock=None,
    target_frac=None,
    lock_max_dist_px=None,
    max_dx_mm=TOF_GUARD_MAX_DX_MM,
    flush_frames=TOF_FLUSH_FRAMES,
):
    """
    Visual safety guard used by TOF movement.

    This uses the current adaptive plant-selection logic when available:
    - selected_component must exist
    - selection_status must be SELECTED
    - selected source should be plant_core_upper / plant_core / upper_core_due_to_bottom_border
    - side_border must be False
    - framing_ok must be True
    - lock_gate_ok must be True when plant_lock exists
    - abs(dx_mm) must stay inside max_dx_mm

    It returns detailed JSON-safe metadata so TOF can log why a position was
    accepted, recovered, or rejected.
    """

    if target_frac is None:
        target_frac = (
            globals().get("ADAPTIVE_TARGET_FRAC_X", 0.50),
            globals().get("ADAPTIVE_TARGET_FRAC_Y", 0.52),
        )

    if lock_max_dist_px is None:
        lock_max_dist_px = globals().get("ADAPTIVE_LOCK_MAX_DIST_PX", 90.0)

    for _ in range(int(flush_frames)):
        try:
            cap.grab()
        except Exception:
            break
        time.sleep(0.02)

    ok, frame = cap.read()

    if not ok or frame is None:
        return False, {
            "label": label,
            "reason": "frame_read_failed",
            "selected_component_exists": False,
            "selection_status": None,
            "center": None,
            "source": None,
            "dx_mm": None,
            "dy_proxy_mm": None,
            "side_border": None,
            "framing_ok": None,
            "lock_gate_ok": None,
            "jump_px": None,
            "quality_score": 0.0,
            "frame": None,
        }

    try:
        selected, selection_status, vis, mask_full, metrics = adaptive_analyse_frame(
            frame=frame,
            plant_lock=plant_lock,
            target_frac=target_frac,
            lock_max_dist_px=lock_max_dist_px,
        )
    except Exception as exc:
        return False, {
            "label": label,
            "reason": f"adaptive_analysis_exception: {exc}",
            "selected_component_exists": False,
            "selection_status": None,
            "center": None,
            "source": None,
            "dx_mm": None,
            "dy_proxy_mm": None,
            "side_border": None,
            "framing_ok": None,
            "lock_gate_ok": None,
            "jump_px": None,
            "quality_score": 0.0,
            "frame": None,
        }

    if selected is None:
        return False, {
            "label": label,
            "reason": "no_selected_component",
            "selected_component_exists": False,
            "selection_status": selection_status,
            "center": None,
            "source": None,
            "dx_mm": None,
            "dy_proxy_mm": None,
            "side_border": None,
            "framing_ok": None,
            "lock_gate_ok": None,
            "jump_px": None,
            "quality_score": 0.0,
            "frame": frame,
        }

    status_name = selection_status.get("status")
    sc = selected.get("selected_center", {}) or {}
    fr = selected.get("framing", {}) or {}
    border = selected.get("border", {}) or {}

    source = sc.get("source")
    center = {
        "x": int(sc.get("x")) if sc.get("x") is not None else None,
        "y": int(sc.get("y")) if sc.get("y") is not None else None,
    }

    dx_mm = sc.get("dx_mm")
    dx_mm = float(dx_mm) if dx_mm is not None else None

    dy_proxy_mm = sc.get("dy_proxy_mm")
    dy_proxy_mm = float(dy_proxy_mm) if dy_proxy_mm is not None else None

    side_border = bool(selected.get("side_border", True))
    framing_ok = bool(fr.get("framing_ok", False))
    lock_gate_ok = bool(selected.get("lock_gate_ok", True))

    jump_px = None
    if previous_center is not None and center["x"] is not None and center["y"] is not None:
        jump_px = float(
            np.hypot(
                float(center["x"] - previous_center[0]),
                float(center["y"] - previous_center[1]),
            )
        )

    quality_score = _tof_score_visual_candidate(
        distance_mm=None,
        selected=selected,
        selection_status=selection_status,
        target_mm=TOF_TARGET_MM,
    )

    info = {
        "label": label,
        "reason": "plant_visible_checked",
        "selected_component_exists": True,
        "selection_status": selection_status,
        "center": center,
        "source": source,
        "dx_mm": dx_mm,
        "dy_proxy_mm": dy_proxy_mm,
        "side_border": side_border,
        "bottom_border": bool(selected.get("bottom_border", False)),
        "border": {
            "left": bool(border.get("left", False)),
            "right": bool(border.get("right", False)),
            "top": bool(border.get("top", False)),
            "bottom": bool(border.get("bottom", False)),
        },
        "framing_ok": framing_ok,
        "framing": fr,
        "lock_gate_ok": lock_gate_ok,
        "jump_px": jump_px,
        "quality_score": float(quality_score),
        "frame": frame,
    }

    if status_name != "SELECTED":
        info["reason"] = f"selection_not_safe: {status_name}"
        return False, info

    if source not in ("plant_core_upper", "plant_core", "upper_core_due_to_bottom_border"):
        info["reason"] = f"weak_center_source: {source}"
        return False, info

    if side_border:
        info["reason"] = "selected_component_touches_side_border"
        return False, info

    if not framing_ok:
        info["reason"] = "framing_not_ok"
        return False, info

    if plant_lock is not None and plant_lock.get("locked") and not lock_gate_ok:
        info["reason"] = "lock_gate_failed"
        return False, info

    if dx_mm is None:
        info["reason"] = "dx_mm_missing"
        return False, info

    if abs(dx_mm) > float(max_dx_mm):
        info["reason"] = f"dx_mm_too_large: {dx_mm:+.1f}"
        return False, info

    if jump_px is not None and jump_px > float(max_center_jump_px):
        info["reason"] = f"center_jump_too_large: {jump_px:.1f}px"
        return False, info

    info["reason"] = "visual_guard_passed"
    return True, info

# TOF DISTANCE ALIGNMENT

def _tof_classify_distance(d_mm: float) -> str:
    if abs(float(d_mm) - TOF_TARGET_MM) <= TOF_TOL_MM:
        return "DISTANCE_OK"
    if float(d_mm) > TOF_TARGET_MM + TOF_TOL_MM:
        return "TOO_FAR"
    if float(d_mm) < TOF_TARGET_MM - TOF_TOL_MM:
        return "TOO_CLOSE"
    return "UNKNOWN"


def _tof_get_arm_pose_snapshot(arm) -> Dict[str, Any]:
    return {
        "base": arm.get_last_pulse(0),
        "shoulder": arm.get_last_pulse(1),
        "elbow": arm.get_last_pulse(2),
        "wrist_pitch": arm.get_last_pulse(3),
        "wrist_roll": arm.get_last_pulse(4),
    }


def _tof_restore_arm_pose(arm, pose: Optional[Dict[str, Any]], time_ms=1200) -> bool:
    if not pose:
        return False

    command = {}

    for joint_name, joint_idx in (
        ("base", 0),
        ("shoulder", 1),
        ("elbow", 2),
        ("wrist_pitch", 3),
        ("wrist_roll", 4),
    ):
        value = pose.get(joint_name)
        if value is not None:
            command[joint_idx] = int(value)

    if not command:
        return False

    try:
        print(f"[TOF][RESTORE] restoring best pose: {command}")
        arm.goto_us(command, time_ms=time_ms)
        time.sleep(TOF_SETTLE_S)
        return True
    except Exception as exc:
        print(f"[TOF][RESTORE-ERR] {exc}")
        return False


def _tof_public_guard_info(info: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if info is None:
        return None

    # Do not put raw image arrays into JSON/event output.
    return {
        k: v for k, v in info.items()
        if k not in ("frame",)
    }


def _tof_score_visual_candidate(
    distance_mm: Optional[float],
    selected: Optional[Dict[str, Any]],
    selection_status: Optional[Dict[str, Any]],
    target_mm: float,
) -> float:
    if selected is None or not selection_status or selection_status.get("status") != "SELECTED":
        return 0.0

    sc = selected.get("selected_center", {}) or {}
    fr = selected.get("framing", {}) or {}

    dx_mm = sc.get("dx_mm")
    dx_mm = abs(float(dx_mm)) if dx_mm is not None else 999.0

    source = sc.get("source")
    side_border = bool(selected.get("side_border", True))
    framing_ok = bool(fr.get("framing_ok", False))
    lock_gate_ok = bool(selected.get("lock_gate_ok", True))

    if side_border or not framing_ok or not lock_gate_ok:
        hard_penalty = 0.35
    else:
        hard_penalty = 0.0

    if distance_mm is None:
        distance_score = 0.50
    else:
        distance_error = abs(float(distance_mm) - float(target_mm))
        distance_score = max(0.0, 1.0 - distance_error / 220.0)

    center_score = max(0.0, 1.0 - dx_mm / 70.0)
    framing_score = 1.0 if framing_ok else 0.0
    lock_score = 1.0 if lock_gate_ok else 0.0

    if source == "plant_core_upper":
        source_score = 1.0
    elif source == "plant_core":
        source_score = 0.85
    elif source == "upper_core_due_to_bottom_border":
        source_score = 0.65
    else:
        source_score = 0.35

    score = (
        0.35 * distance_score
        + 0.25 * center_score
        + 0.25 * framing_score
        + 0.10 * source_score
        + 0.05 * lock_score
        - hard_penalty
    )

    return float(np.clip(score, 0.0, 1.0))


def _tof_guard_to_candidate(
    arm,
    guard_ok: bool,
    guard_info: Dict[str, Any],
    distance_mm: Optional[float],
    classification: Optional[str],
    iteration: int,
    movement_type: str,
) -> Dict[str, Any]:
    pose = _tof_get_arm_pose_snapshot(arm)

    quality_score = float(guard_info.get("quality_score", 0.0) or 0.0)
    if guard_ok:
        # Replace visual-only score with combined distance+vision score.
        pseudo_selected = {
            "selected_center": {
                "dx_mm": guard_info.get("dx_mm"),
                "source": guard_info.get("source"),
            },
            "framing": {"framing_ok": guard_info.get("framing_ok")},
            "side_border": guard_info.get("side_border"),
            "lock_gate_ok": guard_info.get("lock_gate_ok"),
        }
        quality_score = _tof_score_visual_candidate(
            distance_mm=distance_mm,
            selected=pseudo_selected,
            selection_status={"status": "SELECTED"},
            target_mm=TOF_TARGET_MM,
        )

    return {
        "iteration": int(iteration),
        "movement_type": movement_type,
        "tof_distance_mm": float(distance_mm) if distance_mm is not None else None,
        "distance_error_mm": (
            float(distance_mm - TOF_TARGET_MM)
            if distance_mm is not None else None
        ),
        "classification": classification,
        "vision_ok": bool(guard_ok),
        "vision_reason": guard_info.get("reason"),
        "selection_status": guard_info.get("selection_status"),
        "source": guard_info.get("source"),
        "dx_mm": guard_info.get("dx_mm"),
        "dy_proxy_mm": guard_info.get("dy_proxy_mm"),
        "side_border": guard_info.get("side_border"),
        "bottom_border": guard_info.get("bottom_border"),
        "framing_ok": guard_info.get("framing_ok"),
        "framing": guard_info.get("framing"),
        "lock_gate_ok": guard_info.get("lock_gate_ok"),
        "quality_score": float(quality_score),
        "arm_pulses": pose,
    }


def _tof_calculate_step_mm(d_mm: float, classification: str, iteration: int = 1) -> float:
    """
    Convert TOF distance classification into shoulder movement.

    Robot-specific calibration:
    - negative shoulder nudge moves the ToF/camera closer to the plant
    - positive shoulder nudge moves it farther away

    Strategy:
    - The first TOF step can be moderate.
    - After the first step, use smaller steps because visual framing is fragile.

    Therefore:
    - TOO_FAR   -> negative step
    - TOO_CLOSE -> positive step
    """
    error_mag = abs(float(d_mm) - float(TOF_TARGET_MM))
    step_mag = TOF_KP * error_mag

    if int(iteration) <= 1:
        max_step = TOF_MAX_STEP_MM
    else:
        max_step = TOF_MAX_STEP_AFTER_FIRST_MM

    step_mag = float(np.clip(step_mag, TOF_MIN_STEP_MM, max_step))

    if classification == "TOO_FAR":
        return float(TOF_SHOULDER_FORWARD_SIGN * step_mag)

    if classification == "TOO_CLOSE":
        return float(-TOF_SHOULDER_FORWARD_SIGN * step_mag)

    return 0.0


def _tof_apply_shoulder_move_with_elbow_comp(arm, step_mm: float, t_ms: int = 1200) -> Dict[str, Any]:
    """
    Apply a TOF shoulder move plus a very small elbow compensation.

    This is intentionally conservative. The shoulder move controls distance;
    the elbow compensation only helps preserve the camera/ToF plane during
    approach/retraction. It does not replace the post-move visual guard.
    """
    info = {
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

    shoulder_result = arm.nudge_shoulder_mm(step_mm, t_ms=t_ms, wait=True)
    info["shoulder_result"] = shoulder_result if isinstance(shoulder_result, dict) else None

    if not TOF_USE_ELBOW_COMPENSATION:
        return info

    try:
        elbow_before = arm.get_last_pulse(2)
        info["elbow_before_us"] = elbow_before

        if elbow_before is None:
            info["elbow_error"] = "elbow_last_pulse_missing"
            return info

        raw_delta = -float(step_mm) * float(TOF_ELBOW_COMP_US_PER_MM)
        delta_us = int(round(float(np.clip(raw_delta, -TOF_ELBOW_COMP_MAX_US, TOF_ELBOW_COMP_MAX_US))))

        if delta_us == 0:
            info["elbow_after_us"] = elbow_before
            return info

        requested_target = int(elbow_before + delta_us)
        target = int(np.clip(requested_target, TOF_ELBOW_MIN_US, TOF_ELBOW_MAX_US))

        info["elbow_delta_us"] = int(target - elbow_before)
        info["elbow_target_us"] = int(target)
        info["elbow_clamped"] = bool(target != requested_target)

        if target != elbow_before:
            print(
                f"[TOF][ELBOW-COMP] elbow {elbow_before} -> {target} us "
                f"(delta={target - elbow_before:+d} us, shoulder_step={step_mm:+.1f} mm)"
            )
            arm.goto_us({2: target}, time_ms=500)
            time.sleep(0.15)

        info["elbow_after_us"] = arm.get_last_pulse(2)

    except Exception as exc:
        info["elbow_error"] = str(exc)
        print(f"[TOF][ELBOW-COMP-WARN] {exc}")

    return info


def _tof_try_visual_recovery(
    arm,
    cap,
    plant_lock=None,
    reason="visual_guard_failed",
) -> Dict[str, Any]:
    """
    Try to recover framing using a small base-only correction.
    This does not use rail/carriage movement and does not change multi-view logic.
    """

    recovery = {
        "attempted": False,
        "success": False,
        "reason": reason,
        "before": None,
        "after": None,
        "base_step_mm": None,
        "pose_before": _tof_get_arm_pose_snapshot(arm),
        "pose_after": None,
    }

    if cap is None:
        recovery["reason"] = "no_camera_for_visual_recovery"
        return recovery

    guard_ok, guard_info = check_plant_visible_for_motion(
        cap=cap,
        previous_center=None,
        max_center_jump_px=TOF_GUARD_MAX_CENTER_JUMP_PX,
        label="TOF-RECOVERY-BEFORE",
        plant_lock=plant_lock,
    )
    recovery["before"] = _tof_public_guard_info(guard_info)

    dx_mm = guard_info.get("dx_mm") if guard_info else None
    if dx_mm is None:
        recovery["reason"] = "recovery_dx_missing"
        return recovery

    if abs(float(dx_mm)) < MIN_STEP_MM:
        recovery["reason"] = "recovery_dx_too_small"
        return recovery

    step_mm = float(np.clip(float(dx_mm), -TOF_RECOVERY_MAX_BASE_STEP_MM, TOF_RECOVERY_MAX_BASE_STEP_MM))

    try:
        recovery["attempted"] = True
        recovery["base_step_mm"] = step_mm

        tmp_state = {
            "base": arm.get_last_pulse(0) or PLANT_POSITIONS[0],
            "shoulder": arm.get_last_pulse(1) or PLANT_POSITIONS[1],
            "elbow": arm.get_last_pulse(2) or PLANT_POSITIONS[2],
            "wrist_pitch": arm.get_last_pulse(3) or PLANT_POSITIONS[3],
        }

        print(f"[TOF][RECOVERY] base correction from dx={dx_mm:+.1f} mm, step={step_mm:+.1f} mm")
        move_arm_base_mm(arm=arm, arm_state=tmp_state, dx_mm=-step_mm)
        time.sleep(TOF_SETTLE_S)

        after_ok, after_info = check_plant_visible_for_motion(
            cap=cap,
            previous_center=None,
            max_center_jump_px=TOF_GUARD_MAX_CENTER_JUMP_PX,
            label="TOF-RECOVERY-AFTER",
            plant_lock=plant_lock,
        )

        recovery["after"] = _tof_public_guard_info(after_info)
        recovery["pose_after"] = _tof_get_arm_pose_snapshot(arm)
        recovery["success"] = bool(after_ok)
        recovery["reason"] = after_info.get("reason")

    except Exception as exc:
        recovery["reason"] = f"visual_recovery_exception: {exc}"
        recovery["pose_after"] = _tof_get_arm_pose_snapshot(arm)

    return recovery


def align_distance_with_tof(arm, cap=None, plant_lock=None) -> Dict[str, Any]:
    """
    Joint TOF + visual safety alignment.

    It does not blindly chase the target distance. It searches for the best valid
    pose where:
    - distance is close to TOF_TARGET_MM
    - plant remains selected and framed
    - side borders are avoided
    - lock gate is respected
    - robot arm pulse state is logged for later analysis/training
    """

    result = {
        "attempted": bool(USE_TOF),
        "success": False,
        "aligned": False,  # compatibility with existing run_for_plant()
        "status": "NOT_ATTEMPTED" if not USE_TOF else "PENDING",
        "target_mm": float(TOF_TARGET_MM),
        "tolerance_mm": float(TOF_TOL_MM),
        "ok_min_mm": float(TOF_TARGET_MM - TOF_TOL_MM),
        "ok_max_mm": float(TOF_TARGET_MM + TOF_TOL_MM),
        "final_distance_mm": None,
        "capture_distance_mm": None,
        "iterations": 0,
        "movements": [],
        "candidate_history": [],
        "visual_guard_history": [],
        "best_candidate": None,
        "best_pose_restored": False,
        "visual_recovery_history": [],
        "total_move_mm": 0.0,
        "failure_code": None,
        "error": None,
        "reason": None,

        # Diagnostics retained from previous structure
        "backend_module": None,
        "backend_name": None,
        "data_ready_used": None,
        "last_ready_wait_s": None,
        "last_raw_samples_mm": [],
        "last_samples_valid": 0,
        "last_samples_invalid": 0,
        "last_median_mm": None,
        "rejected_range_reads": 0,
        "rejected_jump_reads": 0,

        # Visual safety guard
        "visual_guard_enabled": bool(TOF_REQUIRE_PLANT_VISIBLE),
        "visual_guard_failed": False,
        "visual_guard_last": None,
    }

    if not USE_TOF:
        print("[TOF] USE_TOF=False, distance alignment skipped.")
        result["reason"] = "USE_TOF_FALSE"
        return result

    if not hasattr(arm, "nudge_shoulder_mm"):
        print("[TOF][WARN] Arm.nudge_shoulder_mm() not available.")
        result["status"] = "ARM_TOF_MOVE_NOT_AVAILABLE"
        result["error"] = "Arm.nudge_shoulder_mm() not available"
        result["failure_code"] = ACQ_E03
        return result

    tof = ToFSensor(
        distance_mode="short",
        timing_budget_ms=50,
        intermeas_ms=60,
        samples=7,
        sample_delay_s=0.03,
        ready_timeout_s=1.5,
    )

    t0 = time.time()
    total_move_mm = 0.0
    last_move_mm = 0.0
    last_distance_before_move_mm = None
    last_move_classification = None
    best_candidate = None

    print(
        f"[TOF] Target={TOF_TARGET_MM:.1f} mm "
        f"Tol=±{TOF_TOL_MM:.1f} mm "
        f"OK range={TOF_TARGET_MM - TOF_TOL_MM:.1f}–{TOF_TARGET_MM + TOF_TOL_MM:.1f} mm"
    )

    try:
        for i in range(1, TOF_MAX_ITERS + 1):
            result["iterations"] = i

            if (time.time() - t0) > TOF_TIMEOUT_S:
                print("[TOF][STOP] timeout.")
                result["status"] = "TIMEOUT"
                result["reason"] = "timeout"
                result["failure_code"] = ACQ_E03
                break

            try:
                d, meta = tof.read_mm_median_with_meta()
            except Exception as exc:
                print(f"[TOF][READ-FAIL] iter={i:02d}: {exc}")
                result["status"] = "READ_FAILED"
                result["error"] = str(exc)
                result["reason"] = "tof_read_failed"
                result["failure_code"] = ACQ_E03
                break

            d = float(d)
            classification = _tof_classify_distance(d)

            result["backend_module"] = meta.get("backend_module")
            result["backend_name"] = meta.get("backend_name")
            result["data_ready_used"] = meta.get("data_ready_used")
            result["last_ready_wait_s"] = meta.get("ready_wait_s")
            result["last_raw_samples_mm"] = meta.get("raw_samples_mm", [])
            result["last_samples_valid"] = int(meta.get("samples_valid", 0))
            result["last_samples_invalid"] = int(meta.get("samples_invalid", 0))
            result["last_median_mm"] = float(meta.get("median_mm", d))
            result["final_distance_mm"] = d

            print(f"[TOF] {i:02d} median={d:.1f} mm -> {classification}")

            # If the previous TOF move made distance clearly worse, undo it.
            # This protects against wrong shoulder direction, background readings,
            # or perspective changes after a movement.

            distance_worsened = False
            if last_distance_before_move_mm is not None and abs(last_move_mm) > 0.0:
                if (
                    last_move_classification == "TOO_FAR"
                    and d > float(last_distance_before_move_mm) + TOF_DISTANCE_WORSE_MARGIN_MM
                ):
                    distance_worsened = True

                if (
                    last_move_classification == "TOO_CLOSE"
                    and d < float(last_distance_before_move_mm) - TOF_DISTANCE_WORSE_MARGIN_MM
                ):
                    distance_worsened = True

            if distance_worsened:
                print(
                    f"[TOF][WORSE] distance worsened after last move "
                    f"{last_move_mm:+.1f} mm: "
                    f"{float(last_distance_before_move_mm):.1f} -> {d:.1f} mm"
                )

                try:
                    undo_mm = -last_move_mm
                    print(f"[TOF][UNDO] worsened distance -> move {undo_mm:+.1f} mm")
                    _tof_apply_shoulder_move_with_elbow_comp(arm, undo_mm, t_ms=1200)
                    total_move_mm += undo_mm
                    result["total_move_mm"] = total_move_mm
                    result["movements"].append({
                        "iteration": int(i),
                        "movement_type": "UNDO_AFTER_DISTANCE_WORSENED",
                        "distance_mm": d,
                        "classification": "UNDO_AFTER_DISTANCE_WORSENED",
                        "step_mm": float(undo_mm),
                        "total_move_mm": float(total_move_mm),
                        "previous_distance_mm": float(last_distance_before_move_mm),
                        "current_distance_mm": float(d),
                        "last_move_classification": last_move_classification,
                        "arm_pulses_after": _tof_get_arm_pose_snapshot(arm),
                    })
                except Exception as exc:
                    print(f"[TOF][UNDO-ERR] {exc}")
                    result["error"] = f"undo_failed_after_distance_worsened: {exc}"

                result["status"] = "DISTANCE_WORSENED_RETURNED"
                result["reason"] = "distance_worsened_after_tof_move"
                result["failure_code"] = ACQ_E03
                result["capture_distance_mm"] = (
                    best_candidate.get("tof_distance_mm") if best_candidate else None
                )
                break

            # Read-level hard safety

            if d < TOF_MIN_SAFE_MM:
                print(
                    f"[TOF][SAFETY-STOP] {d:.1f} mm < "
                    f"TOF_MIN_SAFE_MM={TOF_MIN_SAFE_MM:.1f} mm"
                )

                result["status"] = "TOO_CLOSE_SAFETY_STOP"
                result["reason"] = "median_below_min_safe_mm"
                result["failure_code"] = ACQ_E03

                try:
                    recover_mm = float(-TOF_SHOULDER_FORWARD_SIGN * TOF_MAX_STEP_MM)
                    print(f"[TOF][RECOVER] too close -> move away {recover_mm:+.1f} mm")
                    _tof_apply_shoulder_move_with_elbow_comp(arm, recover_mm, t_ms=1200)
                    total_move_mm += recover_mm
                    result["total_move_mm"] = total_move_mm
                    result["movements"].append({
                        "iteration": int(i),
                        "movement_type": "TOO_CLOSE_SAFETY_RECOVERY",
                        "distance_mm": d,
                        "classification": classification,
                        "step_mm": float(recover_mm),
                        "total_move_mm": float(total_move_mm),
                        "arm_pulses_after": _tof_get_arm_pose_snapshot(arm),
                    })
                    result["status"] = "TOO_CLOSE_RECOVERED"
                except Exception as exc:
                    result["error"] = f"too_close_recovery_failed: {exc}"

                break

            if d > TOF_MAX_SAFE_MM:
                print(
                    f"[TOF][STOP] {d:.1f} mm > "
                    f"TOF_MAX_SAFE_MM={TOF_MAX_SAFE_MM:.1f} mm; possible background reading."
                )

                result["status"] = "TOF_READING_OUT_OF_RANGE_OR_BACKGROUND"
                result["reason"] = "median_above_max_safe_mm"
                result["failure_code"] = ACQ_E03

                # If the last TOF movement produced this unsafe/background reading,
                # undo only that last movement before leaving TOF alignment.
                if abs(last_move_mm) > 0.0:
                    try:
                        undo_mm = -last_move_mm
                        print(f"[TOF][UNDO] out-of-range reading -> move {undo_mm:+.1f} mm")
                        _tof_apply_shoulder_move_with_elbow_comp(arm, undo_mm, t_ms=1200)
                        total_move_mm += undo_mm
                        result["total_move_mm"] = total_move_mm
                        result["movements"].append({
                            "iteration": int(i),
                            "movement_type": "UNDO_AFTER_TOF_OUT_OF_RANGE",
                            "distance_mm": d,
                            "classification": "UNDO_AFTER_TOF_OUT_OF_RANGE",
                            "step_mm": float(undo_mm),
                            "total_move_mm": float(total_move_mm),
                            "reason": "tof_reading_above_max_safe_mm",
                            "arm_pulses_after": _tof_get_arm_pose_snapshot(arm),
                        })
                    except Exception as exc:
                        print(f"[TOF][UNDO-ERR] {exc}")
                        result["error"] = f"undo_failed_after_tof_out_of_range: {exc}"

                break

            # Evaluate current visual-distance candidate before movement.

            guard_ok = True
            guard_info = {
                "reason": "visual_guard_disabled",
                "quality_score": 0.5,
                "frame": None,
            }

            if TOF_REQUIRE_PLANT_VISIBLE and cap is not None:
                guard_ok, guard_info = check_plant_visible_for_motion(
                    cap=cap,
                    previous_center=None,
                    max_center_jump_px=TOF_GUARD_MAX_CENTER_JUMP_PX,
                    label=f"TOF-GUARD-CURRENT-{i:02d}",
                    plant_lock=plant_lock,
                )

                result["visual_guard_last"] = _tof_public_guard_info(guard_info)
                result["visual_guard_history"].append(_tof_public_guard_info(guard_info))

            candidate = _tof_guard_to_candidate(
                arm=arm,
                guard_ok=guard_ok,
                guard_info=guard_info,
                distance_mm=d,
                classification=classification,
                iteration=i,
                movement_type="CURRENT_POSITION",
            )

            result["candidate_history"].append(candidate)

            if guard_ok and candidate["quality_score"] >= TOF_GUARD_MIN_SCORE:
                if best_candidate is None or candidate["quality_score"] > best_candidate["quality_score"]:
                    best_candidate = candidate
                    result["best_candidate"] = candidate
                    print(
                        f"[TOF][BEST] iter={i} score={candidate['quality_score']:.3f} "
                        f"d={d:.1f}mm dx={candidate.get('dx_mm')}"
                    )

            if not guard_ok:
                print(f"[TOF][VISUAL] current visual guard failed: {guard_info.get('reason')}")

                recovery = _tof_try_visual_recovery(
                    arm=arm,
                    cap=cap,
                    plant_lock=plant_lock,
                    reason=guard_info.get("reason"),
                )
                result["visual_recovery_history"].append(recovery)

                if not recovery.get("success"):
                    result["visual_guard_failed"] = True
                    result["status"] = "VISUAL_RECOVERY_FAILED"
                    result["reason"] = recovery.get("reason")
                    result["failure_code"] = ACQ_E02
                    break

                print("[TOF][RECOVERY] visual recovery succeeded; continue with new pose.")
                continue

            # Correct distance OK condition.

            if classification == "DISTANCE_OK":
                print(f"[TOF] DISTANCE_OK_VISUAL_OK at {d:.1f} mm")
                result["success"] = True
                result["aligned"] = True
                result["status"] = "DISTANCE_OK_VISUAL_OK"
                result["reason"] = "target_distance_and_visual_guard_ok"
                result["failure_code"] = None
                result["capture_distance_mm"] = d
                result["total_move_mm"] = total_move_mm
                break

            step_mm = _tof_calculate_step_mm(d, classification, iteration=i)

            if abs(total_move_mm + step_mm) > TOF_TOTAL_LIMIT_MM:
                print("[TOF][STOP] total TOF movement limit reached.")
                result["status"] = "TOTAL_MOVE_LIMIT_REACHED"
                result["reason"] = "total_tof_movement_limit_reached"
                result["failure_code"] = ACQ_E03
                break

            if classification == "TOO_FAR":
                print(
                    f"[TOF] TOO_FAR -> move shoulder {step_mm:+.1f} mm "
                    f"(forward_sign={TOF_SHOULDER_FORWARD_SIGN:+.1f})"
                )
            elif classification == "TOO_CLOSE":
                print(
                    f"[TOF] TOO_CLOSE -> move shoulder {step_mm:+.1f} mm "
                    f"(forward_sign={TOF_SHOULDER_FORWARD_SIGN:+.1f})"
                )
            else:
                result["status"] = "UNKNOWN_DISTANCE_CLASSIFICATION"
                result["reason"] = classification
                result["failure_code"] = ACQ_E03
                break

            pose_before = _tof_get_arm_pose_snapshot(arm)

            try:
                move_result = _tof_apply_shoulder_move_with_elbow_comp(arm, step_mm, t_ms=1200)
                total_move_mm += step_mm
                last_move_mm = step_mm
                last_distance_before_move_mm = d
                last_move_classification = classification
                result["total_move_mm"] = total_move_mm

                movement_record = {
                    "iteration": int(i),
                    "movement_type": "TOF_MOVE",
                    "distance_mm": d,
                    "classification": classification,
                    "step_mm": float(step_mm),
                    "total_move_mm": float(total_move_mm),
                    "arm_pulses_before": pose_before,
                    "arm_pulses_after": _tof_get_arm_pose_snapshot(arm),
                    "move_result": move_result if isinstance(move_result, dict) else None,
                }
                result["movements"].append(movement_record)

                print(
                    f"[TOF] shoulder step={step_mm:+.1f} mm "
                    f"(total={total_move_mm:+.1f} mm)"
                )

            except RuntimeError as exc:
                print(f"[TOF][MOVE-ERR] {exc}")
                result["status"] = "MOVE_FAILED"
                result["error"] = str(exc)
                result["reason"] = "arm_nudge_shoulder_failed"
                result["failure_code"] = ACQ_E03
                break

            time.sleep(TOF_SETTLE_S)

            # Required post-move visual guard.

            if TOF_REQUIRE_PLANT_VISIBLE and cap is not None:
                post_ok, post_info = check_plant_visible_for_motion(
                    cap=cap,
                    previous_center=None,
                    max_center_jump_px=TOF_GUARD_MAX_CENTER_JUMP_PX,
                    label=f"TOF-GUARD-POST-{i:02d}",
                    plant_lock=plant_lock,
                )

                result["visual_guard_last"] = _tof_public_guard_info(post_info)
                result["visual_guard_history"].append(_tof_public_guard_info(post_info))

                post_candidate = _tof_guard_to_candidate(
                    arm=arm,
                    guard_ok=post_ok,
                    guard_info=post_info,
                    distance_mm=d,
                    classification=classification,
                    iteration=i,
                    movement_type="POST_MOVE_POSITION",
                )
                result["candidate_history"].append(post_candidate)

                current_best_score = best_candidate["quality_score"] if best_candidate else -1.0
                post_score = post_candidate["quality_score"]

                if post_ok and post_score >= TOF_GUARD_MIN_SCORE:
                    if best_candidate is None or post_score > best_candidate["quality_score"]:
                        best_candidate = post_candidate
                        result["best_candidate"] = post_candidate
                        print(
                            f"[TOF][BEST] post-move score={post_score:.3f} "
                            f"d={d:.1f}mm dx={post_candidate.get('dx_mm')}"
                        )

                    if current_best_score >= 0.0 and post_score < (current_best_score - TOF_WORSE_SCORE_DROP):
                        print(
                            f"[TOF][WORSE] visual score dropped "
                            f"{current_best_score:.3f} -> {post_score:.3f}; returning to best pose."
                        )

                        if best_candidate and _tof_restore_arm_pose(arm, best_candidate.get("arm_pulses")):
                            result["best_pose_restored"] = True
                            result["status"] = "VISUAL_WORSENED_RETURNED_TO_BEST"
                            result["reason"] = "post_move_visual_score_worse_than_best"
                            result["capture_distance_mm"] = best_candidate.get("tof_distance_mm")
                        else:
                            result["status"] = "VISUAL_WORSENED_BEST_RESTORE_FAILED"
                            result["reason"] = "best_pose_restore_failed"
                            result["failure_code"] = ACQ_E03
                        break

                else:
                    print(f"[TOF][STOP] post-move visual guard failed: {post_info.get('reason')}")

                    result["visual_guard_failed"] = True

                    # After a TOF shoulder move, losing the safe selected component means
                    # the distance move disturbed the imaging plane. Do not attempt base
                    # recovery first. Return to the best known safe visual-distance pose.
                    if best_candidate and _tof_restore_arm_pose(arm, best_candidate.get("arm_pulses")):
                        result["best_pose_restored"] = True
                        result["status"] = "DEGRADED_BEST_VISUAL_POSITION"
                        result["reason"] = "post_move_visual_guard_failed_returned_to_best"
                        result["capture_distance_mm"] = best_candidate.get("tof_distance_mm")
                        result["failure_code"] = None
                    else:
                        # Last-resort undo of only the last TOF step.
                        try:
                            undo_mm = -step_mm
                            print(f"[TOF][UNDO] move {undo_mm:+.1f} mm")
                            _tof_apply_shoulder_move_with_elbow_comp(arm, undo_mm, t_ms=1200)
                            total_move_mm += undo_mm
                            result["total_move_mm"] = total_move_mm
                            result["movements"].append({
                                "iteration": int(i),
                                "movement_type": "UNDO_AFTER_VISUAL_FAIL",
                                "distance_mm": d,
                                "classification": "UNDO_AFTER_VISUAL_FAIL",
                                "step_mm": float(undo_mm),
                                "total_move_mm": float(total_move_mm),
                                "arm_pulses_after": _tof_get_arm_pose_snapshot(arm),
                            })
                        except Exception as exc:
                            result["error"] = f"undo_failed_after_visual_guard: {exc}"

                        result["status"] = "VISUAL_GUARD_FAILED_AFTER_MOVE"
                        result["reason"] = post_info.get("reason")
                        result["failure_code"] = ACQ_E02

                    break

        else:
            result["status"] = "MAX_ITERS_REACHED"
            result["reason"] = "distance_not_aligned_within_max_iters"

            if best_candidate:
                if _tof_restore_arm_pose(arm, best_candidate.get("arm_pulses")):
                    result["best_pose_restored"] = True
                    result["status"] = "MAX_ITERS_BEST_POSITION_USED"
                    result["capture_distance_mm"] = best_candidate.get("tof_distance_mm")
                    result["failure_code"] = None
                else:
                    result["failure_code"] = ACQ_E03
            else:
                result["failure_code"] = ACQ_E03

    finally:
        try:
            tof.close()
        except Exception:
            pass

        # If we are using a degraded but visually valid best pose, this is not a crash.
        # It remains aligned=False so greenhouse_main can mark the event DEGRADED,
        # but capture can still proceed from the safest known pose.
        if result.get("status") in (
            "DEGRADED_BEST_VISUAL_POSITION",
            "VISUAL_WORSENED_RETURNED_TO_BEST",
            "MAX_ITERS_BEST_POSITION_USED",
        ):
            result["success"] = False
            result["aligned"] = False
            if result.get("failure_code") is None:
                result["failure_code"] = ACQ_E03

        print(
            f"[TOF] done. status={result.get('status')} "
            f"aligned={result.get('aligned')} "
            f"final={result.get('final_distance_mm')} "
            f"capture_distance={result.get('capture_distance_mm')} "
            f"total_move={result.get('total_move_mm'):+.1f} mm"
        )

    return result


def enforce_safe_distance(cap, arm, min_r_ins_px=70.0, backoff_mm=10.0, max_total_backoff_mm=40.0):
    ok, frame = cap.read()

    if not ok:
        print("[SAFE] frame read failed, skipped.")
        return

    center, r_ins, _, _ = _find_plant_center_internal(frame, debug=False)

    if center is None:
        print("[SAFE] center not found, skipped.")
        return

    print(f"[SAFE] r_ins={r_ins:.1f} px (limit={min_r_ins_px:.1f} px)")

    if r_ins <= min_r_ins_px:
        return

    excess = r_ins - min_r_ins_px
    step_mm = max(backoff_mm, min(backoff_mm + excess * 0.1, max_total_backoff_mm))

    try:
        safe_step_mm = float(-TOF_SHOULDER_FORWARD_SIGN * step_mm)
        print(f"[SAFE] too close to plant, moving back by ~{safe_step_mm:.1f} mm")
        arm.nudge_shoulder_mm(safe_step_mm, t_ms=1200, wait=True)
    except RuntimeError as exc:
        print("[SAFE][ERR]", exc)

# VISUAL ALIGNMENT

def align_to_center(
    cap,
    arm,
    stepper,
    arm_state,
    max_iters=10,
    debug=True,
    max_step_x_mm=None,
    max_step_y_mm=None,
    ray_state=None,
    ray_limit_mm=None,
) -> Dict[str, Any]:
    result = {
        "attempted": True,
        "aligned": False,
        "iterations": 0,
        "final_dx_mm": None,
        "final_dy_mm": None,
        "fallback_used": False,
        "failure_code": None,
        "lost_during_alignment": False,
        "center_jump_px": None,
        "lost_frames": 0,
    }

    ok, frame = cap.read()

    if not ok:
        print("[ERR] align_to_center: first frame could not be read.")
        result["failure_code"] = ACQ_E02
        return result

    h, w = frame.shape[:2]
    target_cx = w // 2
    target_cy = h // 2

    print(f"[ALIGN] Target center: ({target_cx}, {target_cy})")

    vis_last = frame.copy()
    max_step_x = MAX_STEP_MM_X if max_step_x_mm is None else max_step_x_mm
    max_step_y = MAX_STEP_MM_Y if max_step_y_mm is None else max_step_y_mm

    lost_frames = 0
    previous_center = None

    jump_skip_count = 0
    MAX_JUMP_SKIPS = 3

    for i in range(1, max_iters + 1):
        result["iterations"] = i

        ok, frame = cap.read()

        if not ok:
            lost_frames += 1
            result["lost_frames"] = lost_frames
            print(f"[ALIGN] frame read failed (iter={i}) lost_frames={lost_frames}")

            if lost_frames >= ALIGN_MAX_LOST_FRAMES:
                print("[ALIGN][STOP] camera frames lost during visual alignment.")
                result["failure_code"] = ACQ_E02
                result["lost_during_alignment"] = True
                break

            continue

        center, r_ins, vf, vis = _find_plant_center_internal(
            frame,
            debug=debug,
            preferred_center=previous_center,
            max_track_jump_px=ALIGN_MAX_CENTER_JUMP_PX,
        )

        vis_last = vis.copy()

        cv2.drawMarker(
            vis_last,
            (target_cx, target_cy),
            (0, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=16,
            thickness=2,
        )

        if center is None:
            lost_frames += 1
            result["lost_frames"] = lost_frames

            print(f"[{i}] center=None (vf={vf*100:.1f}%) lost_frames={lost_frames}")

            if lost_frames >= ALIGN_MAX_LOST_FRAMES:
                print("[ALIGN][STOP] plant lost during visual alignment.")
                result["failure_code"] = ACQ_E02
                result["lost_during_alignment"] = True
                break

            if not HEADLESS:
                cv2.imshow("Align Debug", vis_last)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            continue

        lost_frames = 0
        result["lost_frames"] = lost_frames

        jump_px = 0.0

        if previous_center is not None:
            jump_px = float(
                np.hypot(
                    float(center[0] - previous_center[0]),
                    float(center[1] - previous_center[1]),
                )
            )

            if jump_px > ALIGN_MAX_CENTER_JUMP_PX:
                jump_skip_count += 1
                result["jump_skip_count"] = jump_skip_count
                result["center_jump_px"] = jump_px

                print(
                    f"[ALIGN][WARN] center jump too large, keeping previous target: "
                    f"{jump_px:.1f}px skip={jump_skip_count}/{MAX_JUMP_SKIPS}"
                )

                if jump_skip_count >= MAX_JUMP_SKIPS:
                    print("[ALIGN][STOP] repeated center jumps, possible second plant or wrong target.")
                    result["failure_code"] = ACQ_E02
                    result["lost_during_alignment"] = True
                    break

                time.sleep(SETTLE_S)

                if not HEADLESS:
                    cv2.imshow("Align Debug", vis_last)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                continue

        jump_skip_count = 0
        result["jump_skip_count"] = jump_skip_count
        result["center_jump_px"] = jump_px
        previous_center = center

        cx, cy = center
        dx_px = cx - target_cx
        dy_px = cy - target_cy

        dx_mm = dx_px * PIXEL_TO_MM_X
        dy_mm = dy_px * PIXEL_TO_MM_Y

        result["final_dx_mm"] = dx_mm
        result["final_dy_mm"] = dy_mm

        print(
            f"[{i}] center=({cx},{cy}) "
            f"dx={dx_mm:+.1f}mm dy={dy_mm:+.1f}mm r_ins={r_ins:.1f}"
        )

        if abs(dx_mm) <= TOL_MM_X and abs(dy_mm) <= TOL_MM_Y:
            print(f"[ALIGN] aligned within tolerance (iter={i})")
            result["aligned"] = True
            break

        do_x = False
        do_y = False

        if abs(dx_mm) > TOL_MM_X:
            do_x = True
        elif abs(dy_mm) > TOL_MM_Y:
            do_y = True

        if do_x:
            dx_step = float(np.clip(dx_mm, -max_step_x, max_step_x))

            if abs(dx_step) >= MIN_STEP_MM:
                fallback_used = move_arm_base_mm(
                    arm,
                    arm_state,
                    dx_step,
                    stepper=stepper,
                    ray_state=ray_state,
                    ray_limit_mm=ray_limit_mm,
                )

                if fallback_used:
                    result["fallback_used"] = True

        if do_y and (max_step_y_mm not in (None, 0.0)):
            dy_step = float(np.clip(dy_mm, -max_step_y, max_step_y))

            if abs(dy_step) >= MIN_STEP_MM:
                moved_y = move_arm_forward_mm(arm, arm_state, dy_step)

                if not moved_y:
                    print("[ALIGN-Y][STOP] Y movement blocked or unsafe; stopping alignment.")
                    result["failure_code"] = ACQ_E02
                    result["lost_during_alignment"] = True
                    break

        time.sleep(SETTLE_S)

        if not HEADLESS:
            cv2.imshow("Align Debug", vis_last)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if not result["aligned"] and not result["lost_during_alignment"]:
        ok, frame_final = cap.read()

        if ok:
            center2, _, _, _ = _find_plant_center_internal(frame_final, debug=False)

            if center2 is not None:
                cx2, cy2 = center2
                dx2_px = cx2 - target_cx
                dy2_px = cy2 - target_cy

                dx2_mm = dx2_px * PIXEL_TO_MM_X
                dy2_mm = dy2_px * PIXEL_TO_MM_Y

                result["final_dx_mm"] = dx2_mm
                result["final_dy_mm"] = dy2_mm

                if abs(dx2_mm) <= 2.0 * TOL_MM_X and abs(dy2_mm) <= 2.5 * TOL_MM_Y:
                    print("[ALIGN] final position close enough, treating as aligned.")
                    result["aligned"] = True

    if not result["aligned"]:
        if result["failure_code"] is None:
            result["failure_code"] = ACQ_E02

        print("[ALIGN][WARN] align_to_center failed.")
    else:
        print("[ALIGN] align_to_center completed successfully.")

    return result


def recenter_ray_after_alignment(cap, arm, stepper, arm_state, ray_state_main) -> bool:
    off = float(ray_state_main.get("offset_mm", 0.0))

    if abs(off) < 1.0:
        print(f"[RAY-RECENTER] offset={off:+.1f} mm, skipped.")
        return False

    print(f"[RAY-RECENTER] moving {-off:+.1f} mm back to zero")
    move_ray_mm(stepper, -off, pps=ALIGN_PPS)
    ray_state_main["offset_mm"] = 0.0
    time.sleep(SETTLE_S)

    recheck = align_to_center(
        cap=cap,
        arm=arm,
        stepper=stepper,
        arm_state=arm_state,
        max_iters=4,
        debug=False,
        max_step_x_mm=MAX_STEP_MM_X,
        max_step_y_mm=MAX_STEP_MM_Y,
        ray_state=None,
        ray_limit_mm=None,
    )

    return recheck["aligned"]


def _capture_camera_mode_snapshot(cap) -> Dict[str, Any]:
    """Return the camera mode currently used for visual analysis."""
    return {
        "width": int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)),
    }


def _apply_capture_camera_mode(
    cap,
    *,
    width: int,
    height: int,
    fps: Optional[float] = None,
    fourcc: Optional[int] = None,
    use_mjpg: bool = False,
) -> Dict[str, Any]:
    if use_mjpg:
        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"),
        )
    elif fourcc is not None and int(fourcc) > 0:
        cap.set(cv2.CAP_PROP_FOURCC, int(fourcc))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))

    if fps is not None and float(fps) > 0:
        cap.set(cv2.CAP_PROP_FPS, float(fps))

    return _capture_camera_mode_snapshot(cap)


def _capture_final_highres_and_restore(
    cap,
    out_path: Path,
    analysis_mode: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Capture one final image at high resolution and restore the original analysis
    mode before any visual algorithm continues.
    """
    result = {
        "success": False,
        "path": None,
        "requested": {
            "width": int(FINAL_CAPTURE_WIDTH),
            "height": int(FINAL_CAPTURE_HEIGHT),
            "fps": float(FINAL_CAPTURE_FPS),
            "mjpg": bool(FINAL_CAPTURE_USE_MJPG),
        },
        "accepted_highres_mode": None,
        "restored_analysis_mode": None,
        "error": None,
    }

    try:
        accepted = _apply_capture_camera_mode(
            cap,
            width=FINAL_CAPTURE_WIDTH,
            height=FINAL_CAPTURE_HEIGHT,
            fps=FINAL_CAPTURE_FPS,
            use_mjpg=FINAL_CAPTURE_USE_MJPG,
        )
        result["accepted_highres_mode"] = accepted

        for _ in range(int(FINAL_CAPTURE_FLUSH_FRAMES)):
            cap.grab()
            time.sleep(FINAL_CAPTURE_FLUSH_DELAY_S)

        ok, highres_frame = cap.read()
        if not ok or highres_frame is None:
            raise RuntimeError("high_resolution_frame_read_failed")

        write_ok = bool(
            cv2.imwrite(
                str(out_path),
                highres_frame,
                [
                    int(cv2.IMWRITE_JPEG_QUALITY),
                    int(FINAL_CAPTURE_JPEG_QUALITY),
                ],
            )
        )
        if not write_ok:
            raise RuntimeError("high_resolution_file_write_failed")

        result["success"] = True
        result["path"] = str(out_path)

    except Exception as exc:
        result["error"] = str(exc)

    finally:
        try:
            restored = _apply_capture_camera_mode(
                cap,
                width=int(analysis_mode["width"]),
                height=int(analysis_mode["height"]),
                fps=float(analysis_mode.get("fps") or 0.0),
                fourcc=int(analysis_mode.get("fourcc") or 0),
                use_mjpg=False,
            )
            result["restored_analysis_mode"] = restored

            for _ in range(12):
                cap.grab()
                time.sleep(0.02)

        except Exception as restore_exc:
            restore_text = f"analysis_mode_restore_failed: {restore_exc}"
            result["error"] = (
                f"{result['error']}; {restore_text}"
                if result.get("error")
                else restore_text
            )

    return _exact_json_safe(result)

# MULTI-VIEW CAPTURE

def capture_multiview(
    cap,
    arm,
    stepper,
    arm_state,
    plant_dir,
    file_prefix,
    section_id,
    debug=False,
) -> Dict[str, Any]:
    """
    Multi-view acquisition.

    This version keeps the existing center capture flow unchanged and delegates
    right/left side-view acquisition to side_view_controller.capture_adaptive_side_views().

    Nothing else in the pipeline is changed.
    """

    result = {
        "images": {"center": None, "right": None, "left": None},
        "masks": {"center": None, "right": None, "left": None, "roi_debug": None},
        "preview_images": {"center": None, "right": None, "left": None},
        "multiview_summary": {
            "center_captured": False,
            "right_captured": False,
            "left_captured": False,
            "center_reason": None,
            "right_reason": None,
            "left_reason": None,
            "right_saved_count": 0,
            "left_saved_count": 0,
            "right_sequence_paths": [],
            "left_sequence_paths": [],
            "right_adaptive_result": None,
            "left_adaptive_result": None,
            "valid_view_count": 0,
            "status_code": None,
            "center_capture_position": None,
        },
    }

    center_arm_state = dict(arm_state)
    side_tof = None
    analysis_camera_mode = _capture_camera_mode_snapshot(cap)

    result["multiview_summary"]["analysis_camera_mode"] = _exact_json_safe(
        analysis_camera_mode
    )
    result["multiview_summary"]["final_capture_mode_requested"] = {
        "enabled": bool(FINAL_CAPTURE_HIGHRES_ENABLED),
        "width": int(FINAL_CAPTURE_WIDTH),
        "height": int(FINAL_CAPTURE_HEIGHT),
        "fps": float(FINAL_CAPTURE_FPS),
        "mjpg": bool(FINAL_CAPTURE_USE_MJPG),
    }
    plant_pose_time_ms = (
        SECTION2_PLANT_POSE_TIME_MS
        if int(section_id) == 2
        else DEFAULT_PLANT_POSE_TIME_MS
    )

    def flush_camera(local_cap, n=12, delay=0.02):
        for _ in range(n):
            try:
                local_cap.grab()
            except Exception:
                break
            time.sleep(delay)

    def goto_center_pose(time_ms=700):
        arm.goto_us(
            {
                0: center_arm_state["base"],
                1: center_arm_state["shoulder"],
                2: center_arm_state["elbow"],
                3: center_arm_state["wrist_pitch"],
                4: WRIST_CENTER_US,
            },
            time_ms=time_ms,
        )

    def goto_plant_pose(time_ms=None):
        if time_ms is None:
            time_ms = plant_pose_time_ms
        pos = dict(PLANT_POSITIONS)
        pos[0] = center_arm_state["base"]
        arm.goto_us(pos, time_ms=int(time_ms))

    def after_capture_to_plant():
        time.sleep(0.5)
        goto_plant_pose()
        time.sleep(0.3)

    def capture_with_retry(label_key: str, out_path: Path, retry_once=True) -> bool:
        preview_path = out_path.with_name(
            f"{out_path.stem}_preview{out_path.suffix}"
        )

        def _try_capture():
            # Read and save the frame used by the existing analysis/Quality Gate.
            flush_camera(cap, n=12, delay=0.02)
            ok, preview_frame = cap.read()

            if not ok or preview_frame is None:
                return False, "camera_read_failed", None

            preview_ok = bool(
                cv2.imwrite(
                    str(preview_path),
                    preview_frame,
                    [
                        int(cv2.IMWRITE_JPEG_QUALITY),
                        int(FINAL_PREVIEW_JPEG_QUALITY),
                    ],
                )
            )
            if not preview_ok:
                return False, "preview_file_write_failed", None

            if FINAL_CAPTURE_HIGHRES_ENABLED:
                final_result = _capture_final_highres_and_restore(
                    cap=cap,
                    out_path=out_path,
                    analysis_mode=analysis_camera_mode,
                )
                if not final_result.get("success"):
                    try:
                        preview_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    return (
                        False,
                        "highres_capture_failed: "
                        f"{final_result.get('error')}",
                        final_result,
                    )
            else:
                write_ok = bool(
                    cv2.imwrite(
                        str(out_path),
                        preview_frame,
                        [
                            int(cv2.IMWRITE_JPEG_QUALITY),
                            int(FINAL_CAPTURE_JPEG_QUALITY),
                        ],
                    )
                )
                final_result = {
                    "success": write_ok,
                    "disabled": True,
                    "path": str(out_path) if write_ok else None,
                }
                if not write_ok:
                    try:
                        preview_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    return False, "file_write_failed", final_result

            result["images"][label_key] = str(out_path)
            result["preview_images"][label_key] = str(preview_path)
            result["multiview_summary"][
                f"{label_key}_highres_capture"
            ] = final_result

            return True, None, final_result

        ok1, reason1, _ = _try_capture()

        if ok1:
            result["multiview_summary"][
                f"{label_key}_reason"
            ] = "highres_capture_ok"
            return True

        if not retry_once:
            result["multiview_summary"][f"{label_key}_reason"] = reason1
            return False

        print(
            f"[CAP][WARN] {label_key} capture failed -> retry ({reason1})"
        )

        try:
            goto_plant_pose()
            time.sleep(0.6)
        except Exception as exc:
            print(
                f"[CAP][WARN] goto_plant_pose failed during retry: {exc}"
            )

        ok2, reason2, _ = _try_capture()

        if ok2:
            result["multiview_summary"][
                f"{label_key}_reason"
            ] = "highres_capture_retry_ok"
            return True

        result["multiview_summary"][f"{label_key}_reason"] = reason2
        print(
            f"[CAP][ERR] {label_key} capture failed twice ({reason2})"
        )
        return False

    def side_tof_reader() -> Optional[float]:
        """
        Shared ToF reader for adaptive side-view module.
        It is opened lazily once and closed before capture_multiview() returns.
        """
        nonlocal side_tof

        if not USE_TOF:
            return None

        try:
            if side_tof is None:
                side_tof = ToFSensor(
                    distance_mode="short",
                    timing_budget_ms=50,
                    intermeas_ms=60,
                    samples=5,
                    sample_delay_s=0.03,
                    ready_timeout_s=1.0,
                )

            d, meta = side_tof.read_mm_median_with_meta()
            return float(d)

        except Exception as exc:
            print(f"[SIDE-TOF][WARN] adaptive side ToF read failed: {exc}")
            return None

    view2_sec2 = {0: 2400, 1: 1400, 2: 1400, 3: 2300, 4: 1700}
    view3_sec2 = {0: 2500, 1: 1400, 2: 1400, 3: 2300, 4: 650}

    view2_joints = view2_sec2 if section_id == 2 else VIEW2_JOINTS
    view3_joints = view3_sec2 if section_id == 2 else VIEW3_JOINTS

    # Existing section reversal rule is preserved.
    section_sign = -1.0 if section_id == 2 else 1.0

    try:
        # ---------------- CENTER VIEW ----------------
        goto_center_pose()
        time.sleep(1.0)

        img_center = plant_dir / f"{file_prefix}_center.jpg"
        ok_center = capture_with_retry("center", img_center, retry_once=True)
        result["multiview_summary"]["center_captured"] = ok_center
        result["multiview_summary"]["center_capture_position"] = make_position_snapshot(
            stepper=stepper,
            arm=arm,
            stage="CENTER_IMAGE_CAPTURED" if ok_center else "CENTER_IMAGE_CAPTURE_ATTEMPT_FAILED",
            image_path=result["images"].get("center"),
        )
        after_capture_to_plant()

        # ---------------- ADAPTIVE RIGHT SIDE ----------------
        goto_center_pose()
        time.sleep(0.4)

        right_result = capture_adaptive_side_views(
            side_name="right",
            cap=cap,
            arm=arm,
            stepper=stepper,
            plant_positions=PLANT_POSITIONS,
            fixed_side_pose=view2_joints,
            centre_base_us=center_arm_state["base"],
            plant_dir=plant_dir,
            file_prefix=file_prefix,
            green_mask_func=green_mask_strict,
            align_pps=ALIGN_PPS,
            side_sign=section_sign * -1.0,
            tof_reader=side_tof_reader if USE_TOF else None,
            debug_save_rejected=True,
            plant_return_time_ms=plant_pose_time_ms,
        )

        ok_right = right_result.get("status") == "OK"
        result["multiview_summary"]["right_captured"] = ok_right
        result["multiview_summary"]["right_reason"] = right_result.get("reason")
        result["multiview_summary"]["right_adaptive_result"] = right_result
        result["multiview_summary"]["right_sequence_paths"] = right_result.get("saved_paths", [])
        result["multiview_summary"]["right_saved_count"] = len(right_result.get("saved_paths", []))

        if right_result.get("best_path"):
            result["images"]["right"] = right_result["best_path"]
        if right_result.get("best_preview_path"):
            result["preview_images"]["right"] = right_result[
                "best_preview_path"
            ]

        after_capture_to_plant()
        goto_center_pose()
        time.sleep(0.4)

        # ---------------- ADAPTIVE LEFT SIDE ----------------
        goto_center_pose()
        time.sleep(0.4)

        left_result = capture_adaptive_side_views(
            side_name="left",
            cap=cap,
            arm=arm,
            stepper=stepper,
            plant_positions=PLANT_POSITIONS,
            fixed_side_pose=view3_joints,
            centre_base_us=center_arm_state["base"],
            plant_dir=plant_dir,
            file_prefix=file_prefix,
            green_mask_func=green_mask_strict,
            align_pps=ALIGN_PPS,
            side_sign=section_sign * +1.0,
            tof_reader=side_tof_reader if USE_TOF else None,
            debug_save_rejected=True,
            plant_return_time_ms=plant_pose_time_ms,
        )

        ok_left = left_result.get("status") == "OK"
        result["multiview_summary"]["left_captured"] = ok_left
        result["multiview_summary"]["left_reason"] = left_result.get("reason")
        result["multiview_summary"]["left_adaptive_result"] = left_result
        result["multiview_summary"]["left_sequence_paths"] = left_result.get("saved_paths", [])
        result["multiview_summary"]["left_saved_count"] = len(left_result.get("saved_paths", []))

        if left_result.get("best_path"):
            result["images"]["left"] = left_result["best_path"]
        if left_result.get("best_preview_path"):
            result["preview_images"]["left"] = left_result[
                "best_preview_path"
            ]

        after_capture_to_plant()
        goto_center_pose()

    finally:
        if side_tof is not None:
            try:
                side_tof.close()
            except Exception:
                pass

    post_clear_mm = 0.0
    print("[CLEAR] skipped inside capture_multiview; main loop will handle clearance.")

    center_ok = bool(result["multiview_summary"]["center_captured"])
    right_ok = bool(result["multiview_summary"]["right_captured"])
    left_ok = bool(result["multiview_summary"]["left_captured"])

    valid_view_count = sum([1 if center_ok else 0, 1 if right_ok else 0, 1 if left_ok else 0])
    result["multiview_summary"]["valid_view_count"] = valid_view_count

    if center_ok and right_ok and left_ok:
        result["multiview_summary"]["status_code"] = MV_S01
    elif center_ok and (right_ok or left_ok):
        result["multiview_summary"]["status_code"] = MV_S02
    elif center_ok:
        result["multiview_summary"]["status_code"] = MV_S03
    else:
        result["multiview_summary"]["status_code"] = None

    return result

# TEST EXTENSION: EXACT ADAPTIVE POST-HIT LOCK + MANUAL CURRENT CAPTURE


# TEST CONFIG

EXACT_DEFAULT_TARGET_X = 0.50
EXACT_DEFAULT_TARGET_Y = 0.52

EXACT_HYBRID_BBOX_WEIGHT = 0.60
EXACT_HYBRID_CENTROID_WEIGHT = 0.40

EXACT_TOL_MM_X = 15.0
EXACT_DEFAULT_MAX_STEP_X_MM = 12.0

EXACT_BORDER_MARGIN_PX = 8

EXACT_ROI_LEFT_MARGIN_MIN_PX = 20
EXACT_ROI_RIGHT_MARGIN_MIN_PX = 20
EXACT_ROI_TOP_MARGIN_MIN_PX = 20
EXACT_ROI_BOTTOM_MARGIN_MIN_PX = 25

EXACT_DEFAULT_LOCK_MAX_DIST_PX = 90.0
EXACT_DEFAULT_AMBIGUOUS_DELTA = 0.12

EXACT_LOCK_EMA_ALPHA = 0.35

EXACT_POST_MOVE_FLUSH_FRAMES = 15

# Adaptive post-hit search
# v6: smaller movement increments and longer settling to reduce motion blur.
EXACT_POST_HIT_STEP_MM = 10.0
EXACT_POST_HIT_MAX_FORWARD_MM = 80.0
EXACT_POST_HIT_BACKTRACK_MM = 10.0
EXACT_POST_HIT_MAX_BACKWARD_MM = 80.0
EXACT_POST_HIT_SETTLE_S = 0.80

# False-positive / shadow / soil filtering
EXACT_MIN_COMPONENT_AREA_STRONG = 3500.0
EXACT_MIN_COMPONENT_BBOX_H = 70
EXACT_MIN_COMPONENT_BBOX_W = 70
EXACT_MIN_COMPONENT_GREEN_DOMINANCE = 1.08
EXACT_MIN_COMPONENT_MEAN_SAT = 35.0
EXACT_MIN_COMPONENT_EXG = 8.0
EXACT_BOTTOM_BORDER_SMALL_AREA_REJECT = 9000.0

# Mask leakage control
EXACT_MASK_OPEN_KERNEL = 5
EXACT_MASK_CLOSE_KERNEL = 3
EXACT_UPPER_CORE_KEEP_FRAC = 0.78
EXACT_UPPER_CORE_MIN_AREA_FRAC = 0.35

# Plant-only core extraction.
# This is stricter than the main green mask and is used for the decision bbox/center,
# not for detecting whether vegetation exists. It suppresses soil/shadow leakage that
# is connected to the plant in the broad mask.
EXACT_PLANT_CORE_GREEN_DOMINANCE = 1.25
EXACT_PLANT_CORE_MIN_SAT = 55.0
EXACT_PLANT_CORE_MIN_EXG = 18.0
EXACT_PLANT_CORE_OPEN_KERNEL = 3
EXACT_PLANT_CORE_CLOSE_KERNEL = 7
EXACT_PLANT_CORE_MIN_AREA = 1800.0
EXACT_PLANT_CORE_MIN_AREA_FRAC = 0.06

# v6: decision bbox/center should come from the upper leaf core when available.
# This prevents lower soil/shadow leakage from controlling framing.
EXACT_UPPER_LEAF_CORE_KEEP_FRAC = 0.65
EXACT_UPPER_LEAF_CORE_MIN_AREA = 1600.0
EXACT_UPPER_LEAF_CORE_MIN_AREA_FRAC = 0.25

# v6: adaptive shadow rejection inside the selected component.
EXACT_SHADOW_V_MIN_ABS = 42.0
EXACT_SHADOW_V_MEDIAN_FACTOR = 0.55
EXACT_SHADOW_GREEN_MARGIN = 8.0

# Adaptive post-HIT/targeting ROI.
# This is intentionally narrower than the scan/HIT ROI.
EXACT_ADAPTIVE_ROI_Y0_FRAC = 0.10
EXACT_ADAPTIVE_ROI_Y1_FRAC = 0.90

# Lock continuity:
# A small upper-leaf core can change between frames even when the carriage is
# correctly following the same plant. The full connected vegetation component
# is therefore used as a secondary tracking reference.
EXACT_CORE_JUMP_FALLBACK_PX = 90.0
EXACT_TRACKING_CENTER_MAX_DIST_PX = 150.0
EXACT_TRACKING_BBOX_MIN_IOU = 0.08

# BASIC HELPERS

def _exact_utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _exact_ts_tag_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _exact_ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _exact_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _exact_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_exact_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_exact_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _exact_save_json(path: Path, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_exact_json_safe(data), f, indent=2)


def _exact_find_contours(mask):
    contours_ret = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_ret) == 2:
        cnts, _ = contours_ret
    else:
        _, cnts, _ = contours_ret
    return cnts


def _exact_touches_roi_border(x, y, bw, bh, roi_w, roi_h, margin_px=EXACT_BORDER_MARGIN_PX):
    left = x <= margin_px
    top = y <= margin_px
    right = (x + bw) >= (roi_w - margin_px)
    bottom = (y + bh) >= (roi_h - margin_px)

    return {
        "touches": bool(left or right or top or bottom),
        "left": bool(left),
        "right": bool(right),
        "top": bool(top),
        "bottom": bool(bottom),
    }


def _exact_draw_cross(img, center, color, label, marker_size=22):
    if center is None:
        return

    x, y = int(round(center[0])), int(round(center[1]))

    cv2.drawMarker(
        img,
        (x, y),
        color,
        markerType=cv2.MARKER_CROSS,
        markerSize=marker_size,
        thickness=2,
    )

    cv2.putText(
        img,
        label,
        (x + 8, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def _exact_draw_text_panel(img, lines, x=10, y=24):
    for line in lines:
        cv2.putText(
            img,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 24


def _exact_capture_frame(cap, flush_n=EXACT_POST_MOVE_FLUSH_FRAMES):
    for _ in range(flush_n):
        cap.grab()
        time.sleep(0.02)

    ok, frame = cap.read()
    if not ok or frame is None:
        return None

    return frame


def _exact_parse_expected_zone(args):
    values = [
        args.expected_x_min,
        args.expected_x_max,
        args.expected_y_min,
        args.expected_y_max,
    ]

    if any(v is None for v in values):
        return None

    return {
        "x_min_frac": float(args.expected_x_min),
        "x_max_frac": float(args.expected_x_max),
        "y_min_frac": float(args.expected_y_min),
        "y_max_frac": float(args.expected_y_max),
    }


def _exact_point_in_expected_zone(cx, cy, frame_w, frame_h, expected_zone):
    if expected_zone is None:
        return True

    x_min = frame_w * expected_zone["x_min_frac"]
    x_max = frame_w * expected_zone["x_max_frac"]
    y_min = frame_h * expected_zone["y_min_frac"]
    y_max = frame_h * expected_zone["y_max_frac"]

    return bool(x_min <= cx <= x_max and y_min <= cy <= y_max)


def _exact_clean_roi_mask(mask_roi):
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (EXACT_MASK_OPEN_KERNEL, EXACT_MASK_OPEN_KERNEL),
    )

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (EXACT_MASK_CLOSE_KERNEL, EXACT_MASK_CLOSE_KERNEL),
    )

    cleaned = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, open_kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    return cleaned


def _exact_component_colour_metrics(roi, component_mask):
    pixels = roi[component_mask > 0]

    if pixels.size == 0:
        return None

    b_mean = float(np.mean(pixels[:, 0]))
    g_mean = float(np.mean(pixels[:, 1]))
    r_mean = float(np.mean(pixels[:, 2]))

    green_dominance = g_mean / max(1.0, ((r_mean + b_mean) / 2.0))

    exg_mean = float(np.mean(
        2.0 * pixels[:, 1].astype(np.float32)
        - pixels[:, 2].astype(np.float32)
        - pixels[:, 0].astype(np.float32)
    ))

    hsv_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)
    sat_mean = float(np.mean(hsv_pixels[:, 0, 1]))
    val_mean = float(np.mean(hsv_pixels[:, 0, 2]))

    return {
        "b_mean": b_mean,
        "g_mean": g_mean,
        "r_mean": r_mean,
        "green_dominance": green_dominance,
        "exg_mean": exg_mean,
        "sat_mean": sat_mean,
        "val_mean": val_mean,
    }


def _exact_is_false_positive_component(area, bw, bh, y, roi_h, colour):
    if colour is None:
        return True, "empty_component_pixels"

    small_component = area < EXACT_MIN_COMPONENT_AREA_STRONG
    short_component = bh < EXACT_MIN_COMPONENT_BBOX_H
    narrow_component = bw < EXACT_MIN_COMPONENT_BBOX_W

    weak_green = (
        colour["green_dominance"] < EXACT_MIN_COMPONENT_GREEN_DOMINANCE
        or colour["sat_mean"] < EXACT_MIN_COMPONENT_MEAN_SAT
        or colour["exg_mean"] < EXACT_MIN_COMPONENT_EXG
    )

    bottom_touch = (y + bh) >= (roi_h - EXACT_BORDER_MARGIN_PX)

    if small_component and weak_green:
        return True, "small_weak_green"

    if short_component and weak_green:
        return True, "short_weak_green"

    if narrow_component and weak_green:
        return True, "narrow_weak_green"

    if bottom_touch and area < EXACT_BOTTOM_BORDER_SMALL_AREA_REJECT:
        return True, "small_bottom_border_fragment"

    return False, None


def _exact_compute_center_from_mask(mask, y0_frame):
    cnts = _exact_find_contours(mask)
    if not cnts:
        return None

    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))

    if area < 1.0:
        return None

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None

    x, y, bw, bh = cv2.boundingRect(c)

    centroid_x_roi = float(M["m10"] / M["m00"])
    centroid_y_roi = float(M["m01"] / M["m00"])

    bbox_x_roi = float(x + bw / 2.0)
    bbox_y_roi = float(y + bh / 2.0)

    hybrid_x_roi = float(
        EXACT_HYBRID_BBOX_WEIGHT * bbox_x_roi
        + EXACT_HYBRID_CENTROID_WEIGHT * centroid_x_roi
    )

    hybrid_y_roi = float(
        EXACT_HYBRID_BBOX_WEIGHT * bbox_y_roi
        + EXACT_HYBRID_CENTROID_WEIGHT * centroid_y_roi
    )

    return {
        "area": area,
        "bbox_roi": {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)},
        "centroid": {
            "x": float(centroid_x_roi),
            "y": float(centroid_y_roi + y0_frame),
        },
        "bbox": {
            "x": float(bbox_x_roi),
            "y": float(bbox_y_roi + y0_frame),
        },
        "hybrid": {
            "x": float(hybrid_x_roi),
            "y": float(hybrid_y_roi + y0_frame),
        },
        "contour_roi": c,
    }


def _exact_make_upper_core_mask(component_mask, bbox_roi):
    x = int(bbox_roi["x"])
    y = int(bbox_roi["y"])
    h = int(bbox_roi["h"])

    cut_y = int(y + EXACT_UPPER_CORE_KEEP_FRAC * h)

    upper = component_mask.copy()
    upper[cut_y:, :] = 0

    return upper


def _exact_make_plant_core_mask(roi, component_mask):
    """
    Build a stricter plant-only mask inside one already-selected vegetation component.

    v6 changes:
    - Adds adaptive shadow rejection using the component brightness distribution.
    - Requires green channel margins over red/blue to suppress dark soil/shadow leakage.
    - This mask is used only for plant-core decision logic; broad detection still uses
      green_mask_strict() so we do not lose the plant completely under difficult light.
    """
    if roi is None or component_mask is None:
        return None, {}

    comp = component_mask > 0
    if not np.any(comp):
        return None, {}

    b = roi[:, :, 0].astype(np.float32)
    g = roi[:, :, 1].astype(np.float32)
    r = roi[:, :, 2].astype(np.float32)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    green_dominance = g / np.maximum(1.0, (r + b) / 2.0)
    exg = (2.0 * g) - r - b

    comp_val = val[comp]
    if comp_val.size > 0:
        v_median = float(np.median(comp_val))
        v_p20 = float(np.percentile(comp_val, 20))
        v_p80 = float(np.percentile(comp_val, 80))
    else:
        v_median = 0.0
        v_p20 = 0.0
        v_p80 = 0.0

    shadow_v_thr = max(
        EXACT_SHADOW_V_MIN_ABS,
        EXACT_SHADOW_V_MEDIAN_FACTOR * max(1.0, v_median),
    )

    # Pixel-level strict leaf core.
    # Green dominance alone is not enough in changing greenhouse light; the green
    # channel must also be meaningfully above red/blue and the pixel must not be
    # extremely dark relative to the component.
    strong = (
        comp
        & (val >= shadow_v_thr)
        & (green_dominance >= EXACT_PLANT_CORE_GREEN_DOMINANCE)
        & (sat >= EXACT_PLANT_CORE_MIN_SAT)
        & (exg >= EXACT_PLANT_CORE_MIN_EXG)
        & ((g - r) >= EXACT_SHADOW_GREEN_MARGIN)
        & ((g - b) >= EXACT_SHADOW_GREEN_MARGIN)
    )

    core = np.zeros(component_mask.shape, dtype=np.uint8)
    core[strong] = 255

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (EXACT_PLANT_CORE_OPEN_KERNEL, EXACT_PLANT_CORE_OPEN_KERNEL),
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (EXACT_PLANT_CORE_CLOSE_KERNEL, EXACT_PLANT_CORE_CLOSE_KERNEL),
    )

    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, open_kernel, iterations=1)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    core = cv2.bitwise_and(core, component_mask)

    diagnostics = {
        "v_median": v_median,
        "v_p20": v_p20,
        "v_p80": v_p80,
        "shadow_v_thr": float(shadow_v_thr),
        "green_margin": float(EXACT_SHADOW_GREEN_MARGIN),
    }

    return core, diagnostics


def _exact_mask_to_public_center_data(center_data, y0_frame):
    """Return JSON-safe center/bbox data without contour arrays."""
    if center_data is None:
        return None

    bbox_roi = center_data["bbox_roi"]
    return {
        "area": float(center_data["area"]),
        "bbox_roi": {
            "x": int(bbox_roi["x"]),
            "y": int(bbox_roi["y"]),
            "w": int(bbox_roi["w"]),
            "h": int(bbox_roi["h"]),
        },
        "bbox_frame": {
            "x": int(bbox_roi["x"]),
            "y": int(bbox_roi["y"] + y0_frame),
            "w": int(bbox_roi["w"]),
            "h": int(bbox_roi["h"]),
        },
        "centroid": center_data["centroid"],
        "bbox": center_data["bbox"],
        "hybrid": center_data["hybrid"],
    }

def _exact_compute_plant_core_data(roi, component_mask, y0_frame, component_area):
    core_mask, shadow_diag = _exact_make_plant_core_mask(roi, component_mask)

    if core_mask is None:
        return None

    center_data = _exact_compute_center_from_mask(core_mask, y0_frame=y0_frame)

    if center_data is None:
        return None

    core_area = float(center_data["area"])
    min_area = max(EXACT_PLANT_CORE_MIN_AREA, EXACT_PLANT_CORE_MIN_AREA_FRAC * float(component_area))

    if core_area < min_area:
        return None

    full_public = _exact_mask_to_public_center_data(center_data, y0_frame=y0_frame)

    # v6 decision core: cut off lower leakage inside the already strict leaf core.
    # The decision bbox/center uses this upper leaf core whenever it has enough area.
    bbox_roi = center_data["bbox_roi"]
    x = int(bbox_roi["x"])
    y = int(bbox_roi["y"])
    h = int(bbox_roi["h"])
    cut_y = int(y + EXACT_UPPER_LEAF_CORE_KEEP_FRAC * h)

    upper_leaf_mask = core_mask.copy()
    upper_leaf_mask[cut_y:, :] = 0

    upper_center_data = _exact_compute_center_from_mask(upper_leaf_mask, y0_frame=y0_frame)
    upper_public = None
    decision_public = full_public
    decision_source = "plant_core_full"

    if upper_center_data is not None:
        upper_area = float(upper_center_data["area"])
        upper_min_area = max(
            EXACT_UPPER_LEAF_CORE_MIN_AREA,
            EXACT_UPPER_LEAF_CORE_MIN_AREA_FRAC * core_area,
        )
        if upper_area >= upper_min_area:
            upper_public = _exact_mask_to_public_center_data(upper_center_data, y0_frame=y0_frame)
            decision_public = upper_public
            decision_source = "upper_leaf_core"

    return {
        "available": True,
        "area": core_area,
        "area_fraction_of_component": float(core_area / max(1.0, float(component_area))),
        "bbox_roi": full_public["bbox_roi"],
        "bbox_frame": full_public["bbox_frame"],
        "centroid": full_public["centroid"],
        "bbox": full_public["bbox"],
        "hybrid": full_public["hybrid"],
        "upper_leaf_core": upper_public,
        "decision": decision_public,
        "decision_source": decision_source,
        "shadow_rejection": shadow_diag,
    }


def _exact_bbox_iou(a, b):
    if not isinstance(a, dict) or not isinstance(b, dict):
        return 0.0

    ax0 = float(a.get("x", 0))
    ay0 = float(a.get("y", 0))
    ax1 = ax0 + float(a.get("w", 0))
    ay1 = ay0 + float(a.get("h", 0))

    bx0 = float(b.get("x", 0))
    by0 = float(b.get("y", 0))
    bx1 = bx0 + float(b.get("w", 0))
    by1 = by0 + float(b.get("h", 0))

    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)

    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih

    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter

    return float(inter / union) if union > 1e-6 else 0.0

# COMPONENT EXTRACTION + SCORING

def _exact_extract_components(
    frame,
    target_frac=(EXACT_DEFAULT_TARGET_X, EXACT_DEFAULT_TARGET_Y),
    plant_lock=None,
    expected_zone=None,
    lock_max_dist_px=EXACT_DEFAULT_LOCK_MAX_DIST_PX,
):
    h, w = frame.shape[:2]

    target_cx = int(w * target_frac[0])
    target_cy = int(h * target_frac[1])

    y0 = int(h * EXACT_ADAPTIVE_ROI_Y0_FRAC)
    y1 = int(h * EXACT_ADAPTIVE_ROI_Y1_FRAC)

    roi = frame[y0:y1, :]
    roi_h, roi_w = roi.shape[:2]

    raw_mask_roi = green_mask_strict(roi)
    mask_roi = _exact_clean_roi_mask(raw_mask_roi)

    mask_full = np.zeros((h, w), dtype=np.uint8)
    mask_full[y0:y1, :] = mask_roi

    fg = mask_roi > 0
    fg_count = int(fg.sum())
    vf = fg_count / float(mask_roi.size)

    base_metrics = {
        "frame_width": int(w),
        "frame_height": int(h),
        "target_frac": {"x": float(target_frac[0]), "y": float(target_frac[1])},
        "target_px": {"x": int(target_cx), "y": int(target_cy)},
        "roi": {
            "x0": 0,
            "x1": int(w),
            "y0": int(y0),
            "y1": int(y1),
            "width": int(roi_w),
            "height": int(roi_h),
        },
        "vf": float(vf),
        "fg_pixels": int(fg_count),
        "reject_reason": None,
        "components": [],
        "filtered_components": [],
        "plant_lock_in": _exact_json_safe(plant_lock),
        "expected_zone": expected_zone,
        "mask_processing": {
            "morph_open_kernel": EXACT_MASK_OPEN_KERNEL,
            "morph_close_kernel": EXACT_MASK_CLOSE_KERNEL,
            "upper_core_keep_frac": EXACT_UPPER_CORE_KEEP_FRAC,
            "plant_core_green_dominance": EXACT_PLANT_CORE_GREEN_DOMINANCE,
            "plant_core_min_sat": EXACT_PLANT_CORE_MIN_SAT,
            "plant_core_min_exg": EXACT_PLANT_CORE_MIN_EXG,
            "plant_core_open_kernel": EXACT_PLANT_CORE_OPEN_KERNEL,
            "plant_core_close_kernel": EXACT_PLANT_CORE_CLOSE_KERNEL,
            "upper_leaf_core_keep_frac": EXACT_UPPER_LEAF_CORE_KEEP_FRAC,
            "upper_leaf_core_min_area": EXACT_UPPER_LEAF_CORE_MIN_AREA,
            "upper_leaf_core_min_area_frac": EXACT_UPPER_LEAF_CORE_MIN_AREA_FRAC,
            "shadow_v_min_abs": EXACT_SHADOW_V_MIN_ABS,
            "shadow_v_median_factor": EXACT_SHADOW_V_MEDIAN_FACTOR,
            "shadow_green_margin": EXACT_SHADOW_GREEN_MARGIN,
        },
    }

    if vf < ALIGN_MIN_VF:
        base_metrics["reject_reason"] = "vf_too_low"
        return [], mask_full, base_metrics

    if fg_count < ALIGN_MIN_PIX:
        base_metrics["reject_reason"] = "fg_pixels_too_low"
        return [], mask_full, base_metrics

    cnts = _exact_find_contours(mask_roi)

    if not cnts:
        base_metrics["reject_reason"] = "no_contours"
        return [], mask_full, base_metrics

    raw_components = []

    for idx, c in enumerate(cnts):
        area = float(cv2.contourArea(c))

        if area < ALIGN_MIN_AREA:
            base_metrics["filtered_components"].append({
                "id": int(idx),
                "area": area,
                "reason": "area_below_ALIGN_MIN_AREA",
            })
            continue

        hull = cv2.convexHull(c)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 1e-6 else 0.0

        if solidity < ALIGN_MIN_SOLIDITY:
            base_metrics["filtered_components"].append({
                "id": int(idx),
                "area": area,
                "solidity": solidity,
                "reason": "low_solidity",
            })
            continue

        M = cv2.moments(c)
        if M["m00"] == 0:
            base_metrics["filtered_components"].append({
                "id": int(idx),
                "area": area,
                "reason": "zero_moment",
            })
            continue

        x, y, bw, bh = cv2.boundingRect(c)

        component_mask = np.zeros(mask_roi.shape, dtype=np.uint8)
        cv2.drawContours(component_mask, [c], -1, 255, -1)

        colour = _exact_component_colour_metrics(roi, component_mask)

        fp_reject, fp_reason = _exact_is_false_positive_component(
            area=area,
            bw=bw,
            bh=bh,
            y=y,
            roi_h=roi_h,
            colour=colour,
        )

        if fp_reject:
            base_metrics["filtered_components"].append({
                "id": int(idx),
                "area": area,
                "bbox_roi": {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)},
                "reason": fp_reason,
                "component_colour": colour,
            })
            continue

        border = _exact_touches_roi_border(x, y, bw, bh, roi_w, roi_h)

        raw_center_data = _exact_compute_center_from_mask(component_mask, y0_frame=y0)
        if raw_center_data is None:
            base_metrics["filtered_components"].append({
                "id": int(idx),
                "area": area,
                "reason": "raw_center_failed",
            })
            continue

        upper_center_data = None
        plant_core_data = _exact_compute_plant_core_data(
            roi=roi,
            component_mask=component_mask,
            y0_frame=y0,
            component_area=area,
        )

        center_source = "raw_hybrid"
        decision_bbox_source = "component_bbox"

        if border["bottom"]:
            upper_mask = _exact_make_upper_core_mask(
                component_mask=component_mask,
                bbox_roi={"x": x, "y": y, "w": bw, "h": bh},
            )

            upper_center_data = _exact_compute_center_from_mask(upper_mask, y0_frame=y0)

            if upper_center_data is not None:
                upper_area = float(upper_center_data["area"])
                if upper_area >= (EXACT_UPPER_CORE_MIN_AREA_FRAC * area):
                    center_source = "upper_core_due_to_bottom_border"

        # Prefer the stricter plant-only core whenever it is available.
        # This is the important difference from the previous version: the selected
        # center and the decision bbox no longer have to follow the full connected
        # component when the full component includes soil/shadow leakage.
        if plant_core_data is not None:
            decision_data = plant_core_data.get("decision") or plant_core_data
            decision_source = plant_core_data.get("decision_source", "plant_core_full")
            center_source = "plant_core_upper" if decision_source == "upper_leaf_core" else "plant_core"
            decision_bbox_source = "upper_leaf_core_bbox" if decision_source == "upper_leaf_core" else "plant_core_bbox"
            selected_x = float(decision_data["hybrid"]["x"])
            selected_y = float(decision_data["hybrid"]["y"])
            decision_bbox_roi = dict(decision_data["bbox_roi"])
            decision_bbox_frame = dict(decision_data["bbox_frame"])
        elif center_source == "upper_core_due_to_bottom_border":
            selected_x = float(upper_center_data["hybrid"]["x"])
            selected_y = float(upper_center_data["hybrid"]["y"])
            decision_bbox_roi = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)}
            decision_bbox_frame = {"x": int(x), "y": int(y + y0), "w": int(bw), "h": int(bh)}
        else:
            selected_x = float(raw_center_data["hybrid"]["x"])
            selected_y = float(raw_center_data["hybrid"]["y"])
            decision_bbox_roi = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)}
            decision_bbox_frame = {"x": int(x), "y": int(y + y0), "w": int(bw), "h": int(bh)}

        dx_px = float(selected_x - target_cx)
        dy_px = float(selected_y - target_cy)

        dx_mm = float(dx_px * PIXEL_TO_MM_X)
        dy_proxy_mm = float(dy_px * PIXEL_TO_MM_Y)

        component_bbox_roi = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)}
        component_bbox_frame = {"x": int(x), "y": int(y + y0), "w": int(bw), "h": int(bh)}

        bbox_frame_x = int(decision_bbox_frame["x"])
        bbox_frame_y = int(decision_bbox_frame["y"])
        bbox_frame_w = int(decision_bbox_frame["w"])
        bbox_frame_h = int(decision_bbox_frame["h"])

        bbox_left = bbox_frame_x
        bbox_right = bbox_frame_x + bbox_frame_w
        bbox_top = bbox_frame_y
        bbox_bottom = bbox_frame_y + bbox_frame_h

        left_margin_px = bbox_left
        right_margin_px = w - bbox_right
        top_margin_px = bbox_top - y0
        bottom_margin_px = y1 - bbox_bottom

        decision_border = _exact_touches_roi_border(
            int(decision_bbox_roi["x"]),
            int(decision_bbox_roi["y"]),
            int(decision_bbox_roi["w"]),
            int(decision_bbox_roi["h"]),
            roi_w,
            roi_h,
        )

        lateral_framing_ok = (
            left_margin_px >= EXACT_ROI_LEFT_MARGIN_MIN_PX
            and right_margin_px >= EXACT_ROI_RIGHT_MARGIN_MIN_PX
        )

        depth_framing_ok = (
            top_margin_px >= EXACT_ROI_TOP_MARGIN_MIN_PX
            and bottom_margin_px >= EXACT_ROI_BOTTOM_MARGIN_MIN_PX
        )

        expected_zone_ok = _exact_point_in_expected_zone(
            selected_x,
            selected_y,
            w,
            h,
            expected_zone,
        )

        lock_dist_px = None
        tracking_dist_px = None
        tracking_bbox_iou = None
        lock_gate_ok = True
        lock_continuity_fallback_used = False

        if plant_lock is not None and plant_lock.get("locked"):
            lx = float(plant_lock["center"]["x"])
            ly = float(plant_lock["center"]["y"])
            lock_dist_px = float(
                np.sqrt((selected_x - lx) ** 2 + (selected_y - ly) ** 2)
            )

            tracking_center = (
                plant_lock.get("tracking_center")
                or plant_lock.get("center")
            )
            tx = float(tracking_center["x"])
            ty = float(tracking_center["y"])
            raw_x = float(raw_center_data["hybrid"]["x"])
            raw_y = float(raw_center_data["hybrid"]["y"])
            tracking_dist_px = float(
                np.sqrt((raw_x - tx) ** 2 + (raw_y - ty) ** 2)
            )

            previous_tracking_bbox = (
                plant_lock.get("tracking_bbox_frame")
                or plant_lock.get("component_bbox_frame")
                or plant_lock.get("bbox_frame")
            )
            tracking_bbox_iou = _exact_bbox_iou(
                previous_tracking_bbox,
                component_bbox_frame,
            )

            core_gate_ok = lock_dist_px <= lock_max_dist_px
            tracking_gate_ok = (
                tracking_dist_px <= EXACT_TRACKING_CENTER_MAX_DIST_PX
                or tracking_bbox_iou >= EXACT_TRACKING_BBOX_MIN_IOU
            )

            # If only the small upper-leaf core jumped but the full vegetation
            # component remains continuous, use the stable raw-hybrid centre for
            # this frame. This prevents a correct carriage movement from being
            # marked as a different plant.
            if (
                not core_gate_ok
                and tracking_gate_ok
                and lock_dist_px >= EXACT_CORE_JUMP_FALLBACK_PX
            ):
                selected_x = raw_x
                selected_y = raw_y
                center_source = "raw_hybrid_lock_continuity"
                decision_bbox_source = "lock_bbox_continuity"

                # Reuse the previous decision-box size around the continuous
                # full-component centre. This prevents one changing leaf core
                # from making the same plant look as if it suddenly touches a
                # frame side.
                previous_bbox = (
                    plant_lock.get("bbox_frame")
                    or plant_lock.get("tracking_bbox_frame")
                    or component_bbox_frame
                )
                prev_w = max(1, int(previous_bbox.get("w", 1)))
                prev_h = max(1, int(previous_bbox.get("h", 1)))

                bbox_frame_x = int(round(selected_x - prev_w / 2.0))
                bbox_frame_y = int(round(selected_y - prev_h / 2.0))
                bbox_frame_x = max(0, min(w - prev_w, bbox_frame_x))
                bbox_frame_y = max(y0, min(y1 - prev_h, bbox_frame_y))
                bbox_frame_w = prev_w
                bbox_frame_h = prev_h

                decision_bbox_frame = {
                    "x": bbox_frame_x,
                    "y": bbox_frame_y,
                    "w": bbox_frame_w,
                    "h": bbox_frame_h,
                }
                decision_bbox_roi = {
                    "x": bbox_frame_x,
                    "y": bbox_frame_y - y0,
                    "w": bbox_frame_w,
                    "h": bbox_frame_h,
                }

                bbox_left = bbox_frame_x
                bbox_right = bbox_frame_x + bbox_frame_w
                bbox_top = bbox_frame_y
                bbox_bottom = bbox_frame_y + bbox_frame_h

                left_margin_px = bbox_left
                right_margin_px = w - bbox_right
                top_margin_px = bbox_top - y0
                bottom_margin_px = y1 - bbox_bottom

                dx_px = float(selected_x - target_cx)
                dy_px = float(selected_y - target_cy)
                dx_mm = float(dx_px * PIXEL_TO_MM_X)
                dy_proxy_mm = float(dy_px * PIXEL_TO_MM_Y)

                lock_dist_px = tracking_dist_px
                lock_continuity_fallback_used = True
                lock_gate_ok = True
            else:
                lock_gate_ok = bool(core_gate_ok or tracking_gate_ok)

        dist = cv2.distanceTransform(mask_roi, cv2.DIST_L2, 5)
        sx = int(np.clip(round(selected_x), 0, roi_w - 1))
        sy = int(np.clip(round(selected_y - y0), 0, roi_h - 1))
        r_ins = float(dist[sy, sx])

        c_frame = c.copy()
        c_frame[:, 0, 1] += y0

        component = {
            "id": int(idx),
            "area": area,
            "solidity": solidity,
            "component_colour": colour,
            "center_source": center_source,
            "decision_bbox_source": decision_bbox_source,
            "raw_hybrid_center": {
                "x": float(raw_center_data["hybrid"]["x"]),
                "y": float(raw_center_data["hybrid"]["y"]),
            },
            "upper_core_center": (
                {
                    "x": float(upper_center_data["hybrid"]["x"]),
                    "y": float(upper_center_data["hybrid"]["y"]),
                    "area": float(upper_center_data["area"]),
                }
                if upper_center_data is not None else None
            ),
            "plant_core": plant_core_data,
            "component_bbox_roi": component_bbox_roi,
            "component_bbox_frame": component_bbox_frame,
            "bbox_roi": {
                "x": int(decision_bbox_roi["x"]),
                "y": int(decision_bbox_roi["y"]),
                "w": int(decision_bbox_roi["w"]),
                "h": int(decision_bbox_roi["h"]),
            },
            "bbox_frame": {
                "x": bbox_frame_x,
                "y": bbox_frame_y,
                "w": bbox_frame_w,
                "h": bbox_frame_h,
            },
            "centers": {
                "centroid": raw_center_data["centroid"],
                "bbox": raw_center_data["bbox"],
                "hybrid": {
                    "x": float(selected_x),
                    "y": float(selected_y),
                },
            },
            "selected_center": {
                "method": "hybrid",
                "source": center_source,
                "x": int(round(selected_x)),
                "y": int(round(selected_y)),
                "r_ins_px": r_ins,
                "dx_mm": dx_mm,
                "dy_proxy_mm": dy_proxy_mm,
            },
            "errors": {
                "dx_px": dx_px,
                "dy_px": dy_px,
                "dx_mm": dx_mm,
                "dy_proxy_mm": dy_proxy_mm,
            },
            "component_border": border,
            "border": decision_border,
            "framing": {
                "left_margin_px": int(left_margin_px),
                "right_margin_px": int(right_margin_px),
                "top_margin_px": int(top_margin_px),
                "bottom_margin_px": int(bottom_margin_px),
                "lateral_framing_ok": bool(lateral_framing_ok),
                "depth_framing_ok": bool(depth_framing_ok),
                "framing_ok": bool(lateral_framing_ok and depth_framing_ok),
                "bbox_source": decision_bbox_source,
            },
            "expected_zone_ok": bool(expected_zone_ok),
            "lock_distance_px": lock_dist_px,
            "tracking_distance_px": tracking_dist_px,
            "tracking_bbox_iou": tracking_bbox_iou,
            "lock_continuity_fallback_used": bool(
                lock_continuity_fallback_used
            ),
            "lock_gate_ok": bool(lock_gate_ok),
            "side_border": bool(decision_border["left"] or decision_border["right"]),
            "bottom_border": bool(decision_border["bottom"]),
            "contour_frame": c_frame,
            "score": None,
            "score_terms": {},
        }

        raw_components.append(component)

    if not raw_components:
        base_metrics["reject_reason"] = "no_valid_components_after_filter"
        return [], mask_full, base_metrics

    max_area = max(c["area"] for c in raw_components)
    diag = float(np.sqrt(w * w + h * h))

    for c in raw_components:
        area_score = float(c["area"] / max_area) if max_area > 1e-6 else 0.0

        target_dist_px = float(np.sqrt(
            (c["centers"]["hybrid"]["x"] - target_cx) ** 2
            + (c["centers"]["hybrid"]["y"] - target_cy) ** 2
        ))

        target_score = float(1.0 - min(target_dist_px / diag, 1.0))

        if c["lock_distance_px"] is None:
            lock_score = 0.5
        else:
            lock_score = float(1.0 - min(c["lock_distance_px"] / lock_max_dist_px, 1.0))

        expected_score = 1.0 if c["expected_zone_ok"] else 0.0

        border_penalty = 0.0

        if c["border"]["left"] or c["border"]["right"]:
            border_penalty += 2.0

        if c["border"]["bottom"]:
            border_penalty += 0.20

        if c["border"]["top"]:
            border_penalty += 0.10

        colour = c.get("component_colour") or {}
        colour_penalty = 0.0

        if colour.get("green_dominance", 999) < 1.15:
            colour_penalty += 0.15

        if colour.get("sat_mean", 999) < 45.0:
            colour_penalty += 0.15

        if colour.get("exg_mean", 999) < 15.0:
            colour_penalty += 0.15

        centre_source_bonus = 0.08 if c["center_source"] in ("upper_core_due_to_bottom_border", "plant_core_upper") else 0.0

        if plant_lock is not None and plant_lock.get("locked"):
            score = (
                0.70 * lock_score
                + 0.15 * area_score
                + 0.05 * target_score
                + 0.10 * expected_score
                + centre_source_bonus
                - border_penalty
                - colour_penalty
            )
        else:
            score = (
                0.50 * area_score
                + 0.20 * target_score
                + 0.30 * expected_score
                + centre_source_bonus
                - border_penalty
                - colour_penalty
            )

        if not c["lock_gate_ok"]:
            score -= 2.0

        if not c["expected_zone_ok"]:
            score -= 0.8

        c["score"] = float(score)
        c["score_terms"] = {
            "area_score": area_score,
            "target_score": target_score,
            "lock_score": lock_score,
            "expected_score": expected_score,
            "border_penalty": border_penalty,
            "colour_penalty": colour_penalty,
            "centre_source_bonus": centre_source_bonus,
            "lock_gate_ok": bool(c["lock_gate_ok"]),
        }

    raw_components.sort(key=lambda item: item["score"], reverse=True)

    base_metrics["components"] = [
        {k: v for k, v in c.items() if k != "contour_frame"}
        for c in raw_components
    ]

    return raw_components, mask_full, base_metrics


def _exact_select_component(
    components,
    ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
    allow_side_border=False,
):
    if not components:
        return None, {
            "status": "NO_COMPONENT",
            "reason": "no_components",
            "selected_id": None,
            "best_score": None,
            "second_score": None,
        }

    viable = []

    for c in components:
        if not c["lock_gate_ok"]:
            continue

        if not allow_side_border and c["side_border"]:
            continue

        viable.append(c)

    if not viable:
        best = components[0]
        return best, {
            "status": "NO_SAFE_COMPONENT",
            "reason": "all_components_side_border_or_outside_lock_gate",
            "selected_id": best["id"],
            "best_score": float(best["score"]),
            "second_score": float(components[1]["score"]) if len(components) > 1 else None,
        }

    best = viable[0]
    second = viable[1] if len(viable) > 1 else None

    best_score = float(best["score"])
    second_score = float(second["score"]) if second is not None else None

    if second is not None and (best_score - second_score) < ambiguous_delta:
        return best, {
            "status": "AMBIGUOUS_TARGET",
            "reason": "safe_best_second_score_too_close",
            "selected_id": best["id"],
            "best_score": best_score,
            "second_id": second["id"],
            "second_score": second_score,
            "score_delta": float(best_score - second_score),
        }

    return best, {
        "status": "SELECTED",
        "reason": "selected_by_lock_aware_score",
        "selected_id": best["id"],
        "best_score": best_score,
        "second_score": second_score,
    }


def _exact_create_or_update_lock(plant_lock, selected_component, iteration):
    if selected_component["side_border"]:
        return plant_lock

    cx = float(selected_component["centers"]["hybrid"]["x"])
    cy = float(selected_component["centers"]["hybrid"]["y"])

    raw_center = (
        selected_component.get("raw_hybrid_center")
        or selected_component["centers"]["hybrid"]
    )
    tracking_cx = float(raw_center["x"])
    tracking_cy = float(raw_center["y"])

    bbox = selected_component["bbox_frame"]
    tracking_bbox = (
        selected_component.get("component_bbox_frame")
        or selected_component["bbox_frame"]
    )
    area = float(selected_component["area"])

    if plant_lock is None or not plant_lock.get("locked"):
        return {
            "locked": True,
            "created_iter": int(iteration),
            "updated_iter": int(iteration),
            "center": {"x": cx, "y": cy},
            "tracking_center": {
                "x": tracking_cx,
                "y": tracking_cy,
            },
            "bbox_frame": dict(bbox),
            "tracking_bbox_frame": dict(tracking_bbox),
            "area": area,
            "lost_count": 0,
        }

    old_x = float(plant_lock["center"]["x"])
    old_y = float(plant_lock["center"]["y"])

    old_tracking = (
        plant_lock.get("tracking_center")
        or plant_lock.get("center")
    )
    old_tx = float(old_tracking["x"])
    old_ty = float(old_tracking["y"])

    new_x = (1.0 - EXACT_LOCK_EMA_ALPHA) * old_x + EXACT_LOCK_EMA_ALPHA * cx
    new_y = (1.0 - EXACT_LOCK_EMA_ALPHA) * old_y + EXACT_LOCK_EMA_ALPHA * cy
    new_tx = (
        (1.0 - EXACT_LOCK_EMA_ALPHA) * old_tx
        + EXACT_LOCK_EMA_ALPHA * tracking_cx
    )
    new_ty = (
        (1.0 - EXACT_LOCK_EMA_ALPHA) * old_ty
        + EXACT_LOCK_EMA_ALPHA * tracking_cy
    )

    plant_lock["center"] = {"x": float(new_x), "y": float(new_y)}
    plant_lock["tracking_center"] = {
        "x": float(new_tx),
        "y": float(new_ty),
    }
    plant_lock["bbox_frame"] = dict(bbox)
    plant_lock["tracking_bbox_frame"] = dict(tracking_bbox)
    plant_lock["area"] = area
    plant_lock["updated_iter"] = int(iteration)
    plant_lock["lost_count"] = 0

    return plant_lock


def _exact_draw_component_debug(
    frame,
    components,
    selected_component,
    selection_status,
    metrics,
    plant_lock,
):
    vis = frame.copy()

    roi = metrics["roi"]

    cv2.rectangle(
        vis,
        (roi["x0"], roi["y0"]),
        (roi["x1"] - 1, roi["y1"] - 1),
        (0, 255, 255),
        2,
    )

    target = metrics["target_px"]
    _exact_draw_cross(vis, (target["x"], target["y"]), (0, 255, 0), "target", marker_size=26)

    if plant_lock is not None and plant_lock.get("locked"):
        lx = int(round(plant_lock["center"]["x"]))
        ly = int(round(plant_lock["center"]["y"]))
        _exact_draw_cross(vis, (lx, ly), (255, 255, 255), "lock", marker_size=24)

    for c in components:
        cid = c["id"]
        contour = c["contour_frame"]
        bbox = c["bbox_frame"]
        component_bbox = c.get("component_bbox_frame", bbox)
        center = c["centers"]["hybrid"]
        raw_center = c.get("raw_hybrid_center")
        score = c["score"]

        if selected_component is not None and cid == selected_component["id"]:
            color = (0, 165, 255)
            thickness = 3
        else:
            color = (180, 180, 180)
            thickness = 1

        # Full connected component contour remains visible, but it is no longer the
        # decision box. The orange/thick rectangle is the plant-core/decision bbox.
        cv2.drawContours(vis, [contour], -1, (170, 170, 170), 1)

        cv2.rectangle(
            vis,
            (component_bbox["x"], component_bbox["y"]),
            (component_bbox["x"] + component_bbox["w"], component_bbox["y"] + component_bbox["h"]),
            (120, 120, 120),
            1,
        )

        cv2.rectangle(
            vis,
            (bbox["x"], bbox["y"]),
            (bbox["x"] + bbox["w"], bbox["y"] + bbox["h"]),
            color,
            thickness,
        )

        if raw_center is not None:
            _exact_draw_cross(
                vis,
                (raw_center["x"], raw_center["y"]),
                (255, 0, 255),
                "raw",
                marker_size=14,
            )

        _exact_draw_cross(
            vis,
            (center["x"], center["y"]),
            color,
            f"id{cid} s={score:.2f}",
            marker_size=16,
        )

    if selected_component is not None:
        sc = selected_component["selected_center"]
        _exact_draw_cross(
            vis,
            (sc["x"], sc["y"]),
            (0, 0, 255),
            "selected",
            marker_size=30,
        )

    if selected_component is not None:
        sc = selected_component["selected_center"]
        fr = selected_component["framing"]
        b = selected_component["border"]
        col = selected_component.get("component_colour") or {}

        lines = [
            f"status={selection_status['status']} reason={selection_status['reason']}",
            f"selected_id={selection_status.get('selected_id')} score={selection_status.get('best_score')}",
            f"source={sc.get('source')} bbox={fr.get('bbox_source')} dx={sc['dx_mm']:+.1f}mm dyProxy={sc['dy_proxy_mm']:+.1f}mm",
            f"margins L/R/T/B={fr['left_margin_px']}/{fr['right_margin_px']}/{fr['top_margin_px']}/{fr['bottom_margin_px']}px",
            f"border L/R/T/B={b['left']}/{b['right']}/{b['top']}/{b['bottom']}",
            f"GD={col.get('green_dominance', 0):.2f} SAT={col.get('sat_mean', 0):.1f} EXG={col.get('exg_mean', 0):.1f}",
        ]
    else:
        lines = [
            f"status={selection_status['status']}",
            f"reason={selection_status['reason']}",
        ]

    _exact_draw_text_panel(vis, lines)

    return vis


def _exact_analyse_frame_full(
    frame,
    target_frac,
    plant_lock=None,
    expected_zone=None,
    lock_max_dist_px=EXACT_DEFAULT_LOCK_MAX_DIST_PX,
    ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
    allow_side_border=False,
):
    components, mask_full, metrics = _exact_extract_components(
        frame=frame,
        target_frac=target_frac,
        plant_lock=plant_lock,
        expected_zone=expected_zone,
        lock_max_dist_px=lock_max_dist_px,
    )

    selected, selection_status = _exact_select_component(
        components,
        ambiguous_delta=ambiguous_delta,
        allow_side_border=allow_side_border,
    )

    metrics["selection_status"] = selection_status

    metrics["selected_component"] = (
        {k: v for k, v in selected.items() if k != "contour_frame"}
        if selected is not None else None
    )

    vis = _exact_draw_component_debug(
        frame=frame,
        components=components,
        selected_component=selected,
        selection_status=selection_status,
        metrics=metrics,
        plant_lock=plant_lock,
    )

    return selected, selection_status, vis, mask_full, metrics


def _exact_save_analysis_outputs(out_dir, label, frame, vis, mask_full, metrics):
    raw_path = out_dir / f"{label}_raw.jpg"
    debug_path = out_dir / f"{label}_debug.jpg"
    mask_path = out_dir / f"{label}_mask.jpg"
    metrics_path = out_dir / f"{label}_metrics.json"

    cv2.imwrite(str(raw_path), frame)
    cv2.imwrite(str(debug_path), vis)
    cv2.imwrite(str(mask_path), mask_full)
    _exact_save_json(metrics_path, metrics)

    return {
        "raw_image": str(raw_path),
        "debug_image": str(debug_path),
        "mask_image": str(mask_path),
        "metrics_json": str(metrics_path),
    }

# ADAPTIVE POST-HIT FIND + LOCK

def _exact_adaptive_post_hit_find_and_lock(
    cap,
    stepper,
    out_dir: Path,
    target_frac,
    expected_zone=None,
    lock_max_dist_px=EXACT_DEFAULT_LOCK_MAX_DIST_PX,
    ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
    gui=True,
    initial_frame=None,
):
    """
    Bidirectional adaptive post-hit lock.

    Correct behaviour:
    - Analyse the HIT/post-scan frame before any movement.
    - If safe, lock immediately.
    - If the selected plant is touching the right border, move forward in small steps.
    - If the selected plant is touching the left border, move backward in small steps.
    - Never make a blind first 25 mm movement.
    """

    BACKWARD_MAX_MM = EXACT_POST_HIT_MAX_BACKWARD_MM
    UNKNOWN_FORWARD_MAX_MM = EXACT_POST_HIT_MAX_FORWARD_MM

    result = {
        "attempted": True,
        "locked": False,
        "reason": None,
        "mode": "_exact_adaptive_post_hit_find_and_lock_bidirectional",
        "step_mm": EXACT_POST_HIT_STEP_MM,
        "max_forward_mm": EXACT_POST_HIT_MAX_FORWARD_MM,
        "max_backward_mm": BACKWARD_MAX_MM,
        "backtrack_mm": EXACT_POST_HIT_BACKTRACK_MM,
        "total_forward_mm": 0.0,
        "total_backward_mm": 0.0,
        "net_moved_mm": 0.0,
        "frames": [],
        "plant_lock": None,
    }

    provisional_lock = None
    attempt_idx = 0
    total_forward_mm = 0.0
    total_backward_mm = 0.0
    net_moved_mm = 0.0

    def _record_and_maybe_lock(frame, label, moved_mm, movement_direction, initial=False):
        nonlocal attempt_idx, provisional_lock

        selected, status, vis, mask_full, metrics = _exact_analyse_frame_full(
            frame=frame,
            target_frac=target_frac,
            plant_lock=provisional_lock,
            expected_zone=expected_zone,
            lock_max_dist_px=lock_max_dist_px,
            ambiguous_delta=ambiguous_delta,
            allow_side_border=False,
        )

        paths = _exact_save_analysis_outputs(out_dir, label, frame, vis, mask_full, metrics)

        if gui:
            cv2.imshow("ADAPTIVE POST-HIT FIND + LOCK", vis)
            cv2.waitKey(400)

        frame_record = {
            "index": int(attempt_idx),
            "captured": True,
            "moved_mm": float(moved_mm),
            "movement_direction": movement_direction,
            "initial_frame": bool(initial),
            "selection_status": status,
            "selected_component": (
                {k: v for k, v in selected.items() if k != "contour_frame"}
                if selected is not None else None
            ),
            **paths,
        }
        result["frames"].append(_exact_json_safe(frame_record))

        if selected is not None and status.get("status") == "SELECTED" and not selected.get("side_border"):
            provisional_lock = _exact_create_or_update_lock(
                provisional_lock,
                selected,
                iteration=attempt_idx,
            )
            result["locked"] = True
            result["plant_lock"] = _exact_json_safe(provisional_lock)
            return selected, status, True

        return selected, status, False

    def _border_direction(selected, status):
        """
        Decide where to move based on the current selected component.
        +1 = forward, -1 = backward, 0 = cannot decide / stop.
        """
        if selected is None:
            # No reliable component yet. Move forward because the plant may only be entering.
            return +1, "NO_COMPONENT_FORWARD_SEARCH"

        border = selected.get("border", {}) or {}

        if border.get("left", False):
            return -1, "LEFT_BORDER_BACKWARD_RECOVERY"

        if border.get("right", False):
            return +1, "RIGHT_BORDER_FORWARD_SEARCH"

        # No side border but not selected usually means ambiguity or lock-gate issue.
        # A small forward move is the least destructive recovery for first acquisition.
        if status.get("status") in ("NO_SAFE_COMPONENT", "AMBIGUOUS_TARGET"):
            return +1, f"{status.get('status')}_FORWARD_RECOVERY"

        return 0, f"STOP_{status.get('status', 'UNKNOWN')}"

    # 0) Analyse the current HIT/post-scan frame before movement.

    if initial_frame is not None:
        attempt_idx = 0
        selected, status, locked = _record_and_maybe_lock(
            frame=initial_frame,
            label="post_hit_find_00_initial",
            moved_mm=net_moved_mm,
            movement_direction="initial",
            initial=True,
        )

        if locked:
            result["reason"] = "SAFE_LOCK_FOUND_AT_INITIAL_HIT_FRAME"
            result["total_forward_mm"] = float(total_forward_mm)
            result["total_backward_mm"] = float(total_backward_mm)
            result["net_moved_mm"] = float(net_moved_mm)
            print("[POST-HIT][LOCK] safe lock found at initial frame; no carriage movement needed.")
            return result

        direction, direction_reason = _border_direction(selected, status)
        result["reason"] = direction_reason
        print(f"[POST-HIT] initial frame not safe: {direction_reason}")
    else:
        selected = None
        status = {"status": "NO_INITIAL_FRAME"}
        direction = +1
        direction_reason = "NO_INITIAL_FRAME_FORWARD_SEARCH"
        result["reason"] = direction_reason

    # 1) Bidirectional recovery/search loop.

    while True:
        if direction == 0:
            result["reason"] = direction_reason
            break

        if direction > 0:
            if total_forward_mm >= UNKNOWN_FORWARD_MAX_MM:
                result["reason"] = "FORWARD_SEARCH_LIMIT_REACHED"
                break

            step_mm = min(EXACT_POST_HIT_STEP_MM, UNKNOWN_FORWARD_MAX_MM - total_forward_mm)
            print(f"[POST-HIT] forward search step {step_mm:.1f} mm ({direction_reason})")
            stepper.move_mm(step_mm, pps=SCAN_PPS)
            total_forward_mm += step_mm
            net_moved_mm += step_mm
            movement_label = "forward"

        else:
            if total_backward_mm >= BACKWARD_MAX_MM:
                result["reason"] = "BACKWARD_RECOVERY_LIMIT_REACHED"
                break

            step_mm = min(EXACT_POST_HIT_BACKTRACK_MM, BACKWARD_MAX_MM - total_backward_mm)
            print(f"[POST-HIT] backward recovery step {step_mm:.1f} mm ({direction_reason})")
            stepper.move_mm(-step_mm, pps=SCAN_PPS)
            total_backward_mm += step_mm
            net_moved_mm -= step_mm
            movement_label = "backward"

        result["total_forward_mm"] = float(total_forward_mm)
        result["total_backward_mm"] = float(total_backward_mm)
        result["net_moved_mm"] = float(net_moved_mm)
        time.sleep(EXACT_POST_HIT_SETTLE_S)

        attempt_idx += 1
        frame = _exact_capture_frame(cap, flush_n=EXACT_POST_MOVE_FLUSH_FRAMES)

        if frame is None:
            result["frames"].append({
                "index": int(attempt_idx),
                "captured": False,
                "moved_mm": float(net_moved_mm),
                "movement_direction": movement_label,
                "reason": "camera_read_failed",
            })
            result["reason"] = "camera_read_failed"
            continue

        sign = "p" if net_moved_mm >= 0 else "m"
        label = f"post_hit_find_{attempt_idx:02d}_{movement_label}_net_{sign}{abs(int(round(net_moved_mm)))}mm"

        selected, status, locked = _record_and_maybe_lock(
            frame=frame,
            label=label,
            moved_mm=net_moved_mm,
            movement_direction=movement_label,
            initial=False,
        )

        if locked:
            if movement_label == "backward":
                result["reason"] = "SAFE_LOCK_FOUND_AFTER_BACKWARD_RECOVERY"
            else:
                result["reason"] = "SAFE_LOCK_FOUND_AFTER_FORWARD_SEARCH"
            result["total_forward_mm"] = float(total_forward_mm)
            result["total_backward_mm"] = float(total_backward_mm)
            result["net_moved_mm"] = float(net_moved_mm)
            print(
                f"[POST-HIT][LOCK] safe lock found after {movement_label}; "
                f"net={net_moved_mm:+.1f} mm, forward={total_forward_mm:.1f} mm, backward={total_backward_mm:.1f} mm"
            )
            return result

        direction, direction_reason = _border_direction(selected, status)
        result["reason"] = direction_reason

    result["locked"] = False
    result["total_forward_mm"] = float(total_forward_mm)
    result["total_backward_mm"] = float(total_backward_mm)
    result["net_moved_mm"] = float(net_moved_mm)

    if result["reason"] is None:
        result["reason"] = "POST_HIT_SAFE_LOCK_NOT_FOUND"

    print(
        f"[POST-HIT][FAIL] {result['reason']} "
        f"net={net_moved_mm:+.1f} mm, forward={total_forward_mm:.1f} mm, backward={total_backward_mm:.1f} mm"
    )
    return result

# LOCK-AWARE X ALIGNMENT

def _exact_align_with_plant_lock(
    cap,
    arm,
    stepper,
    arm_state,
    out_dir: Path,
    target_frac,
    initial_lock,
    expected_zone=None,
    max_iters=MAX_ALIGN_ITERS_MAIN,
    max_step_x_mm=EXACT_DEFAULT_MAX_STEP_X_MM,
    ray_limit_mm=RAY_LIMIT_MM_MAIN,
    lock_max_dist_px=EXACT_DEFAULT_LOCK_MAX_DIST_PX,
    ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
    gui=True,
):
    result = {
        "attempted": True,
        "mode": "post_hit_lock_x_alignment",
        "aligned": False,
        "stopped_reason": None,
        "target_frac": {"x": float(target_frac[0]), "y": float(target_frac[1])},
        "expected_zone": expected_zone,
        "tolerance_mm": {"x": EXACT_TOL_MM_X},
        "max_step_x_mm": float(max_step_x_mm),
        "lock_max_dist_px": float(lock_max_dist_px),
        "ambiguous_delta": float(ambiguous_delta),
        "iterations": 0,
        "final_dx_mm": None,
        "final_dy_proxy_mm": None,
        "fallback_used": False,
        "ray_state": {"offset_mm": 0.0},
        "plant_lock_start": _exact_json_safe(initial_lock),
        "plant_lock_history": [],
        "iteration_metrics": [],
        "raw_images": [],
        "debug_images": [],
        "mask_images": [],
    }

    if initial_lock is None or not initial_lock.get("locked"):
        result["stopped_reason"] = "NO_INITIAL_LOCK"
        return result

    ray_state = {"offset_mm": 0.0}
    plant_lock = dict(initial_lock)

    for i in range(1, max_iters + 1):
        result["iterations"] = i

        frame = _exact_capture_frame(cap, flush_n=EXACT_POST_MOVE_FLUSH_FRAMES)

        if frame is None:
            print(f"[ALIGN][WARN] frame read failed iter={i}")
            time.sleep(SETTLE_S)
            continue

        selected, status, vis, mask_full, metrics = _exact_analyse_frame_full(
            frame=frame,
            target_frac=target_frac,
            plant_lock=plant_lock,
            expected_zone=expected_zone,
            lock_max_dist_px=lock_max_dist_px,
            ambiguous_delta=ambiguous_delta,
            allow_side_border=False,
        )

        label = f"align_iter_{i:02d}"
        paths = _exact_save_analysis_outputs(out_dir, label, frame, vis, mask_full, metrics)

        metrics["iteration"] = int(i)
        metrics.update(paths)

        result["iteration_metrics"].append(_exact_json_safe(metrics))
        result["raw_images"].append(paths["raw_image"])
        result["debug_images"].append(paths["debug_image"])
        result["mask_images"].append(paths["mask_image"])

        if gui:
            cv2.imshow("PLANT LOCK ALIGNMENT - press q to stop", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                result["stopped_reason"] = "USER_STOPPED"
                break

        if selected is None:
            result["stopped_reason"] = status["status"]
            print(f"[{i}] no selected component: {status['status']}")
            break

        if status["status"] in ("AMBIGUOUS_TARGET", "LOCK_LOST", "NO_SAFE_COMPONENT"):
            result["stopped_reason"] = status["status"]
            print(f"[{i}] {status['status']}: {status['reason']}")
            break

        if status["status"] != "SELECTED":
            result["stopped_reason"] = status["status"]
            print(f"[{i}] stopped: {status}")
            break

        sc = selected["selected_center"]
        fr = selected["framing"]
        border = selected["border"]

        dx_mm = float(sc["dx_mm"])
        dy_proxy_mm = float(sc["dy_proxy_mm"])

        result["final_dx_mm"] = dx_mm
        result["final_dy_proxy_mm"] = dy_proxy_mm

        x_ok = abs(dx_mm) <= EXACT_TOL_MM_X
        framing_ok = bool(fr["framing_ok"])

        print(
            f"[{i}] id={selected['id']} "
            f"source={sc.get('source')} "
            f"dx={dx_mm:+.1f}mm dyProxy={dy_proxy_mm:+.1f}mm "
            f"score={selected['score']:.3f} "
            f"border L/R/T/B={border['left']}/{border['right']}/{border['top']}/{border['bottom']} "
            f"margins L/R/T/B={fr['left_margin_px']}/{fr['right_margin_px']}/{fr['top_margin_px']}/{fr['bottom_margin_px']} "
            f"x_ok={x_ok} framing_ok={framing_ok}"
        )

        if selected["side_border"]:
            result["stopped_reason"] = "SIDE_BORDER_PARTIAL_TARGET"
            print(f"[{i}] side-border target blocked before lock update/movement.")
            break

        plant_lock = _exact_create_or_update_lock(
            plant_lock,
            selected,
            iteration=i,
        )

        result["plant_lock_history"].append(_exact_json_safe(plant_lock))

        if x_ok and framing_ok:
            result["aligned"] = True
            result["stopped_reason"] = "SUCCESS"
            print(f"[ALIGN] x + framing success at iter={i}")
            break

        if x_ok and not framing_ok:
            result["stopped_reason"] = "X_OK_FRAMING_NOT_OK"
            print("[ALIGN] X ok, framing not ok. Depth correction is not applied in this test.")
            break

        if not x_ok:
            dx_step = float(np.clip(dx_mm, -max_step_x_mm, max_step_x_mm))

            if abs(dx_step) >= MIN_STEP_MM:
                print(f"[ALIGN-X] dx_step={dx_step:+.1f} mm")

                fallback_used = move_arm_base_mm(
                    arm=arm,
                    arm_state=arm_state,
                    dx_mm=-dx_step,
                    stepper=stepper,
                    ray_state=ray_state,
                    ray_limit_mm=ray_limit_mm,
                )

                if fallback_used:
                    result["fallback_used"] = True

        time.sleep(SETTLE_S)

    if result["stopped_reason"] is None:
        result["stopped_reason"] = "MAX_ITERS_REACHED"

    result["ray_state"] = _exact_json_safe(ray_state)
    result["plant_lock_final"] = _exact_json_safe(plant_lock)

    return result

# CAPTURE + ANALYSE

def _exact_capture_and_analyse(
    cap,
    out_dir: Path,
    label: str,
    target_frac,
    plant_lock=None,
    expected_zone=None,
    lock_max_dist_px=EXACT_DEFAULT_LOCK_MAX_DIST_PX,
    ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
    gui=True,
    wait_ms=500,
):
    frame = _exact_capture_frame(cap, flush_n=EXACT_POST_MOVE_FLUSH_FRAMES)

    if frame is None:
        return {
            "captured": False,
            "reason": "camera_read_failed",
        }

    selected, status, vis, mask_full, metrics = _exact_analyse_frame_full(
        frame=frame,
        target_frac=target_frac,
        plant_lock=plant_lock,
        expected_zone=expected_zone,
        lock_max_dist_px=lock_max_dist_px,
        ambiguous_delta=ambiguous_delta,
        allow_side_border=False,
    )

    paths = _exact_save_analysis_outputs(out_dir, label, frame, vis, mask_full, metrics)

    if gui:
        cv2.imshow(label, vis)
        cv2.waitKey(wait_ms)

    return {
        "captured": True,
        **paths,
        "metrics": _exact_json_safe(metrics),
    }

# TEST EXTENSION: EXACT ADAPTIVE CORE WRAPPERS FOR CENTER_AND_SHOOT

# This version intentionally uses the same centre-selection logic as the
# working find_center_motion_test.py / center_test.py upload. Do not replace it
# with the earlier simplified adaptive_analyse_frame implementation.

ADAPTIVE_TARGET_FRAC_X = EXACT_DEFAULT_TARGET_X
ADAPTIVE_TARGET_FRAC_Y = EXACT_DEFAULT_TARGET_Y
ADAPTIVE_TOL_MM_X = EXACT_TOL_MM_X
ADAPTIVE_MAX_STEP_X_MM = EXACT_DEFAULT_MAX_STEP_X_MM
ADAPTIVE_LOCK_MAX_DIST_PX = EXACT_DEFAULT_LOCK_MAX_DIST_PX
ADAPTIVE_POST_HIT_STEP_MM = EXACT_POST_HIT_STEP_MM
ADAPTIVE_POST_HIT_MAX_FORWARD_MM = EXACT_POST_HIT_MAX_FORWARD_MM
ADAPTIVE_POST_HIT_BACKTRACK_MM = EXACT_POST_HIT_BACKTRACK_MM
ADAPTIVE_POST_HIT_SETTLE_S = EXACT_POST_HIT_SETTLE_S

# Compatibility names expected by run_for_plant() / manual helper paths.
def _adaptive_json_safe(obj):
    return _exact_json_safe(obj)


def _adaptive_save_json(path: Path, payload: Dict[str, Any]) -> None:
    return _exact_save_json(path, payload)


def _adaptive_save_analysis(debug_dir: Path, label: str, frame, vis, mask_full, metrics):
    return _exact_save_analysis_outputs(debug_dir, label, frame, vis, mask_full, metrics)


def adaptive_analyse_frame(frame, plant_lock=None, target_frac=(ADAPTIVE_TARGET_FRAC_X, ADAPTIVE_TARGET_FRAC_Y), lock_max_dist_px=ADAPTIVE_LOCK_MAX_DIST_PX):
    return _exact_analyse_frame_full(
        frame=frame,
        target_frac=target_frac,
        plant_lock=plant_lock,
        expected_zone=None,
        lock_max_dist_px=lock_max_dist_px,
        ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
        allow_side_border=False,
    )


def adaptive_create_or_update_lock(lock, selected, iteration):
    return _exact_create_or_update_lock(lock, selected, iteration)


def adaptive_post_hit_find_and_lock(cap, stepper, debug_dir: Path, gui=not HEADLESS, initial_frame=None):
    return _exact_adaptive_post_hit_find_and_lock(
        cap=cap,
        stepper=stepper,
        out_dir=debug_dir,
        target_frac=(ADAPTIVE_TARGET_FRAC_X, ADAPTIVE_TARGET_FRAC_Y),
        expected_zone=None,
        lock_max_dist_px=ADAPTIVE_LOCK_MAX_DIST_PX,
        ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
        gui=gui,
        initial_frame=initial_frame,
    )


def adaptive_lock_current_position(cap, debug_dir: Path, gui=not HEADLESS):
    result = {
        "attempted": True,
        "locked": False,
        "reason": None,
        "mode": "manual_current_position_lock",
        "plant_lock": None,
        "frames": [],
    }
    frame = _exact_capture_frame(cap, flush_n=EXACT_POST_MOVE_FLUSH_FRAMES)
    if frame is None:
        result["reason"] = "camera_read_failed"
        return result

    selected, status, vis, mask_full, metrics = _exact_analyse_frame_full(
        frame=frame,
        target_frac=(ADAPTIVE_TARGET_FRAC_X, ADAPTIVE_TARGET_FRAC_Y),
        plant_lock=None,
        expected_zone=None,
        lock_max_dist_px=ADAPTIVE_LOCK_MAX_DIST_PX,
        ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
        allow_side_border=False,
    )
    paths = _exact_save_analysis_outputs(debug_dir, "manual_current_lock", frame, vis, mask_full, metrics)
    if gui:
        cv2.imshow("MANUAL CURRENT SAFE LOCK", vis)
        cv2.waitKey(500)

    result["frames"].append(_exact_json_safe({
        "index": 1,
        "captured": True,
        "selection_status": status,
        "selected_component": ({k: v for k, v in selected.items() if k != "contour_frame"} if selected is not None else None),
        **paths,
    }))

    if selected is not None and status.get("status") == "SELECTED" and not selected.get("side_border"):
        lock = _exact_create_or_update_lock(None, selected, 1)
        result["locked"] = True
        result["reason"] = "SAFE_LOCK_AT_MANUAL_CURRENT_POSITION"
        result["plant_lock"] = _exact_json_safe(lock)
    else:
        result["reason"] = status.get("status", "NO_SAFE_COMPONENT")
    return result


def adaptive_align_with_lock(cap, arm, stepper, arm_state, debug_dir: Path, initial_lock, gui=not HEADLESS):
    result = _exact_align_with_plant_lock(
        cap=cap,
        arm=arm,
        stepper=stepper,
        arm_state=arm_state,
        out_dir=debug_dir,
        target_frac=(ADAPTIVE_TARGET_FRAC_X, ADAPTIVE_TARGET_FRAC_Y),
        initial_lock=initial_lock,
        expected_zone=None,
        max_iters=MAX_ALIGN_ITERS_MAIN,
        max_step_x_mm=ADAPTIVE_MAX_STEP_X_MM,
        ray_limit_mm=RAY_LIMIT_MM_MAIN,
        lock_max_dist_px=ADAPTIVE_LOCK_MAX_DIST_PX,
        ambiguous_delta=EXACT_DEFAULT_AMBIGUOUS_DELTA,
        gui=gui,
    )
    # center_and_shoot.run_for_plant expects failure_code semantics.
    if result.get("aligned"):
        result["failure_code"] = None
    else:
        result["failure_code"] = result.get("failure_code") or ACQ_E02
    if "lost_during_alignment" not in result:
        result["lost_during_alignment"] = not bool(result.get("aligned"))
    return result

# MAIN SINGLE-PLANT FLOW

def run_for_plant(
    arm: Arm,
    stepper: Stepper,
    cap: cv2.VideoCapture,
    section_id: int,
    plant_index: int,
    plant_dir: Path,
    session_id: str,
    session_type: str,
    linked_previous_session_id: Optional[str] = None,
    linked_previous_plant_record_id: Optional[str] = None,
    expected_zone: Optional[str] = None,
) -> Dict[str, Any]:
    plant_dir = Path(plant_dir)
    plant_dir.mkdir(parents=True, exist_ok=True)

    ts_tag = ts_tag_now()

    ctx = build_event_context(
        session_id=session_id,
        session_type=session_type,
        section_id=section_id,
        plant_index=plant_index,
        ts_tag=ts_tag,
        linked_previous_session_id=linked_previous_session_id,
        linked_previous_plant_record_id=linked_previous_plant_record_id,
        expected_zone=expected_zone,
    )

    plant_id = ctx.plant_id
    file_prefix = f"{plant_id}_{ts_tag}"

    result = {
        "ctx": ctx,
        "artifacts": {
            "images": {"center": None, "right": None, "left": None},
            "masks": {"center": None, "right": None, "left": None, "roi_debug": None},
            "preview_images": {"center": None, "right": None, "left": None},
            "sensors_json": None,
            "excel_path": None,
            "event_json": None,
        },
        "capture_summary": {
            "candidate_hit": False,
            "verification_ok": False,
            "alignment_ok": False,
            "tof_ok": False,
            "multiview_status_code": None,
            "capture_ok": False,
            "quality_gate_ok": None,
            "quality_gate_decision": None,
            "capture_phase_status": "PENDING",
            "capture_phase_code": None,
        },
    }

    print(f"[RUN] Section={section_id}, Plant={plant_index} ({plant_id}), event={ctx.event_id}")

    state_idx = start_state(ctx, STATE_PLANT_EVENT_START)

    current_base = arm.get_last_pulse(0)

    if current_base is None:
        current_base = PLANT_POSITIONS[0]

    try:
        pos = dict(PLANT_POSITIONS)
        pos[0] = current_base
        initial_plant_time_ms = (
            SECTION2_PLANT_POSE_TIME_MS
            if int(section_id) == 2
            else 800
        )
        arm.goto_us(pos, time_ms=initial_plant_time_ms)
        time.sleep(0.4)

        end_state(ctx, state_idx, status="SUCCESS", code=None, details={"reason": "plant_pose_ready"})

    except Exception as exc:
        end_state(
            ctx,
            state_idx,
            status="FAILED",
            code=ACQ_E02,
            details={"reason": f"plant_pose_restore_failed: {exc}"},
        )

        ctx.final_status = {
            "status": "PROVISIONAL",
            "code": ACQ_E02,
            "details": {"capture_phase_status": "FAILED", "resolved_by_main": False},
        }

        ctx.end_time = utc_now_iso()
        return result

    arm_state = {
        "base": current_base,
        "shoulder": PLANT_POSITIONS[1],
        "elbow": PLANT_POSITIONS[2],
        "wrist_pitch": PLANT_POSITIONS[3],
    }

    state_idx = start_state(ctx, STATE_SCAN_ACTIVE)
    ctx.position_summary["scan_start"] = make_position_snapshot(
        stepper=stepper,
        arm=arm,
        stage="SCAN_START",
    )

    try:
        stepper.scan_start(pps=SCAN_PPS)
        print("[RUN] Scan started.")

        min_active_time = 0.0 if plant_index == 1 else 1.0

        catch_result = catch_next_plant(
            cap,
            show_debug=not HEADLESS,
            timeout_s=60,
            min_active_time_s=min_active_time,
            return_evaluation=True,
        )

        stepper.scan_stop()

    except Exception as exc:
        try:
            stepper.scan_stop()
        except Exception:
            pass

        end_state(
            ctx,
            state_idx,
            status="FAILED",
            code=ACQ_E01,
            details={"reason": f"scan_exception: {exc}"},
        )

        ctx.candidate_metrics = {
            "hit_detected": False,
            "hit_center": None,
            "hit_r_ins_px": None,
            "hit_vf": None,
            "verification_mode": "PHASE_1_PASS_THROUGH",
            "verification_result": "REJECTED",
            "verification_code": CV_R05,
            "frame_evaluation": {
                "accepted": False,
                "code": CV_R05,
                "reason": "scan_exception",
                "metrics": {},
                "temporal_state": {},
            },
        }

        result["capture_summary"]["capture_phase_status"] = "FAILED"
        result["capture_summary"]["capture_phase_code"] = PL_E01

        ctx.final_status = {
            "status": "PROVISIONAL",
            "code": PL_E01,
            "details": {"capture_phase_status": "FAILED", "resolved_by_main": False},
        }

        ctx.end_time = utc_now_iso()
        return result

    hit, info, evaluation = catch_result

    if not hit:
        reject_code = evaluation.get("code", CV_R01)
        reject_reason = evaluation.get("reason", "no_candidate")

        end_state(
            ctx,
            state_idx,
            status="FAILED",
            code=ACQ_E01,
            details={"reason": reject_reason},
        )

        metrics = evaluation.get("metrics", {})
        center = metrics.get("center")

        ctx.candidate_metrics = {
            "hit_detected": False,
            "hit_center": center,
            "hit_r_ins_px": metrics.get("r_ins_px"),
            "hit_vf": metrics.get("vf"),
            "verification_mode": evaluation.get("verification_mode", "PHASE_1_RULE_BASED"),
            "verification_result": "REJECTED",
            "verification_code": reject_code,
            "frame_evaluation": evaluation,
        }

        result["capture_summary"]["candidate_hit"] = False
        result["capture_summary"]["verification_ok"] = False
        result["capture_summary"]["capture_phase_status"] = "FAILED"
        result["capture_summary"]["capture_phase_code"] = PL_E01

        ctx.final_status = {
            "status": "PROVISIONAL",
            "code": PL_E01,
            "details": {"capture_phase_status": "FAILED", "resolved_by_main": False},
        }

        ctx.end_time = utc_now_iso()
        return result

    (cx_hit, cy_hit), r_ins_hit, vf_hit, frame_hit = info

    ctx.position_summary["candidate_hit"] = make_position_snapshot(
        stepper=stepper,
        arm=arm,
        stage="CANDIDATE_HIT",
    )

    end_state(ctx, state_idx, status="SUCCESS", code=None, details={"reason": "candidate_hit"})
    result["capture_summary"]["candidate_hit"] = True

    ctx.candidate_metrics = {
        "hit_detected": True,
        "hit_center": {"x": cx_hit, "y": cy_hit},
        "hit_r_ins_px": r_ins_hit,
        "hit_vf": vf_hit,
        "verification_mode": evaluation.get("verification_mode", "PHASE_1_RULE_BASED"),
        "verification_result": "PENDING",
        "verification_code": None,
        "frame_evaluation": evaluation,
    }

    print(f"[RUN][HIT] center=({cx_hit},{cy_hit}) r_ins={r_ins_hit:.1f}px VF={vf_hit*100:.1f}%")

    roi_mask_path = save_roi_mask_debug(frame_hit, plant_dir, plant_id, ts_tag)
    result["artifacts"]["masks"]["roi_debug"] = str(roi_mask_path) if roi_mask_path else None

    state_idx = start_state(ctx, STATE_CANDIDATE_VERIFICATION)

    adaptive_debug_dir = plant_dir / f"{file_prefix}_adaptive_debug"
    adaptive_debug_dir.mkdir(parents=True, exist_ok=True)

    adaptive_lock_result = adaptive_post_hit_find_and_lock(
        cap=cap,
        stepper=stepper,
        debug_dir=adaptive_debug_dir,
        gui=not HEADLESS,
        initial_frame=frame_hit,
    )

    ctx.candidate_metrics["adaptive_post_hit_lock"] = adaptive_lock_result
    ctx.position_summary["post_hit_lock"] = make_position_snapshot(
        stepper=stepper,
        arm=arm,
        stage="POST_HIT_LOCK_COMPLETE" if adaptive_lock_result.get("locked") else "POST_HIT_LOCK_FAILED",
    )

    if adaptive_lock_result.get("locked"):
        ctx.candidate_metrics["verification_mode"] = "ADAPTIVE_POST_HIT_SAFE_LOCK"
        ctx.candidate_metrics["verification_result"] = "VERIFIED"
        ctx.candidate_metrics["verification_code"] = None
        result["capture_summary"]["verification_ok"] = True
        end_state(ctx, state_idx, status="SUCCESS", code=None, details={"reason": adaptive_lock_result.get("reason"), "adaptive_total_forward_mm": adaptive_lock_result.get("total_forward_mm")})
    else:
        ctx.candidate_metrics["verification_mode"] = "ADAPTIVE_POST_HIT_SAFE_LOCK"
        ctx.candidate_metrics["verification_result"] = "REJECTED"
        ctx.candidate_metrics["verification_code"] = ACQ_E02
        result["capture_summary"]["verification_ok"] = False
        end_state(ctx, state_idx, status="FAILED", code=ACQ_E02, details={"reason": adaptive_lock_result.get("reason")})

    state_idx = start_state(ctx, STATE_VISUAL_ALIGNMENT)

    ray_state_main = {"offset_mm": 0.0}

    carriage_target_result = None

    if adaptive_lock_result.get("locked"):
        carriage_target_result = center_locked_plant_with_carriage(
            cap=cap,
            stepper=stepper,
            plant_lock=adaptive_lock_result.get("plant_lock"),
            plant_dir=plant_dir,
            file_prefix=file_prefix,
            analyse_frame_func=adaptive_analyse_frame,
            update_lock_func=adaptive_create_or_update_lock,
            capture_frame_func=_exact_capture_frame,
            section_id=section_id,
            pps=ALIGN_PPS,
            gui=not HEADLESS,
        )

        ctx.candidate_metrics["carriage_targeting"] = carriage_target_result

        if carriage_target_result.get("plant_lock_final"):
            adaptive_lock_result["plant_lock"] = carriage_target_result["plant_lock_final"]

        alignment_result = adaptive_align_with_lock(
            cap=cap,
            arm=arm,
            stepper=stepper,
            arm_state=arm_state,
            debug_dir=adaptive_debug_dir,
            initial_lock=adaptive_lock_result.get("plant_lock"),
            gui=not HEADLESS,
        )
        alignment_result["carriage_targeting"] = carriage_target_result
    else:
        alignment_result = {
            "attempted": False,
            "aligned": False,
            "iterations": 0,
            "final_dx_mm": None,
            "final_dy_mm": None,
            "fallback_used": False,
            "failure_code": ACQ_E02,
            "lost_during_alignment": True,
            "stopped_reason": "NO_ADAPTIVE_LOCK",
            "carriage_targeting": None,
        }

    ctx.alignment_summary = alignment_result
    result["capture_summary"]["alignment_ok"] = alignment_result["aligned"]

    if alignment_result["aligned"]:
        try:
            recentered = recenter_ray_after_alignment(
                cap=cap,
                arm=arm,
                stepper=stepper,
                arm_state=arm_state,
                ray_state_main=ray_state_main,
            )

            if recentered:
                ctx.alignment_summary["fallback_used"] = ctx.alignment_summary["fallback_used"] or True

        except Exception as exc:
            print("[RUN][WARN] recenter_ray_after_alignment failed:", exc)

        end_state(
            ctx,
            state_idx,
            status="SUCCESS",
            code=None,
            details={
                "reason": "aligned",
                "fallback_used": bool(ctx.alignment_summary.get("fallback_used", False)),
            },
        )

    else:
        end_state(ctx, state_idx, status="FAILED", code=ACQ_E02, details={"reason": "alignment_failed"})

    state_idx = start_state(ctx, STATE_CENTER_DISTANCE_ALIGNMENT)

    if alignment_result["aligned"]:
        tof_result = align_distance_with_tof(arm, cap=cap, plant_lock=adaptive_lock_result.get("plant_lock"))
        enforce_safe_distance(cap, arm)
    else:
        tof_result = {
            "attempted": False,
            "aligned": False,
            "target_mm": TOF_TARGET_MM,
            "tolerance_mm": TOF_TOL_MM,
            "final_distance_mm": None,
            "iterations": 0,
            "total_move_mm": 0.0,
            "failure_code": ACQ_E03,
            "visual_guard_enabled": bool(TOF_REQUIRE_PLANT_VISIBLE),
            "visual_guard_failed": False,
            "visual_guard_last": None,
        }

    ctx.tof_summary = tof_result
    result["capture_summary"]["tof_ok"] = tof_result["aligned"]

    if tof_result["aligned"]:
        end_state(ctx, state_idx, status="SUCCESS", code=None, details={"reason": "distance_aligned"})
    else:
        end_state(
            ctx,
            state_idx,
            status="FAILED",
            code=ACQ_E03,
            details={"reason": "distance_alignment_failed"},
        )

    state_idx = start_state(ctx, STATE_MULTI_VIEW_CAPTURE)

    if tof_result.get("aligned"):
        # Keep the successful TOF-aligned pose for the center capture.
        # capture_multiview() builds its center pose from arm_state, so refresh
        # arm_state from the arm's latest commanded pulse values.
        arm_state["base"] = arm.get_last_pulse(0) or current_base
        arm_state["shoulder"] = arm.get_last_pulse(1) or PLANT_POSITIONS[1]
        arm_state["elbow"] = arm.get_last_pulse(2) or PLANT_POSITIONS[2]
        arm_state["wrist_pitch"] = arm.get_last_pulse(3) or PLANT_POSITIONS[3]
        print("[RUN] TOF aligned -> keeping TOF pose for center capture")

    else:
        print("[RUN][WARN] TOF not aligned -> fallback capture from PLANT pose")

        try:
            pos = dict(PLANT_POSITIONS)
            pos[0] = current_base
            fallback_plant_time_ms = (
                SECTION2_PLANT_POSE_TIME_MS
                if int(section_id) == 2
                else DEFAULT_PLANT_POSE_TIME_MS
            )
            arm.goto_us(pos, time_ms=fallback_plant_time_ms)
            time.sleep(0.5)

            arm_state["base"] = current_base
            arm_state["shoulder"] = PLANT_POSITIONS[1]
            arm_state["elbow"] = PLANT_POSITIONS[2]
            arm_state["wrist_pitch"] = PLANT_POSITIONS[3]

        except Exception as exc:
            print("[RUN][WARN] fallback PLANT pose failed:", exc)

    capture_result = capture_multiview(
        cap=cap,
        arm=arm,
        stepper=stepper,
        arm_state=arm_state,
        plant_dir=plant_dir,
        file_prefix=file_prefix,
        section_id=section_id,
        debug=False,
    )

    result["artifacts"]["images"] = capture_result["images"]
    result["artifacts"]["masks"]["center"] = capture_result["masks"]["center"]
    result["artifacts"]["masks"]["right"] = capture_result["masks"]["right"]
    result["artifacts"]["masks"]["left"] = capture_result["masks"]["left"]
    result["artifacts"]["preview_images"] = capture_result["preview_images"]

    if result["artifacts"]["masks"]["roi_debug"] is None:
        result["artifacts"]["masks"]["roi_debug"] = capture_result["masks"]["roi_debug"]

    ctx.multiview_summary = capture_result["multiview_summary"]
    ctx.position_summary["center_capture"] = capture_result["multiview_summary"].get(
        "center_capture_position"
    )

    quality_input_images = {
        view_name: (
            capture_result["preview_images"].get(view_name)
            or capture_result["images"].get(view_name)
        )
        for view_name in ("center", "right", "left")
    }
    quality_result = evaluate_multiview_quality(quality_input_images)
    ctx.preview_metrics = quality_result

    ctx.multiview_summary["quality_gate_enabled"] = True
    ctx.multiview_summary["quality_decision_mode"] = "RULE_BASED_LOGGING_ONLY"
    ctx.multiview_summary["quality_gate_version"] = quality_result.get("quality_gate_version")
    ctx.multiview_summary["quality_final_decision"] = quality_result.get("final_decision")
    ctx.multiview_summary["quality_usable_view_count"] = quality_result.get("usable_view_count", 0)
    ctx.multiview_summary["quality_rejected_views"] = quality_result.get("rejected_views", [])

    for view_name, view_quality in quality_result.get("views", {}).items():
        ctx.multiview_summary[f"{view_name}_quality_label"] = view_quality.get("label")
        ctx.multiview_summary[f"{view_name}_quality_usable"] = bool(view_quality.get("usable", False))
        ctx.multiview_summary[f"{view_name}_quality_code"] = view_quality.get("code")
        ctx.multiview_summary[f"{view_name}_quality_reason"] = view_quality.get("reason")

    result["capture_summary"]["quality_gate_ok"] = (
        quality_result.get("final_decision") in ("ACCEPT", "ACCEPT_WITH_WARNINGS")
    )
    result["capture_summary"]["quality_gate_decision"] = quality_result.get("final_decision")
    result["capture_summary"]["multiview_status_code"] = ctx.multiview_summary["status_code"]

    print(
        "[QUALITY] decision={decision} usable_views={usable} rejected={rejected}".format(
            decision=quality_result.get("final_decision"),
            usable=quality_result.get("usable_view_count"),
            rejected=quality_result.get("rejected_views"),
        )
    )

    center_ok = ctx.multiview_summary["center_captured"]
    right_ok = ctx.multiview_summary["right_captured"]
    left_ok = ctx.multiview_summary["left_captured"]

    if center_ok or right_ok or left_ok:
        result["capture_summary"]["capture_ok"] = True

    if ctx.multiview_summary["status_code"] is not None:
        end_state(
            ctx,
            state_idx,
            status="SUCCESS",
            code=ctx.multiview_summary["status_code"],
            details={"reason": "multiview_completed"},
        )
    else:
        end_state(
            ctx,
            state_idx,
            status="FAILED",
            code=PL_E06,
            details={"reason": "no_valid_multiview_output"},
        )

    try:
        print("[RUN][ARM] -> PLANT (end of plant cycle)")
        pos = dict(PLANT_POSITIONS)
        pos[0] = current_base
        end_plant_time_ms = (
            SECTION2_PLANT_POSE_TIME_MS
            if int(section_id) == 2
            else 800
        )
        arm.goto_us(pos, time_ms=end_plant_time_ms)

    except Exception as exc:
        print("[RUN][WARN] end-of-cycle PLANT return failed:", exc)

    capture_phase_status = "FAILED"
    capture_phase_code = None

    if not result["capture_summary"]["candidate_hit"]:
        capture_phase_status = "FAILED"
        capture_phase_code = PL_E01

    elif not result["capture_summary"]["verification_ok"]:
        capture_phase_status = "FAILED"
        capture_phase_code = PL_E02

    elif not result["capture_summary"]["capture_ok"]:
        capture_phase_status = "FAILED"
        capture_phase_code = PL_E06

    elif result["capture_summary"]["capture_ok"]:
        if (
            result["capture_summary"]["alignment_ok"]
            and result["capture_summary"]["tof_ok"]
            and ctx.multiview_summary.get("status_code") == MV_S01
        ):
            capture_phase_status = "SUCCESS"
            capture_phase_code = MV_S01

        else:
            capture_phase_status = "DEGRADED"

            if ctx.multiview_summary.get("status_code") is not None:
                capture_phase_code = ctx.multiview_summary["status_code"]
            elif not result["capture_summary"]["alignment_ok"]:
                capture_phase_code = ACQ_E02
            elif not result["capture_summary"]["tof_ok"]:
                capture_phase_code = ACQ_E03
            else:
                capture_phase_code = PL_E06

    result["capture_summary"]["capture_phase_status"] = capture_phase_status
    result["capture_summary"]["capture_phase_code"] = capture_phase_code

    ctx.final_status = {
        "status": "PROVISIONAL",
        "code": capture_phase_code,
        "details": {
            "capture_phase_status": capture_phase_status,
            "resolved_by_main": False,
        },
    }

    ctx.end_time = utc_now_iso()
    return result

# TEST MANUAL CURRENT-POSITION FLOW

def run_manual_current_position(
    arm: Arm,
    stepper: Stepper,
    cap: cv2.VideoCapture,
    section_id: int,
    plant_index: int,
    plant_dir: Path,
    session_id: str,
    session_type: str,
    linked_previous_session_id: Optional[str] = None,
    linked_previous_plant_record_id: Optional[str] = None,
    expected_zone: Optional[str] = "MANUAL_CURRENT_POSITION",
) -> Dict[str, Any]:
    """
    Manual mode acquisition.
    The operator manually moves the carriage to the desired plant first.
    This function does NOT scan the rail. It locks the plant at the current camera view,
    aligns, runs ToF, and captures the normal multiview set.
    """
    plant_dir = Path(plant_dir)
    plant_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = ts_tag_now()
    ctx = build_event_context(
        session_id=session_id,
        session_type=session_type,
        section_id=section_id,
        plant_index=plant_index,
        ts_tag=ts_tag,
        linked_previous_session_id=linked_previous_session_id,
        linked_previous_plant_record_id=linked_previous_plant_record_id,
        expected_zone=expected_zone,
    )
    plant_id = ctx.plant_id
    file_prefix = f"{plant_id}_{ts_tag}"
    result = {
        "ctx": ctx,
        "artifacts": {
            "images": {"center": None, "right": None, "left": None},
            "masks": {"center": None, "right": None, "left": None, "roi_debug": None},
            "preview_images": {"center": None, "right": None, "left": None},
            "sensors_json": None,
            "excel_path": None,
            "event_json": None,
        },
        "capture_summary": {
            "candidate_hit": True,
            "verification_ok": False,
            "alignment_ok": False,
            "tof_ok": False,
            "multiview_status_code": None,
            "capture_ok": False,
            "quality_gate_ok": None,
            "quality_gate_decision": None,
            "capture_phase_status": "PENDING",
            "capture_phase_code": None,
        },
    }
    print(f"[MANUAL-RUN] Section={section_id}, Plant={plant_index} ({plant_id}), event={ctx.event_id}")

    state_idx = start_state(ctx, STATE_PLANT_EVENT_START)
    current_base = arm.get_last_pulse(0) or PLANT_POSITIONS[0]
    try:
        pos = dict(PLANT_POSITIONS)
        pos[0] = current_base
        arm.goto_us(pos, time_ms=800)
        time.sleep(0.4)
        end_state(ctx, state_idx, status="SUCCESS", code=None, details={"reason": "manual_plant_pose_ready"})
    except Exception as exc:
        end_state(ctx, state_idx, status="FAILED", code=ACQ_E02, details={"reason": f"manual_plant_pose_failed: {exc}"})
        result["capture_summary"]["capture_phase_status"] = "FAILED"
        result["capture_summary"]["capture_phase_code"] = ACQ_E02
        ctx.final_status = {"status": "PROVISIONAL", "code": ACQ_E02, "details": {"capture_phase_status": "FAILED", "resolved_by_main": False}}
        ctx.end_time = utc_now_iso()
        return result

    arm_state = {
        "base": current_base,
        "shoulder": PLANT_POSITIONS[1],
        "elbow": PLANT_POSITIONS[2],
        "wrist_pitch": PLANT_POSITIONS[3],
    }

    state_idx = start_state(ctx, STATE_CANDIDATE_VERIFICATION)
    debug_dir = plant_dir / f"{file_prefix}_manual_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    lock_result = adaptive_lock_current_position(cap=cap, debug_dir=debug_dir, gui=not HEADLESS)
    ctx.candidate_metrics = {"hit_detected": True, "manual_current_lock": lock_result, "verification_mode": "MANUAL_CURRENT_POSITION_SAFE_LOCK"}

    if lock_result.get("locked"):
        ctx.candidate_metrics["verification_result"] = "VERIFIED"
        ctx.candidate_metrics["verification_code"] = None
        result["capture_summary"]["verification_ok"] = True
        end_state(ctx, state_idx, status="SUCCESS", code=None, details={"reason": lock_result.get("reason")})
    else:
        ctx.candidate_metrics["verification_result"] = "REJECTED"
        ctx.candidate_metrics["verification_code"] = ACQ_E02
        result["capture_summary"]["verification_ok"] = False
        end_state(ctx, state_idx, status="FAILED", code=ACQ_E02, details={"reason": lock_result.get("reason")})

    state_idx = start_state(ctx, STATE_VISUAL_ALIGNMENT)
    if lock_result.get("locked"):
        alignment_result = adaptive_align_with_lock(
            cap=cap,
            arm=arm,
            stepper=stepper,
            arm_state=arm_state,
            debug_dir=debug_dir,
            initial_lock=lock_result.get("plant_lock"),
            gui=not HEADLESS,
        )
    else:
        alignment_result = {"attempted": False, "aligned": False, "failure_code": ACQ_E02, "stopped_reason": "NO_MANUAL_LOCK", "fallback_used": False}

    ctx.alignment_summary = alignment_result
    result["capture_summary"]["alignment_ok"] = bool(alignment_result.get("aligned", False))

    if alignment_result.get("aligned"):
        end_state(ctx, state_idx, status="SUCCESS", code=None, details={"reason": alignment_result.get("stopped_reason"), "fallback_used": bool(alignment_result.get("fallback_used", False))})
    else:
        end_state(ctx, state_idx, status="FAILED", code=ACQ_E02, details={"reason": alignment_result.get("stopped_reason", "alignment_failed")})

    state_idx = start_state(ctx, STATE_CENTER_DISTANCE_ALIGNMENT)
    if alignment_result.get("aligned"):
        tof_result = align_distance_with_tof(arm, cap=cap, plant_lock=lock_result.get("plant_lock"))
        enforce_safe_distance(cap, arm)
    else:
        tof_result = {"attempted": False, "aligned": False, "target_mm": TOF_TARGET_MM, "tolerance_mm": TOF_TOL_MM, "final_distance_mm": None, "iterations": 0, "total_move_mm": 0.0, "failure_code": ACQ_E03, "visual_guard_enabled": bool(TOF_REQUIRE_PLANT_VISIBLE), "visual_guard_failed": False, "visual_guard_last": None}
    ctx.tof_summary = tof_result
    result["capture_summary"]["tof_ok"] = bool(tof_result.get("aligned", False))
    end_state(ctx, state_idx, status="SUCCESS" if tof_result.get("aligned") else "FAILED", code=None if tof_result.get("aligned") else ACQ_E03, details={"reason": "distance_aligned" if tof_result.get("aligned") else "distance_alignment_failed"})

    state_idx = start_state(ctx, STATE_MULTI_VIEW_CAPTURE)
    capture_result = capture_multiview(
        cap=cap,
        arm=arm,
        stepper=stepper,
        arm_state=arm_state,
        plant_dir=plant_dir,
        file_prefix=file_prefix,
        section_id=section_id,
        debug=False,
    )
    result["artifacts"]["images"] = capture_result["images"]
    result["artifacts"]["masks"]["center"] = capture_result["masks"]["center"]
    result["artifacts"]["masks"]["right"] = capture_result["masks"]["right"]
    result["artifacts"]["masks"]["left"] = capture_result["masks"]["left"]
    result["artifacts"]["preview_images"] = capture_result["preview_images"]
    ctx.multiview_summary = capture_result["multiview_summary"]
    quality_input_images = {
        view_name: (
            capture_result["preview_images"].get(view_name)
            or capture_result["images"].get(view_name)
        )
        for view_name in ("center", "right", "left")
    }
    quality_result = evaluate_multiview_quality(quality_input_images)
    ctx.preview_metrics = quality_result
    ctx.multiview_summary["quality_gate_enabled"] = True
    ctx.multiview_summary["quality_decision_mode"] = "RULE_BASED_LOGGING_ONLY"
    ctx.multiview_summary["quality_final_decision"] = quality_result.get("final_decision")
    result["capture_summary"]["quality_gate_ok"] = quality_result.get("final_decision") in ("ACCEPT", "ACCEPT_WITH_WARNINGS")
    result["capture_summary"]["quality_gate_decision"] = quality_result.get("final_decision")
    result["capture_summary"]["multiview_status_code"] = ctx.multiview_summary.get("status_code")
    if ctx.multiview_summary.get("center_captured") or ctx.multiview_summary.get("right_captured") or ctx.multiview_summary.get("left_captured"):
        result["capture_summary"]["capture_ok"] = True
    if ctx.multiview_summary.get("status_code") is not None:
        end_state(ctx, state_idx, status="SUCCESS", code=ctx.multiview_summary.get("status_code"), details={"reason": "manual_multiview_completed"})
    else:
        end_state(ctx, state_idx, status="FAILED", code=PL_E06, details={"reason": "no_valid_manual_multiview_output"})

    if not result["capture_summary"]["capture_ok"]:
        result["capture_summary"]["capture_phase_status"] = "FAILED"
        result["capture_summary"]["capture_phase_code"] = PL_E06
    elif result["capture_summary"]["alignment_ok"] and result["capture_summary"]["tof_ok"] and ctx.multiview_summary.get("status_code") == MV_S01:
        result["capture_summary"]["capture_phase_status"] = "SUCCESS"
        result["capture_summary"]["capture_phase_code"] = MV_S01
    else:
        result["capture_summary"]["capture_phase_status"] = "DEGRADED"
        result["capture_summary"]["capture_phase_code"] = ctx.multiview_summary.get("status_code") or ACQ_E02

    ctx.final_status = {"status": "PROVISIONAL", "code": result["capture_summary"]["capture_phase_code"], "details": {"capture_phase_status": result["capture_summary"]["capture_phase_status"], "resolved_by_main": False}}
    ctx.end_time = utc_now_iso()
    return result
