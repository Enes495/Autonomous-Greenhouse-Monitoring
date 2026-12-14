#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plant_catcher.py

Purpose:
- Detect the next plant candidate during continuous rail scan.
- Apply conservative plant-acceptance rules.
- Return a stable HIT only after temporal confirmation.

Phase 1 notes:
- Existing plant-catching behavior is preserved as much as possible.
- Reject decisions are surfaced as machine-readable CV_Rxx codes.
- expected_zone enforcement is not implemented yet.
- Weak-dominance family is reserved but not actively assigned yet.

Primary public API:
- catch_next_plant(...)
- green_mask_strict(...)
- is_shadowy(...)
- mean_green_ratio(...)

Compatibility:
- Default return format remains:
      hit, info
- If return_evaluation=True:
      hit, info, evaluation
"""

import os
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from error_codes import (
    CV_R01,
    CV_R02,
    CV_R05,
    CV_R06,
    CV_R07,
)

# CONFIGURATION / CONSTANTS

HEADLESS = not bool(os.environ.get("DISPLAY"))

# Scan/HIT ROI: keep enough vertical coverage to detect entering plants,
# while excluding more ceiling/rail and pot/soil regions.
ROI_Y0_FRAC = 0.08
ROI_Y1_FRAC = 0.92

MIN_VF = 0.010
MIN_FG_PIXELS = 300
MIN_AREA = 2500.0
MIN_SOLIDITY = 0.45

MAX_FRAGMENTATION_RATIO = 3.0
MIN_GREEN_RATIO = 1.30
LARGE_CANOPY_MIN_VF = 0.12
LARGE_CANOPY_MIN_AREA = 15000.0
LARGE_CANOPY_MIN_GREEN_RATIO = 1.22
MIN_R_INS_PX = 16.0

SHADOW_GREEN_RATIO_THR = 1.18

EMA_ALPHA = 0.35
EMA_HIGH_THR = 0.62
EMA_LOW_THR = 0.38

MIN_HIT_HOLD_S = 0.22
MIN_ACTIVE_TIME_S_DEFAULT = 0.0
MAX_TIMEOUT_S_DEFAULT = 60.0

ANCHOR_STABLE_FRAMES = 4
ANCHOR_MOVE_PX_THR = 35.0

DEBUG_WINDOW_NAME = "Plant Catcher Debug"

OPEN_KERNEL = (3, 3)
CLOSE_KERNEL = (5, 5)

# BASIC MASK / METRIC HELPERS

def green_mask_strict(bgr_roi: np.ndarray) -> np.ndarray:
    """
    Conservative vegetation mask.
    Returns uint8 mask in {0, 255}.
    """
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)

    lower1 = np.array([25, 40, 20], dtype=np.uint8)
    upper1 = np.array([95, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower1, upper1)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, OPEN_KERNEL)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, CLOSE_KERNEL)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    return mask


def mean_green_ratio(bgr_roi: np.ndarray, mask: np.ndarray) -> float:
    """
    Mean green dominance ratio on masked pixels:
        G / ((R + B)/2 + eps)
    """
    fg = mask > 0
    if not np.any(fg):
        return 0.0

    roi = bgr_roi.astype(np.float32)
    b = roi[:, :, 0][fg]
    g = roi[:, :, 1][fg]
    r = roi[:, :, 2][fg]

    denom = ((r + b) * 0.5) + 1e-6
    ratio = g / denom
    return float(np.mean(ratio))


def is_shadowy(mask: np.ndarray, bgr_roi: np.ndarray) -> bool:
    """
    Heuristic shadow detector:
    returns True if the masked region is too dark overall.
    """
    fg = mask > 0
    if not np.any(fg):
        return True

    roi = bgr_roi.astype(np.float32)
    v = np.max(roi, axis=2)
    mean_v = float(np.mean(v[fg]))

    return mean_v < 45.0

# INTERNAL METRIC EXTRACTION

def _largest_contour(mask: np.ndarray):
    contours_ret = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_ret) == 2:
        contours, _ = contours_ret
    else:
        _, contours, _ = contours_ret

    if not contours:
        return None

    return max(contours, key=cv2.contourArea)


def _fragmentation_ratio(mask: np.ndarray, largest_area: float) -> float:
    contours_ret = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_ret) == 2:
        contours, _ = contours_ret
    else:
        _, contours, _ = contours_ret

    if not contours or largest_area <= 1e-6:
        return 0.0

    total_area = 0.0
    for cnt in contours:
        total_area += cv2.contourArea(cnt)

    return float(total_area / largest_area) if largest_area > 0 else 0.0


def _contour_center_and_radius(mask: np.ndarray, cnt) -> Tuple[Optional[Tuple[int, int]], float]:
    if cnt is None:
        return None, 0.0

    moments = cv2.moments(cnt)
    if moments["m00"] == 0:
        return None, 0.0

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])

    m_close = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    dist = cv2.distanceTransform(m_close, cv2.DIST_L2, 5)
    r_ins = float(dist[cy, cx])

    return (cx, cy), r_ins

# CANDIDATE EVALUATION

def evaluate_candidate_frame(
    frame: np.ndarray,
    expected_zone: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a single frame and return a structured candidate decision.

    Phase 1 active reject families:
    - CV_R01: low vegetation fraction / low mask area
    - CV_R02: fragmented mask
    - CV_R05: reserved for temporal instability at catch_next_plant level
    - CV_R06: shadow-dominant candidate
    - CV_R07: low solidity

    Not actively assigned in Phase 1:
    - CV_R03: out of expected zone
    - CV_R04: weak dominance
    """
    h, w = frame.shape[:2]
    y0 = int(h * ROI_Y0_FRAC)
    y1 = int(h * ROI_Y1_FRAC)

    roi = frame[y0:y1, :]
    mask = green_mask_strict(roi)

    fg = mask > 0
    fg_pixels = int(np.sum(fg))
    vf = float(fg_pixels / mask.size) if mask.size > 0 else 0.0

    result = {
        "verification_mode": "PHASE_1_RULE_BASED",
        "accepted": False,
        "code": None,
        "reason": None,
        "metrics": {
            "vf": vf,
            "fg_pixels": fg_pixels,
            "area": 0.0,
            "solidity": 0.0,
            "fragmentation_ratio": 0.0,
            "green_ratio": 0.0,
            "shadow": None,
            "center": None,
            "r_ins_px": 0.0,
        },
        "frame_info": {
            "roi_y0": y0,
            "roi_y1": y1,
            "frame_width": w,
            "frame_height": h,
            "expected_zone_provided": expected_zone is not None,
            "expected_zone_enforced": False,
        },
        "temporal_state": {
            "ema_score": None,
            "stable_counter": None,
            "hold_active": None,
            "hold_elapsed": None,
        },
    }

    if vf < MIN_VF or fg_pixels < MIN_FG_PIXELS:
        result["code"] = CV_R01
        result["reason"] = "low_vegetation_fraction_or_low_mask_area"
        return result

    cnt = _largest_contour(mask)
    if cnt is None:
        result["code"] = CV_R01
        result["reason"] = "no_valid_contour"
        return result

    area = float(cv2.contourArea(cnt))
    result["metrics"]["area"] = area

    if area < MIN_AREA:
        result["code"] = CV_R01
        result["reason"] = "low_mask_area"
        return result

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = (area / hull_area) if hull_area > 1e-6 else 0.0
    result["metrics"]["solidity"] = float(solidity)

    frag_ratio = _fragmentation_ratio(mask, area)
    result["metrics"]["fragmentation_ratio"] = frag_ratio

    if frag_ratio > MAX_FRAGMENTATION_RATIO:
        result["code"] = CV_R02
        result["reason"] = "fragmented_mask"
        return result

    if solidity < MIN_SOLIDITY:
        result["code"] = CV_R07
        result["reason"] = "low_solidity"
        return result

    center_roi, r_ins = _contour_center_and_radius(mask, cnt)
    result["metrics"]["r_ins_px"] = r_ins

    if center_roi is not None:
        cx_roi, cy_roi = center_roi
        result["metrics"]["center"] = {
            "x": int(cx_roi),
            "y": int(cy_roi + y0),
        }

    green_ratio = mean_green_ratio(roi, mask)
    shadow = is_shadowy(mask, roi)

    result["metrics"]["green_ratio"] = green_ratio
    result["metrics"]["shadow"] = shadow

    large_canopy = (
        vf >= LARGE_CANOPY_MIN_VF
        and area >= LARGE_CANOPY_MIN_AREA
    )
    required_green_ratio = (
        LARGE_CANOPY_MIN_GREEN_RATIO
        if large_canopy
        else MIN_GREEN_RATIO
    )

    if green_ratio < required_green_ratio:
        result["code"] = CV_R06
        result["reason"] = "weak_green_dominance"
        return result

    if shadow and green_ratio < SHADOW_GREEN_RATIO_THR:
        result["code"] = CV_R06
        result["reason"] = "shadow_dominant_candidate"
        return result

    if r_ins < MIN_R_INS_PX and area < (MIN_AREA * 2.0):
        result["code"] = CV_R01
        result["reason"] = "candidate_too_small_or_thin"
        return result

    if center_roi is None:
        result["code"] = CV_R01
        result["reason"] = "center_estimation_failed"
        return result

    result["accepted"] = True
    result["code"] = None
    result["reason"] = "candidate_accepted"
    return result

# VISUALIZATION

def _make_debug_view(frame: np.ndarray, evaluation: Dict[str, Any], ema_score: float, hold_active: bool) -> np.ndarray:
    vis = frame.copy()

    h, w = frame.shape[:2]
    y0 = evaluation["frame_info"]["roi_y0"]
    y1 = evaluation["frame_info"]["roi_y1"]

    cv2.rectangle(vis, (0, y0), (w - 1, y1 - 1), (0, 255, 255), 1)

    accepted = bool(evaluation["accepted"])
    color = (0, 255, 0) if accepted else (0, 0, 255)

    center = evaluation["metrics"]["center"]
    if center is not None:
        cx = int(center["x"])
        cy = int(center["y"])
        r_ins = max(5, int(evaluation["metrics"]["r_ins_px"]))
        cv2.circle(vis, (cx, cy), 6, color, -1)
        cv2.circle(vis, (cx, cy), r_ins, color, 2)

    text_lines = [
        f"accepted={accepted}",
        f"code={evaluation['code']}",
        f"reason={evaluation['reason']}",
        f"vf={evaluation['metrics']['vf']:.4f}",
        f"fg={evaluation['metrics']['fg_pixels']}",
        f"area={evaluation['metrics']['area']:.1f}",
        f"solidity={evaluation['metrics']['solidity']:.3f}",
        f"frag={evaluation['metrics']['fragmentation_ratio']:.2f}",
        f"gr={evaluation['metrics']['green_ratio']:.2f}",
        f"r_ins={evaluation['metrics']['r_ins_px']:.1f}",
        f"ema={ema_score:.2f}",
        f"stable={evaluation['temporal_state'].get('stable_counter')}",
        f"hold={hold_active}",
    ]
    y_text = 22
    for line in text_lines:
        cv2.putText(
            vis,
            line,
            (10, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
        y_text += 20

    return vis

# MAIN TEMPORAL GATE

def catch_next_plant(
    cap,
    show_debug: bool = False,
    timeout_s: float = MAX_TIMEOUT_S_DEFAULT,
    min_active_time_s: float = MIN_ACTIVE_TIME_S_DEFAULT,
    return_evaluation: bool = False,
):
    """
    Scan frames until a temporally stable plant HIT is produced.

    Returns by default:
        hit, info

    Where:
        hit: bool
        info: ((cx, cy), r_ins_px, vf, frame) or None

    If return_evaluation=True:
        hit, info, evaluation

    evaluation includes:
    - frame-level acceptance / reject result
    - compact temporal gate state
    """
    t0 = time.time()

    ema_score = 0.0
    hold_start_ts = None

    accepted_anchor = None
    stable_counter = 0

    last_evaluation = {
        "verification_mode": "PHASE_1_RULE_BASED",
        "accepted": False,
        "code": CV_R05,
        "reason": "no_frame_processed_yet",
        "metrics": {
            "vf": 0.0,
            "fg_pixels": 0,
            "area": 0.0,
            "solidity": 0.0,
            "fragmentation_ratio": 0.0,
            "green_ratio": 0.0,
            "shadow": None,
            "center": None,
            "r_ins_px": 0.0,
        },
        "frame_info": {
            "roi_y0": 0,
            "roi_y1": 0,
            "frame_width": 0,
            "frame_height": 0,
            "expected_zone_provided": False,
            "expected_zone_enforced": False,
        },
        "temporal_state": {
            "ema_score": 0.0,
            "stable_counter": 0,
            "hold_active": False,
            "hold_elapsed": 0.0,
        },
    }

    while True:
        if (time.time() - t0) > timeout_s:
            if return_evaluation:
                return False, None, last_evaluation
            return False, None

        ok, frame = cap.read()
        if not ok or frame is None:
            last_evaluation = {
                **last_evaluation,
                "accepted": False,
                "code": CV_R05,
                "reason": "camera_read_failed",
                "temporal_state": {
                    "ema_score": ema_score,
                    "stable_counter": stable_counter,
                    "hold_active": False,
                    "hold_elapsed": 0.0,
                },
            }
            time.sleep(0.02)
            continue

        elapsed = time.time() - t0
        evaluation = evaluate_candidate_frame(frame)

        accepted = bool(evaluation["accepted"])
        center = evaluation["metrics"]["center"]

        target = 1.0 if accepted else 0.0
        ema_score = (EMA_ALPHA * target) + ((1.0 - EMA_ALPHA) * ema_score)

        hold_active = False
        hold_elapsed = 0.0

        if elapsed < min_active_time_s:
            accepted_for_hold = False
        else:
            accepted_for_hold = accepted and (ema_score >= EMA_HIGH_THR)

        if accepted_for_hold and center is not None:
            cx = int(center["x"])
            cy = int(center["y"])

            if accepted_anchor is None:
                accepted_anchor = (cx, cy)
                stable_counter = 1
            else:
                dx = float(cx - accepted_anchor[0])
                dy = float(cy - accepted_anchor[1])
                dist = float(np.hypot(dx, dy))

                if dist <= ANCHOR_MOVE_PX_THR:
                    stable_counter += 1
                else:
                    accepted_anchor = (cx, cy)
                    stable_counter = 1

            if stable_counter >= ANCHOR_STABLE_FRAMES:
                if hold_start_ts is None:
                    hold_start_ts = time.time()
                hold_active = True
                hold_elapsed = time.time() - hold_start_ts
            else:
                hold_start_ts = None
                hold_elapsed = 0.0
        else:
            if ema_score <= EMA_LOW_THR:
                accepted_anchor = None
                stable_counter = 0
                hold_start_ts = None

        evaluation["temporal_state"] = {
            "ema_score": float(ema_score),
            "stable_counter": int(stable_counter),
            "hold_active": bool(hold_active),
            "hold_elapsed": float(hold_elapsed),
        }
        last_evaluation = evaluation

        if show_debug and not HEADLESS:
            dbg = _make_debug_view(frame, evaluation, ema_score, hold_active)
            cv2.imshow(DEBUG_WINDOW_NAME, dbg)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                if return_evaluation:
                    return False, None, last_evaluation
                return False, None

        if hold_start_ts is not None:
            hold_elapsed = time.time() - hold_start_ts
            if hold_elapsed >= MIN_HIT_HOLD_S:
                center = evaluation["metrics"]["center"]
                if center is not None:
                    hit_info = (
                        (int(center["x"]), int(center["y"])),
                        float(evaluation["metrics"]["r_ins_px"]),
                        float(evaluation["metrics"]["vf"]),
                        frame,
                    )
                    evaluation["temporal_state"] = {
                        "ema_score": float(ema_score),
                        "stable_counter": int(stable_counter),
                        "hold_active": True,
                        "hold_elapsed": float(hold_elapsed),
                    }

                    if return_evaluation:
                        return True, hit_info, evaluation
                    return True, hit_info