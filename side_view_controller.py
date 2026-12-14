#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
side_view_controller.py

Adaptive side-view acquisition helper.

This module is intentionally separate from center_and_shoot.py.
It selects a better carriage offset for right/left side views, then captures
accepted side-view images using image quality + optional ToF distance.
"""

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


VERSION = "embedded_v8_highres_final_capture"

# CONFIGURATION

SIDE_FRAME_COUNT = 5
SIDE_MAX_ACCEPTED = 5
SIDE_MIN_ACCEPTED = 1

SIDE_CAMERA_FLUSH_N = 10
SIDE_CAMERA_FLUSH_DELAY_S = 0.02
SIDE_OFFSET_SETTLE_S = 0.45
SIDE_POSE_SETTLE_S = 0.55

# Before right/left offset search, move the carriage forward along the rail.
# This moves the camera past the centred top-view position before side-view geometry starts.
# It is returned at the end of each side acquisition, so the main loop position is not shifted.
SIDE_PRE_ADVANCE_MM = 150.0
SIDE_PRE_ADVANCE_SIGN = 1.0
SIDE_PRE_ADVANCE_SETTLE_S = 0.70

# Safety sequence: the arm changes between PLANT and side pose only at the
# farthest rail point that this side-view routine can use.
SIDE_ARM_POSE_TIME_MS = 650
SIDE_PLANT_RETURN_TIME_MS = 900

# Absolute offsets. The caller supplies side_sign, so these remain positive.
RIGHT_OFFSET_CANDIDATES_MM = [110.0, 130.0, 150.0, 170.0, 190.0, 200.0]
LEFT_OFFSET_CANDIDATES_MM = [110.0, 135.0, 160.0, 185.0, 210.0, 220]

# Local refinement around the selected coarse offset.
SIDE_LOCAL_SEARCH_MM = [-20.0, -10.0, 0.0, 10.0, 20.0]

# Pose sweep: 0.0 = fixed side pose, 1.0 = full PLANT_POSITIONS.
# Keep this small. Full plant pose often causes the wrist angle to pull the image away.
SIDE_NEAR_POSE_RATIO = 0.12

# ToF scoring.
SIDE_TOF_MIN_SAFE_MM = 80.0
SIDE_TOF_IDEAL_MM = 210.0
SIDE_TOF_MAX_REASONABLE_MM = 450.0

# Image scoring.
SIDE_MIN_VF = 0.035
SIDE_MAX_VF = 0.55
SIDE_MIN_COMPONENT_AREA = 1200.0
SIDE_MIN_SCORE_TO_SELECT_OFFSET = 0.30
SIDE_MIN_SCORE_TO_SAVE = 0.30

SIDE_TARGET_X = 0.50
SIDE_TARGET_Y = 0.52
SIDE_BORDER_MARGIN_FRAC_X = 0.08
SIDE_BORDER_MARGIN_FRAC_Y = 0.08

# Extra anti-close filters for side views. These are configurable from
# side_view_config.json. They are deliberately stricter than centre-view logic.
SIDE_MAX_BBOX_FRAC_W = 0.68
SIDE_MAX_BBOX_FRAC_H = 0.72
SIDE_MAX_BBOX_AREA_FRAC = 0.42
SIDE_REJECT_TOO_LARGE_BBOX = True
SIDE_SAVE_RESULT_JSON = True

# Test-mode diagnostics:
# save every coarse/local search frame, and if no accepted frame exists,
# save the best diagnostic frame as *_best_effort.jpg so we can see what happened.
SIDE_SAVE_SEARCH_FRAMES = True
SIDE_SAVE_BEST_EFFORT_IF_NO_ACCEPTED = True

# Coverage-sequence mode:
# Side views are expected to be partial. The plant will often not fit in one frame.
# Therefore, touching a frame border is not a hard failure for saving side images.
SIDE_COVERAGE_SEQUENCE_MODE = True
SIDE_TOF_COLLISION_MM = 45.0
SIDE_REQUIRE_TOF_FOR_ACCEPT = False
SIDE_MIN_VISIBLE_AREA_FOR_SAVE = 2500.0

# Final-image capture settings.
# All search, scoring and acceptance decisions remain at the existing analysis
# resolution. Only an already accepted side image is recaptured at high
# resolution for storage.
SIDE_HIGHRES_CAPTURE_ENABLED = True
SIDE_HIGHRES_WIDTH = 1920
SIDE_HIGHRES_HEIGHT = 1080
SIDE_HIGHRES_FPS = 15
SIDE_HIGHRES_USE_MJPG = True
SIDE_HIGHRES_FLUSH_N = 12
SIDE_HIGHRES_FLUSH_DELAY_S = 0.03
SIDE_HIGHRES_JPEG_QUALITY = 95
SIDE_PREVIEW_JPEG_QUALITY = 92


def _current_config_snapshot() -> Dict[str, Any]:
    keys = [
        "SIDE_FRAME_COUNT",
        "SIDE_MAX_ACCEPTED",
        "SIDE_MIN_ACCEPTED",
        "SIDE_CAMERA_FLUSH_N",
        "SIDE_CAMERA_FLUSH_DELAY_S",
        "SIDE_OFFSET_SETTLE_S",
        "SIDE_POSE_SETTLE_S",
        "SIDE_PRE_ADVANCE_MM",
        "SIDE_PRE_ADVANCE_SIGN",
        "SIDE_PRE_ADVANCE_SETTLE_S",
        "SIDE_ARM_POSE_TIME_MS",
        "SIDE_PLANT_RETURN_TIME_MS",
        "RIGHT_OFFSET_CANDIDATES_MM",
        "LEFT_OFFSET_CANDIDATES_MM",
        "SIDE_LOCAL_SEARCH_MM",
        "SIDE_NEAR_POSE_RATIO",
        "SIDE_TOF_MIN_SAFE_MM",
        "SIDE_TOF_IDEAL_MM",
        "SIDE_TOF_MAX_REASONABLE_MM",
        "SIDE_MIN_VF",
        "SIDE_MAX_VF",
        "SIDE_MIN_COMPONENT_AREA",
        "SIDE_MIN_SCORE_TO_SELECT_OFFSET",
        "SIDE_MIN_SCORE_TO_SAVE",
        "SIDE_TARGET_X",
        "SIDE_TARGET_Y",
        "SIDE_BORDER_MARGIN_FRAC_X",
        "SIDE_BORDER_MARGIN_FRAC_Y",
        "SIDE_MAX_BBOX_FRAC_W",
        "SIDE_MAX_BBOX_FRAC_H",
        "SIDE_MAX_BBOX_AREA_FRAC",
        "SIDE_REJECT_TOO_LARGE_BBOX",
        "SIDE_SAVE_RESULT_JSON",
        "SIDE_SAVE_SEARCH_FRAMES",
        "SIDE_SAVE_BEST_EFFORT_IF_NO_ACCEPTED",
        "SIDE_COVERAGE_SEQUENCE_MODE",
        "SIDE_TOF_COLLISION_MM",
        "SIDE_REQUIRE_TOF_FOR_ACCEPT",
        "SIDE_MIN_VISIBLE_AREA_FOR_SAVE",
        "SIDE_HIGHRES_CAPTURE_ENABLED",
        "SIDE_HIGHRES_WIDTH",
        "SIDE_HIGHRES_HEIGHT",
        "SIDE_HIGHRES_FPS",
        "SIDE_HIGHRES_USE_MJPG",
        "SIDE_HIGHRES_FLUSH_N",
        "SIDE_HIGHRES_FLUSH_DELAY_S",
        "SIDE_HIGHRES_JPEG_QUALITY",
        "SIDE_PREVIEW_JPEG_QUALITY",
    ]
    return {k: _json_safe(globals().get(k)) for k in keys}


def _load_side_view_config() -> Dict[str, Any]:
    """
    External JSON loading is intentionally disabled in this version.
    All side-view values are embedded directly in this Python file.
    """
    loaded = {
        "config_path": None,
        "loaded": False,
        "external_json_disabled": True,
        "error": None,
        "version": VERSION,
        "values": _current_config_snapshot(),
    }
    print(f"[SIDE-CONFIG] external JSON disabled; using embedded Python constants. version={VERSION}")
    return loaded


SIDE_CONFIG_LOAD_INFO = None


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# Apply optional JSON configuration after _json_safe is available.
SIDE_CONFIG_LOAD_INFO = _load_side_view_config()



def _flush_camera(cap, n=SIDE_CAMERA_FLUSH_N, delay_s=SIDE_CAMERA_FLUSH_DELAY_S):
    for _ in range(int(n)):
        try:
            cap.grab()
        except Exception:
            break
        time.sleep(delay_s)


def _read_frame(cap):
    _flush_camera(cap)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def _camera_mode_snapshot(cap) -> Dict[str, Any]:
    """Read the camera mode currently used by the analysis pipeline."""
    return {
        "width": int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)),
    }


def _apply_camera_mode(
    cap,
    *,
    width: int,
    height: int,
    fps: Optional[float] = None,
    fourcc: Optional[int] = None,
    use_mjpg: bool = False,
) -> Dict[str, Any]:
    """Request a camera mode and return the mode accepted by the driver."""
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

    return _camera_mode_snapshot(cap)


def _capture_highres_and_restore(
    cap,
    out_path: Path,
    analysis_mode: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Capture one final image at high resolution, then restore the exact analysis
    mode used before capture.

    The caller has already accepted the current pose using the low-resolution
    analysis frame. This function performs no plant scoring.
    """
    result = {
        "success": False,
        "path": None,
        "requested": {
            "width": int(SIDE_HIGHRES_WIDTH),
            "height": int(SIDE_HIGHRES_HEIGHT),
            "fps": float(SIDE_HIGHRES_FPS),
            "mjpg": bool(SIDE_HIGHRES_USE_MJPG),
        },
        "accepted_highres_mode": None,
        "restored_analysis_mode": None,
        "error": None,
    }

    try:
        accepted = _apply_camera_mode(
            cap,
            width=SIDE_HIGHRES_WIDTH,
            height=SIDE_HIGHRES_HEIGHT,
            fps=SIDE_HIGHRES_FPS,
            use_mjpg=SIDE_HIGHRES_USE_MJPG,
        )
        result["accepted_highres_mode"] = accepted

        for _ in range(int(SIDE_HIGHRES_FLUSH_N)):
            cap.grab()
            time.sleep(SIDE_HIGHRES_FLUSH_DELAY_S)

        ok, highres_frame = cap.read()
        if not ok or highres_frame is None:
            raise RuntimeError("high_resolution_frame_read_failed")

        write_ok = bool(
            cv2.imwrite(
                str(out_path),
                highres_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(SIDE_HIGHRES_JPEG_QUALITY)],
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
            restored = _apply_camera_mode(
                cap,
                width=int(analysis_mode["width"]),
                height=int(analysis_mode["height"]),
                fps=float(analysis_mode.get("fps") or 0.0),
                fourcc=int(analysis_mode.get("fourcc") or 0),
                use_mjpg=False,
            )
            result["restored_analysis_mode"] = restored

            for _ in range(int(SIDE_CAMERA_FLUSH_N)):
                cap.grab()
                time.sleep(SIDE_CAMERA_FLUSH_DELAY_S)

        except Exception as restore_exc:
            restore_text = f"analysis_mode_restore_failed: {restore_exc}"
            result["error"] = (
                f"{result['error']}; {restore_text}"
                if result.get("error")
                else restore_text
            )

    return _json_safe(result)


def _safe_move_mm(stepper, delta_mm: float, pps: float):
    delta_mm = float(delta_mm)
    if abs(delta_mm) < 0.5:
        return
    stepper.move_mm(delta_mm, pps=pps)


def _goto_pose(arm, pose: Dict[int, int], time_ms: int = 700):
    arm.goto_us({int(k): int(v) for k, v in pose.items()}, time_ms=time_ms)


def _interpolate_pose(
    plant_positions: Dict[int, int],
    fixed_side_pose: Dict[int, int],
    ratio_from_fixed_to_plant: float,
    centre_base_us: Optional[int] = None,
) -> Dict[int, int]:
    """Build a pose between fixed side pose and plant pose."""
    r = float(np.clip(ratio_from_fixed_to_plant, 0.0, 1.0))
    pose = dict(fixed_side_pose)

    if centre_base_us is not None and 0 not in pose:
        pose[0] = int(centre_base_us)

    # Include joint 4. Keeping wrist fixed was one reason side views drifted.
    for joint_idx in (1, 2, 3, 4):
        start_us = int(fixed_side_pose[joint_idx])
        end_us = int(plant_positions[joint_idx])
        pose[joint_idx] = int(round(start_us + (end_us - start_us) * r))

    return pose


def _simple_green_analysis(frame, green_mask_func: Callable[[Any], Any]) -> Dict[str, Any]:
    h, w = frame.shape[:2]

    try:
        mask = green_mask_func(frame)
    except Exception as exc:
        return {"ok": False, "reason": f"green_mask_failed: {exc}", "score": 0.0}

    if mask is None:
        return {"ok": False, "reason": "mask_none", "score": 0.0}

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    fg = mask > 0
    fg_count = int(fg.sum())
    vf = float(fg_count / max(1, mask.size))

    if vf < SIDE_MIN_VF:
        return {"ok": False, "reason": "vf_too_low", "score": 0.0, "vf": vf}

    if vf > SIDE_MAX_VF:
        return {"ok": False, "reason": "vf_too_high_too_close_or_overexposed", "score": 0.0, "vf": vf}

    contours_ret = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_ret) == 2:
        cnts, _ = contours_ret
    else:
        _, cnts, _ = contours_ret

    if not cnts:
        return {"ok": False, "reason": "no_contours", "score": 0.0, "vf": vf}

    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))

    if area < SIDE_MIN_COMPONENT_AREA:
        return {"ok": False, "reason": "component_area_too_small", "score": 0.0, "vf": vf, "area": area}

    x, y, bw, bh = cv2.boundingRect(cnt)
    cx = float(x + bw / 2.0)
    cy = float(y + bh / 2.0)

    left_bad = cx < w * SIDE_BORDER_MARGIN_FRAC_X
    right_bad = cx > w * (1.0 - SIDE_BORDER_MARGIN_FRAC_X)
    top_bad = cy < h * SIDE_BORDER_MARGIN_FRAC_Y
    bottom_bad = cy > h * (1.0 - SIDE_BORDER_MARGIN_FRAC_Y)

    touches_frame_side = bool(
        x <= int(w * 0.02)
        or (x + bw) >= int(w * 0.98)
        or y <= int(h * 0.02)
        or (y + bh) >= int(h * 0.98)
    )

    dx_norm = abs((cx / w) - SIDE_TARGET_X) / 0.50
    dy_norm = abs((cy / h) - SIDE_TARGET_Y) / 0.50
    centre_score = max(0.0, 1.0 - 0.75 * dx_norm - 0.35 * dy_norm)

    ideal_vf = 0.18
    area_score = max(0.0, 1.0 - abs(vf - ideal_vf) / 0.22)

    if bool(SIDE_COVERAGE_SEQUENCE_MODE):
        # Partial side views are expected; border contact is a penalty, not a hard failure.
        border_score = 0.45 if (left_bad or right_bad or top_bad or bottom_bad or touches_frame_side) else 1.0
    else:
        border_score = 0.0 if (left_bad or right_bad or top_bad or bottom_bad or touches_frame_side) else 1.0

    bbox_frac_w = bw / max(1.0, float(w))
    bbox_frac_h = bh / max(1.0, float(h))
    bbox_area_frac = (float(bw) * float(bh)) / max(1.0, float(w * h))

    too_large_bbox = bool(
        bbox_frac_w > float(SIDE_MAX_BBOX_FRAC_W)
        or bbox_frac_h > float(SIDE_MAX_BBOX_FRAC_H)
        or bbox_area_frac > float(SIDE_MAX_BBOX_AREA_FRAC)
    )

    if bool(SIDE_REJECT_TOO_LARGE_BBOX) and too_large_bbox and not bool(SIDE_COVERAGE_SEQUENCE_MODE):
        return {
            "ok": False,
            "reason": "bbox_too_large_too_close_or_occluded",
            "score": 0.0,
            "vf": vf,
            "fg_count": fg_count,
            "area": area,
            "bbox": {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)},
            "bbox_frac": {"w": float(bbox_frac_w), "h": float(bbox_frac_h), "area": float(bbox_area_frac)},
            "center": {"x": float(cx), "y": float(cy)},
            "center_frac": {"x": float(cx / w), "y": float(cy / h)},
            "border_flags": {
                "left_bad": bool(left_bad),
                "right_bad": bool(right_bad),
                "top_bad": bool(top_bad),
                "bottom_bad": bool(bottom_bad),
                "touches_frame_side": bool(touches_frame_side),
            },
        }

    size_shape_score = 1.0
    if bbox_frac_w < 0.12 and bbox_frac_h < 0.18:
        size_shape_score = 0.35

    score = (
        0.38 * centre_score
        + 0.32 * area_score
        + 0.22 * border_score
        + 0.08 * size_shape_score
    )
    score = float(np.clip(score, 0.0, 1.0))

    visible_enough = bool(area >= float(SIDE_MIN_VISIBLE_AREA_FOR_SAVE))
    ok_flag = bool(score >= SIDE_MIN_SCORE_TO_SELECT_OFFSET and visible_enough)

    return {
        "ok": ok_flag,
        "reason": "side_quality_ok" if ok_flag else "side_quality_low",
        "score": score,
        "vf": vf,
        "fg_count": fg_count,
        "area": area,
        "bbox": {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)},
        "bbox_frac": {"w": float(bbox_frac_w), "h": float(bbox_frac_h), "area": float(bbox_area_frac)},
        "too_large_bbox": bool(too_large_bbox),
        "coverage_sequence_mode": bool(SIDE_COVERAGE_SEQUENCE_MODE),
        "center": {"x": float(cx), "y": float(cy)},
        "center_frac": {"x": float(cx / w), "y": float(cy / h)},
        "centre_score": float(centre_score),
        "area_score": float(area_score),
        "border_score": float(border_score),
        "size_shape_score": float(size_shape_score),
        "border_flags": {
            "left_bad": bool(left_bad),
            "right_bad": bool(right_bad),
            "top_bad": bool(top_bad),
            "bottom_bad": bool(bottom_bad),
            "touches_frame_side": bool(touches_frame_side),
        },
    }


def _tof_score(distance_mm: Optional[float]) -> Tuple[float, str]:
    if distance_mm is None:
        return 0.50, "tof_not_used"

    d = float(distance_mm)

    if d < SIDE_TOF_COLLISION_MM:
        return 0.0, "tof_collision_too_close"

    if d < SIDE_TOF_MIN_SAFE_MM:
        return 0.25, "tof_close_but_usable"

    if d > SIDE_TOF_MAX_REASONABLE_MM:
        return 0.25, "tof_probably_background"

    score = max(0.0, 1.0 - abs(d - SIDE_TOF_IDEAL_MM) / 220.0)
    return float(np.clip(score, 0.0, 1.0)), "tof_ok"


def _read_tof_mm(tof_reader: Optional[Callable[[], Optional[float]]]) -> Optional[float]:
    if tof_reader is None:
        return None
    try:
        value = tof_reader()
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _combined_score(image_info: Dict[str, Any], distance_mm: Optional[float]) -> Dict[str, Any]:
    img_score = float(image_info.get("score", 0.0) or 0.0)
    tof_s, tof_reason = _tof_score(distance_mm)

    if distance_mm is not None and float(distance_mm) < SIDE_TOF_COLLISION_MM:
        combined = 0.0
    else:
        combined = 0.78 * img_score + 0.22 * tof_s

    out = dict(image_info)
    out["tof_distance_mm"] = float(distance_mm) if distance_mm is not None else None
    out["tof_score"] = float(tof_s)
    out["tof_reason"] = tof_reason
    out["combined_score"] = float(np.clip(combined, 0.0, 1.0))
    return _json_safe(out)


def capture_adaptive_side_views(
    *,
    side_name: str,
    cap,
    arm,
    stepper,
    plant_positions: Dict[int, int],
    fixed_side_pose: Dict[int, int],
    centre_base_us: Optional[int],
    plant_dir: Path,
    file_prefix: str,
    green_mask_func: Callable[[Any], Any],
    align_pps: float,
    side_sign: float,
    tof_reader: Optional[Callable[[], Optional[float]]] = None,
    debug_save_rejected: bool = False,
    plant_return_time_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Select the best side offset and capture accepted side images.

    side_sign controls carriage direction. Section reversal should be handled by caller.
    """

    side_name = side_name.lower().strip()
    if side_name not in ("right", "left"):
        raise ValueError("side_name must be 'right' or 'left'")

    plant_dir = Path(plant_dir)
    plant_dir.mkdir(parents=True, exist_ok=True)

    candidate_offsets = RIGHT_OFFSET_CANDIDATES_MM if side_name == "right" else LEFT_OFFSET_CANDIDATES_MM

    result: Dict[str, Any] = {
        "side": side_name,
        "version": VERSION,
        "status": "PENDING",
        "reason": None,
        "selected_offset_mm": None,
        "selected_score": None,
        "selected_distance_mm": None,
        "saved_paths": [],
        "preview_paths": [],
        "best_path": None,
        "best_preview_path": None,
        "candidate_history": [],
        "capture_history": [],
        "return_move_mm": 0.0,
        "pre_advance_mm": 0.0,
        "safety_offset_mm": 0.0,
        "plant_pose_at_safety_offset": False,
        "safety_order": "farthest_offset_then_side_pose_then_capture_then_farthest_offset_then_plant_pose_then_center",
        "config_load_info": _json_safe(SIDE_CONFIG_LOAD_INFO),
        "config_used": _current_config_snapshot(),
        "result_json_path": None,
    }

    def _finalize_and_return(payload: Dict[str, Any]) -> Dict[str, Any]:
        payload = _json_safe(payload)
        if bool(SIDE_SAVE_RESULT_JSON):
            try:
                side_log_path = plant_dir / f"{file_prefix}_{side_name}_adaptive_side_result.json"
                payload["result_json_path"] = str(side_log_path)
                with open(side_log_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                print(f"[SIDE-LOG] {side_name}: {side_log_path}")
            except Exception as exc:
                payload["result_json_error"] = str(exc)
                print(f"[SIDE-LOG][WARN] {side_name}: failed to save result JSON: {exc}")
        return payload

    analysis_camera_mode = _camera_mode_snapshot(cap)
    result["analysis_camera_mode"] = _json_safe(analysis_camera_mode)
    result["final_capture_mode_requested"] = {
        "enabled": bool(SIDE_HIGHRES_CAPTURE_ENABLED),
        "width": int(SIDE_HIGHRES_WIDTH),
        "height": int(SIDE_HIGHRES_HEIGHT),
        "fps": float(SIDE_HIGHRES_FPS),
        "mjpg": bool(SIDE_HIGHRES_USE_MJPG),
    }

    current_offset = 0.0
    best_info = None
    best_diagnostic_info = None
    best_diagnostic_path = None

    fixed_pose = _interpolate_pose(
        plant_positions=plant_positions,
        fixed_side_pose=fixed_side_pose,
        ratio_from_fixed_to_plant=0.0,
        centre_base_us=centre_base_us,
    )

    # 0) Move to the farthest possible side-view rail point before changing
    # the arm from PLANT/centre pose to the side-view pose.
    #
    # Candidate evaluation and scoring are unchanged. This is only a collision-
    # avoidance ordering rule for arm pose changes.
    max_local_outward_mm = max(0.0, max(float(v) for v in SIDE_LOCAL_SEARCH_MM))
    safety_abs_offset_mm = max(float(v) for v in candidate_offsets) + max_local_outward_mm
    safety_offset_mm = float(side_sign) * safety_abs_offset_mm

    print(
        f"[SIDE-SAFETY-OUT] {side_name}: move to farthest safety point "
        f"{safety_offset_mm:+.1f}mm before side arm pose"
    )
    _safe_move_mm(stepper, safety_offset_mm, pps=align_pps)
    current_offset = float(safety_offset_mm)
    result["pre_advance_mm"] = float(safety_offset_mm)
    result["safety_offset_mm"] = float(safety_offset_mm)
    time.sleep(SIDE_PRE_ADVANCE_SETTLE_S)

    _goto_pose(arm, fixed_pose, time_ms=SIDE_ARM_POSE_TIME_MS)
    time.sleep(SIDE_POSE_SETTLE_S)

    if plant_return_time_ms is None:
        plant_return_time_ms = SIDE_PLANT_RETURN_TIME_MS
    plant_return_time_ms = int(plant_return_time_ms)

    def _return_to_center_via_safe_point():
        """Return safely without changing image-selection or search logic."""
        nonlocal current_offset

        # First move away from the plant while the arm is still in side pose.
        delta_to_safety = float(safety_offset_mm) - float(current_offset)
        if abs(delta_to_safety) >= 0.5:
            print(
                f"[SIDE-SAFETY-RETURN] {side_name}: side pose -> farthest point "
                f"delta={delta_to_safety:+.1f}mm"
            )
            _safe_move_mm(stepper, delta_to_safety, pps=align_pps)
            current_offset = float(safety_offset_mm)
            time.sleep(SIDE_PRE_ADVANCE_SETTLE_S)

        # Only at the farthest point, fold the arm back to PLANT pose.
        safe_plant_pose = {int(k): int(v) for k, v in plant_positions.items()}
        if centre_base_us is not None:
            safe_plant_pose[0] = int(centre_base_us)

        print(
            f"[SIDE-SAFETY-ARM] {side_name}: farthest point -> PLANT pose "
            f"({plant_return_time_ms} ms)"
        )
        _goto_pose(arm, safe_plant_pose, time_ms=plant_return_time_ms)
        result["plant_pose_at_safety_offset"] = True
        time.sleep(SIDE_POSE_SETTLE_S)

        # The arm is now folded; return the carriage to the original centre.
        return_mm = -float(current_offset)
        print(f"[SIDE-SAFETY-CENTER] {side_name}: return to centre {return_mm:+.1f}mm")
        _safe_move_mm(stepper, return_mm, pps=align_pps)
        current_offset = 0.0
        result["return_move_mm"] = float(return_mm)

    # 1) Coarse offset search.
    # Each candidate target is an absolute offset from the centred position.
    # The arm goes to fixed_pose only after the carriage reaches that target.
    for abs_offset in candidate_offsets:
        target_offset = float(side_sign) * float(abs_offset)
        delta = target_offset - current_offset
        _safe_move_mm(stepper, delta, pps=align_pps)
        current_offset = target_offset
        time.sleep(SIDE_OFFSET_SETTLE_S)

        _goto_pose(arm, fixed_pose, time_ms=550)
        time.sleep(SIDE_POSE_SETTLE_S)

        frame = _read_frame(cap)
        if frame is None:
            info = {
                "phase": "coarse_search",
                "offset_mm": float(current_offset),
                "ok": False,
                "reason": "camera_read_failed",
                "combined_score": 0.0,
            }
        else:
            image_info = _simple_green_analysis(frame, green_mask_func=green_mask_func)
            distance_mm = _read_tof_mm(tof_reader)
            info = _combined_score(image_info, distance_mm)
            info["phase"] = "coarse_search"
            info["offset_mm"] = float(current_offset)

            if bool(SIDE_SAVE_SEARCH_FRAMES):
                candidate_path = plant_dir / f"{file_prefix}_{side_name}_search_coarse_{int(abs_offset):03d}.jpg"
                try:
                    cv2.imwrite(str(candidate_path), frame)
                    info["candidate_frame_path"] = str(candidate_path)
                except Exception as exc:
                    info["candidate_frame_error"] = str(exc)

            if best_diagnostic_info is None or float(info.get("combined_score", 0.0)) > float(best_diagnostic_info.get("combined_score", 0.0)):
                best_diagnostic_info = dict(info)
                best_diagnostic_path = info.get("candidate_frame_path")

        result["candidate_history"].append(_json_safe(info))

        print(
            f"[SIDE-SEARCH] {side_name} offset={current_offset:+.1f}mm "
            f"score={float(info.get('combined_score', 0.0)):.3f} "
            f"vf={info.get('vf')} tof={info.get('tof_distance_mm')} reason={info.get('reason')}"
        )

        selectable = bool(
            info.get("ok", False)
            and info.get("tof_reason") != "tof_collision_too_close"
            and (not bool(SIDE_REQUIRE_TOF_FOR_ACCEPT) or info.get("tof_distance_mm") is not None)
        )
        info["selectable"] = selectable

        if selectable:
            if best_info is None or float(info.get("combined_score", 0.0)) > float(best_info.get("combined_score", 0.0)):
                best_info = info

    if best_info is None:
        result["status"] = "FAILED"
        result["reason"] = "no_selectable_offset_candidates_coverage_mode"
        result["best_diagnostic_info"] = _json_safe(best_diagnostic_info)
        result["best_diagnostic_path"] = best_diagnostic_path

        if bool(SIDE_SAVE_BEST_EFFORT_IF_NO_ACCEPTED) and best_diagnostic_path:
            best_effort_path = plant_dir / f"{file_prefix}_{side_name}_best_effort.jpg"
            try:
                img = cv2.imread(str(best_diagnostic_path))
                if img is not None:
                    cv2.imwrite(str(best_effort_path), img)
                    result["best_effort_path"] = str(best_effort_path)
                    print(f"[SIDE-BEST-EFFORT] {side_name}: saved {best_effort_path}")
            except Exception as exc:
                result["best_effort_error"] = str(exc)

        _return_to_center_via_safe_point()
        return _finalize_and_return(result)

    if float(best_info.get("combined_score", 0.0)) < SIDE_MIN_SCORE_TO_SELECT_OFFSET:
        result["status"] = "FAILED"
        result["reason"] = "no_acceptable_side_offset"
        result["selected_offset_mm"] = float(best_info.get("offset_mm", 0.0))
        result["selected_score"] = float(best_info.get("combined_score", 0.0))
        _return_to_center_via_safe_point()
        return _finalize_and_return(result)

    # 2) Local refinement around best offset.
    selected_offset = float(best_info["offset_mm"])
    _safe_move_mm(stepper, selected_offset - current_offset, pps=align_pps)
    current_offset = selected_offset
    time.sleep(SIDE_OFFSET_SETTLE_S)

    local_best = dict(best_info)

    for local_delta_abs in SIDE_LOCAL_SEARCH_MM:
        target_offset = selected_offset + float(side_sign) * float(local_delta_abs)
        delta = target_offset - current_offset
        _safe_move_mm(stepper, delta, pps=align_pps)
        current_offset = target_offset
        time.sleep(SIDE_OFFSET_SETTLE_S)

        _goto_pose(arm, fixed_pose, time_ms=500)
        time.sleep(SIDE_POSE_SETTLE_S)

        frame = _read_frame(cap)
        if frame is None:
            continue

        image_info = _simple_green_analysis(frame, green_mask_func=green_mask_func)
        distance_mm = _read_tof_mm(tof_reader)
        info = _combined_score(image_info, distance_mm)
        info["phase"] = "local_search"
        info["offset_mm"] = float(current_offset)

        if bool(SIDE_SAVE_SEARCH_FRAMES):
            candidate_path = plant_dir / f"{file_prefix}_{side_name}_search_local_{int(round(current_offset)):+04d}.jpg"
            try:
                cv2.imwrite(str(candidate_path), frame)
                info["candidate_frame_path"] = str(candidate_path)
            except Exception as exc:
                info["candidate_frame_error"] = str(exc)

        if best_diagnostic_info is None or float(info.get("combined_score", 0.0)) > float(best_diagnostic_info.get("combined_score", 0.0)):
            best_diagnostic_info = dict(info)
            best_diagnostic_path = info.get("candidate_frame_path")

        result["candidate_history"].append(_json_safe(info))

        print(
            f"[SIDE-LOCAL] {side_name} offset={current_offset:+.1f}mm "
            f"score={float(info.get('combined_score', 0.0)):.3f} "
            f"vf={info.get('vf')} tof={info.get('tof_distance_mm')} reason={info.get('reason')}"
        )

        selectable = bool(
            info.get("ok", False)
            and info.get("tof_reason") != "tof_collision_too_close"
            and (not bool(SIDE_REQUIRE_TOF_FOR_ACCEPT) or info.get("tof_distance_mm") is not None)
        )
        info["selectable"] = selectable

        if selectable and float(info.get("combined_score", 0.0)) > float(local_best.get("combined_score", 0.0)):
            local_best = info

    selected_offset = float(local_best["offset_mm"])
    _safe_move_mm(stepper, selected_offset - current_offset, pps=align_pps)
    current_offset = selected_offset
    time.sleep(SIDE_OFFSET_SETTLE_S)

    result["selected_offset_mm"] = float(selected_offset)
    result["selected_score"] = float(local_best.get("combined_score", 0.0))
    result["selected_distance_mm"] = local_best.get("tof_distance_mm")

    # 3) Capture accepted sequence at selected offset.
    saved_paths: List[str] = []
    preview_paths: List[str] = []
    best_path = None
    best_preview_path = None
    best_score = -1.0
    reject_streak = 0

    ratios = np.linspace(0.0, SIDE_NEAR_POSE_RATIO, SIDE_FRAME_COUNT)

    for idx, ratio in enumerate(ratios, start=1):
        pose = _interpolate_pose(
            plant_positions=plant_positions,
            fixed_side_pose=fixed_side_pose,
            ratio_from_fixed_to_plant=float(ratio),
            centre_base_us=centre_base_us,
        )
        _goto_pose(arm, pose, time_ms=650)
        time.sleep(SIDE_POSE_SETTLE_S)

        frame = _read_frame(cap)
        if frame is None:
            item = {
                "idx": int(idx),
                "ratio": float(ratio),
                "offset_mm": float(current_offset),
                "accepted": False,
                "reason": "camera_read_failed",
                "combined_score": 0.0,
            }
            result["capture_history"].append(_json_safe(item))
            reject_streak += 1
            if reject_streak >= 2:
                break
            continue

        image_info = _simple_green_analysis(frame, green_mask_func=green_mask_func)
        distance_mm = _read_tof_mm(tof_reader)
        info = _combined_score(image_info, distance_mm)
        info["idx"] = int(idx)
        info["ratio"] = float(ratio)
        info["offset_mm"] = float(current_offset)

        accepted = bool(
            info.get("ok", False)
            and float(info.get("combined_score", 0.0)) >= SIDE_MIN_SCORE_TO_SAVE
            and info.get("tof_reason") != "tof_collision_too_close"
            and (not bool(SIDE_REQUIRE_TOF_FOR_ACCEPT) or info.get("tof_distance_mm") is not None)
        )
        info["accepted"] = bool(accepted)
        result["capture_history"].append(_json_safe(info))

        if not accepted:
            reject_streak += 1
            print(
                f"[SIDE-REJECT] {side_name}_{idx:02d} "
                f"score={float(info.get('combined_score', 0.0)):.3f} "
                f"reason={info.get('reason')} tof={info.get('tof_distance_mm')}"
            )

            if debug_save_rejected:
                reject_path = plant_dir / f"{file_prefix}_{side_name}_{idx:02d}_reject.jpg"
                cv2.imwrite(str(reject_path), frame)

            if reject_streak >= 2:
                print(f"[SIDE-STOP] {side_name}: two consecutive rejects; stopping sequence.")
                break
            continue

        reject_streak = 0

        # Preserve the accepted low-resolution analysis frame for Quality Gate.
        preview_path = (
            plant_dir
            / f"{file_prefix}_{side_name}_{idx:02d}_preview.jpg"
        )
        preview_ok = bool(
            cv2.imwrite(
                str(preview_path),
                frame,
                [
                    int(cv2.IMWRITE_JPEG_QUALITY),
                    int(SIDE_PREVIEW_JPEG_QUALITY),
                ],
            )
        )

        if not preview_ok:
            print(
                f"[SIDE-REJECT] {side_name}_{idx:02d}: "
                "preview_file_write_failed"
            )
            continue

        out_path = plant_dir / f"{file_prefix}_{side_name}_{idx:02d}.jpg"

        if SIDE_HIGHRES_CAPTURE_ENABLED:
            highres_result = _capture_highres_and_restore(
                cap=cap,
                out_path=out_path,
                analysis_mode=analysis_camera_mode,
            )
            info["highres_capture"] = highres_result
            write_ok = bool(highres_result.get("success"))
        else:
            write_ok = bool(
                cv2.imwrite(
                    str(out_path),
                    frame,
                    [
                        int(cv2.IMWRITE_JPEG_QUALITY),
                        int(SIDE_HIGHRES_JPEG_QUALITY),
                    ],
                )
            )
            info["highres_capture"] = {
                "success": write_ok,
                "disabled": True,
                "path": str(out_path) if write_ok else None,
            }

        if not write_ok:
            print(
                f"[SIDE-REJECT] {side_name}_{idx:02d}: "
                f"highres_capture_failed "
                f"{info.get('highres_capture', {}).get('error')}"
            )
            try:
                preview_path.unlink(missing_ok=True)
            except Exception:
                pass
            continue

        path_str = str(out_path)
        preview_str = str(preview_path)
        saved_paths.append(path_str)
        preview_paths.append(preview_str)
        score = float(info.get("combined_score", 0.0))

        if score > best_score:
            best_score = score
            best_path = path_str
            best_preview_path = preview_str

        print(
            f"[SIDE-OK] {side_name}_{idx:02d} saved "
            f"final={path_str} preview={preview_str} "
            f"score={score:.3f} offset={current_offset:+.1f}mm "
            f"ratio={float(ratio):.2f}"
        )

        if len(saved_paths) >= SIDE_MAX_ACCEPTED:
            break

    result["saved_paths"] = saved_paths
    result["preview_paths"] = preview_paths
    result["best_path"] = best_path
    result["best_preview_path"] = best_preview_path

    if len(saved_paths) >= SIDE_MIN_ACCEPTED:
        result["status"] = "OK"
        result["reason"] = f"saved_{len(saved_paths)}"
    else:
        result["status"] = "FAILED"
        result["reason"] = "no_accepted_side_images"
        result["best_diagnostic_info"] = _json_safe(best_diagnostic_info)
        result["best_diagnostic_path"] = best_diagnostic_path

        if bool(SIDE_SAVE_BEST_EFFORT_IF_NO_ACCEPTED) and best_diagnostic_path:
            best_effort_path = plant_dir / f"{file_prefix}_{side_name}_best_effort.jpg"
            try:
                img = cv2.imread(str(best_diagnostic_path))
                if img is not None:
                    cv2.imwrite(str(best_effort_path), img)
                    result["best_effort_path"] = str(best_effort_path)
                    print(f"[SIDE-BEST-EFFORT] {side_name}: saved {best_effort_path}")
            except Exception as exc:
                result["best_effort_error"] = str(exc)

    # 4) Collision-safe return sequence:
    # side pose -> farthest rail point -> PLANT pose -> centred rail position.
    _return_to_center_via_safe_point()

    return _finalize_and_return(result)
