#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
carriage_release.py

Post-capture release stage for the greenhouse carriage system.

Purpose:
- After center/right/left images and event writing are completed, move the
  carriage in the normal scan direction until the just-captured locked plant is
  no longer occupying the central target window.
- This prevents the next scan from taking HIT on the same plant again.

Important rules:
- This module does NOT search for the next plant.
- This module does NOT use the arm.
- This module only releases the previous locked plant from the central target
  window using camera + stepper.
- All release images and metrics are saved under a per-event release directory.
"""

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

# CONFIGURATION

RELEASE_ENABLED = True

# The release direction must match the normal scan direction.
# If stepper.move_mm(+mm) is your scan direction, keep +1.0.
RELEASE_MOVE_SIGN = 1.0

RELEASE_STEP_MM = 20.0
RELEASE_MIN_MM = 40.0
RELEASE_MAX_MM = 180.0
RELEASE_SETTLE_S = 0.35
RELEASE_CONFIRM_FRAMES = 2

# The old locked plant is considered released when its selected centre exits
# this central target window after the minimum release distance.
RELEASE_CENTER_EXIT_LEFT_FRAC = 0.35
RELEASE_CENTER_EXIT_RIGHT_FRAC = 0.65

# Extra safety: if the lock/selection is lost after minimum movement, the old
# plant is no longer a safe central target, so release can be accepted.
# Lock loss or NO_SAFE_COMPONENT is not enough to prove that the old plant
# has left the central window. The centre must be observed outside the release
# window. If this cannot be proven, the existing failed-release fallback is used.
RELEASE_ACCEPT_LOCK_LOSS_AFTER_MIN_MM = False

# OpenCV GUI window name.
RELEASE_WINDOW_NAME = "CARRIAGE RELEASE PREVIOUS TARGET"

# JSON / SAVE HELPERS

def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, ensure_ascii=False, indent=2)


def _save_release_outputs(
    release_dir: Path,
    label: str,
    frame,
    vis,
    mask_full,
    metrics: Dict[str, Any],
) -> Dict[str, str]:
    release_dir.mkdir(parents=True, exist_ok=True)

    raw_path = release_dir / f"{label}_raw.jpg"
    debug_path = release_dir / f"{label}_debug.jpg"
    mask_path = release_dir / f"{label}_mask.jpg"
    metrics_path = release_dir / f"{label}_metrics.json"

    if frame is not None:
        cv2.imwrite(str(raw_path), frame)
    if vis is not None:
        cv2.imwrite(str(debug_path), vis)
    if mask_full is not None:
        cv2.imwrite(str(mask_path), mask_full)

    _save_json(metrics_path, metrics)

    return {
        "raw_image": str(raw_path),
        "debug_image": str(debug_path),
        "mask_image": str(mask_path),
        "metrics_json": str(metrics_path),
    }

# RELEASE LOGIC

def _extract_release_observation(
    selected: Optional[Dict[str, Any]],
    status: Dict[str, Any],
    metrics: Dict[str, Any],
    moved_mm: float,
) -> Dict[str, Any]:
    frame_w = metrics.get("frame_width")
    frame_h = metrics.get("frame_height")

    selected_exists = selected is not None
    status_name = status.get("status") if isinstance(status, dict) else None

    center_x = None
    center_y = None
    center_x_frac = None
    center_y_frac = None
    dx_mm = None
    lock_gate_ok = None
    side_border = None
    framing_ok = None
    source = None

    if selected_exists:
        sc = selected.get("selected_center", {}) or {}
        fr = selected.get("framing", {}) or {}

        center_x = sc.get("x")
        center_y = sc.get("y")
        dx_mm = sc.get("dx_mm")
        source = sc.get("source")
        lock_gate_ok = selected.get("lock_gate_ok")
        side_border = selected.get("side_border")
        framing_ok = fr.get("framing_ok")

        if frame_w and center_x is not None:
            center_x_frac = float(center_x) / float(frame_w)
        if frame_h and center_y is not None:
            center_y_frac = float(center_y) / float(frame_h)

    in_release_window = False
    if center_x_frac is not None:
        in_release_window = (
            RELEASE_CENTER_EXIT_LEFT_FRAC
            <= float(center_x_frac)
            <= RELEASE_CENTER_EXIT_RIGHT_FRAC
        )

    return {
        "moved_mm": float(moved_mm),
        "selected_exists": bool(selected_exists),
        "selection_status": status,
        "selection_status_name": status_name,
        "center_x": int(center_x) if center_x is not None else None,
        "center_y": int(center_y) if center_y is not None else None,
        "center_x_frac": float(center_x_frac) if center_x_frac is not None else None,
        "center_y_frac": float(center_y_frac) if center_y_frac is not None else None,
        "dx_mm": float(dx_mm) if dx_mm is not None else None,
        "source": source,
        "lock_gate_ok": bool(lock_gate_ok) if lock_gate_ok is not None else None,
        "side_border": bool(side_border) if side_border is not None else None,
        "framing_ok": bool(framing_ok) if framing_ok is not None else None,
        "release_window": {
            "left_frac": float(RELEASE_CENTER_EXIT_LEFT_FRAC),
            "right_frac": float(RELEASE_CENTER_EXIT_RIGHT_FRAC),
        },
        "in_release_window": bool(in_release_window),
    }


def _is_released(observation: Dict[str, Any], moved_mm: float) -> Tuple[bool, str]:
    if moved_mm < RELEASE_MIN_MM:
        return False, "minimum_release_distance_not_reached"

    selected_exists = bool(observation.get("selected_exists", False))
    status_name = observation.get("selection_status_name")
    center_x_frac = observation.get("center_x_frac")
    in_release_window = bool(observation.get("in_release_window", False))

    if not selected_exists:
        return False, "no_selected_component_release_not_proven"

    if center_x_frac is None:
        return False, "center_x_frac_missing"

    # Even when the adaptive selector reports NO_SAFE_COMPONENT, a measured
    # centre outside the release window is still valid release evidence.
    # Conversely, NO_SAFE_COMPONENT while the centre remains inside the window
    # must never be accepted as release.
    if not in_release_window:
        if status_name == "SELECTED":
            return True, "released_by_locked_target_exiting_central_window"
        return True, (
            "released_by_observed_center_exit_with_degraded_selection: "
            f"{status_name}"
        )

    if status_name != "SELECTED":
        return False, (
            "selection_degraded_but_target_still_inside_central_window: "
            f"{status_name}"
        )

    return False, "locked_target_still_inside_central_window"


def release_locked_plant_before_next_scan(
    cap,
    stepper,
    plant_lock: Optional[Dict[str, Any]],
    plant_dir: Path,
    file_prefix: str,
    analyse_frame_func: Callable,
    update_lock_func: Callable,
    capture_frame_func: Callable,
    pps: float,
    gui: bool = False,
) -> Dict[str, Any]:
    """
    Release the current locked plant before the next scan.

    Parameters are intentionally injected from center_and_shoot_test.py so this
    module can reuse the exact same adaptive component analysis and lock update
    logic without duplicating that code.
    """
    plant_dir = Path(plant_dir)
    release_dir = plant_dir / f"{file_prefix}_carriage_release"
    release_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "attempted": bool(RELEASE_ENABLED),
        "mode": "post_capture_locked_plant_release_before_next_scan",
        "release_dir": str(release_dir),
        "enabled": bool(RELEASE_ENABLED),
        "success": False,
        "released": False,
        "reason": None,
        "move_sign": float(RELEASE_MOVE_SIGN),
        "step_mm": float(RELEASE_STEP_MM),
        "min_mm": float(RELEASE_MIN_MM),
        "max_mm": float(RELEASE_MAX_MM),
        "confirm_frames_required": int(RELEASE_CONFIRM_FRAMES),
        "confirm_frames": 0,
        "iterations": 0,
        "total_moved_mm": 0.0,
        "plant_lock_start": _json_safe(plant_lock),
        "plant_lock_final": None,
        "observations": [],
        "moves": [],
        "summary_json": None,
    }

    summary_path = release_dir / "carriage_release_summary.json"
    result["summary_json"] = str(summary_path)

    if not RELEASE_ENABLED:
        result["reason"] = "release_disabled"
        _save_json(summary_path, result)
        return result

    if plant_lock is None or not plant_lock.get("locked"):
        result["reason"] = "no_valid_plant_lock_for_release"
        _save_json(summary_path, result)
        return result

    current_lock = dict(plant_lock)
    total_moved = 0.0
    confirm_frames = 0

    print(
        "[CARRIAGE-RELEASE] start: "
        f"min={RELEASE_MIN_MM:.1f}mm max={RELEASE_MAX_MM:.1f}mm "
        f"step={RELEASE_STEP_MM:.1f}mm sign={RELEASE_MOVE_SIGN:+.1f}"
    )

    iteration = 0

    while total_moved <= RELEASE_MAX_MM + 1e-6:
        iteration += 1
        result["iterations"] = iteration

        frame = capture_frame_func(cap)
        if frame is None:
            observation = {
                "iteration": int(iteration),
                "captured": False,
                "moved_mm": float(total_moved),
                "reason": "camera_read_failed",
            }
            result["observations"].append(observation)
            result["reason"] = "camera_read_failed"
            break

        try:
            selected, status, vis, mask_full, metrics = analyse_frame_func(
                frame=frame,
                plant_lock=current_lock,
            )
        except Exception as exc:
            observation = {
                "iteration": int(iteration),
                "captured": True,
                "moved_mm": float(total_moved),
                "reason": f"adaptive_analysis_failed: {exc}",
            }
            result["observations"].append(observation)
            result["reason"] = observation["reason"]
            break

        obs = _extract_release_observation(
            selected=selected,
            status=status,
            metrics=metrics,
            moved_mm=total_moved,
        )
        obs["iteration"] = int(iteration)
        obs["captured"] = True

        label = f"carriage_release_{iteration:02d}_moved_{int(round(total_moved)):04d}mm"
        paths = _save_release_outputs(
            release_dir=release_dir,
            label=label,
            frame=frame,
            vis=vis,
            mask_full=mask_full,
            metrics={
                "iteration": int(iteration),
                "moved_mm": float(total_moved),
                "release_observation": obs,
                "adaptive_metrics": metrics,
            },
        )
        obs.update(paths)

        if gui and vis is not None:
            cv2.imshow(RELEASE_WINDOW_NAME, vis)
            cv2.waitKey(1)

        released_now, release_reason = _is_released(obs, total_moved)

        if released_now:
            confirm_frames += 1
        else:
            confirm_frames = 0

        obs["released_now"] = bool(released_now)
        obs["release_reason"] = release_reason
        obs["confirm_frames"] = int(confirm_frames)
        result["observations"].append(_json_safe(obs))
        result["confirm_frames"] = int(confirm_frames)

        print(
            "[CARRIAGE-RELEASE] "
            f"iter={iteration:02d} moved={total_moved:.1f}mm "
            f"status={obs.get('selection_status_name')} "
            f"cx_frac={obs.get('center_x_frac')} "
            f"in_window={obs.get('in_release_window')} "
            f"released_now={released_now} confirm={confirm_frames}/{RELEASE_CONFIRM_FRAMES} "
            f"reason={release_reason}"
        )

        if confirm_frames >= RELEASE_CONFIRM_FRAMES:
            result["success"] = True
            result["released"] = True
            result["reason"] = release_reason
            result["total_moved_mm"] = float(total_moved)
            result["plant_lock_final"] = _json_safe(current_lock)
            print(f"[CARRIAGE-RELEASE] released: moved={total_moved:.1f}mm")
            _save_json(summary_path, result)
            return result

        if selected is not None and status.get("status") == "SELECTED" and not selected.get("side_border", False):
            try:
                current_lock = update_lock_func(current_lock, selected, iteration)
            except Exception as exc:
                print(f"[CARRIAGE-RELEASE][WARN] lock update failed: {exc}")

        if total_moved >= RELEASE_MAX_MM:
            result["reason"] = "release_max_distance_reached"
            break

        step = min(RELEASE_STEP_MM, RELEASE_MAX_MM - total_moved)
        if step <= 0:
            result["reason"] = "release_step_zero"
            break

        move_mm = float(RELEASE_MOVE_SIGN * step)
        print(f"[CARRIAGE-RELEASE] rail move {move_mm:+.1f}mm")
        stepper.move_mm(move_mm, pps=pps)
        total_moved += abs(step)
        result["total_moved_mm"] = float(total_moved)
        result["moves"].append({
            "iteration": int(iteration),
            "move_mm": float(move_mm),
            "total_moved_mm": float(total_moved),
            "pps": float(pps),
        })
        time.sleep(RELEASE_SETTLE_S)

    result["success"] = False
    result["released"] = False
    result["plant_lock_final"] = _json_safe(current_lock)
    if result["reason"] is None:
        result["reason"] = "release_failed_unknown_reason"

    print(
        f"[CARRIAGE-RELEASE][STOP] {result['reason']} "
        f"moved={result['total_moved_mm']:.1f}mm"
    )
    _save_json(summary_path, result)
    return result
