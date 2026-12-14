#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
carriage_targeting.py

Carriage-only coarse targeting for the greenhouse acquisition pipeline.

Purpose:
- After a plant has been detected and locked, move only the rail/carriage so
  the locked plant is brought into the central target window before arm-based
  fine alignment starts.
- Do not use the robotic arm.
- Do not capture final images.
- Do not create final event JSON.
- Save all targeting frames, masks, debug images, and metrics in a dedicated
  carriage_targeting folder for each plant event.

Design rule:
- This module does not choose a new target plant.
- It receives an existing plant_lock and keeps using lock-aware adaptive
  analysis supplied by center_and_shoot_test.py.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

# CONFIGURATION

CARRIAGE_TARGETING_ENABLED = True

# Conservative rail-only correction. These are deliberately small because the
# crop spacing is tight and neighbouring plants may be visible at the same time.
CARRIAGE_TARGETING_MAX_ITERS = 9
CARRIAGE_TARGETING_STEP_GAIN = 0.60
CARRIAGE_TARGETING_MAX_STEP_MM = 15.0
CARRIAGE_TARGETING_MIN_STEP_MM = 3.0
CARRIAGE_TARGETING_TOTAL_LIMIT_MM = 90.0
CARRIAGE_TARGETING_SETTLE_S = 0.55

# Target window inside the full image. The locked plant centre should end here.
# X matters most because rail motion is mainly lateral in the camera view.
TARGET_WINDOW_X_MIN_FRAC = 0.42
TARGET_WINDOW_X_MAX_FRAC = 0.58
TARGET_WINDOW_Y_MIN_FRAC = 0.28
TARGET_WINDOW_Y_MAX_FRAC = 0.82

# Fine centre tolerance expressed in mm-equivalent dx from adaptive analysis.
TARGET_DX_TOL_MM = 18.0

# Safety: if the locked target is already near both horizontal sides, do not
# keep moving. This usually means the target segmentation is unstable or two
# plants have merged.
MIN_SIDE_MARGIN_PX = 18

# Direction calibration for carriage-only centering.
# IMPORTANT:
# - This does NOT change scan/release direction.
# - This only controls how image dx_mm is converted into carriage correction.
# - Section 1 was tested correct with +1.0.
# - Section 2 moves in the wrong direction during carriage centering, so it uses -1.0.
RAIL_MOVE_SIGN_DEFAULT = 1.0

RAIL_MOVE_SIGN_BY_SECTION = {
    1: 1.0,
    2: -1.0,
    3: 1.0,
}

# Logging/capture settings.
FLUSH_FRAMES = 10
FLUSH_DELAY_S = 0.02
JPEG_QUALITY = 92

# SMALL HELPERS

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rail_move_sign_for_section(
    section_id: Optional[int],
    plant_lock: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Return the carriage-centering correction sign for the current section.

    This does not change the physical scan direction. It only changes how
    dx_mm from adaptive visual analysis is converted into a rail correction.
    """
    sid = None

    if section_id is not None:
        try:
            sid = int(section_id)
        except Exception:
            sid = None

    if sid is None and isinstance(plant_lock, dict):
        for key in ("section_id", "section", "section_index"):
            if key in plant_lock:
                try:
                    sid = int(plant_lock.get(key))
                    break
                except Exception:
                    pass

    return float(RAIL_MOVE_SIGN_BY_SECTION.get(sid, RAIL_MOVE_SIGN_DEFAULT))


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


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, ensure_ascii=False, indent=2)


def _write_image(path: Path, image) -> Optional[str]:
    if image is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok = cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        return str(path) if ok else None
    except Exception:
        return None


def _default_capture_frame(cap):
    if cap is None:
        return None
    for _ in range(int(FLUSH_FRAMES)):
        try:
            cap.grab()
        except Exception:
            break
        time.sleep(FLUSH_DELAY_S)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def _target_window_status(selected: Dict[str, Any], frame_w: int, frame_h: int) -> Dict[str, Any]:
    sc = selected.get("selected_center", {}) or {}
    fr = selected.get("framing", {}) or {}

    x = sc.get("x")
    y = sc.get("y")
    dx_mm = sc.get("dx_mm")
    dy_proxy_mm = sc.get("dy_proxy_mm")

    x_frac = float(x) / float(frame_w) if x is not None and frame_w > 0 else None
    y_frac = float(y) / float(frame_h) if y is not None and frame_h > 0 else None

    in_x = (
        x_frac is not None
        and TARGET_WINDOW_X_MIN_FRAC <= x_frac <= TARGET_WINDOW_X_MAX_FRAC
    )
    in_y = (
        y_frac is not None
        and TARGET_WINDOW_Y_MIN_FRAC <= y_frac <= TARGET_WINDOW_Y_MAX_FRAC
    )

    dx_ok = dx_mm is not None and abs(float(dx_mm)) <= TARGET_DX_TOL_MM

    left_margin = fr.get("left_margin_px")
    right_margin = fr.get("right_margin_px")
    side_margin_ok = (
        left_margin is not None
        and right_margin is not None
        and int(left_margin) >= MIN_SIDE_MARGIN_PX
        and int(right_margin) >= MIN_SIDE_MARGIN_PX
    )

    framing_ok = bool(fr.get("framing_ok", False))

    return {
        "center_x_frac": x_frac,
        "center_y_frac": y_frac,
        "dx_mm": float(dx_mm) if dx_mm is not None else None,
        "dy_proxy_mm": float(dy_proxy_mm) if dy_proxy_mm is not None else None,
        "target_window": {
            "x_min_frac": TARGET_WINDOW_X_MIN_FRAC,
            "x_max_frac": TARGET_WINDOW_X_MAX_FRAC,
            "y_min_frac": TARGET_WINDOW_Y_MIN_FRAC,
            "y_max_frac": TARGET_WINDOW_Y_MAX_FRAC,
        },
        "in_target_x": bool(in_x),
        "in_target_y": bool(in_y),
        "dx_ok": bool(dx_ok),
        "framing_ok": framing_ok,
        "side_margin_ok": bool(side_margin_ok),
        "left_margin_px": int(left_margin) if left_margin is not None else None,
        "right_margin_px": int(right_margin) if right_margin is not None else None,
        "target_reached": bool(dx_ok and in_x and side_margin_ok),
    }


def _draw_target_window(vis, frame_w: int, frame_h: int):
    if vis is None:
        return None
    x0 = int(frame_w * TARGET_WINDOW_X_MIN_FRAC)
    x1 = int(frame_w * TARGET_WINDOW_X_MAX_FRAC)
    y0 = int(frame_h * TARGET_WINDOW_Y_MIN_FRAC)
    y1 = int(frame_h * TARGET_WINDOW_Y_MAX_FRAC)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 2)
    cv2.putText(
        vis,
        "carriage target window",
        (x0 + 8, max(24, y0 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return vis


def _save_iteration_outputs(
    out_dir: Path,
    label: str,
    frame,
    vis,
    mask_full,
    metrics: Dict[str, Any],
) -> Dict[str, Optional[str]]:
    paths = {
        "raw_image": _write_image(out_dir / f"{label}_raw.jpg", frame),
        "debug_image": _write_image(out_dir / f"{label}_debug.jpg", vis),
        "mask_image": _write_image(out_dir / f"{label}_mask.jpg", mask_full),
        "metrics_json": str(out_dir / f"{label}_metrics.json"),
    }
    _write_json(Path(paths["metrics_json"]), metrics)
    return paths

# PUBLIC API

def center_locked_plant_with_carriage(
    *,
    cap,
    stepper,
    plant_lock: Dict[str, Any],
    plant_dir: Path,
    file_prefix: str,
    analyse_frame_func: Callable[..., Tuple[Any, Dict[str, Any], Any, Any, Dict[str, Any]]],
    update_lock_func: Callable[[Any, Dict[str, Any], int], Dict[str, Any]],
    capture_frame_func: Optional[Callable[..., Any]] = None,
    section_id: Optional[int] = None,
    pps: int = 120,
    gui: bool = False,
) -> Dict[str, Any]:
    """
    Move the rail/carriage so the already locked plant reaches the target window.

    Required callables are supplied by center_and_shoot_test.py to avoid a
    circular import and to force this module to use the same segmentation/lock
    logic as the main acquisition code.
    """

    out_dir = Path(plant_dir) / f"{file_prefix}_carriage_targeting"
    out_dir.mkdir(parents=True, exist_ok=True)

    rail_move_sign = _rail_move_sign_for_section(section_id, plant_lock)

    result = {
        "attempted": bool(CARRIAGE_TARGETING_ENABLED),
        "mode": "carriage_only_locked_plant_targeting",
        "status": "SKIPPED",
        "success": False,
        "reason": None,
        "start_time": utc_now_iso(),
        "end_time": None,
        "output_dir": str(out_dir),
        "config": {
            "max_iters": CARRIAGE_TARGETING_MAX_ITERS,
            "step_gain": CARRIAGE_TARGETING_STEP_GAIN,
            "max_step_mm": CARRIAGE_TARGETING_MAX_STEP_MM,
            "min_step_mm": CARRIAGE_TARGETING_MIN_STEP_MM,
            "total_limit_mm": CARRIAGE_TARGETING_TOTAL_LIMIT_MM,
            "target_dx_tol_mm": TARGET_DX_TOL_MM,
            "rail_move_sign": rail_move_sign,
            "section_id": int(section_id) if section_id is not None else None,
            "rail_move_sign_by_section": RAIL_MOVE_SIGN_BY_SECTION,
            "target_window_x_min_frac": TARGET_WINDOW_X_MIN_FRAC,
            "target_window_x_max_frac": TARGET_WINDOW_X_MAX_FRAC,
            "target_window_y_min_frac": TARGET_WINDOW_Y_MIN_FRAC,
            "target_window_y_max_frac": TARGET_WINDOW_Y_MAX_FRAC,
        },
        "plant_lock_start": _json_safe(plant_lock),
        "plant_lock_final": None,
        "iterations": 0,
        "total_moved_mm": 0.0,
        "moves": [],
        "frames": [],
        "summary_json": str(out_dir / "carriage_targeting_summary.json"),
    }

    if not CARRIAGE_TARGETING_ENABLED:
        result["reason"] = "disabled"
        result["end_time"] = utc_now_iso()
        _write_json(Path(result["summary_json"]), result)
        return result

    if not plant_lock or not plant_lock.get("locked"):
        result["status"] = "FAILED"
        result["reason"] = "missing_or_unlocked_plant_lock"
        result["end_time"] = utc_now_iso()
        _write_json(Path(result["summary_json"]), result)
        return result

    capture = capture_frame_func or _default_capture_frame
    lock = dict(plant_lock)
    total_moved = 0.0

    print(
        "[CARRIAGE-TARGET] start "
        f"section={section_id} sign={rail_move_sign:+.1f} "
        f"target_x={TARGET_WINDOW_X_MIN_FRAC:.2f}-{TARGET_WINDOW_X_MAX_FRAC:.2f} "
        f"dx_tol=±{TARGET_DX_TOL_MM:.1f} mm"
    )

    try:
        for i in range(1, CARRIAGE_TARGETING_MAX_ITERS + 1):
            result["iterations"] = i

            try:
                frame = capture(cap)
            except TypeError:
                frame = capture(cap=cap)

            if frame is None:
                result["status"] = "FAILED"
                result["reason"] = "camera_read_failed"
                break

            frame_h, frame_w = frame.shape[:2]

            selected, selection_status, vis, mask_full, metrics = analyse_frame_func(
                frame=frame,
                plant_lock=lock,
            )

            if vis is not None:
                vis = _draw_target_window(vis, frame_w, frame_h)

            frame_record = {
                "iteration": int(i),
                "timestamp": utc_now_iso(),
                "selection_status": _json_safe(selection_status),
                "selected_component": None,
                "target_status": None,
                "move_command_mm": None,
                "total_moved_mm_before": float(total_moved),
                "total_moved_mm_after": float(total_moved),
            }

            if selected is not None:
                selected_public = {k: v for k, v in selected.items() if k != "contour_frame"}
                frame_record["selected_component"] = _json_safe(selected_public)

            label = f"carriage_targeting_{i:02d}"

            if selected is None:
                metrics["carriage_targeting"] = {
                    "iteration": int(i),
                    "reason": "no_selected_component",
                    "total_moved_mm": float(total_moved),
                }
                paths = _save_iteration_outputs(out_dir, label, frame, vis, mask_full, metrics)
                frame_record.update(paths)
                result["frames"].append(frame_record)
                result["status"] = "FAILED"
                result["reason"] = selection_status.get("status", "no_selected_component")
                break

            if selection_status.get("status") != "SELECTED":
                metrics["carriage_targeting"] = {
                    "iteration": int(i),
                    "reason": f"selection_not_safe: {selection_status.get('status')}",
                    "total_moved_mm": float(total_moved),
                }
                paths = _save_iteration_outputs(out_dir, label, frame, vis, mask_full, metrics)
                frame_record.update(paths)
                result["frames"].append(frame_record)
                result["status"] = "DEGRADED"
                result["reason"] = f"selection_not_safe: {selection_status.get('status')}"
                break

            if not selected.get("lock_gate_ok", True):
                metrics["carriage_targeting"] = {
                    "iteration": int(i),
                    "reason": "lock_gate_failed",
                    "total_moved_mm": float(total_moved),
                }
                paths = _save_iteration_outputs(out_dir, label, frame, vis, mask_full, metrics)
                frame_record.update(paths)
                result["frames"].append(frame_record)
                result["status"] = "FAILED"
                result["reason"] = "lock_gate_failed"
                break

            target_status = _target_window_status(selected, frame_w, frame_h)
            frame_record["target_status"] = target_status

            metrics["carriage_targeting"] = {
                "iteration": int(i),
                "target_status": target_status,
                "total_moved_mm": float(total_moved),
                "rail_move_sign": float(rail_move_sign),
                "section_id": int(section_id) if section_id is not None else None,
            }

            paths = _save_iteration_outputs(out_dir, label, frame, vis, mask_full, metrics)
            frame_record.update(paths)

            if gui and vis is not None:
                cv2.imshow("CARRIAGE TARGETING", vis)
                cv2.waitKey(1)

            dx_mm = target_status.get("dx_mm")
            print(
                f"[CARRIAGE-TARGET] iter={i:02d} "
                f"dx={dx_mm} x_frac={target_status.get('center_x_frac')} "
                f"target={target_status.get('target_reached')} "
                f"L/R={target_status.get('left_margin_px')}/{target_status.get('right_margin_px')}"
            )

            # Update lock only after the current selected component passes the lock gate.
            lock = update_lock_func(lock, selected, i)

            if target_status["target_reached"]:
                frame_record["total_moved_mm_after"] = float(total_moved)
                result["frames"].append(frame_record)
                result["status"] = "SUCCESS"
                result["success"] = True
                result["reason"] = "locked_plant_in_target_window"
                result["plant_lock_final"] = _json_safe(lock)
                print(f"[CARRIAGE-TARGET] SUCCESS total={total_moved:+.1f} mm")
                break

            if dx_mm is None:
                frame_record["total_moved_mm_after"] = float(total_moved)
                result["frames"].append(frame_record)
                result["status"] = "DEGRADED"
                result["reason"] = "dx_mm_missing"
                break

            raw_step = float(dx_mm) * CARRIAGE_TARGETING_STEP_GAIN
            clipped_step = float(np.clip(
                raw_step,
                -CARRIAGE_TARGETING_MAX_STEP_MM,
                CARRIAGE_TARGETING_MAX_STEP_MM,
            ))
            move_mm = float(rail_move_sign * clipped_step)

            if abs(move_mm) < CARRIAGE_TARGETING_MIN_STEP_MM:
                frame_record["move_command_mm"] = move_mm
                frame_record["total_moved_mm_after"] = float(total_moved)
                result["frames"].append(frame_record)
                result["status"] = "DEGRADED"
                result["reason"] = "step_below_minimum_before_target_reached"
                break

            if abs(total_moved + move_mm) > CARRIAGE_TARGETING_TOTAL_LIMIT_MM:
                frame_record["move_command_mm"] = move_mm
                frame_record["total_moved_mm_after"] = float(total_moved)
                result["frames"].append(frame_record)
                result["status"] = "DEGRADED"
                result["reason"] = "total_movement_limit_reached"
                break

            print(
                f"[CARRIAGE-TARGET] rail move {move_mm:+.1f} mm "
                f"(section={section_id}, sign={rail_move_sign:+.1f})"
            )
            stepper.move_mm(move_mm, pps=pps)
            total_moved += move_mm

            frame_record["move_command_mm"] = float(move_mm)
            frame_record["total_moved_mm_after"] = float(total_moved)
            result["frames"].append(frame_record)
            result["moves"].append({
                "iteration": int(i),
                "dx_mm": float(dx_mm),
                "move_mm": float(move_mm),
                "total_moved_mm": float(total_moved),
            })
            result["total_moved_mm"] = float(total_moved)

            time.sleep(CARRIAGE_TARGETING_SETTLE_S)

        else:
            result["status"] = "DEGRADED"
            result["reason"] = "max_iterations_reached"

    except Exception as exc:
        result["status"] = "FAILED"
        result["reason"] = f"exception: {exc}"
        result["error"] = str(exc)
        print(f"[CARRIAGE-TARGET][ERR] {exc}")

    result["total_moved_mm"] = float(total_moved)
    result["plant_lock_final"] = result.get("plant_lock_final") or _json_safe(lock)
    result["end_time"] = utc_now_iso()

    _write_json(Path(result["summary_json"]), result)
    print(
        f"[CARRIAGE-TARGET] done status={result['status']} "
        f"reason={result.get('reason')} total={total_moved:+.1f} mm "
        f"dir={out_dir}"
    )

    return result
