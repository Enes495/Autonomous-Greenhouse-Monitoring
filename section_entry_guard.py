#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
section_entry_guard.py

Soft section-entry safety check for S2P1 and S3P1.

Purpose:
- Detect whether a plant-sized green target is present after a section shift.
- Avoid strict plant identity decisions at this stage.
- Stop within a bounded search distance if no plausible plant is found.
- Ask the operator whether to retry, jog manually, abort, or return HOME.

This module does not decide plant identity. It only confirms that a plausible
plant-sized target is present before the normal plant acquisition starts.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional


GUARD_VERSION = "SECTION_ENTRY_GUARD_V1_1_SOFT_STABLE"

# Soft thresholds: deliberately permissive so a real plant is not ignored.
SEARCH_STEP_MM = 20.0
SEARCH_LIMIT_MM = 180.0
SETTLE_S = 0.20
CAMERA_FLUSH_N = 4

MIN_GREEN_VF = 0.025
MIN_COMPONENT_AREA_PX = 2800.0
MIN_BBOX_WIDTH_PX = 45
MIN_BBOX_HEIGHT_PX = 55
MIN_SOLIDITY = 0.30
MIN_CONFIRM_FRAMES = 2
MAX_CONSECUTIVE_CAMERA_FAILURES = 3

# Weak raw-hybrid components are allowed, but they need slightly stronger
# evidence and temporal consistency across two observations.
RAW_HYBRID_MIN_AREA_PX = 4000.0
RAW_HYBRID_MIN_BBOX_WIDTH_PX = 60
RAW_HYBRID_MIN_BBOX_HEIGHT_PX = 65
RAW_HYBRID_MIN_SOLIDITY = 0.35
RAW_HYBRID_MIN_GREEN_VF = 0.030
RAW_HYBRID_MAX_CENTER_SHIFT_PX = 140.0
RAW_HYBRID_MIN_AREA_RATIO = 0.50
RAW_HYBRID_MAX_AREA_RATIO = 2.00
RAW_HYBRID_MIN_BBOX_RATIO = 0.50
RAW_HYBRID_MAX_BBOX_RATIO = 2.00


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()




def _json_safe(value: Any) -> Any:
    """Convert analysis output into compact JSON-safe values.

    OpenCV/NumPy analysis dictionaries can contain ndarray images or masks.
    Those arrays are intentionally omitted from the section-entry log because
    the guard only needs scalar decision evidence.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    # NumPy scalar values (np.float32, np.int64, np.bool_, etc.).
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
            if scalar is not value:
                return _json_safe(scalar)
        except Exception:
            pass

    # OpenCV/NumPy arrays are not useful in the JSON log and can be very large.
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            return {
                "omitted_nonserializable_array": True,
                "shape": [int(x) for x in value.shape],
                "dtype": str(value.dtype),
            }
        except Exception:
            return {"omitted_nonserializable_array": True}

    return str(value)

def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = _json_safe(payload)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(safe_payload, handle, ensure_ascii=False, indent=2)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _component_is_plausible(
    selected: Optional[Dict[str, Any]],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Return a permissive plant-presence decision, not plant identity.

    Plant-core detections use the original soft thresholds. A weaker
    ``raw_hybrid`` centre is still accepted, but only with a slightly stronger
    area/shape requirement and later temporal-stability confirmation.
    """
    vf = _safe_float(metrics.get("vf"), 0.0)

    if not isinstance(selected, dict):
        return {
            "plausible": False,
            "reason": "no_selected_component",
            "vf": vf,
        }

    area = _safe_float(selected.get("area"), 0.0)
    solidity = _safe_float(selected.get("solidity"), 0.0)

    bbox = (
        selected.get("bbox_frame")
        or selected.get("component_bbox_frame")
        or {}
    )
    width = int(bbox.get("w") or 0)
    height = int(bbox.get("h") or 0)

    selected_center = selected.get("selected_center") or {}
    source = str(
        selected_center.get("source")
        or selected.get("center_source")
        or ""
    )
    center_x = _safe_float(selected_center.get("x"), float("nan"))
    center_y = _safe_float(selected_center.get("y"), float("nan"))

    side_border = bool(selected.get("side_border", False))
    selection_is_safe = not side_border

    size_ok = (
        area >= MIN_COMPONENT_AREA_PX
        and width >= MIN_BBOX_WIDTH_PX
        and height >= MIN_BBOX_HEIGHT_PX
    )
    shape_ok = solidity >= MIN_SOLIDITY
    vegetation_ok = vf >= MIN_GREEN_VF

    normal_accept = (
        size_ok
        and shape_ok
        and vegetation_ok
        and selection_is_safe
    )
    soft_accept = (
        area >= (MIN_COMPONENT_AREA_PX * 0.75)
        and width >= int(MIN_BBOX_WIDTH_PX * 0.8)
        and height >= int(MIN_BBOX_HEIGHT_PX * 0.8)
        and vf >= (MIN_GREEN_VF * 1.6)
        and selection_is_safe
    )

    raw_hybrid = source == "raw_hybrid"
    if raw_hybrid:
        raw_hybrid_accept = (
            area >= RAW_HYBRID_MIN_AREA_PX
            and width >= RAW_HYBRID_MIN_BBOX_WIDTH_PX
            and height >= RAW_HYBRID_MIN_BBOX_HEIGHT_PX
            and solidity >= RAW_HYBRID_MIN_SOLIDITY
            and vf >= RAW_HYBRID_MIN_GREEN_VF
            and selection_is_safe
        )
        plausible = bool(raw_hybrid_accept)
        reason = (
            "plausible_raw_hybrid_requires_stability"
            if plausible
            else "raw_hybrid_below_soft_stable_threshold"
        )
    else:
        raw_hybrid_accept = None
        plausible = bool(normal_accept or soft_accept)
        reason = (
            "plausible_plant_presence"
            if plausible
            else "component_below_soft_presence_threshold"
        )

    return {
        "plausible": plausible,
        "reason": reason,
        "vf": vf,
        "area": area,
        "solidity": solidity,
        "bbox_width": width,
        "bbox_height": height,
        "center_x": None if center_x != center_x else center_x,
        "center_y": None if center_y != center_y else center_y,
        "side_border": side_border,
        "center_source": source,
        "requires_temporal_stability": bool(raw_hybrid),
        "normal_accept": normal_accept,
        "soft_accept": soft_accept,
        "raw_hybrid_accept": raw_hybrid_accept,
    }


def _raw_hybrid_is_stable(
    previous_obs: Optional[Dict[str, Any]],
    current_obs: Dict[str, Any],
) -> Dict[str, Any]:
    """Check whether two weak raw-hybrid observations describe one stable target."""
    result = {
        "stable": False,
        "reason": "no_previous_observation",
        "center_shift_px": None,
        "area_ratio": None,
        "bbox_width_ratio": None,
        "bbox_height_ratio": None,
    }

    if not isinstance(previous_obs, dict):
        return result

    if previous_obs.get("center_source") != "raw_hybrid":
        result["reason"] = "previous_source_not_raw_hybrid"
        return result

    if not previous_obs.get("plausible", False):
        result["reason"] = "previous_raw_hybrid_not_plausible"
        return result

    px = _safe_float(previous_obs.get("center_x"), float("nan"))
    py = _safe_float(previous_obs.get("center_y"), float("nan"))
    cx = _safe_float(current_obs.get("center_x"), float("nan"))
    cy = _safe_float(current_obs.get("center_y"), float("nan"))

    if any(v != v for v in (px, py, cx, cy)):
        result["reason"] = "center_missing"
        return result

    center_shift = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5

    prev_area = max(_safe_float(previous_obs.get("area"), 0.0), 1.0)
    curr_area = max(_safe_float(current_obs.get("area"), 0.0), 1.0)
    area_ratio = curr_area / prev_area

    prev_w = max(_safe_float(previous_obs.get("bbox_width"), 0.0), 1.0)
    curr_w = max(_safe_float(current_obs.get("bbox_width"), 0.0), 1.0)
    width_ratio = curr_w / prev_w

    prev_h = max(_safe_float(previous_obs.get("bbox_height"), 0.0), 1.0)
    curr_h = max(_safe_float(current_obs.get("bbox_height"), 0.0), 1.0)
    height_ratio = curr_h / prev_h

    stable = (
        center_shift <= RAW_HYBRID_MAX_CENTER_SHIFT_PX
        and RAW_HYBRID_MIN_AREA_RATIO <= area_ratio <= RAW_HYBRID_MAX_AREA_RATIO
        and RAW_HYBRID_MIN_BBOX_RATIO <= width_ratio <= RAW_HYBRID_MAX_BBOX_RATIO
        and RAW_HYBRID_MIN_BBOX_RATIO <= height_ratio <= RAW_HYBRID_MAX_BBOX_RATIO
    )

    result.update({
        "stable": bool(stable),
        "reason": "raw_hybrid_temporally_stable" if stable else "raw_hybrid_temporally_unstable",
        "center_shift_px": float(center_shift),
        "area_ratio": float(area_ratio),
        "bbox_width_ratio": float(width_ratio),
        "bbox_height_ratio": float(height_ratio),
    })
    return result


def _capture_and_check(
    cap,
    analyse_frame_func: Callable,
    capture_frame_func: Callable,
) -> Dict[str, Any]:
    frame = capture_frame_func(cap, flush_n=CAMERA_FLUSH_N)
    if frame is None:
        return {
            "captured": False,
            "plausible": False,
            "reason": "camera_read_failed",
        }

    try:
        selected, status, _vis, _mask, metrics = analyse_frame_func(
            frame,
            plant_lock=None,
        )
    except Exception as exc:
        return {
            "captured": True,
            "plausible": False,
            "reason": "analysis_failed",
            "error": str(exc),
        }

    presence = _component_is_plausible(selected, metrics or {})
    return {
        "captured": True,
        "selection_status": status,
        "selected_component": selected,
        "metrics": metrics,
        **presence,
    }


def _manual_jog_menu(stepper, move_pps: float) -> None:
    print("\n[SECTION-ENTRY][MANUAL-JOG]")
    print("Enter small movements only. Positive = forward, negative = backward.")
    print("Enter 0 when positioning is complete.")

    while True:
        raw = input("Jog distance mm: ").strip()
        try:
            mm = float(raw)
        except Exception:
            print("[SECTION-ENTRY][ERR] Enter a numeric value.")
            continue

        if abs(mm) < 1e-9:
            return

        if abs(mm) > 250.0:
            print("[SECTION-ENTRY][ERR] Maximum single manual jog is 250 mm.")
            continue

        stepper.move_mm(mm, pps=move_pps)
        try:
            print(f"[SECTION-ENTRY] software rail position={stepper.get_pos_mm():+.1f} mm")
        except Exception:
            pass


def _manual_home_return(stepper, arm, move_pps: float) -> bool:
    print("\n[SECTION-ENTRY][HOME]")
    print(
        "A mechanical blockage may have caused software and physical rail "
        "positions to differ. Enter a manually confirmed return distance."
    )

    while True:
        raw = input("Confirmed HOME return distance in mm (0 = cancel): ").strip()
        try:
            distance = float(raw)
        except Exception:
            print("[SECTION-ENTRY][ERR] Enter a numeric value.")
            continue

        if distance == 0:
            return False
        if distance < 0:
            print("[SECTION-ENTRY][ERR] Enter a positive distance; direction is handled automatically.")
            continue

        confirm = input(f"Confirm carriage movement {-abs(distance):+.1f} mm toward HOME? [y/n]: ").strip().lower()
        if confirm not in ("y", "yes"):
            print("[SECTION-ENTRY] HOME return cancelled.")
            return False

        try:
            arm.goto_home(time_ms=1000)
            time.sleep(0.4)
        except Exception as exc:
            print(f"[SECTION-ENTRY][WARN] Arm HOME command failed: {exc}")

        stepper.move_mm(-abs(distance), pps=move_pps)
        print("[SECTION-ENTRY] Manual HOME return completed.")
        return True


def run_section_entry_guard(
    *,
    section_id: int,
    target_plant_id: str,
    section_shift_commanded_mm: float,
    cap,
    stepper,
    arm,
    plant_dir: Path,
    file_prefix: str,
    analyse_frame_func: Callable,
    capture_frame_func: Callable,
    scan_pps: float,
    move_pps: float,
) -> Dict[str, Any]:
    """
    Run a bounded, operator-assisted soft presence check.

    Returns a dictionary with final_action:
      CONTINUE, ABORT_KEEP_POSITION, HOME_RETURNED
    """
    result: Dict[str, Any] = {
        "guard_version": GUARD_VERSION,
        "section_id": int(section_id),
        "target_plant_id": str(target_plant_id),
        "section_shift_commanded_mm": float(section_shift_commanded_mm),
        "search_step_mm": float(SEARCH_STEP_MM),
        "search_limit_mm_per_attempt": float(SEARCH_LIMIT_MM),
        "thresholds": {
            "min_green_vf": MIN_GREEN_VF,
            "min_component_area_px": MIN_COMPONENT_AREA_PX,
            "min_bbox_width_px": MIN_BBOX_WIDTH_PX,
            "min_bbox_height_px": MIN_BBOX_HEIGHT_PX,
            "min_solidity": MIN_SOLIDITY,
            "min_confirm_frames": MIN_CONFIRM_FRAMES,
            "raw_hybrid_min_area_px": RAW_HYBRID_MIN_AREA_PX,
            "raw_hybrid_min_bbox_width_px": RAW_HYBRID_MIN_BBOX_WIDTH_PX,
            "raw_hybrid_min_bbox_height_px": RAW_HYBRID_MIN_BBOX_HEIGHT_PX,
            "raw_hybrid_min_solidity": RAW_HYBRID_MIN_SOLIDITY,
            "raw_hybrid_min_green_vf": RAW_HYBRID_MIN_GREEN_VF,
            "raw_hybrid_max_center_shift_px": RAW_HYBRID_MAX_CENTER_SHIFT_PX,
        },
        "start_time": utc_now_iso(),
        "end_time": None,
        "attempts": [],
        "plant_presence_confirmed": False,
        "final_action": None,
        "stop_reason": None,
        "operator_actions": [],
    }

    output_path = Path(plant_dir) / f"{file_prefix}_section_entry_check.json"
    result["output_json_path"] = str(output_path)

    attempt_no = 0

    while True:
        attempt_no += 1
        attempt = {
            "attempt_no": attempt_no,
            "start_time": utc_now_iso(),
            "end_time": None,
            "search_moved_mm": 0.0,
            "confirm_counter": 0,
            "observations": [],
            "status": "RUNNING",
        }

        print("\n" + "=" * 58)
        print(f"[SECTION-ENTRY] Soft presence check for {target_plant_id}")
        print(
            f"[SECTION-ENTRY] Search limit={SEARCH_LIMIT_MM:.1f} mm, "
            f"step={SEARCH_STEP_MM:.1f} mm"
        )
        print("[SECTION-ENTRY] This is a permissive plant-presence check, not identity validation.")
        print("=" * 58)

        moved = 0.0
        confirm_counter = 0
        camera_failures = 0
        previous_plausible_obs = None

        while moved <= SEARCH_LIMIT_MM + 1e-6:
            obs = _capture_and_check(
                cap=cap,
                analyse_frame_func=analyse_frame_func,
                capture_frame_func=capture_frame_func,
            )
            obs["search_moved_mm"] = float(moved)
            obs["timestamp"] = utc_now_iso()
            # Keep the returned result JSON-safe as well as the written file.
            # This matters when greenhouse_main stores the guard result inside
            # a session checkpoint after an operator stop.
            obs = _json_safe(obs)
            attempt["observations"].append(obs)

            if not obs.get("captured", False):
                camera_failures += 1
            else:
                camera_failures = 0

            if obs.get("plausible", False):
                if obs.get("requires_temporal_stability", False):
                    stability = _raw_hybrid_is_stable(
                        previous_plausible_obs,
                        obs,
                    )
                    obs["temporal_stability"] = stability

                    if stability.get("stable", False):
                        confirm_counter += 1
                    else:
                        # The first acceptable raw-hybrid frame becomes the
                        # reference frame but does not independently confirm a
                        # section-entry target.
                        confirm_counter = 1
                else:
                    confirm_counter += 1

                previous_plausible_obs = obs
            else:
                # Soft decay rather than immediate reset avoids rejecting a real
                # plant because of one poor frame.
                confirm_counter = max(0, confirm_counter - 1)

            attempt["confirm_counter"] = int(confirm_counter)

            print(
                f"[SECTION-ENTRY] moved={moved:.1f} mm "
                f"plausible={obs.get('plausible', False)} "
                f"confirm={confirm_counter}/{MIN_CONFIRM_FRAMES} "
                f"vf={_safe_float(obs.get('vf'), 0.0):.3f} "
                f"area={_safe_float(obs.get('area'), 0.0):.0f}"
            )

            if confirm_counter >= MIN_CONFIRM_FRAMES:
                attempt["status"] = "PLANT_PRESENCE_CONFIRMED"
                attempt["end_time"] = utc_now_iso()
                attempt["search_moved_mm"] = float(moved)
                result["attempts"].append(attempt)
                result["plant_presence_confirmed"] = True
                result["final_action"] = "CONTINUE"
                result["stop_reason"] = "PLAUSIBLE_PLANT_PRESENT"
                result["end_time"] = utc_now_iso()
                _write_json(output_path, result)
                print(f"[SECTION-ENTRY][PASS] Plausible plant presence confirmed for {target_plant_id}.")
                return result

            if camera_failures >= MAX_CONSECUTIVE_CAMERA_FAILURES:
                attempt["status"] = "CAMERA_FAILURE_LIMIT"
                break

            if moved >= SEARCH_LIMIT_MM:
                attempt["status"] = "SEARCH_LIMIT_REACHED"
                break

            step = min(SEARCH_STEP_MM, SEARCH_LIMIT_MM - moved)
            if step <= 0:
                attempt["status"] = "SEARCH_LIMIT_REACHED"
                break

            stepper.move_mm(step, pps=scan_pps)
            moved += step
            attempt["search_moved_mm"] = float(moved)
            time.sleep(SETTLE_S)

        attempt["end_time"] = utc_now_iso()
        attempt["search_moved_mm"] = float(moved)
        result["attempts"].append(attempt)
        result["stop_reason"] = attempt["status"]
        result["end_time"] = utc_now_iso()
        _write_json(output_path, result)

        print("\n[SECTION-ENTRY][STOP]")
        print(f"Target: {target_plant_id}")
        print(f"Reason: {attempt['status']}")
        print(f"Commanded section shift: {section_shift_commanded_mm:.1f} mm")
        print(f"Guard search used in this attempt: {moved:.1f} mm")
        try:
            print(f"Current software rail position: {stepper.get_pos_mm():+.1f} mm")
        except Exception:
            pass
        print("Possible causes: mechanical blockage, incomplete section shift, missing plant, or plant outside the expected area.")

        print("\n1) Problem resolved — retry the bounded section-entry check")
        print("2) Manually jog carriage, then retry")
        print("3) Abort session and keep current carriage position")
        print("4) Return carriage to HOME using a manually confirmed distance")

        choice = input("Select action: ").strip()
        result["operator_actions"].append({
            "timestamp": utc_now_iso(),
            "choice": choice,
        })

        if choice == "1":
            result["end_time"] = utc_now_iso()
            _write_json(output_path, result)
            continue

        if choice == "2":
            _manual_jog_menu(stepper=stepper, move_pps=move_pps)
            result["end_time"] = utc_now_iso()
            _write_json(output_path, result)
            continue

        if choice == "3":
            result["final_action"] = "ABORT_KEEP_POSITION"
            result["end_time"] = utc_now_iso()
            _write_json(output_path, result)
            print("[SECTION-ENTRY] Session will stop and preserve the current carriage position.")
            return result

        if choice == "4":
            home_done = _manual_home_return(
                stepper=stepper,
                arm=arm,
                move_pps=move_pps,
            )
            if home_done:
                result["final_action"] = "HOME_RETURNED"
                result["end_time"] = utc_now_iso()
                _write_json(output_path, result)
                return result
            print("[SECTION-ENTRY] HOME return was cancelled. Choose another action.")
            continue

        print("[SECTION-ENTRY][ERR] Unknown option.")
