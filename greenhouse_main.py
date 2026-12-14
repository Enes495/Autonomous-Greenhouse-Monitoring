#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
greenhouse_main.py

Phase 1 main orchestration:
- Single acquisition authority for the greenhouse system.
- Creates session identifiers and runs the section/plant loop.
- Calls center_and_shoot.run_for_plant() for capture-side acquisition.
- Calls greenhouse_sensors.collect_sensors() for Phase 1 event-driven sensor reads.
- Resolves sensor binding and final plant status.
- Writes the final immutable *_event.json record.
- Upload is intentionally NOT part of the acquisition truth path.

Important Phase 1 rules:
- Final top-level control model is greenhouse_main.py.
- Upload/sync remains a separate operational layer.
- Final immutable event write happens only here.
- Preview/quality gate remains disabled in Phase 1.
- This file runs once per direct invocation.

Sensor architecture note:
- Event-driven plant sensors in Phase 1:
    * soil
    * leaf humidity / leaf temperature
    * PAR
- Continuous background sensors must be handled by a separate service.
- Atmospheric matching is deferred to a derived sidecar.

Serializer note:
- build_event_record() currently relies on dataclasses.asdict(ctx).
- This is acceptable in Phase 1.
- A dedicated serializer should replace it in a later phase if schema control becomes stricter.
"""

import json
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from arm import Arm, PLANT_POSITIONS
from motion_stepper import Stepper
from center_and_shoot_test import (
    run_for_plant,
    run_manual_current_position,
    adaptive_analyse_frame,
    adaptive_create_or_update_lock,
    _exact_capture_frame,
    ALIGN_PPS,
)
from settings import SETTINGS, DATA_ROOT, PROFILES_DIR, ACQUISITION_MODE

if ACQUISITION_MODE == "full":
    from greenhouse_sensors import collect_sensors
else:
    def collect_sensors(**kwargs):
        return None, None, None
from carriage_release import release_locked_plant_before_next_scan
from smart_monitor_controller_smart_v1 import (
    evaluate_current_event,
    register_transition_anchor,
)
from dynamic_bridge_controller_smart_v1 import recommend_dynamic_bridge
from section_entry_guard import run_section_entry_guard
from plant_identity_validator_v1 import evaluate_plant_identity
from error_codes import (
    SYS_E01,
    SYS_E02,
    SYS_E03,
    SYS_E07,
    SYS_E08,
    SB_S01,
    SB_E02,
    SB_E03,
    MV_S01,
    MV_S02,
    MV_S03,
    PL_S01,
    PL_S02,
    PL_S03,
    PL_E01,
    PL_E07,
    PL_E08,
    IO_E03,
)

# CONFIGURATION / CONSTANTS




# Smart monitoring V1: logging-only runtime support.
# This layer does not apply movement or control decisions.
SMART_RUNTIME_PROFILES_DIR = PROFILES_DIR
DATA_BASE_DIR = DATA_ROOT
SMART_RUNTIME_STATE_DIR = DATA_BASE_DIR / "_smart_runtime_state_v1"
SESSION_DIR = DATA_BASE_DIR / "_sessions"
RECOVERY_CHECKPOINT_PATH = SESSION_DIR / "automatic_recovery_checkpoint.json"
MIN_FREE_SPACE_GB = 5.0

DATA_BASE_DIR.mkdir(parents=True, exist_ok=True)
SESSION_DIR.mkdir(parents=True, exist_ok=True)
# Phase 1 note:
# RUN_MODE remains a fixed configuration value for now.
# It should become a runtime parameter in a later phase.
RUN_MODE = "FULL"  # FULL | FULL_OVERRIDE | MANUAL_REVISIT

OPERATOR_ID = SETTINGS["operator_id"]
GREENHOUSE_ID = SETTINGS["greenhouse_id"]

CODE_VERSION = "PHASE_1_MAIN_CARRIAGE_TARGETING_TEST"
THRESHOLD_VERSION = "PHASE_1_DEFAULT"
CALIBRATION_VERSION = "PHASE_1_DEFAULT"

NUM_SECTIONS = SETTINGS["num_sections"]
PLANTS_PER_SECTION = SETTINGS["plants_per_section"]

SECTION_SHIFT_MM = {int(k): float(v) for k, v in SETTINGS["section_shift_mm"].items()}

STEPS_PER_MM = SETTINGS["steps_per_mm"]
SCAN_PPS = SETTINGS["scan_pps"]
MOVE_PPS = SETTINGS["move_pps"]

ENA_PIN = SETTINGS["ena_pin"]
DIR_PIN = SETTINGS["dir_pin"]
PUL_PIN = SETTINGS["pul_pin"]
DIR_FWD_IS = SETTINGS["dir_fwd_is"]

# TEST VERSION: current-plant clearance is controlled by greenhouse_main.py,
# after image capture + sensor collection + event writing.
AUTO_CLEAR_ENABLED = True
AUTO_CLEAR_STEP_MM = 20.0
AUTO_CLEAR_MIN_MM = 60.0
AUTO_CLEAR_MAX_MM = 140.0

# After a successful/attempted release, move a short extra distance in the
# normal scan direction before the next plant scan starts. This is not a scan;
# it is a bridge movement to get physically closer to the next plant and reduce
# repeat-HIT on the previous target.
POST_RELEASE_ADVANCE_ENABLED = True
POST_RELEASE_ADVANCE_S = 6.5
POST_RELEASE_ADVANCE_PPS = SCAN_PPS
POST_RELEASE_ADVANCE_ONLY_IF_NEXT_PLANT = True

# Dynamic Bridge assisted control.
# A valid V3 runtime profile supplies the bridge distance. If no valid
# recommendation is available, the carriage performs no blind bridge and the
# normal visual scan starts from the completed release position.
DYNAMIC_BRIDGE_ASSISTED_ENABLED = True
DYNAMIC_BRIDGE_FALLBACK_MM = 0.0
DYNAMIC_BRIDGE_MAX_APPLIED_MM = 205.0

CAMERA_INDEX = SETTINGS["camera_index"]
ARM_PORT = SETTINGS["arm_port"]
ARM_BAUD = SETTINGS["arm_baud"]

# Plant Identity assisted control.
# The validator never moves hardware. The main script asks the operator only
# for uncertain/wrong-like classifications. Confirmed and likely targets
# continue through the existing flow.
PLANT_IDENTITY_ASSISTED_ENABLED = True
PLANT_IDENTITY_REVIEW_CLASSES = {
    "UNCERTAIN_TARGET",
    "POSSIBLE_PREVIOUS_PLANT",
    "POSSIBLE_WRONG_OBJECT",
    "INSUFFICIENT_EVIDENCE",
}

# SMALL HELPERS

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ts_tag_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_plant_id(section_id: int, plant_index: int) -> str:
    return f"S{section_id}P{plant_index}"


def make_session_id(session_type: str, ts_tag: str) -> str:
    if session_type == "FULL":
        return f"SES_FULL_{ts_tag}"
    if session_type == "FULL_OVERRIDE":
        return f"SES_FULL_OVERRIDE_{ts_tag}"
    if session_type == "MANUAL_REVISIT":
        return f"SES_MANUAL_REVISIT_{ts_tag}"
    raise ValueError(f"Unsupported session_type: {session_type}")


def ensure_dirs_for_plant(section_id: int, plant_index: int) -> Path:
    plant_id = make_plant_id(section_id, plant_index)
    plant_dir = DATA_BASE_DIR / f"section{section_id}" / plant_id
    plant_dir.mkdir(parents=True, exist_ok=True)
    return plant_dir


def ensure_session_dir() -> Path:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    return SESSION_DIR


def write_json_file(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def get_free_space_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def build_session_record(session_id: str, session_type: str) -> Dict[str, Any]:
    return {
        "session_id": session_id,
        "session_type": session_type,
        "acquisition_mode": ACQUISITION_MODE,
        "linked_previous_session_id": None,
        "operator_id": OPERATOR_ID,
        "greenhouse_id": GREENHOUSE_ID,
        "start_time": utc_now_iso(),
        "end_time": None,
        "code_version": CODE_VERSION,
        "threshold_version": THRESHOLD_VERSION,
        "calibration_version": CALIBRATION_VERSION,
        "override_reason": None,
        "revisit_reason": None,
        "summary": {
            "plants_attempted": 0,
            "plants_full_success": 0,
            "plants_partial_success": 0,
            "plants_failed": 0,
            "plants_recovered": 0,
            "sensor_binding_failures": 0,
            "sensor_binding_not_applicable_count": 0,
            "sensor_binding_full_count": 0,
            "sensor_binding_partial_count": 0,
            "multiview_full_count": 0,
            "multiview_partial_count": 0,
            "missed_plant_count": 0,
            "failure_codes": {},
        },
        "initialization": {
            "camera_ready": False,
            "arm_ready": False,
            "rail_ready": False,
            "storage_ready": False,
            "disk_space_ok": False,
            "tof_ready": "NOT_CHECKED",
            "event_soil_sensor_ready": "NOT_CHECKED",
            "event_leaf_sensor_ready": "NOT_CHECKED",
            "event_par_sensor_ready": "NOT_CHECKED",
            "background_service_ready": "NOT_CHECKED",
        },
    }


def update_failure_histogram(summary: Dict[str, Any], code: Optional[str]) -> None:
    if not code:
        return

    if code not in summary["failure_codes"]:
        summary["failure_codes"][code] = 0

    summary["failure_codes"][code] += 1


def build_event_record(ctx, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    event_record = asdict(ctx)
    event_record["acquisition_mode"] = ACQUISITION_MODE
    event_record["greenhouse_id"] = GREENHOUSE_ID
    event_record["release_adapter_version"] = "REPOSITORY_ADAPTER_V1"
    event_record["code_version"] = CODE_VERSION
    event_record["threshold_version"] = THRESHOLD_VERSION
    event_record["calibration_version"] = CALIBRATION_VERSION
    event_record["artifacts"] = artifacts
    if ACQUISITION_MODE == "full":
        event_record["sensor_binding"]["background_match"]["sidecar_name"] = f"{ctx.plant_id}_{ctx.ts_tag}_background_match.json"
    return event_record


def build_sensor_binding_block(
    sensor_payload: Optional[Dict[str, Any]],
    sensor_json_path: Optional[Path],
) -> Dict[str, Any]:
    """
    Phase 1 sensor-binding policy:
    - atmospheric matching is deferred to a derived sidecar
    - continuous background sensors are not processed here
    - event-driven sensors only:
        * soil
        * leaf
        * PAR
    """
    if ACQUISITION_MODE == "imaging":
        return {"status": "NOT_APPLICABLE", "code": None, "mode": "IMAGING_ONLY",
                "reference_timestamp": None, "background_match": {"status": "NOT_APPLICABLE", "implemented": False, "used": False},
                "event_sensors": {"soil_read_ok": None, "leaf_read_ok": None, "par_read_ok": None},
                "sensor_json_path": None, "details": {"reason": "environmental_sensors_disabled"}}
    if sensor_payload is None:
        return {
            "status": "FAILED",
            "code": SB_E02,
            "mode": "PHASE_1_EVENT_ONLY",
            "reference_timestamp": None,
            "background_match": {
                "implemented": True,
                "status": "DEFERRED_TO_SIDECAR",
                "used": False,
                "matched_record_id": None,
                "delta_t_sec": None,
                "sync_valid": None,
                "error_code": None,
            },
            "event_sensors": {
                "soil_read_ok": False,
                "leaf_read_ok": False,
                "par_read_ok": False,
            },
            "sensor_json_path": None,
            "details": {
                "reason": "sensor_payload_missing",
            },
        }

    sensor_status = sensor_payload.get("sensor_status", {}) or {}

    soil_ok = bool(sensor_status.get("soil_ok", False))
    leaf_ok = bool(sensor_status.get("leaf_ok", False))
    par_ok = bool(sensor_status.get("par_ok", False))

    ok_count = sum([1 if soil_ok else 0, 1 if leaf_ok else 0, 1 if par_ok else 0])

    if ok_count == 3:
        status_code = SB_S01
        status_text = "SUCCESS"
    elif ok_count == 0:
        status_code = SB_E02
        status_text = "FAILED"
    else:
        status_code = SB_E03
        status_text = "DEGRADED"

    return {
        "status": status_text,
        "code": status_code,
        "mode": "PHASE_1_EVENT_ONLY",
        "reference_timestamp": sensor_payload.get("timestamp"),
        "background_match": {
            "implemented": True,
            "status": "DEFERRED_TO_SIDECAR",
            "used": False,
            "matched_record_id": None,
            "delta_t_sec": None,
            "sync_valid": None,
            "error_code": None,
        },
        "event_sensors": {
            "soil_read_ok": soil_ok,
            "leaf_read_ok": leaf_ok,
            "par_read_ok": par_ok,
        },
        "sensor_json_path": str(sensor_json_path) if sensor_json_path else None,
        "details": {
            "reason": "phase_1_event_only_binding",
        },
    }


def resolve_final_status(ctx, capture_summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Final status policy:
    - capture-phase hard fail => final fail
    - sensor binding fail or degrade does NOT automatically kill the plant event
      in Phase 1 if capture remains usable
    - full capture success + full sensor bind => PL_S01 or PL_S03
    - degraded capture or any sensor bind issue => PL_S02
    """
    capture_phase_status = capture_summary.get("capture_phase_status")
    capture_phase_code = capture_summary.get("capture_phase_code")
    sensor_binding_code = ctx.sensor_binding.get("code")
    recovery_used = bool(ctx.recovery_summary.get("recovery_used", False))

    if capture_phase_status == "FAILED":
        return {
            "status": "FAILED",
            "code": capture_phase_code,
            "details": {
                "reason": "capture_phase_failed",
                "recovered": recovery_used,
            },
        }

    if capture_phase_status == "SUCCESS" and (sensor_binding_code == SB_S01 or ACQUISITION_MODE == "imaging"):
        if recovery_used:
            return {
                "status": "SUCCESS",
                "code": PL_S03,
                "details": {
                    "reason": "recovered_after_retry",
                    "recovered": True,
                },
            }

        return {
            "status": "SUCCESS",
            "code": PL_S01,
            "details": {
                "reason": "imaging_success" if ACQUISITION_MODE == "imaging" else "full_success",
                "recovered": False,
            },
        }

    return {
        "status": "PARTIAL_SUCCESS",
        "code": PL_S02,
        "details": {
            "reason": "degraded_capture_or_nonfull_sensor_bind",
            "recovered": recovery_used,
        },
    }


def update_session_summary(
    session_record: Dict[str, Any],
    final_status: Dict[str, Any],
    ctx,
) -> None:
    summary = session_record["summary"]
    summary["plants_attempted"] += 1

    code = final_status.get("code")
    status = final_status.get("status")

    if bool(ctx.recovery_summary.get("recovery_used", False)):
        summary["plants_recovered"] += 1

    multiview_code = ctx.multiview_summary.get("status_code")
    if multiview_code == MV_S01:
        summary["multiview_full_count"] += 1
    elif multiview_code in (MV_S02, MV_S03):
        summary["multiview_partial_count"] += 1

    sensor_binding_code = ctx.sensor_binding.get("code")
    if ACQUISITION_MODE == "imaging":
        summary["sensor_binding_not_applicable_count"] += 1
    elif sensor_binding_code == SB_S01:
        summary["sensor_binding_full_count"] += 1
    elif sensor_binding_code in (SB_E02, SB_E03):
        summary["sensor_binding_partial_count"] += 1

    if code == PL_E07:
        summary["sensor_binding_failures"] += 1

    if code in (PL_E01, PL_E08):
        summary["missed_plant_count"] += 1

    if status == "SUCCESS" and code == PL_S01:
        summary["plants_full_success"] += 1
    elif status == "SUCCESS" and code == PL_S03:
        summary["plants_partial_success"] += 1
    elif status == "PARTIAL_SUCCESS":
        summary["plants_partial_success"] += 1
    else:
        summary["plants_failed"] += 1
        update_failure_histogram(summary, code)




def clear_current_plant_before_next_scan(stepper: Stepper, cap=None) -> Dict[str, Any]:
    """
    Test clearance stage after capture + sensor collection + event JSON write.
    Distance-governed for this test; vision-based re-arm can be added later.
    """
    result = {
        "attempted": bool(AUTO_CLEAR_ENABLED),
        "mode": "distance_clearance_after_event",
        "step_mm": AUTO_CLEAR_STEP_MM,
        "min_mm": AUTO_CLEAR_MIN_MM,
        "max_mm": AUTO_CLEAR_MAX_MM,
        "moved_mm": 0.0,
        "status": "SKIPPED",
    }
    if not AUTO_CLEAR_ENABLED:
        return result
    moved = 0.0
    print(f"[CLEAR-MAIN] clearing current plant: target={AUTO_CLEAR_MIN_MM:.1f} mm, max={AUTO_CLEAR_MAX_MM:.1f} mm")
    try:
        while moved < AUTO_CLEAR_MIN_MM and moved < AUTO_CLEAR_MAX_MM:
            step = min(AUTO_CLEAR_STEP_MM, AUTO_CLEAR_MIN_MM - moved)
            if step <= 0:
                break
            stepper.move_mm(step, pps=SCAN_PPS)
            moved += step
            result["moved_mm"] = float(moved)
            time.sleep(0.15)
        result["status"] = "CLEARED_MIN_DISTANCE" if moved >= AUTO_CLEAR_MIN_MM else "CLEAR_MAX_REACHED"
        print(f"[CLEAR-MAIN] {result['status']} moved={moved:.1f} mm")
        return result
    except Exception as exc:
        result["status"] = "FAILED"
        result["error"] = str(exc)
        print(f"[CLEAR-MAIN][WARN] clearance failed: {exc}")
        return result


def post_release_advance_before_next_scan(
    stepper: Stepper,
    plant_index: int,
    plants_per_section: int,
    requested_move_mm: Optional[float] = None,
    movement_source: str = "FIXED_TIME",
) -> Dict[str, Any]:
    """
    Bridge movement after release and before the next same-section scan.

    In assisted mode, requested_move_mm comes from the learned Dynamic Bridge
    profile. If no valid recommendation exists, requested_move_mm is zero and
    the normal visual scan starts immediately from the completed release pose.
    """
    has_next_plant = int(plant_index) < int(plants_per_section)

    fixed_planned_mm = float(
        (POST_RELEASE_ADVANCE_PPS / STEPS_PER_MM)
        * POST_RELEASE_ADVANCE_S
    )

    if requested_move_mm is None:
        planned_mm = fixed_planned_mm
        movement_source = "FIXED_TIME"
    else:
        planned_mm = max(
            0.0,
            min(
                float(requested_move_mm),
                float(DYNAMIC_BRIDGE_MAX_APPLIED_MM),
            ),
        )

    result = {
        "attempted": bool(POST_RELEASE_ADVANCE_ENABLED),
        "mode": "post_release_bridge_move_before_next_scan",
        "enabled": bool(POST_RELEASE_ADVANCE_ENABLED),
        "only_if_next_plant": bool(
            POST_RELEASE_ADVANCE_ONLY_IF_NEXT_PLANT
        ),
        "has_next_plant_in_section": bool(has_next_plant),
        "movement_source": str(movement_source),
        "duration_s": None,
        "pps": float(POST_RELEASE_ADVANCE_PPS),
        "steps_per_mm": float(STEPS_PER_MM),
        "fixed_time_reference_s": float(POST_RELEASE_ADVANCE_S),
        "fixed_time_reference_mm": fixed_planned_mm,
        "planned_mm": float(planned_mm),
        "moved_mm": 0.0,
        "status": "SKIPPED",
        "start_time": utc_now_iso(),
        "end_time": None,
    }

    if not POST_RELEASE_ADVANCE_ENABLED:
        result["reason"] = "disabled"
        result["end_time"] = utc_now_iso()
        return result

    if (
        POST_RELEASE_ADVANCE_ONLY_IF_NEXT_PLANT
        and not has_next_plant
    ):
        result["reason"] = "no_next_plant_in_current_section"
        result["end_time"] = utc_now_iso()
        print(
            "[POST-RELEASE-ADVANCE] skipped: "
            "no next plant in current section"
        )
        return result

    if planned_mm <= 0.0:
        result["reason"] = "dynamic_bridge_zero_normal_scan_fallback"
        result["status"] = "NO_BRIDGE_NORMAL_SCAN"
        result["end_time"] = utc_now_iso()
        print(
            "[POST-RELEASE-ADVANCE] no blind bridge applied; "
            "normal visual scan will start from release position"
        )
        return result

    try:
        print(
            "[POST-RELEASE-ADVANCE] moving bridge "
            f"source={movement_source}, "
            f"distance={planned_mm:.1f} mm, "
            f"pps={POST_RELEASE_ADVANCE_PPS}"
        )

        stepper.move_mm(
            planned_mm,
            pps=POST_RELEASE_ADVANCE_PPS,
        )

        result["moved_mm"] = float(planned_mm)
        result["status"] = "MOVED"
        result["reason"] = "post_release_bridge_move_completed"
        result["end_time"] = utc_now_iso()
        return result

    except Exception as exc:
        result["status"] = "FAILED"
        result["reason"] = "post_release_bridge_move_failed"
        result["error"] = str(exc)
        result["end_time"] = utc_now_iso()
        print(f"[POST-RELEASE-ADVANCE][WARN] failed: {exc}")
        return result

def parse_plant_id_text(text: str):
    raw = (text or "").strip().upper().replace(" ", "")
    if not raw:
        raise ValueError("empty plant id")
    if raw.startswith("S") and "P" in raw:
        s_part, p_part = raw[1:].split("P", 1)
        return int(s_part), int(p_part)
    if "," in raw:
        a, b = raw.split(",", 1)
        return int(a), int(b)
    raise ValueError("Use format S1P1 or 1,1")


def initialise_hardware_for_test():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(SYS_E01)
    for _ in range(3):
        cap.read()
    arm = Arm(port=ARM_PORT, baud=ARM_BAUD, dry_run=False)
    arm.open()
    arm.goto_home(time_ms=800)
    arm.goto_plant(time_ms=800)
    stepper = Stepper(
        steps_per_mm=STEPS_PER_MM,
        ena_pin=ENA_PIN,
        dir_pin=DIR_PIN,
        pul_pin=PUL_PIN,
        dir_fwd_is=DIR_FWD_IS,
        invert_enable=False,
        dry_run=False,
    )
    stepper.enable()
    stepper.set_pos_mm(0.0)
    return cap, arm, stepper


def shutdown_hardware(cap=None, arm=None, stepper=None, goto_home=True):
    try:
        if stepper is not None:
            stepper.scan_stop()
    except Exception:
        pass
    try:
        if goto_home and arm is not None:
            arm.goto_home(time_ms=1000)
            time.sleep(0.5)
    except Exception:
        pass
    try:
        if cap is not None:
            cap.release()
    except Exception:
        pass
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    try:
        if stepper is not None:
            stepper.disable()
            stepper.cleanup()
    except Exception:
        pass
    try:
        if arm is not None:
            arm.close()
    except Exception:
        pass


def write_capture_event_and_sensors(session_record: Dict[str, Any], session_path: Path, capture_result: Dict[str, Any], section_id: int, plant_index: int, plant_dir: Path) -> None:
    ctx = capture_result["ctx"]
    artifacts = capture_result["artifacts"]
    capture_summary = capture_result["capture_summary"]
    image_artifacts = {
        "center": artifacts["images"]["center"],
        "right": artifacts["images"]["right"],
        "left": artifacts["images"]["left"],
        "roi_debug": artifacts["masks"]["roi_debug"],
    }
    sensor_payload = None
    sensor_json_path = None
    excel_path = None
    try:
        sensor_payload, sensor_json_path, excel_path = collect_sensors(
            section_id=section_id,
            plant_index=plant_index,
            ts_tag=ctx.ts_tag,
            plant_dir=plant_dir,
            image_artifacts=image_artifacts,
        )
    except Exception as exc:
        print(f"[WARN] Sensor collection failed for S{section_id}P{plant_index}: {exc}")
    artifacts["sensors_json"] = str(sensor_json_path) if sensor_json_path else None
    artifacts["excel_path"] = str(excel_path) if excel_path else None
    ctx.sensor_binding = build_sensor_binding_block(sensor_payload=sensor_payload, sensor_json_path=sensor_json_path)
    ctx.final_status = resolve_final_status(ctx, capture_summary)
    ctx.end_time = utc_now_iso()
    event_json_path = plant_dir / f"{ctx.plant_id}_{ctx.ts_tag}_event.json"
    artifacts["event_json"] = str(event_json_path)
    event_record = build_event_record(ctx, artifacts)
    write_json_file(event_json_path, event_record)
    print(f"[EVENT] Immutable event saved: {event_json_path}")
    update_session_summary(session_record, ctx.final_status, ctx)
    write_json_file(session_path, session_record)


def extract_latest_plant_lock(ctx) -> Optional[Dict[str, Any]]:
    """
    Return the best available lock for post-capture release.

    Priority:
    1) carriage_targeting final lock, because this is the latest carriage-corrected target lock
    2) alignment_summary carriage_targeting final lock
    3) adaptive_post_hit_lock plant_lock
    """
    try:
        candidate_metrics = getattr(ctx, "candidate_metrics", {}) or {}
        alignment_summary = getattr(ctx, "alignment_summary", {}) or {}

        carriage_targeting = candidate_metrics.get("carriage_targeting") or {}
        lock = carriage_targeting.get("plant_lock_final")
        if isinstance(lock, dict) and lock.get("locked"):
            return lock

        alignment_carriage_targeting = alignment_summary.get("carriage_targeting") or {}
        lock = alignment_carriage_targeting.get("plant_lock_final")
        if isinstance(lock, dict) and lock.get("locked"):
            return lock

        adaptive_lock = candidate_metrics.get("adaptive_post_hit_lock") or {}
        lock = adaptive_lock.get("plant_lock")
        if isinstance(lock, dict) and lock.get("locked"):
            return lock

    except Exception as exc:
        print(f"[CARRIAGE-RELEASE][WARN] cannot extract plant lock: {exc}")

    return None



def save_recovery_checkpoint(payload: Dict[str, Any]) -> None:
    """
    Persist the minimum information required to recover after an unexpected
    interruption. The carriage's physical location is authoritative after a
    restart; stepper position is included only as diagnostic information.
    """
    checkpoint = dict(payload)
    checkpoint["updated_at"] = utc_now_iso()
    write_json_file(RECOVERY_CHECKPOINT_PATH, checkpoint)


def load_recovery_checkpoint() -> Optional[Dict[str, Any]]:
    if not RECOVERY_CHECKPOINT_PATH.exists():
        return None

    try:
        with RECOVERY_CHECKPOINT_PATH.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else None
    except Exception as exc:
        print(f"[RECOVERY][ERR] Checkpoint could not be read: {exc}")
        return None


def clear_recovery_checkpoint() -> None:
    try:
        if RECOVERY_CHECKPOINT_PATH.exists():
            RECOVERY_CHECKPOINT_PATH.unlink()
            print("[RECOVERY] Automatic checkpoint cleared.")
    except Exception as exc:
        print(f"[RECOVERY][WARN] Checkpoint could not be cleared: {exc}")


def get_next_plant(section_id: int, plant_index: int) -> Optional[tuple[int, int]]:
    if plant_index < PLANTS_PER_SECTION:
        return section_id, plant_index + 1
    if section_id < NUM_SECTIONS:
        return section_id + 1, 1
    return None


def checkpoint_for_active_plant(
    session_id: str,
    section_id: int,
    plant_index: int,
    stepper: Optional[Stepper],
) -> None:
    relative_pos = None
    try:
        if stepper is not None:
            relative_pos = float(stepper.get_pos_mm())
    except Exception:
        pass

    save_recovery_checkpoint(
        {
            "status": "IN_PROGRESS",
            "session_id": session_id,
            "section_id": int(section_id),
            "plant_index": int(plant_index),
            "plant_id": make_plant_id(section_id, plant_index),
            "resume_strategy": "CURRENT_PHYSICAL_POSITION",
            "relative_stepper_position_mm": relative_pos,
            "note": (
                "On restart, retry this plant from the carriage's current physical "
                "position. Do not begin with a forward scan."
            ),
        }
    )


def checkpoint_for_next_plant(
    session_id: str,
    section_id: int,
    plant_index: int,
    stepper: Optional[Stepper],
) -> None:
    next_plant = get_next_plant(section_id, plant_index)

    if next_plant is None:
        clear_recovery_checkpoint()
        return

    next_section, next_index = next_plant
    relative_pos = None
    try:
        if stepper is not None:
            relative_pos = float(stepper.get_pos_mm())
    except Exception:
        pass

    # A section transition still has to be physically executed by the running
    # process. The checkpoint is changed to READY_NORMAL_SCAN only after that
    # shift has completed.
    if next_section != section_id:
        status = "WAITING_SECTION_SHIFT"
        resume_strategy = "MANUAL_VERIFICATION_REQUIRED"
    else:
        status = "READY_NORMAL_SCAN"
        resume_strategy = "NORMAL_SCAN"

    save_recovery_checkpoint(
        {
            "status": status,
            "session_id": session_id,
            "section_id": int(next_section),
            "plant_index": int(next_index),
            "plant_id": make_plant_id(next_section, next_index),
            "resume_strategy": resume_strategy,
            "relative_stepper_position_mm": relative_pos,
        }
    )


def run_automatic_recovery_from_checkpoint() -> None:
    checkpoint = load_recovery_checkpoint()
    if checkpoint is None:
        print("[RECOVERY] No automatic recovery checkpoint exists.")
        return

    status = str(checkpoint.get("status", "UNKNOWN"))
    section_id = int(checkpoint["section_id"])
    plant_index = int(checkpoint["plant_index"])
    plant_id = make_plant_id(section_id, plant_index)

    print("\n========== AUTOMATIC RECOVERY ==========")
    print(f"[RECOVERY] checkpoint status={status}")
    print(f"[RECOVERY] target={plant_id}")
    print(
        "[RECOVERY] The carriage's current physical position is treated as the "
        "restart reference; software position will be zeroed there."
    )

    if status == "WAITING_SECTION_SHIFT":
        print(
            "[RECOVERY][STOP] The previous run stopped around a section transition. "
            "Automatic recovery is unsafe because the script cannot prove whether "
            "the section shift completed. Use manual positioning, then mode 4."
        )
        return

    retry_current_position = status == "IN_PROGRESS"

    run_session(
        start_section_id=section_id,
        start_plant_index=plant_index,
        continuation_mode=True,
        retry_first_plant_from_current_position=retry_current_position,
        recovery_checkpoint=checkpoint,
    )



def update_identity_decision_json(
    identity_result: Dict[str, Any],
    review_payload: Dict[str, Any],
) -> None:
    """Append operator-assisted review to the separate identity JSON."""
    output_value = identity_result.get("output_json_path")
    if not output_value:
        return

    output_path = Path(output_value)
    payload = dict(identity_result)
    payload["operator_review"] = review_payload
    payload["action_applied"] = bool(
        review_payload.get("action") not in (None, "NO_REVIEW_REQUIRED")
    )
    payload["assisted_final_action"] = review_payload.get("action")
    write_json_file(output_path, payload)


def run_identity_operator_review(
    *,
    identity_result: Dict[str, Any],
    plant_id: str,
) -> Dict[str, Any]:
    """
    Safe first assisted mode.

    This function never moves the rail or arm. It only returns an operator
    decision to the main orchestration.
    """
    classification = str(
        identity_result.get("identity_classification")
        or "INSUFFICIENT_EVIDENCE"
    )
    confidence = identity_result.get("confidence_score")

    print("\n" + "=" * 62)
    print("[PLANT-IDENTITY][OPERATOR REVIEW]")
    print(f"Plant: {plant_id}")
    print(f"Classification: {classification}")
    print(f"Confidence: {confidence}")
    print("1) Correct plant — continue normal flow")
    print("2) Previous plant — stop safely and retry this plant later")
    print("3) Wrong object — stop safely and retry this plant later")
    print("4) Uncertain — stop safely for manual verification")
    print("5) Continue this event and use LOGGING_ONLY for the rest of session")
    print("=" * 62)

    while True:
        choice = input("Select identity action: ").strip()

        if choice == "1":
            return {
                "reviewed_at": utc_now_iso(),
                "operator_label": "CORRECT_PLANT",
                "action": "CONTINUE_NORMAL_FLOW",
                "stop_session": False,
                "disable_assisted_for_session": False,
            }

        if choice == "2":
            return {
                "reviewed_at": utc_now_iso(),
                "operator_label": "WRONG_PREVIOUS_PLANT",
                "action": "STOP_KEEP_POSITION_RETRY_CURRENT_PLANT",
                "stop_session": True,
                "disable_assisted_for_session": False,
            }

        if choice == "3":
            return {
                "reviewed_at": utc_now_iso(),
                "operator_label": "WRONG_OBJECT",
                "action": "STOP_KEEP_POSITION_RETRY_CURRENT_PLANT",
                "stop_session": True,
                "disable_assisted_for_session": False,
            }

        if choice == "4":
            return {
                "reviewed_at": utc_now_iso(),
                "operator_label": "UNCERTAIN",
                "action": "STOP_KEEP_POSITION_MANUAL_VERIFICATION",
                "stop_session": True,
                "disable_assisted_for_session": False,
            }

        if choice == "5":
            return {
                "reviewed_at": utc_now_iso(),
                "operator_label": "NOT_LABELLED",
                "action": "CONTINUE_AND_DISABLE_ASSISTED_FOR_SESSION",
                "stop_session": False,
                "disable_assisted_for_session": True,
            }

        print("[PLANT-IDENTITY][ERR] Select 1, 2, 3, 4, or 5.")

# MAIN SESSION EXECUTION

def run_session(
    start_section_id: int = 1,
    start_plant_index: int = 1,
    continuation_mode: bool = False,
    retry_first_plant_from_current_position: bool = False,
    recovery_checkpoint: Optional[Dict[str, Any]] = None,
) -> None:
    session_ts_tag = ts_tag_now()
    session_id = make_session_id(RUN_MODE, session_ts_tag)
    session_record = build_session_record(session_id=session_id, session_type=RUN_MODE)

    try:
        start_section_id = int(start_section_id)
        start_plant_index = int(start_plant_index)
    except Exception:
        raise ValueError("start_section_id and start_plant_index must be integers")

    if start_section_id < 1 or start_section_id > NUM_SECTIONS:
        raise ValueError(f"start_section_id must be between 1 and {NUM_SECTIONS}")

    if start_plant_index < 1 or start_plant_index > PLANTS_PER_SECTION:
        raise ValueError(f"start_plant_index must be between 1 and {PLANTS_PER_SECTION}")

    session_record["continuation_mode"] = bool(continuation_mode)
    session_record["start_from"] = {
        "section_id": int(start_section_id),
        "plant_index": int(start_plant_index),
        "plant_id": make_plant_id(start_section_id, start_plant_index),
    }
    session_record["automatic_recovery"] = {
        "used": bool(recovery_checkpoint),
        "retry_first_plant_from_current_position": bool(
            retry_first_plant_from_current_position
        ),
        "source_checkpoint": recovery_checkpoint,
    }

    ensure_session_dir()
    session_path = SESSION_DIR / f"{session_id}_session.json"

    cap = None
    arm = None
    stepper = None
    recovery_first_plant_pending = bool(
        retry_first_plant_from_current_position
    )
    identity_assisted_active = bool(PLANT_IDENTITY_ASSISTED_ENABLED)

    # Keeps the latest section-entry guard result available for the first
    # plant of each newly entered section. It is used only as evidence by the
    # logging-only Plant Identity Validator.
    section_entry_result_by_section: Dict[int, Dict[str, Any]] = {}

    if continuation_mode:
        print(
            f"[SESSION] Starting CONTINUATION session: {session_id} "
            f"from {make_plant_id(start_section_id, start_plant_index)}"
        )
        print(
            "[SESSION][CONTINUATION] Carriage position is treated as the current "
            "physical position. Automatic final rail HOME return is disabled."
        )
    else:
        print(f"[SESSION] Starting session: {session_id}")

    try:
        try:
            DATA_BASE_DIR.mkdir(parents=True, exist_ok=True)
            session_record["initialization"]["storage_ready"] = True
        except Exception as exc:
            session_record["end_time"] = utc_now_iso()
            write_json_file(session_path, session_record)
            print(f"[ERR] Storage path failure: {exc}")
            raise RuntimeError(SYS_E07)

        free_gb = get_free_space_gb(DATA_BASE_DIR)
        if free_gb < MIN_FREE_SPACE_GB:
            session_record["end_time"] = utc_now_iso()
            write_json_file(session_path, session_record)
            print(f"[ERR] Low disk space: {free_gb:.2f} GB")
            raise RuntimeError(SYS_E08)

        session_record["initialization"]["disk_space_ok"] = True

        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            session_record["end_time"] = utc_now_iso()
            write_json_file(session_path, session_record)
            print("[ERR] Camera could not be opened.")
            raise RuntimeError(SYS_E01)

        for _ in range(3):
            cap.read()

        session_record["initialization"]["camera_ready"] = True
        print("[INFO] Camera ready.")

        try:
            arm = Arm(port=ARM_PORT, baud=ARM_BAUD, dry_run=False)
            arm.open()
            arm.goto_home(time_ms=800)
            arm.goto_plant(time_ms=800)
            session_record["initialization"]["arm_ready"] = True
        except Exception as exc:
            session_record["end_time"] = utc_now_iso()
            write_json_file(session_path, session_record)
            print(f"[ERR] Arm initialization failed: {exc}")
            raise RuntimeError(SYS_E03)

        try:
            stepper = Stepper(
                steps_per_mm=STEPS_PER_MM,
                ena_pin=ENA_PIN,
                dir_pin=DIR_PIN,
                pul_pin=PUL_PIN,
                dir_fwd_is=DIR_FWD_IS,
                invert_enable=False,
                dry_run=False,
            )
            stepper.enable()
            stepper.set_pos_mm(0.0)
            session_record["initialization"]["rail_ready"] = True
        except Exception as exc:
            session_record["end_time"] = utc_now_iso()
            write_json_file(session_path, session_record)
            print(f"[ERR] Rail initialization failed: {exc}")
            raise RuntimeError(SYS_E02)

        write_json_file(session_path, session_record)

        base_plant_sec1 = PLANT_POSITIONS[0]
        base_plant_sec2 = 2450

        for section_id in range(start_section_id, NUM_SECTIONS + 1):
            print("\n" + "=" * 60)
            print(f"[LOOP] Section {section_id} starting")
            print("=" * 60)

            base_target = base_plant_sec2 if section_id == 2 else base_plant_sec1
            print(f"[ARM] Section {section_id} base -> {base_target} us")

            pos = dict(PLANT_POSITIONS)
            pos[0] = base_target
            arm.goto_us(pos, time_ms=800)
            time.sleep(0.3)

            plant_start = start_plant_index if section_id == start_section_id else 1

            for plant_index in range(plant_start, PLANTS_PER_SECTION + 1):
                plant_id = make_plant_id(section_id, plant_index)
                plant_dir = ensure_dirs_for_plant(section_id, plant_index)

                print("\n" + "-" * 40)
                print(f"[PLANT] {plant_id}")
                print("-" * 40)

                checkpoint_for_active_plant(
                    session_id=session_id,
                    section_id=section_id,
                    plant_index=plant_index,
                    stepper=stepper,
                )

                use_current_position_recovery = bool(
                    recovery_first_plant_pending
                    and section_id == start_section_id
                    and plant_index == start_plant_index
                )

                if use_current_position_recovery:
                    print(
                        f"[RECOVERY] Retrying {plant_id} from the current physical "
                        "carriage position; initial forward scan is skipped."
                    )
                    capture_result = run_manual_current_position(
                        arm=arm,
                        stepper=stepper,
                        cap=cap,
                        section_id=section_id,
                        plant_index=plant_index,
                        plant_dir=plant_dir,
                        session_id=session_id,
                        session_type=RUN_MODE,
                    )
                    recovery_first_plant_pending = False
                else:
                    capture_result = run_for_plant(
                        arm=arm,
                        stepper=stepper,
                        cap=cap,
                        section_id=section_id,
                        plant_index=plant_index,
                        plant_dir=plant_dir,
                        session_id=session_id,
                        session_type=RUN_MODE,
                    )

                ctx = capture_result["ctx"]
                artifacts = capture_result["artifacts"]
                capture_summary = capture_result["capture_summary"]

                sensor_payload = None
                sensor_json_path = None
                excel_path = None

                image_artifacts = {
                    "center": artifacts["images"]["center"],
                    "right": artifacts["images"]["right"],
                    "left": artifacts["images"]["left"],
                    "roi_debug": artifacts["masks"]["roi_debug"],
                }

                try:
                    sensor_payload, sensor_json_path, excel_path = collect_sensors(
                        section_id=section_id,
                        plant_index=plant_index,
                        ts_tag=ctx.ts_tag,
                        plant_dir=plant_dir,
                        image_artifacts=image_artifacts,
                    )
                except Exception as exc:
                    print(f"[WARN] Sensor collection failed for {plant_id}: {exc}")

                artifacts["sensors_json"] = str(sensor_json_path) if sensor_json_path else None
                artifacts["excel_path"] = str(excel_path) if excel_path else None

                ctx.sensor_binding = build_sensor_binding_block(
                    sensor_payload=sensor_payload,
                    sensor_json_path=sensor_json_path,
                )

                ctx.final_status = resolve_final_status(ctx, capture_summary)
                ctx.end_time = utc_now_iso()

                event_json_path = plant_dir / f"{ctx.plant_id}_{ctx.ts_tag}_event.json"
                artifacts["event_json"] = str(event_json_path)

                event_record = build_event_record(ctx, artifacts)

                try:
                    write_json_file(event_json_path, event_record)
                except Exception as exc:
                    print(f"[ERR] Event JSON write failed for {plant_id}: {exc}")
                    ctx.final_status = {
                        "status": "FAILED",
                        "code": IO_E03,
                        "details": {
                            "reason": "event_json_write_failed",
                            "recovered": False,
                        },
                    }
                    update_session_summary(session_record, ctx.final_status, ctx)
                    continue

                print(f"[EVENT] Immutable event saved: {event_json_path}")

                # SMART LEARN_AND_LOG:
                # Evaluate the current HIT against the previous plant transition
                # profile. This writes a separate decision JSON and never changes
                # the normal acquisition or movement flow.
                smart_decision_json_path = event_json_path.with_name(
                    event_json_path.name.replace(
                        "_event.json",
                        "_smart_decision_v1.json",
                    )
                )

                try:
                    evaluate_current_event(
                        event_json_path=event_json_path,
                        runtime_profiles_dir=SMART_RUNTIME_PROFILES_DIR,
                        runtime_state_dir=SMART_RUNTIME_STATE_DIR,
                    )
                except Exception as exc:
                    print(f"[SMART][WARN] Current event evaluation failed: {exc}")

                # PLANT IDENTITY VALIDATOR V1 - LOGGING ONLY:
                # Combines transition, section-entry, lock, targeting, alignment,
                # ToF and quality evidence. It does not reject a HIT, stop the
                # session, or move hardware.
                section_entry_json_path = None
                if plant_index == 1:
                    section_entry_result = section_entry_result_by_section.get(
                        int(section_id)
                    )
                    if isinstance(section_entry_result, dict):
                        section_entry_output = section_entry_result.get(
                            "output_json_path"
                        )
                        if section_entry_output:
                            section_entry_json_path = Path(section_entry_output)

                identity_result = None
                try:
                    identity_result = evaluate_plant_identity(
                        event_json_path=event_json_path,
                        smart_decision_json_path=(
                            smart_decision_json_path
                            if smart_decision_json_path.exists()
                            else None
                        ),
                        section_entry_json_path=section_entry_json_path,
                    )
                except Exception as exc:
                    print(
                        f"[PLANT-IDENTITY][WARN] "
                        f"Identity evaluation failed: {exc}"
                    )

                # ASSISTED MODE:
                # Confirmed/Likely results continue automatically. Only uncertain
                # or wrong-like results request operator input. No automatic
                # rejection or movement is performed.
                if isinstance(identity_result, dict):
                    identity_class = str(
                        identity_result.get("identity_classification")
                        or "INSUFFICIENT_EVIDENCE"
                    )

                    if (
                        identity_assisted_active
                        and identity_class in PLANT_IDENTITY_REVIEW_CLASSES
                    ):
                        review = run_identity_operator_review(
                            identity_result=identity_result,
                            plant_id=plant_id,
                        )
                        update_identity_decision_json(
                            identity_result=identity_result,
                            review_payload=review,
                        )

                        if review.get("disable_assisted_for_session"):
                            identity_assisted_active = False
                            print(
                                "[PLANT-IDENTITY] Assisted prompts disabled for "
                                "the rest of this session; LOGGING_ONLY behaviour "
                                "will continue."
                            )

                        if review.get("stop_session"):
                            session_record["end_time"] = utc_now_iso()
                            session_record["plant_identity_stop"] = {
                                "plant_id": plant_id,
                                "identity_result_path": identity_result.get(
                                    "output_json_path"
                                ),
                                "operator_review": review,
                            }
                            write_json_file(session_path, session_record)

                            relative_pos = None
                            try:
                                relative_pos = float(stepper.get_pos_mm())
                            except Exception:
                                pass

                            save_recovery_checkpoint(
                                {
                                    "status": "IDENTITY_OPERATOR_STOP",
                                    "session_id": session_id,
                                    "section_id": int(section_id),
                                    "plant_index": int(plant_index),
                                    "plant_id": plant_id,
                                    "resume_strategy": "CURRENT_PHYSICAL_POSITION",
                                    "relative_stepper_position_mm": relative_pos,
                                    "identity_classification": identity_class,
                                    "operator_review": review,
                                    "identity_result_path": identity_result.get(
                                        "output_json_path"
                                    ),
                                    "note": (
                                        "Plant Identity assisted review stopped "
                                        "the run before post-capture release. "
                                        "Verify the current target, then retry "
                                        "this plant from the current position."
                                    ),
                                }
                            )
                            print(
                                "[SESSION][STOP] Plant Identity operator review "
                                f"stopped the run at {plant_id}. Carriage position "
                                "was kept and no post-capture release was applied."
                            )
                            return
                    else:
                        no_review = {
                            "reviewed_at": utc_now_iso(),
                            "operator_label": None,
                            "action": "NO_REVIEW_REQUIRED",
                            "stop_session": False,
                            "disable_assisted_for_session": False,
                            "reason": (
                                "assisted_disabled_for_session"
                                if not identity_assisted_active
                                else "classification_safe_for_auto_continue"
                            ),
                        }
                        update_identity_decision_json(
                            identity_result=identity_result,
                            review_payload=no_review,
                        )

                update_session_summary(session_record, ctx.final_status, ctx)

                # POST-CAPTURE RELEASE:
                # Move in the normal scan direction until the just-captured locked plant
                # is no longer a safe central target. This prevents the next scan from
                # taking HIT on the same plant again.
                release_lock = extract_latest_plant_lock(ctx)

                if release_lock is not None:
                    release_result = release_locked_plant_before_next_scan(
                        cap=cap,
                        stepper=stepper,
                        plant_lock=release_lock,
                        plant_dir=plant_dir,
                        file_prefix=f"{ctx.plant_id}_{ctx.ts_tag}",
                        analyse_frame_func=adaptive_analyse_frame,
                        update_lock_func=adaptive_create_or_update_lock,
                        capture_frame_func=_exact_capture_frame,
                        pps=ALIGN_PPS,
                        gui=False,
                    )
                else:
                    release_result = {
                        "attempted": False,
                        "mode": "post_capture_locked_plant_release_before_next_scan",
                        "success": False,
                        "released": False,
                        "reason": "no_plant_lock_available_from_capture_context",
                        # Explicit zero movement keeps the transition anchor
                        # mathematically valid when the failed-release fallback
                        # bridge is applied from the center-capture position.
                        "total_moved_mm": 0.0,
                        "move_sign": 1.0,
                    }
                    print("[CARRIAGE-RELEASE][SKIP] no plant lock available")

                ctx.recovery_summary["post_event_release"] = release_result

                release_json_path = plant_dir / f"{ctx.plant_id}_{ctx.ts_tag}_post_event_release.json"
                try:
                    write_json_file(release_json_path, release_result)
                    print(f"[CARRIAGE-RELEASE] Release log saved: {release_json_path}")
                except Exception as exc:
                    print(f"[CARRIAGE-RELEASE][WARN] Release log write failed: {exc}")

                # SMART DYNAMIC BRIDGE - ASSISTED:
                # Read the learned V3 transition profile and calculate the bridge
                # distance to apply after this release. If no valid recommendation
                # exists, the safe fallback is zero blind movement followed by the
                # normal visual scan.
                fixed_bridge_mm = float(
                    (POST_RELEASE_ADVANCE_PPS / STEPS_PER_MM)
                    * POST_RELEASE_ADVANCE_S
                )
                bridge_recommendation = {
                    "recommendation_available": False,
                    "recommended_bridge_mm": 0.0,
                    "reason": "recommendation_not_generated",
                    "action_applied": False,
                }

                try:
                    bridge_recommendation = recommend_dynamic_bridge(
                        event_json_path=event_json_path,
                        release_json_path=release_json_path,
                        runtime_profiles_dir=SMART_RUNTIME_PROFILES_DIR,
                        current_fixed_bridge_mm=fixed_bridge_mm,
                        plants_per_section=PLANTS_PER_SECTION,
                    )
                except Exception as exc:
                    bridge_recommendation["reason"] = (
                        f"recommendation_failed: {exc}"
                    )
                    print(
                        f"[DYNAMIC-BRIDGE][WARN] Recommendation failed: {exc}"
                    )

                if (
                    DYNAMIC_BRIDGE_ASSISTED_ENABLED
                    and bridge_recommendation.get(
                        "recommendation_available",
                        False,
                    )
                ):
                    requested_bridge_mm = float(
                        bridge_recommendation.get(
                            "recommended_bridge_mm",
                            0.0,
                        )
                    )
                    if bridge_recommendation.get("recommendation_basis") == (
                        "FAILED_RELEASE_CAPTURE_ANCHOR_FALLBACK"
                    ):
                        bridge_source = "DYNAMIC_PROFILE_V3_CAPTURE_FALLBACK"
                    else:
                        bridge_source = "DYNAMIC_PROFILE_V3"
                else:
                    requested_bridge_mm = float(
                        DYNAMIC_BRIDGE_FALLBACK_MM
                    )
                    bridge_source = "SAFE_VISUAL_SCAN_FALLBACK"

                advance_result = post_release_advance_before_next_scan(
                    stepper=stepper,
                    plant_index=plant_index,
                    plants_per_section=PLANTS_PER_SECTION,
                    requested_move_mm=requested_bridge_mm,
                    movement_source=bridge_source,
                )
                ctx.recovery_summary["post_release_advance"] = advance_result

                bridge_recommendation["action_applied"] = bool(
                    advance_result.get("status") == "MOVED"
                    and bridge_source in (
                        "DYNAMIC_PROFILE_V3",
                        "DYNAMIC_PROFILE_V3_CAPTURE_FALLBACK",
                    )
                )
                bridge_recommendation["applied_bridge_mm"] = float(
                    advance_result.get("moved_mm") or 0.0
                )
                bridge_recommendation["applied_movement_source"] = (
                    bridge_source
                )
                bridge_recommendation["advance_status"] = (
                    advance_result.get("status")
                )

                ctx.recovery_summary[
                    "dynamic_bridge_recommendation"
                ] = bridge_recommendation

                try:
                    bridge_output_value = bridge_recommendation.get(
                        "output_json_path"
                    )
                    if bridge_output_value:
                        write_json_file(
                            Path(bridge_output_value),
                            bridge_recommendation,
                        )
                except Exception as exc:
                    print(
                        "[DYNAMIC-BRIDGE][WARN] "
                        f"applied result update failed: {exc}"
                    )

                advance_json_path = plant_dir / f"{ctx.plant_id}_{ctx.ts_tag}_post_release_advance.json"
                try:
                    write_json_file(advance_json_path, advance_result)
                    print(f"[POST-RELEASE-ADVANCE] Advance log saved: {advance_json_path}")

                    # SMART LEARN_AND_LOG:
                    # Save the post-advance transition anchor for the next plant.
                    # The anchor is stored separately and is not treated as a
                    # capture position.
                    try:
                        register_transition_anchor(
                            event_json_path=event_json_path,
                            release_json_path=release_json_path,
                            advance_json_path=advance_json_path,
                            runtime_state_dir=SMART_RUNTIME_STATE_DIR,
                        )
                    except Exception as exc:
                        print(f"[SMART][WARN] Transition anchor registration failed: {exc}")
                except Exception as exc:
                    print(f"[POST-RELEASE-ADVANCE][WARN] Advance log write failed: {exc}")

                checkpoint_for_next_plant(
                    session_id=session_id,
                    section_id=section_id,
                    plant_index=plant_index,
                    stepper=stepper,
                )

            print(f"[SECTION] Section {section_id} complete, arm -> HOME")
            try:
                arm.goto_home(time_ms=1000)
            except Exception as exc:
                print(f"[WARN] Arm HOME failed: {exc}")

            if section_id < NUM_SECTIONS:
                shift_mm = SECTION_SHIFT_MM.get(section_id, 0.0)
                if abs(shift_mm) > 1e-3:
                    print(f"[STEP] Section shift {shift_mm:+.1f} mm")
                    stepper.move_mm(shift_mm, pps=MOVE_PPS)

                try:
                    arm.goto_plant(time_ms=1000)
                except Exception as exc:
                    print(f"[WARN] Arm PLANT failed: {exc}")

                # SECTION ENTRY GUARD:
                # Before S2P1 or S3P1 starts, perform a permissive plant-presence
                # check within a bounded distance. This is not plant identity
                # validation; it only prevents continuing after an incomplete
                # section shift or mechanical blockage when no plausible plant
                # is present in the expected entry area.
                next_section_id = int(section_id + 1)
                next_plant_id = make_plant_id(next_section_id, 1)
                next_plant_dir = ensure_dirs_for_plant(next_section_id, 1)
                entry_prefix = f"{next_plant_id}_{ts_tag_now()}"

                entry_result = run_section_entry_guard(
                    section_id=next_section_id,
                    target_plant_id=next_plant_id,
                    section_shift_commanded_mm=float(shift_mm),
                    cap=cap,
                    stepper=stepper,
                    arm=arm,
                    plant_dir=next_plant_dir,
                    file_prefix=entry_prefix,
                    analyse_frame_func=adaptive_analyse_frame,
                    capture_frame_func=_exact_capture_frame,
                    scan_pps=SCAN_PPS,
                    move_pps=MOVE_PPS,
                )

                section_entry_result_by_section[next_section_id] = entry_result

                if entry_result.get("final_action") != "CONTINUE":
                    session_record["end_time"] = utc_now_iso()
                    session_record["section_entry_stop"] = entry_result
                    write_json_file(session_path, session_record)

                    save_recovery_checkpoint(
                        {
                            "status": "SECTION_ENTRY_OPERATOR_STOP",
                            "session_id": session_id,
                            "section_id": next_section_id,
                            "plant_index": 1,
                            "plant_id": next_plant_id,
                            "resume_strategy": "MANUAL_VERIFICATION_REQUIRED",
                            "relative_stepper_position_mm": float(stepper.get_pos_mm()),
                            "section_entry_result": entry_result,
                            "note": (
                                "Section-entry guard stopped the run. Verify the "
                                "physical carriage position before continuing."
                            ),
                        }
                    )
                    print(
                        "[SESSION][STOP] Section-entry guard ended the automatic "
                        f"run with action={entry_result.get('final_action')}"
                    )
                    return

                save_recovery_checkpoint(
                    {
                        "status": "READY_NORMAL_SCAN",
                        "session_id": session_id,
                        "section_id": next_section_id,
                        "plant_index": 1,
                        "plant_id": next_plant_id,
                        "resume_strategy": "NORMAL_SCAN",
                        "relative_stepper_position_mm": float(stepper.get_pos_mm()),
                        "section_entry_check_path": entry_result.get("output_json_path"),
                        "note": "Section shift and soft section-entry presence check completed successfully.",
                    }
                )
            else:
                total_offset = stepper.get_pos_mm()
                if continuation_mode:
                    print(
                        f"[STEP] Continuation mode: automatic rail HOME skipped "
                        f"(relative_pos_mm={total_offset:+.1f})."
                    )
                else:
                    print(f"[STEP] Dynamic HOME return: pos_mm={total_offset:+.1f} mm")
                    if abs(total_offset) > 1e-3:
                        stepper.move_mm(-total_offset, pps=MOVE_PPS)

        session_record["end_time"] = utc_now_iso()
        write_json_file(session_path, session_record)
        clear_recovery_checkpoint()
        print(f"[SESSION] Completed: {session_id}")

    except Exception as exc:
        checkpoint = load_recovery_checkpoint() or {}
        checkpoint["last_error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "time": utc_now_iso(),
        }
        if checkpoint:
            try:
                save_recovery_checkpoint(checkpoint)
                print(
                    f"[RECOVERY] Checkpoint preserved at: "
                    f"{RECOVERY_CHECKPOINT_PATH}"
                )
            except Exception as checkpoint_exc:
                print(
                    f"[RECOVERY][WARN] Could not preserve checkpoint: "
                    f"{checkpoint_exc}"
                )
        raise

    finally:
        try:
            if stepper is not None:
                stepper.scan_stop()
        except Exception:
            pass

        try:
            if arm is not None:
                arm.goto_home(time_ms=1000)
                time.sleep(1.0)
        except Exception:
            pass

        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        try:
            if stepper is not None:
                stepper.disable()
                stepper.cleanup()
        except Exception:
            pass

        try:
            if arm is not None:
                arm.close()
        except Exception:
            pass




def run_manual_session() -> None:
    session_ts_tag = ts_tag_now()
    session_id = make_session_id("MANUAL_REVISIT", session_ts_tag)
    session_record = build_session_record(session_id=session_id, session_type="MANUAL_REVISIT")
    session_record["operator_id"] = OPERATOR_ID
    session_record["manual_mode"] = True
    ensure_session_dir()
    session_path = SESSION_DIR / f"{session_id}_session.json"
    cap = None
    arm = None
    stepper = None
    print(f"[MANUAL] Starting manual session: {session_id}")
    try:
        DATA_BASE_DIR.mkdir(parents=True, exist_ok=True)
        session_record["initialization"]["storage_ready"] = True
        session_record["initialization"]["disk_space_ok"] = get_free_space_gb(DATA_BASE_DIR) >= MIN_FREE_SPACE_GB
        cap, arm, stepper = initialise_hardware_for_test()
        session_record["initialization"]["camera_ready"] = True
        session_record["initialization"]["arm_ready"] = True
        session_record["initialization"]["rail_ready"] = True
        write_json_file(session_path, session_record)
        while True:
            print("\n========== MANUAL MODE ==========")
            print("1) Jog carriage forward")
            print("2) Jog carriage backward")
            print("3) Capture current plant position by plant ID")
            print("4) Send carriage to rail HOME and arm HOME")
            print("5) Send arm to PLANT pose")
            print("6) Show current rail position")
            print("0) Finish manual session")
            choice = input("Select option: ").strip()
            if choice == "0":
                break
            if choice == "1":
                mm = float(input("Forward mm: ").strip())
                stepper.move_mm(abs(mm), pps=MOVE_PPS)
                print(f"[MANUAL] rail pos={stepper.get_pos_mm():+.1f} mm")
                continue
            if choice == "2":
                mm = float(input("Backward mm: ").strip())
                stepper.move_mm(-abs(mm), pps=MOVE_PPS)
                print(f"[MANUAL] rail pos={stepper.get_pos_mm():+.1f} mm")
                continue
            if choice == "3":
                plant_text = input("Plant ID (e.g., S1P1 or 1,1): ").strip()
                try:
                    section_id, plant_index = parse_plant_id_text(plant_text)
                except Exception as exc:
                    print(f"[MANUAL][ERR] Bad plant ID: {exc}")
                    continue
                plant_dir = ensure_dirs_for_plant(section_id, plant_index)

                # Apply the same section-specific plant pose used by automatic mode.
                # Section 2 requires a different base angle. Sections 1 and 3 use
                # the standard base value from PLANT_POSITIONS.
                base_target = 2450 if section_id == 2 else PLANT_POSITIONS[0]
                manual_plant_pose = dict(PLANT_POSITIONS)
                manual_plant_pose[0] = base_target

                try:
                    print(
                        f"[MANUAL] Section {section_id} plant pose: "
                        f"base={base_target} us"
                    )
                    arm.goto_us(manual_plant_pose, time_ms=800)
                    time.sleep(0.3)
                except Exception as exc:
                    print(f"[MANUAL][ERR] section-specific PLANT pose failed: {exc}")
                    continue

                print(f"[MANUAL] Capturing S{section_id}P{plant_index} at current carriage position")
                capture_result = run_manual_current_position(
                    arm=arm,
                    stepper=stepper,
                    cap=cap,
                    section_id=section_id,
                    plant_index=plant_index,
                    plant_dir=plant_dir,
                    session_id=session_id,
                    session_type="MANUAL_REVISIT",
                )
                try:
                    write_capture_event_and_sensors(session_record, session_path, capture_result, section_id, plant_index, plant_dir)
                except Exception as exc:
                    print(f"[MANUAL][ERR] Event/sensor write failed: {exc}")
                continue
            if choice == "4":
                try:
                    pos = stepper.get_pos_mm()
                    if abs(pos) > 1e-3:
                        print(f"[MANUAL] rail HOME: moving {-pos:+.1f} mm")
                        stepper.move_mm(-pos, pps=MOVE_PPS)
                    arm.goto_home(time_ms=1000)
                except Exception as exc:
                    print(f"[MANUAL][ERR] home failed: {exc}")
                continue
            if choice == "5":
                try:
                    arm.goto_plant(time_ms=1000)
                except Exception as exc:
                    print(f"[MANUAL][ERR] arm PLANT failed: {exc}")
                continue
            if choice == "6":
                try:
                    print(f"[MANUAL] rail pos={stepper.get_pos_mm():+.1f} mm")
                except Exception as exc:
                    print(f"[MANUAL][ERR] cannot read rail pos: {exc}")
                continue
            print("[MANUAL] Unknown option.")
        session_record["end_time"] = utc_now_iso()
        write_json_file(session_path, session_record)
        print(f"[MANUAL] Completed: {session_id}")
    finally:
        shutdown_hardware(cap=cap, arm=arm, stepper=stepper, goto_home=False)


def run_home_only() -> None:
    """
    Manual HOME helper.

    This mode is intentionally different from normal acquisition initialisation:
    - The arm must go to HOME and stay safe.
    - The arm must NOT be sent to the PLANT pose.
    - The rail return distance is entered manually because stepper.set_pos_mm(0.0)
      treats the current physical carriage position as software zero.

    Enter 0 if only the arm should go HOME and the carriage should not move.
    """
    cap = None
    arm = None
    stepper = None

    try:
        # Camera is not needed for HOME-only mode. Do not open it.
        # More importantly, do not call initialise_hardware_for_test(), because
        # that helper sends the arm to PLANT after HOME for acquisition mode.
        arm = Arm(port=ARM_PORT, baud=ARM_BAUD, dry_run=False)
        arm.open()
        arm.goto_home(time_ms=1000)
        time.sleep(0.5)

        stepper = Stepper(
            steps_per_mm=STEPS_PER_MM,
            ena_pin=ENA_PIN,
            dir_pin=DIR_PIN,
            pul_pin=PUL_PIN,
            dir_fwd_is=DIR_FWD_IS,
            invert_enable=False,
            dry_run=False,
        )
        stepper.enable()
        stepper.set_pos_mm(0.0)

        while True:
            text = input(
                "Rail HOME return distance in mm "
                "(positive number = move carriage back toward HOME, 0 = arm HOME only): "
            ).strip()

            try:
                home_distance_mm = float(text)
            except Exception:
                print("[HOME][ERR] Enter a numeric distance, for example 850 or 0.")
                continue

            if home_distance_mm < 0:
                print("[HOME][ERR] Enter a positive distance. Direction is handled by the script.")
                continue

            break

        if home_distance_mm > 0.0:
            move_mm = -abs(home_distance_mm)
            print(f"[HOME] rail manual HOME return: moving {move_mm:+.1f} mm")
            stepper.move_mm(move_mm, pps=MOVE_PPS)
        else:
            print("[HOME] rail movement skipped; arm HOME only.")

        # Final safety command: HOME-only must finish with the arm at HOME.
        arm.goto_home(time_ms=1000)
        print("[HOME] arm is at HOME position")
        print("[HOME] done")

    finally:
        shutdown_hardware(cap=cap, arm=arm, stepper=stepper, goto_home=True)


def prompt_continuation_start() -> tuple[int, int]:
    """
    Ask which plant the automatic run should resume from.

    Accepted input examples:
    - S2P2
    - s2p2
    - 2,2

    The selected plant is included in the resumed run.
    """
    while True:
        text = input("Start from plant ID, including this plant (e.g., S2P2 or 2,2): ").strip()

        try:
            section_id, plant_index = parse_plant_id_text(text)
        except Exception as exc:
            print(f"[CONTINUATION][ERR] Bad plant ID: {exc}")
            continue

        if section_id < 1 or section_id > NUM_SECTIONS:
            print(f"[CONTINUATION][ERR] Section must be between 1 and {NUM_SECTIONS}.")
            continue

        if plant_index < 1 or plant_index > PLANTS_PER_SECTION:
            print(f"[CONTINUATION][ERR] Plant index must be between 1 and {PLANTS_PER_SECTION}.")
            continue

        print(f"[CONTINUATION] Resume will start from {make_plant_id(section_id, plant_index)} including this plant.")
        return section_id, plant_index

# DIRECT ENTRY POINT

def main():
    print("\n========== GREENHOUSE MONITORING ==========")
    print("1) AUTOMATIC full session")
    print("2) MANUAL mode")
    print("3) HOME only")
    print("4) CONTINUATION automatic session from selected plant")
    print("5) RECOVER automatically from last interruption")
    mode = input("Select mode: ").strip()
    if mode == "1":
        run_session()
    elif mode == "2":
        run_manual_session()
    elif mode == "3":
        run_home_only()
    elif mode == "4":
        start_section_id, start_plant_index = prompt_continuation_start()
        run_session(
            start_section_id=start_section_id,
            start_plant_index=start_plant_index,
            continuation_mode=True,
        )
    elif mode == "5":
        run_automatic_recovery_from_checkpoint()
    else:
        print("Unknown mode. Nothing executed.")


if __name__ == "__main__":
    raise SystemExit("Use python run.py --mode imaging or --mode full.")
