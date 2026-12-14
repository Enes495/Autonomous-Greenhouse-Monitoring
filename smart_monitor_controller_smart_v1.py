#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
smart_monitor_controller_smart_v1.py

LEARN_AND_LOG controller for greenhouse_main.py.

This module:
- does not import GPIO,
- does not move the stepper,
- does not move the arm,
- does not reject a HIT,
- only creates smart decision JSON logs.

Two public hooks:
1. evaluate_current_event(...)
2. register_transition_anchor(...)
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from smart_target_validator_smart_v1 import validate_transition_distance


SMART_CONTROL_MODE = "LEARN_AND_LOG"
CONTROLLER_VERSION = "SMART_MONITOR_CONTROLLER_V1"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except Exception:
            pass
        raise


def _event_key(event: Dict[str, Any]) -> str:
    plant_id = str(event.get("plant_id") or "")
    ts_tag = str(event.get("ts_tag") or "")
    return f"{plant_id}_{ts_tag}"


def _find_transition(runtime_profiles_dir: Path, section_id: int, from_plant: str, to_plant: str):
    topology_path = Path(runtime_profiles_dir) / f"section{section_id}_topology_v2.json"
    if not topology_path.exists():
        topology_path = Path(runtime_profiles_dir) / f"section{section_id}_topology_v3.json"
    topology = _load_json(topology_path)
    for row in topology.get("transitions", []):
        if row.get("from_plant_id") == from_plant and row.get("to_plant_id") == to_plant:
            return row, topology_path
    return None, topology_path


def evaluate_current_event(
    event_json_path: Path,
    runtime_profiles_dir: Path,
    runtime_state_dir: Path,
) -> Dict[str, Any]:
    """
    Called immediately after the current immutable event JSON is written.

    It compares the current candidate HIT with the previous plant's registered
    post-advance/post-release/capture anchor.
    """
    event_json_path = Path(event_json_path)
    event = _load_json(event_json_path)

    section_id = int(event.get("section_id"))
    plant_index = int(event.get("plant_index"))
    plant_id = str(event.get("plant_id"))
    session_id = str(event.get("session_id") or "")
    session_type = str(event.get("session_type") or "").upper()
    current_hit = (
        event.get("position_summary", {})
        .get("candidate_hit", {})
        .get("rail_position_mm")
    )

    state_path = Path(runtime_state_dir) / f"section{section_id}_transition_state_v1.json"
    previous = _load_json(state_path)

    decision = {
        "controller_version": CONTROLLER_VERSION,
        "control_mode": SMART_CONTROL_MODE,
        "generated_at": utc_now_iso(),
        "current_event_path": str(event_json_path),
        "current_event_key": _event_key(event),
        "current_plant_id": plant_id,
        "session_id": session_id,
        "session_type": session_type,
        "previous_state_path": str(state_path),
        "transition_evaluated": False,
        "reason": None,
        "validator_result": None,
        "action_applied": False,
    }

    if session_type != "FULL" or not session_id.startswith("SES_FULL_"):
        decision["reason"] = "non_full_or_manual_session"
    elif plant_index <= 1:
        decision["reason"] = "first_plant_in_section_no_previous_transition"
    elif not previous:
        decision["reason"] = "previous_transition_state_missing"
    elif previous.get("session_id") != session_id:
        decision["reason"] = "previous_state_from_different_session"
    elif previous.get("section_id") != section_id:
        decision["reason"] = "previous_state_from_different_section"
    elif int(previous.get("plant_index") or -1) != plant_index - 1:
        decision["reason"] = "previous_state_not_adjacent_plant"
    elif current_hit is None:
        decision["reason"] = "current_hit_position_missing"
    elif previous.get("anchor_position_mm") is None:
        decision["reason"] = "previous_anchor_position_missing"
    else:
        from_plant = str(previous.get("plant_id"))
        transition, topology_path = _find_transition(
            runtime_profiles_dir,
            section_id,
            from_plant,
            plant_id,
        )
        decision["runtime_topology_path"] = str(topology_path)

        if transition is None:
            decision["reason"] = "transition_profile_missing"
        else:
            actual_gap = float(current_hit) - float(previous["anchor_position_mm"])
            validator = validate_transition_distance(transition, actual_gap)
            decision["transition_evaluated"] = True
            decision["reason"] = "learn_and_log_only"
            decision["anchor_type"] = previous.get("anchor_type")
            decision["anchor_position_mm"] = previous.get("anchor_position_mm")
            decision["current_hit_position_mm"] = float(current_hit)
            decision["validator_result"] = validator

    output_path = event_json_path.with_name(
        event_json_path.name.replace("_event.json", "_smart_decision_v1.json")
    )
    _atomic_json(output_path, decision)
    print(
        f"[SMART][LEARN_AND_LOG] {plant_id}: "
        f"evaluated={decision['transition_evaluated']} reason={decision['reason']} "
        f"log={output_path}"
    )
    if decision.get("validator_result"):
        vr = decision["validator_result"]
        print(
            f"[SMART] class={vr.get('classification')} "
            f"recommended={vr.get('recommended_action')} "
            f"actual_gap={vr.get('actual_gap_mm')} "
            f"expected={vr.get('expected_gap_mm')}"
        )
    return decision


def register_transition_anchor(
    event_json_path: Path,
    release_json_path: Optional[Path],
    advance_json_path: Optional[Path],
    runtime_state_dir: Path,
) -> Dict[str, Any]:
    """
    Called after post-event release and post-release advance have completed.

    Anchor priority:
    1. post_advance_position
    2. post_release_position
    3. center_capture_position

    The anchor is for next-transition distance only. It is not a plant position.
    """
    event = _load_json(Path(event_json_path))
    release = _load_json(Path(release_json_path)) if release_json_path else {}
    advance = _load_json(Path(advance_json_path)) if advance_json_path else {}

    section_id = int(event.get("section_id"))
    plant_index = int(event.get("plant_index"))
    plant_id = str(event.get("plant_id"))
    session_id = str(event.get("session_id") or "")
    session_type = str(event.get("session_type") or "").upper()

    capture_pos = (
        event.get("position_summary", {})
        .get("center_capture", {})
        .get("rail_position_mm")
    )

    release_moved = release.get("total_moved_mm")
    release_sign = release.get("move_sign", 1.0)
    advance_moved = advance.get("moved_mm")

    post_release_pos = None
    post_advance_pos = None

    if capture_pos is not None and release_moved is not None:
        post_release_pos = float(capture_pos) + float(release_moved) * float(release_sign)
        if advance_moved is not None:
            post_advance_pos = post_release_pos + float(advance_moved)

    if post_advance_pos is not None:
        anchor_type = "POST_ADVANCE"
        anchor_position = post_advance_pos
    elif post_release_pos is not None:
        anchor_type = "POST_RELEASE"
        anchor_position = post_release_pos
    else:
        anchor_type = "CENTER_CAPTURE"
        anchor_position = float(capture_pos) if capture_pos is not None else None

    state = {
        "controller_version": CONTROLLER_VERSION,
        "control_mode": SMART_CONTROL_MODE,
        "updated_at": utc_now_iso(),
        "session_id": session_id,
        "session_type": session_type,
        "section_id": section_id,
        "plant_index": plant_index,
        "plant_id": plant_id,
        "event_key": _event_key(event),
        "event_json_path": str(event_json_path),
        "anchor_type": anchor_type,
        "anchor_position_mm": anchor_position,
        "center_capture_position_mm": capture_pos,
        "release_signed_mm": (
            float(release_moved) * float(release_sign)
            if release_moved is not None else None
        ),
        "advance_moved_mm": float(advance_moved) if advance_moved is not None else None,
        "release_json_path": str(release_json_path) if release_json_path else None,
        "advance_json_path": str(advance_json_path) if advance_json_path else None,
        "eligible_for_next_transition": bool(
            session_type == "FULL"
            and session_id.startswith("SES_FULL_")
            and anchor_position is not None
        ),
    }

    state_path = Path(runtime_state_dir) / f"section{section_id}_transition_state_v1.json"
    _atomic_json(state_path, state)
    print(
        f"[SMART][STATE] {plant_id}: anchor={anchor_type} "
        f"position={anchor_position} state={state_path}"
    )
    return state
