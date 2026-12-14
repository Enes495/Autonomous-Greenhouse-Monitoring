#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
section_topology_manager_smart_v3.py

Builds release/advance-aware transition profiles from immutable event records.

Only FULL sessions are eligible for topology learning.
MANUAL_REVISIT and non-FULL sessions are excluded from numeric transition models.

Metrics:
- hit_to_hit_gap_mm
- capture_to_capture_gap_mm
- capture_to_next_hit_gap_mm
- post_release_to_next_hit_gap_mm
- post_advance_to_next_hit_gap_mm

Release/advance movement is used only as a transition anchor. It is never stored
as a plant capture position.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Tuple


SCHEMA_VERSION = "SMART_SECTION_TOPOLOGY_V3"
EXCLUDED_EVENT_KEYS = {"S1P2_20260612_153044"}
RECENT_WINDOW = 10
MAX_HISTORY = 40


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _f(value: Any) -> Optional[float]:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _i(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_get(data: Any, *keys: str, default=None):
    cur = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def robust_summary(values: Iterable[Any]) -> Dict[str, Any]:
    clean = [_f(v) for v in values]
    clean = [v for v in clean if v is not None]
    if not clean:
        return {
            "count": 0, "median": None, "mad": None,
            "min": None, "max": None, "mean": None,
        }
    med = float(median(clean))
    mad = float(median([abs(v - med) for v in clean]))
    return {
        "count": len(clean),
        "median": med,
        "mad": mad,
        "min": float(min(clean)),
        "max": float(max(clean)),
        "mean": float(sum(clean) / len(clean)),
    }


def confidence_from_count(count: int) -> float:
    return round(float(1.0 - math.exp(-max(0, int(count)) / 5.0)), 4)


def recent_long(values: List[float]) -> Dict[str, Any]:
    clean = [_f(v) for v in values]
    clean = [v for v in clean if v is not None][-MAX_HISTORY:]
    return {
        "recent": robust_summary(clean[-RECENT_WINDOW:]),
        "long_term": robust_summary(clean),
        "confidence": confidence_from_count(len(clean)),
    }


def discover_event_files(data_root: Path) -> List[Path]:
    output = []
    for path in Path(data_root).rglob("*_event.json"):
        if "_smart_profiles" in path.parts:
            continue
        output.append(path)
    return sorted(output)


def companion_path(event_path: Path, suffix: str) -> Path:
    stem = event_path.name[:-len("_event.json")]
    return event_path.with_name(f"{stem}_{suffix}.json")


def event_key_from_path(event_path: Path) -> str:
    return event_path.name[:-len("_event.json")]


def load_event_record(event_path: Path) -> Dict[str, Any]:
    event = _load_json(event_path)
    event_key = event_key_from_path(event_path)
    session_type = str(event.get("session_type") or "").upper()
    session_id = str(event.get("session_id") or "")
    plant_id = str(event.get("plant_id") or "")
    section_id = _i(event.get("section_id"))
    plant_index = _i(event.get("plant_index"))

    capture_pos = _f(_safe_get(event, "position_summary", "center_capture", "rail_position_mm"))
    hit_pos = _f(_safe_get(event, "position_summary", "candidate_hit", "rail_position_mm"))
    scan_start_pos = _f(_safe_get(event, "position_summary", "scan_start", "rail_position_mm"))

    release_path = companion_path(event_path, "post_event_release")
    advance_path = companion_path(event_path, "post_release_advance")

    release = _load_json(release_path) if release_path.exists() else {}
    advance = _load_json(advance_path) if advance_path.exists() else {}

    release_moved = _f(release.get("total_moved_mm"))
    release_sign = _f(release.get("move_sign"))
    if release_moved is not None:
        release_signed_mm = release_moved * (release_sign if release_sign is not None else 1.0)
    else:
        release_signed_mm = None

    advance_moved = _f(advance.get("moved_mm"))

    post_release_pos = None
    post_advance_pos = None
    if capture_pos is not None and release_signed_mm is not None:
        post_release_pos = capture_pos + release_signed_mm
        if advance_moved is not None:
            post_advance_pos = post_release_pos + advance_moved

    topology_eligible = (
        event_key not in EXCLUDED_EVENT_KEYS
        and session_type == "FULL"
        and session_id.startswith("SES_FULL_")
        and section_id is not None
        and plant_index is not None
    )

    exclusion_reason = None
    if event_key in EXCLUDED_EVENT_KEYS:
        exclusion_reason = "explicit_blacklist"
    elif session_type != "FULL":
        exclusion_reason = f"session_type_{session_type or 'UNKNOWN'}"
    elif not session_id.startswith("SES_FULL_"):
        exclusion_reason = "session_id_not_full"
    elif section_id is None or plant_index is None:
        exclusion_reason = "missing_section_or_plant_index"

    return {
        "event_path": str(event_path),
        "event_key": event_key,
        "session_id": session_id,
        "session_type": session_type,
        "plant_id": plant_id,
        "section_id": section_id,
        "plant_index": plant_index,
        "topology_eligible": topology_eligible,
        "exclusion_reason": exclusion_reason,
        "scan_start_position_mm": scan_start_pos,
        "candidate_hit_position_mm": hit_pos,
        "center_capture_position_mm": capture_pos,
        "release_signed_mm": release_signed_mm,
        "advance_moved_mm": advance_moved,
        "post_release_position_mm": post_release_pos,
        "post_advance_position_mm": post_advance_pos,
        "release_success": bool(release.get("success")),
        "advance_status": advance.get("status"),
        "release_path": str(release_path) if release_path.exists() else None,
        "advance_path": str(advance_path) if advance_path.exists() else None,
    }


def _difference(next_value: Any, previous_value: Any) -> Optional[float]:
    nxt, prv = _f(next_value), _f(previous_value)
    if nxt is None or prv is None:
        return None
    return float(nxt - prv)


def build_topology_v3(data_root: Path) -> Dict[int, Dict[str, Any]]:
    records = [load_event_record(path) for path in discover_event_files(data_root)]

    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    excluded_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for record in records:
        section_id = record.get("section_id")
        if section_id is not None and not record["topology_eligible"]:
            excluded_counts[int(section_id)][record.get("exclusion_reason") or "unknown"] += 1
        if not record["topology_eligible"]:
            continue
        grouped[(record["session_id"], int(record["section_id"]))].append(record)

    transitions: Dict[int, Dict[Tuple[int, int], Dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {
            "hit_to_hit": [],
            "capture_to_capture": [],
            "capture_to_next_hit": [],
            "post_release_to_next_hit": [],
            "post_advance_to_next_hit": [],
            "eligible_pairs": [],
            "missing_pairs": [],
            "release_signed_mm": [],
            "advance_moved_mm": [],
        })
    )

    for (session_id, section_id), session_records in grouped.items():
        by_index = {int(r["plant_index"]): r for r in session_records}

        for idx in sorted(by_index):
            next_idx = idx + 1
            if next_idx not in by_index:
                continue

            current = by_index[idx]
            nxt = by_index[next_idx]
            row = transitions[section_id][(idx, next_idx)]

            metrics = {
                "hit_to_hit": _difference(
                    nxt["candidate_hit_position_mm"],
                    current["candidate_hit_position_mm"],
                ),
                "capture_to_capture": _difference(
                    nxt["center_capture_position_mm"],
                    current["center_capture_position_mm"],
                ),
                "capture_to_next_hit": _difference(
                    nxt["candidate_hit_position_mm"],
                    current["center_capture_position_mm"],
                ),
                "post_release_to_next_hit": _difference(
                    nxt["candidate_hit_position_mm"],
                    current["post_release_position_mm"],
                ),
                "post_advance_to_next_hit": _difference(
                    nxt["candidate_hit_position_mm"],
                    current["post_advance_position_mm"],
                ),
            }

            pair_info = {
                "session_id": session_id,
                "from_event": current["event_key"],
                "to_event": nxt["event_key"],
                "metrics_mm": metrics,
                "from_release_signed_mm": current["release_signed_mm"],
                "from_advance_moved_mm": current["advance_moved_mm"],
            }

            if current["release_signed_mm"] is not None:
                row["release_signed_mm"].append(current["release_signed_mm"])
            if current["advance_moved_mm"] is not None:
                row["advance_moved_mm"].append(current["advance_moved_mm"])

            any_numeric = False
            for metric_name, value in metrics.items():
                if value is not None:
                    row[metric_name].append(value)
                    any_numeric = True

            if any_numeric:
                row["eligible_pairs"].append(pair_info)
            else:
                row["missing_pairs"].append({
                    "session_id": session_id,
                    "from_event": current["event_key"],
                    "to_event": nxt["event_key"],
                    "reason": "required_position_fields_missing",
                })

    output: Dict[int, Dict[str, Any]] = {}
    for section_id, section_transitions in sorted(transitions.items()):
        rows = []
        for (from_idx, to_idx), data in sorted(section_transitions.items()):
            profile_metrics = {
                "hit_to_hit_gap_mm": recent_long(data["hit_to_hit"]),
                "capture_to_capture_gap_mm": recent_long(data["capture_to_capture"]),
                "capture_to_next_hit_gap_mm": recent_long(data["capture_to_next_hit"]),
                "post_release_to_next_hit_gap_mm": recent_long(data["post_release_to_next_hit"]),
                "post_advance_to_next_hit_gap_mm": recent_long(data["post_advance_to_next_hit"]),
            }

            control_metric = "post_advance_to_next_hit_gap_mm"
            control_count = profile_metrics[control_metric]["long_term"]["count"]
            if control_count == 0:
                control_metric = "post_release_to_next_hit_gap_mm"
                control_count = profile_metrics[control_metric]["long_term"]["count"]
            if control_count == 0:
                control_metric = "capture_to_next_hit_gap_mm"
                control_count = profile_metrics[control_metric]["long_term"]["count"]
            if control_count == 0:
                control_metric = "hit_to_hit_gap_mm"
                control_count = profile_metrics[control_metric]["long_term"]["count"]

            release_profile = recent_long(data["release_signed_mm"])
            advance_profile = recent_long(data["advance_moved_mm"])

            rows.append({
                "from_plant_index": from_idx,
                "to_plant_index": to_idx,
                "from_plant_id": f"S{section_id}P{from_idx}",
                "to_plant_id": f"S{section_id}P{to_idx}",
                "metrics": profile_metrics,
                "movement_context": {
                    "release_signed_mm": release_profile,
                    "advance_moved_mm": advance_profile,
                },
                "preferred_runtime_metric": control_metric,
                "preferred_runtime_support_count": control_count,
                "transition_confidence": confidence_from_count(control_count),
                "eligible_pair_count": len(data["eligible_pairs"]),
                "missing_numeric_pair_count": len(data["missing_pairs"]),
                "eligible_pairs": data["eligible_pairs"][-MAX_HISTORY:],
                "missing_pairs": data["missing_pairs"][-MAX_HISTORY:],
            })

        output[section_id] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": utc_now_iso(),
            "section_id": section_id,
            "coordinate_strategy": "FULL_SESSION_RELATIVE_TRANSITION_ANCHORS",
            "dynamic_bridge_strategy": "POST_RELEASE_GAP_ADJUSTED_BY_CURRENT_RELEASE",
            "manual_and_nonfull_sessions_excluded": True,
            "excluded_event_counts": dict(excluded_counts.get(section_id, {})),
            "transitions": rows,
        }

    return output
