#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
dynamic_bridge_controller_smart_v1.py

Raspberry Pi runtime helper for assisted dynamic bridge runtime support.

This module does NOT move hardware. It reads the learned post-release-to-next-HIT
transition profile and writes a recommended bridge distance for the next
same-section plant.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


CONTROLLER_VERSION = "DYNAMIC_BRIDGE_CONTROLLER_SMART_V1"
DYNAMIC_BRIDGE_MODE = "ASSISTED"

MIN_SUPPORT_COUNT = 3
MIN_TRANSITION_CONFIDENCE = 0.40
SAFETY_VISUAL_SCAN_MARGIN_MM = 70.0
MAX_RECOMMENDED_BRIDGE_MM = 240.0
MIN_RECOMMENDED_BRIDGE_MM = 0.0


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
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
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


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _find_transition(
    runtime_profiles_dir: Path,
    section_id: int,
    from_plant_id: str,
    to_plant_id: str,
):
    profile_path = Path(runtime_profiles_dir) / f"section{section_id}_topology_v3.json"
    topology = _load_json(profile_path)
    for row in topology.get("transitions", []):
        if (
            row.get("from_plant_id") == from_plant_id
            and row.get("to_plant_id") == to_plant_id
        ):
            return row, profile_path
    return None, profile_path


def recommend_dynamic_bridge(
    event_json_path: Path,
    release_json_path: Path,
    runtime_profiles_dir: Path,
    current_fixed_bridge_mm: float,
    plants_per_section: int,
) -> Dict[str, Any]:
    """
    Produce a recommendation after release and before the existing fixed bridge.

    The learned metric already starts at the completed post-release position:

        recommended_bridge = learned_post_release_gap
                             - safety_visual_scan_margin

    Therefore, the current release distance must not be subtracted again.
    Release values are retained only as diagnostics in the output JSON.

    This module calculates and logs the recommendation. The main script applies the movement after validating the result.
    """
    event_json_path = Path(event_json_path)
    release_json_path = Path(release_json_path)

    event = _load_json(event_json_path)
    release = _load_json(release_json_path)

    section_id = int(event.get("section_id"))
    plant_index = int(event.get("plant_index"))
    plant_id = str(event.get("plant_id") or f"S{section_id}P{plant_index}")
    next_plant_id = f"S{section_id}P{plant_index + 1}"
    has_next = plant_index < int(plants_per_section)

    release_moved = _number(release.get("total_moved_mm"))
    release_sign = _number(release.get("move_sign"))
    if release_sign is None:
        release_sign = 1.0
    current_release_signed = (
        release_moved * release_sign if release_moved is not None else None
    )

    result: Dict[str, Any] = {
        "controller_version": CONTROLLER_VERSION,
        "mode": DYNAMIC_BRIDGE_MODE,
        "generated_at": utc_now_iso(),
        "event_json_path": str(event_json_path),
        "release_json_path": str(release_json_path),
        "section_id": section_id,
        "from_plant_id": plant_id,
        "to_plant_id": next_plant_id if has_next else None,
        "has_next_plant_in_section": bool(has_next),
        "profile_found": False,
        "recommendation_available": False,
        "reason": None,
        "support_count": 0,
        "transition_confidence": 0.0,
        "recommendation_basis": None,
        "profile_metric_used": None,
        "learned_post_release_gap_mm": None,
        "learned_post_release_gap_mad_mm": None,
        "learned_capture_to_next_hit_gap_mm": None,
        "learned_capture_to_next_hit_gap_mad_mm": None,
        "historical_release_median_mm": None,
        "current_release_signed_mm": current_release_signed,
        "release_adjustment_mm": None,
        "adjusted_remaining_gap_mm": None,
        "safety_visual_scan_margin_mm": SAFETY_VISUAL_SCAN_MARGIN_MM,
        "recommended_bridge_mm": 0.0,
        "current_fixed_bridge_mm": float(current_fixed_bridge_mm),
        "fixed_minus_recommended_mm": None,
        "overshoot_risk": False,
        "action_applied": False,
    }

    if not has_next:
        result["reason"] = "no_next_plant_in_current_section"
    else:
        transition, profile_path = _find_transition(
            runtime_profiles_dir=runtime_profiles_dir,
            section_id=section_id,
            from_plant_id=plant_id,
            to_plant_id=next_plant_id,
        )
        result["runtime_profile_path"] = str(profile_path)

        if transition is None:
            result["reason"] = "transition_profile_missing"
        else:
            result["profile_found"] = True
            confidence = _number(transition.get("transition_confidence")) or 0.0
            metrics = transition.get("metrics", {}) or {}
            post_release_summary = (
                metrics.get("post_release_to_next_hit_gap_mm", {})
                .get("long_term", {})
            )
            capture_summary = (
                metrics.get("capture_to_next_hit_gap_mm", {})
                .get("long_term", {})
            )
            release_summary = (
                transition.get("movement_context", {})
                .get("release_signed_mm", {})
                .get("long_term", {})
            )

            post_release_count = int(post_release_summary.get("count") or 0)
            post_release_gap = _number(post_release_summary.get("median"))
            post_release_mad = _number(post_release_summary.get("mad"))
            capture_count = int(capture_summary.get("count") or 0)
            capture_gap = _number(capture_summary.get("median"))
            capture_mad = _number(capture_summary.get("mad"))
            historical_release = _number(release_summary.get("median"))

            result["transition_confidence"] = confidence
            result["learned_post_release_gap_mm"] = post_release_gap
            result["learned_post_release_gap_mad_mm"] = post_release_mad
            result["learned_capture_to_next_hit_gap_mm"] = capture_gap
            result["learned_capture_to_next_hit_gap_mad_mm"] = capture_mad
            result["historical_release_median_mm"] = historical_release

            release_success = bool(release.get("success"))
            if release_success and current_release_signed is not None:
                result["recommendation_basis"] = "SUCCESSFUL_RELEASE"
                result["profile_metric_used"] = "post_release_to_next_hit_gap_mm"
                support_count = post_release_count
                learned_gap = post_release_gap
                missing_reason = "learned_post_release_gap_missing"
                success_reason = "recommendation_generated"
            else:
                # Failed-release recovery: the carriage is still referenced to the
                # center-capture position. Use the learned capture-to-next-HIT gap
                # rather than issuing a zero bridge that can immediately re-detect
                # the previous plant.
                result["recommendation_basis"] = "FAILED_RELEASE_CAPTURE_ANCHOR_FALLBACK"
                result["profile_metric_used"] = "capture_to_next_hit_gap_mm"
                support_count = capture_count
                learned_gap = capture_gap
                missing_reason = "learned_capture_to_next_hit_gap_missing"
                success_reason = "capture_anchor_fallback_recommendation_generated"

            result["support_count"] = support_count

            if support_count < MIN_SUPPORT_COUNT:
                result["reason"] = "insufficient_profile_support"
            elif confidence < MIN_TRANSITION_CONFIDENCE:
                result["reason"] = "transition_confidence_too_low"
            elif learned_gap is None:
                result["reason"] = missing_reason
            else:
                raw_recommendation = learned_gap - SAFETY_VISUAL_SCAN_MARGIN_MM
                recommended = min(
                    MAX_RECOMMENDED_BRIDGE_MM,
                    max(MIN_RECOMMENDED_BRIDGE_MM, raw_recommendation),
                )
                fixed_difference = float(current_fixed_bridge_mm) - recommended

                result["release_adjustment_mm"] = 0.0
                result["adjusted_remaining_gap_mm"] = learned_gap
                result["recommended_bridge_mm"] = recommended
                result["fixed_minus_recommended_mm"] = fixed_difference
                result["overshoot_risk"] = fixed_difference > 10.0
                result["recommendation_available"] = True
                result["reason"] = success_reason

    output_path = event_json_path.with_name(
        event_json_path.name.replace(
            "_event.json",
            "_dynamic_bridge_recommendation_v1.json",
        )
    )
    result["output_json_path"] = str(output_path)
    _atomic_json(output_path, result)

    print(
        f"[DYNAMIC-BRIDGE][ASSISTED] {plant_id}: "
        f"available={result['recommendation_available']} "
        f"recommended={result['recommended_bridge_mm']:.1f}mm "
        f"fixed={result['current_fixed_bridge_mm']:.1f}mm "
        f"reason={result['reason']}"
    )
    return result
