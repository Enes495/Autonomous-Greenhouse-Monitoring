#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
smart_target_validator_smart_v1.py

Pure decision logic. It never moves hardware.

Input:
- a transition profile
- actual distance from the selected transition anchor to the current HIT

Output:
- EXPECTED_TARGET / EARLY_HIT / VERY_EARLY_HIT / LATE_HIT /
  VERY_LATE_HIT / LOW_CONFIDENCE
- recommended action only
"""

from __future__ import annotations

from typing import Any, Dict, Optional


VALIDATOR_VERSION = "SMART_TARGET_VALIDATOR_V1"

MIN_SUPPORT_FOR_LOGGED_DECISION = 3
MIN_CONFIDENCE_FOR_LOGGED_DECISION = 0.40

MIN_WINDOW_MM = 30.0
MAD_MULTIPLIER_EXPECTED = 3.0
MAD_MULTIPLIER_WARNING = 5.0


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_transition_distance(
    transition_profile: Dict[str, Any],
    actual_gap_mm: float,
) -> Dict[str, Any]:
    metric_name = transition_profile.get("preferred_runtime_metric")
    metric_block = transition_profile.get("metrics", {}).get(metric_name, {})
    summary = metric_block.get("long_term", {}) if isinstance(metric_block, dict) else {}

    count = int(summary.get("count") or 0)
    median = _number(summary.get("median"))
    mad = _number(summary.get("mad"))
    confidence = _number(transition_profile.get("transition_confidence")) or 0.0
    actual = _number(actual_gap_mm)

    result = {
        "validator_version": VALIDATOR_VERSION,
        "from_plant_id": transition_profile.get("from_plant_id"),
        "to_plant_id": transition_profile.get("to_plant_id"),
        "metric_used": metric_name,
        "support_count": count,
        "transition_confidence": confidence,
        "expected_gap_mm": median,
        "gap_mad_mm": mad,
        "actual_gap_mm": actual,
        "gap_error_mm": None,
        "expected_window_mm": None,
        "warning_window_mm": None,
        "classification": "LOW_CONFIDENCE",
        "recommended_action": "FALLBACK_TO_CLASSIC_FLOW",
        "action_applied": False,
    }

    if (
        actual is None
        or median is None
        or count < MIN_SUPPORT_FOR_LOGGED_DECISION
        or confidence < MIN_CONFIDENCE_FOR_LOGGED_DECISION
    ):
        return result

    robust_scale = max(MIN_WINDOW_MM, (mad or 0.0) * MAD_MULTIPLIER_EXPECTED)
    warning_scale = max(robust_scale * 1.75, (mad or 0.0) * MAD_MULTIPLIER_WARNING)

    error = actual - median
    result["gap_error_mm"] = error
    result["expected_window_mm"] = [median - robust_scale, median + robust_scale]
    result["warning_window_mm"] = [median - warning_scale, median + warning_scale]

    if abs(error) <= robust_scale:
        result["classification"] = "EXPECTED_TARGET"
        result["recommended_action"] = "ACCEPT"
    elif error < -warning_scale:
        result["classification"] = "VERY_EARLY_HIT"
        result["recommended_action"] = "CONTINUE_FORWARD"
    elif error < -robust_scale:
        result["classification"] = "EARLY_HIT"
        result["recommended_action"] = "CONTINUE_FORWARD_CAUTION"
    elif error > warning_scale:
        result["classification"] = "VERY_LATE_HIT"
        result["recommended_action"] = "RECOVERY_REVIEW"
    else:
        result["classification"] = "LATE_HIT"
        result["recommended_action"] = "ACCEPT_WITH_WARNING"

    return result
