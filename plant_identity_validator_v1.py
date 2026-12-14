#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plant_identity_validator_v1.py

Logging-only plant identity evidence evaluator.

Important:
- It never moves hardware.
- It never rejects a HIT.
- It never changes the acquisition result.
- It combines transition, section-entry, lock, targeting, alignment, ToF,
  and quality evidence into a soft identity classification.
"""

from __future__ import annotations

import json
import os
import tempfile
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VALIDATOR_VERSION = "PLANT_IDENTITY_VALIDATOR_V1_1_CALIBRATED"
CONTROL_MODE = "ASSISTED"

# Confidence calibration:
# The evidence score may exceed the useful probability range because several
# independent positive signals can be present at the same time. A logistic
# transform prevents routine good events from saturating at 1.000 while
# preserving ordering between strong, moderate, and weak cases.
CONFIDENCE_LOGISTIC_GAIN = 4.0
CONFIRMED_THRESHOLD = 0.82
LIKELY_THRESHOLD = 0.64
UNCERTAIN_THRESHOLD = 0.42


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Optional[Path]) -> Dict[str, Any]:
    if not path:
        return {}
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
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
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


def _num(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _state_status(event: Dict[str, Any], state_name: str) -> Tuple[Optional[str], Optional[str]]:
    for row in event.get("state_history", []) or []:
        if row.get("state") == state_name:
            return row.get("status"), row.get("code")
    return None, None


def _last_lock_frame(event: Dict[str, Any]) -> Dict[str, Any]:
    adaptive = (
        event.get("candidate_metrics", {})
        .get("adaptive_post_hit_lock", {})
    ) or {}
    frames = adaptive.get("frames", []) or []
    for frame in reversed(frames):
        if isinstance(frame, dict) and frame.get("selected_component"):
            return frame
    return {}


def _add_evidence(
    evidence: List[Dict[str, Any]],
    category: str,
    code: str,
    message: str,
    weight: float,
    value: Any = None,
) -> None:
    evidence.append({
        "category": category,
        "code": code,
        "message": message,
        "weight": float(weight),
        "value": value,
    })


def evaluate_plant_identity(
    *,
    event_json_path: Path,
    smart_decision_json_path: Optional[Path] = None,
    section_entry_json_path: Optional[Path] = None,
    output_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    event_json_path = Path(event_json_path)
    event = _load_json(event_json_path)
    smart = _load_json(smart_decision_json_path)
    section_entry = _load_json(section_entry_json_path)

    plant_id = str(event.get("plant_id") or "UNKNOWN")
    plant_index = int(event.get("plant_index") or 0)
    section_id = int(event.get("section_id") or 0)

    positive: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    critical: List[Dict[str, Any]] = []
    score = 0.50

    # 1) Transition evidence for P2+.
    vr = smart.get("validator_result") if isinstance(smart, dict) else None
    transition_class = vr.get("classification") if isinstance(vr, dict) else None
    if transition_class == "EXPECTED_TARGET":
        score += 0.24
        _add_evidence(positive, "transition", "TR_EXPECTED", "Transition distance matches the expected target window.", 0.24, vr)
    elif transition_class == "LATE_HIT":
        score += 0.08
        _add_evidence(warnings, "transition", "TR_LATE", "Target was found later than expected but remains within the warning window.", 0.08, vr)
    elif transition_class == "EARLY_HIT":
        score -= 0.18
        _add_evidence(warnings, "transition", "TR_EARLY", "HIT occurred earlier than expected; previous-plant repeat is possible.", -0.18, vr)
    elif transition_class == "VERY_EARLY_HIT":
        score -= 0.38
        _add_evidence(critical, "transition", "TR_VERY_EARLY", "HIT occurred far too early; previous plant or wrong object is likely.", -0.38, vr)
    elif transition_class == "VERY_LATE_HIT":
        score -= 0.20
        _add_evidence(warnings, "transition", "TR_VERY_LATE", "HIT occurred much later than the learned transition profile.", -0.20, vr)
    elif transition_class == "LOW_CONFIDENCE":
        _add_evidence(warnings, "transition", "TR_LOW_CONFIDENCE", "Transition profile confidence is insufficient for a strong identity decision.", 0.0, vr)
    elif plant_index > 1:
        _add_evidence(warnings, "transition", "TR_MISSING", "No usable same-section transition decision is available.", 0.0, None)

    # 2) Section-entry evidence for P1.
    if plant_index == 1:
        if section_entry:
            if section_entry.get("plant_presence_confirmed"):
                score += 0.10
                _add_evidence(positive, "section_entry", "SE_PRESENCE", "Section-entry guard confirmed a plausible plant-sized target.", 0.10, section_entry.get("stop_reason"))
            else:
                score -= 0.22
                _add_evidence(critical, "section_entry", "SE_NOT_CONFIRMED", "Section-entry guard did not confirm a plausible plant target.", -0.22, section_entry.get("stop_reason"))
        else:
            _add_evidence(warnings, "section_entry", "SE_LOG_MISSING", "No section-entry result is available for this first plant.", 0.0, None)

    # 3) Candidate/lock evidence.
    candidate = event.get("candidate_metrics", {}) or {}
    lock = candidate.get("adaptive_post_hit_lock", {}) or {}
    if candidate.get("hit_detected"):
        score += 0.04
        _add_evidence(positive, "candidate", "HIT_PRESENT", "A temporally stable vegetation HIT was detected.", 0.04, candidate.get("hit_vf"))
    else:
        score -= 0.35
        _add_evidence(critical, "candidate", "NO_HIT", "No valid candidate HIT was recorded.", -0.35, None)

    if lock.get("locked"):
        score += 0.08
        _add_evidence(positive, "lock", "LOCKED", "Adaptive post-HIT lock was established.", 0.08, lock.get("reason"))
    else:
        score -= 0.25
        _add_evidence(critical, "lock", "LOCK_FAILED", "Adaptive post-HIT lock was not established.", -0.25, lock.get("reason"))

    last_frame = _last_lock_frame(event)
    selected = last_frame.get("selected_component", {}) or {}
    selection_status = last_frame.get("selection_status", {}) or {}
    selected_center = selected.get("selected_center", {}) or {}
    source = selected_center.get("source") or selected.get("center_source")
    area = _num(selected.get("area")) or 0.0
    solidity = _num(selected.get("solidity")) or 0.0
    selected_score = _num(selected.get("score"))

    if source in ("plant_core_upper", "plant_core", "upper_core_due_to_bottom_border"):
        score += 0.13
        _add_evidence(positive, "vision", "STRONG_CENTER_SOURCE", "Target centre was derived from a plant-core source.", 0.13, source)
    elif source == "raw_hybrid":
        score -= 0.10
        _add_evidence(warnings, "vision", "RAW_HYBRID_SOURCE", "Target centre used the weaker raw-hybrid source.", -0.10, source)

    if area >= 12000:
        score += 0.10
        _add_evidence(positive, "vision", "STRONG_COMPONENT_AREA", "Locked component area is consistent with a substantial plant target.", 0.10, area)
    elif area >= 5000:
        score += 0.03
        _add_evidence(warnings, "vision", "MODERATE_COMPONENT_AREA", "Locked component area is moderate.", 0.03, area)
    elif area > 0:
        score -= 0.12
        _add_evidence(warnings, "vision", "SMALL_COMPONENT_AREA", "Locked component is small for a full plant target.", -0.12, area)

    if solidity >= 0.55:
        score += 0.04
        _add_evidence(positive, "vision", "SOLID_COMPONENT", "Component shape solidity is acceptable.", 0.04, solidity)
    elif 0 < solidity < 0.40:
        score -= 0.06
        _add_evidence(warnings, "vision", "LOW_SOLIDITY", "Component is fragmented or weakly consolidated.", -0.06, solidity)

    if selection_status.get("status") == "SELECTED":
        score += 0.04
        _add_evidence(positive, "vision", "SAFE_SELECTION", "Final lock frame had a safe selected component.", 0.04, selected_score)
    elif selection_status:
        score -= 0.08
        _add_evidence(warnings, "vision", "NON_SAFE_SELECTION", "Final lock frame was not a clean safe selection.", -0.08, selection_status)

    # 4) Targeting, alignment and ToF. These are supporting evidence only.
    targeting = candidate.get("carriage_targeting", {}) or {}
    if targeting.get("success"):
        score += 0.11
        _add_evidence(positive, "targeting", "TARGETING_SUCCESS", "Carriage targeting reached the intended window.", 0.11, targeting.get("reason"))
    elif targeting.get("attempted"):
        score -= 0.07
        _add_evidence(warnings, "targeting", "TARGETING_DEGRADED", "Carriage targeting did not complete successfully.", -0.07, targeting.get("reason"))

    align_status, _ = _state_status(event, "VISUAL_ALIGNMENT")
    if align_status == "SUCCESS":
        score += 0.10
        _add_evidence(positive, "alignment", "ALIGN_SUCCESS", "Visual alignment succeeded.", 0.10, None)
    elif align_status == "FAILED":
        score -= 0.06
        _add_evidence(warnings, "alignment", "ALIGN_FAILED", "Visual alignment failed; this alone does not prove wrong identity.", -0.06, event.get("alignment_summary", {}).get("stopped_reason"))

    tof = event.get("tof_summary", {}) or {}
    if tof.get("aligned") or tof.get("success"):
        score += 0.09
        _add_evidence(positive, "tof", "TOF_ALIGNED", "ToF distance alignment succeeded while preserving the target.", 0.09, tof.get("final_distance_mm"))
    elif tof.get("attempted"):
        score -= 0.04
        _add_evidence(warnings, "tof", "TOF_FAILED", "ToF alignment did not succeed; this is weak negative identity evidence.", -0.04, tof.get("reason"))
    else:
        _add_evidence(warnings, "tof", "TOF_NOT_ATTEMPTED", "ToF alignment was not attempted.", 0.0, None)

    # 5) Quality gate is late supporting evidence.
    quality = event.get("preview_metrics", {}) or {}
    q_decision = quality.get("final_decision")
    usable = int(quality.get("usable_view_count") or 0)
    if q_decision == "ACCEPT" or usable >= 2:
        score += 0.08
        _add_evidence(positive, "quality", "USABLE_VIEWS", "Multiple usable views support a genuine plant target.", 0.08, usable)
    elif q_decision == "REJECT" and usable == 0:
        score -= 0.12
        _add_evidence(warnings, "quality", "NO_USABLE_VIEWS", "Quality gate rejected all views.", -0.12, quality.get("rejected_views"))

    # Preserve the complete evidence sum for diagnostics, then convert it into
    # a calibrated confidence. This avoids artificial 1.000 saturation.
    raw_evidence_score = float(score)
    confidence = 1.0 / (
        1.0 + math.exp(
            -CONFIDENCE_LOGISTIC_GAIN * (raw_evidence_score - 0.50)
        )
    )
    confidence = max(0.02, min(0.98, confidence))

    # Soft classification. No hardware action is applied in V1.
    if transition_class == "VERY_EARLY_HIT":
        classification = "POSSIBLE_PREVIOUS_PLANT"
    elif confidence >= CONFIRMED_THRESHOLD:
        classification = "CONFIRMED_TARGET"
    elif confidence >= LIKELY_THRESHOLD:
        classification = "LIKELY_TARGET"
    elif confidence >= UNCERTAIN_THRESHOLD:
        classification = "UNCERTAIN_TARGET"
    elif candidate.get("hit_detected"):
        classification = "POSSIBLE_WRONG_OBJECT"
    else:
        classification = "INSUFFICIENT_EVIDENCE"

    operator_label_required = classification in {
        "UNCERTAIN_TARGET",
        "POSSIBLE_PREVIOUS_PLANT",
        "POSSIBLE_WRONG_OBJECT",
        "INSUFFICIENT_EVIDENCE",
    }

    result = {
        "validator_version": VALIDATOR_VERSION,
        "control_mode": CONTROL_MODE,
        "generated_at": utc_now_iso(),
        "event_json_path": str(event_json_path),
        "smart_decision_json_path": str(smart_decision_json_path) if smart_decision_json_path else None,
        "section_entry_json_path": str(section_entry_json_path) if section_entry_json_path else None,
        "section_id": section_id,
        "expected_plant_id": plant_id,
        "plant_index": plant_index,
        "identity_classification": classification,
        "confidence_score": round(confidence, 4),
        "raw_evidence_score": round(raw_evidence_score, 4),
        "confidence_calibration": {
            "method": "logistic",
            "gain": CONFIDENCE_LOGISTIC_GAIN,
            "centre": 0.50,
            "minimum": 0.02,
            "maximum": 0.98,
            "classification_thresholds": {
                "confirmed": CONFIRMED_THRESHOLD,
                "likely": LIKELY_THRESHOLD,
                "uncertain": UNCERTAIN_THRESHOLD,
            },
        },
        "automatic_action": "OPERATOR_REVIEW_WHEN_REQUIRED",
        "action_applied": False,
        "operator_label_required": operator_label_required,
        "suggested_operator_labels": [
            "CORRECT_PLANT",
            "WRONG_PREVIOUS_PLANT",
            "WRONG_OBJECT",
            "MISSED_PLANT",
        ],
        "evidence_summary": {
            "positive_count": len(positive),
            "warning_count": len(warnings),
            "critical_count": len(critical),
        },
        "positive_evidence": positive,
        "warning_evidence": warnings,
        "critical_evidence": critical,
        "key_features": {
            "transition_classification": transition_class,
            "section_entry_confirmed": section_entry.get("plant_presence_confirmed") if section_entry else None,
            "hit_detected": bool(candidate.get("hit_detected")),
            "lock_established": bool(lock.get("locked")),
            "center_source": source,
            "locked_component_area": area,
            "locked_component_solidity": solidity,
            "carriage_targeting_success": bool(targeting.get("success")),
            "visual_alignment_status": align_status,
            "tof_aligned": bool(tof.get("aligned") or tof.get("success")),
            "quality_decision": q_decision,
            "usable_view_count": usable,
        },
    }

    if output_json_path is None:
        output_json_path = event_json_path.with_name(
            event_json_path.name.replace(
                "_event.json", "_plant_identity_decision_v1.json"
            )
        )

    result["output_json_path"] = str(output_json_path)
    _atomic_json(Path(output_json_path), result)

    print(
        f"[PLANT-IDENTITY][ASSISTED] {plant_id}: "
        f"class={classification} confidence={confidence:.3f} "
        f"operator_label_required={operator_label_required}"
    )
    print(f"[PLANT-IDENTITY] log={output_json_path}")
    return result
