#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
quality_gate.py

Rule-based image quality gate for greenhouse monitoring.

Phase 2 logging-only role:
- Evaluates center/right/left images after multi-view capture.
- Does not move the rail.
- Does not move the robotic arm.
- Does not write the final event JSON.
- Returns structured quality results for PlantEventContext.preview_metrics
  and PlantEventContext.multiview_summary.

The thresholds below are deliberately conservative starting values.
They must be tuned with real tomato images after a few test sessions.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from plant_catcher import green_mask_strict, mean_green_ratio, is_shadowy
from error_codes import (
    IQ_S01,
    IQ_R01,
    IQ_R02,
    IQ_R03,
    IQ_R04,
    IQ_R05,
    IQ_R06,
    IQ_R07,
    IQ_R09,
    IQ_R10,
    IQ_R11,
    IQ_R12,
    SV_S01,
    SV_R01,
    SV_R02,
    SV_R03,
    SV_R04,
    SV_R05,
    SV_R06,
    SV_R07,
    SV_R09,
    SV_R10,
    SV_R11,
    SV_R12,
)

QUALITY_GATE_VERSION = "RULE_BASED_QG_V3_SOFT_CENTER_BORDER"

CENTER_ROI = {
    "x0_frac": 0.06,
    "x1_frac": 0.94,
    "y0_frac": 0.16,
    "y1_frac": 0.88,
}

SIDE_ROI = {
    "x0_frac": 0.08,
    "x1_frac": 0.92,
    "y0_frac": 0.10,
    "y1_frac": 0.92,
}

QUALITY_THRESHOLDS = {
    "blur_laplacian_min": 25.0,
    "dark_mean_v_min": 35.0,
    "overexposed_ratio_max": 0.45,
    "center_min_green_vf": 0.010,
    "side_min_green_vf": 0.005,
    "center_max_green_vf": 0.80,
    "side_max_green_vf": 0.85,
    "center_min_fg_pixels": 300,
    "side_min_fg_pixels": 200,
    "center_min_contour_area": 700.0,
    "side_min_contour_area": 400.0,
    "max_fragmentation_ratio": 2.50,
    "side_fragmentation_warning_max": 3.50,
    "min_solidity": 0.25,
    "min_green_ratio": 1.05,
    "border_margin_px": 8,
    "offcenter_ratio_max": 0.42,

    # Center-view border relaxation:
    # If the center plant mask touches the ROI border but all other objective
    # quality metrics are acceptable and the plant is not severely off-centre,
    # keep the image as usable with warnings instead of rejecting it.
    "center_border_soft_accept_enabled": True,
    "center_border_soft_offcenter_ratio_max": 0.42,
}


def _empty_result(view: str, image_path: Optional[str], code: str, reason: str) -> Dict[str, Any]:
    return {
        "view": view,
        "image_path": image_path,
        "usable": False,
        "status": "REJECTED",
        "code": code,
        "label": "BAD_IMAGE",
        "reason": reason,
        "metrics": {},
        "roi": {},
    }


def _roi_for_view(view: str) -> Dict[str, float]:
    if view == "center":
        return CENTER_ROI
    return SIDE_ROI


def _codes_for_view(view: str) -> Dict[str, str]:
    if view == "center":
        return {
            "ok": IQ_S01,
            "blur": IQ_R01,
            "dark": IQ_R02,
            "overexposed": IQ_R03,
            "too_small": IQ_R04,
            "too_large": IQ_R05,
            "offcenter": IQ_R06,
            "fragmented": IQ_R07,
            "unknown": IQ_R09,
            "border": IQ_R10,
            "no_plant": IQ_R11,
            "low_dominance": IQ_R12,
        }

    return {
        "ok": SV_S01,
        "blur": SV_R01,
        "dark": SV_R02,
        "overexposed": SV_R03,
        "too_small": SV_R04,
        "too_large": SV_R05,
        "offcenter": SV_R06,
        "fragmented": SV_R07,
        "unknown": SV_R09,
        "border": SV_R10,
        "no_plant": SV_R11,
        "low_dominance": SV_R12,
    }


def _crop_roi(frame: np.ndarray, roi_cfg: Dict[str, float]) -> Tuple[np.ndarray, Dict[str, int]]:
    h, w = frame.shape[:2]

    x0 = int(w * roi_cfg["x0_frac"])
    x1 = int(w * roi_cfg["x1_frac"])
    y0 = int(h * roi_cfg["y0_frac"])
    y1 = int(h * roi_cfg["y1_frac"])

    x0 = max(0, min(w - 1, x0))
    x1 = max(x0 + 1, min(w, x1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(y0 + 1, min(h, y1))

    return frame[y0:y1, x0:x1], {
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "width": x1 - x0,
        "height": y1 - y0,
    }


def _largest_contour(mask: np.ndarray):
    contours_ret = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_ret) == 2:
        contours, _ = contours_ret
    else:
        _, contours, _ = contours_ret

    if not contours:
        return None, []

    return max(contours, key=cv2.contourArea), contours


def _blur_score(roi: np.ndarray) -> float:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _brightness_metrics(roi: np.ndarray) -> Dict[str, float]:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    return {
        "mean_v": float(np.mean(v)),
        "overexposed_ratio": float(np.mean(v >= 245.0)),
    }


def _reject(
    view: str,
    image_path: str,
    code: str,
    reason: str,
    label: str,
    metrics: Dict[str, Any],
    roi_info: Dict[str, int],
) -> Dict[str, Any]:
    return {
        "view": view,
        "image_path": image_path,
        "usable": False,
        "status": "REJECTED",
        "code": code,
        "label": label,
        "reason": reason,
        "metrics": metrics,
        "roi": roi_info,
    }


def _accept_with_warning(
    view: str,
    image_path: str,
    code: str,
    reason: str,
    label: str,
    metrics: Dict[str, Any],
    roi_info: Dict[str, int],
) -> Dict[str, Any]:
    return {
        "view": view,
        "image_path": image_path,
        "usable": True,
        "status": "ACCEPTED_WITH_WARNINGS",
        "code": code,
        "label": label,
        "reason": reason,
        "metrics": metrics,
        "roi": roi_info,
    }


def evaluate_view_quality(image_path: Optional[str], view: str) -> Dict[str, Any]:
    """
    Evaluate one captured view.

    view:
        "center", "right", or "left"
    """
    codes = _codes_for_view(view)

    if not image_path:
        return _empty_result(view, image_path, codes["unknown"], "image_path_missing")

    path = Path(image_path)
    if not path.exists():
        return _empty_result(view, str(path), codes["unknown"], "image_file_missing")

    frame = cv2.imread(str(path))
    if frame is None:
        return _empty_result(view, str(path), codes["unknown"], "image_read_failed")

    roi, roi_info = _crop_roi(frame, _roi_for_view(view))
    metrics: Dict[str, Any] = {
        "frame_width": int(frame.shape[1]),
        "frame_height": int(frame.shape[0]),
    }

    blur = _blur_score(roi)
    brightness = _brightness_metrics(roi)

    metrics["blur_laplacian_var"] = blur
    metrics.update(brightness)

    if blur < QUALITY_THRESHOLDS["blur_laplacian_min"]:
        return _reject(view, str(path), codes["blur"], "image_blur", "BAD_IMAGE", metrics, roi_info)

    if brightness["mean_v"] < QUALITY_THRESHOLDS["dark_mean_v_min"]:
        return _reject(view, str(path), codes["dark"], "image_too_dark", "BAD_IMAGE", metrics, roi_info)

    if brightness["overexposed_ratio"] > QUALITY_THRESHOLDS["overexposed_ratio_max"]:
        return _reject(view, str(path), codes["overexposed"], "image_overexposed", "BAD_IMAGE", metrics, roi_info)

    mask = green_mask_strict(roi)
    fg = mask > 0
    fg_pixels = int(np.sum(fg))
    green_vf = float(fg_pixels / mask.size) if mask.size > 0 else 0.0

    min_green_vf = (
        QUALITY_THRESHOLDS["center_min_green_vf"]
        if view == "center"
        else QUALITY_THRESHOLDS["side_min_green_vf"]
    )
    max_green_vf = (
        QUALITY_THRESHOLDS["center_max_green_vf"]
        if view == "center"
        else QUALITY_THRESHOLDS["side_max_green_vf"]
    )
    min_fg_pixels = (
        QUALITY_THRESHOLDS["center_min_fg_pixels"]
        if view == "center"
        else QUALITY_THRESHOLDS["side_min_fg_pixels"]
    )
    min_contour_area = (
        QUALITY_THRESHOLDS["center_min_contour_area"]
        if view == "center"
        else QUALITY_THRESHOLDS["side_min_contour_area"]
    )

    metrics["green_vf"] = green_vf
    metrics["fg_pixels"] = fg_pixels

    if green_vf < min_green_vf or fg_pixels < min_fg_pixels:
        return _reject(view, str(path), codes["no_plant"], "no_plant_or_low_green_coverage", "NO_PLANT", metrics, roi_info)

    if green_vf > max_green_vf:
        return _reject(view, str(path), codes["too_large"], "green_coverage_too_large", "PARTIAL_PLANT", metrics, roi_info)

    cnt, contours = _largest_contour(mask)
    if cnt is None:
        return _reject(view, str(path), codes["no_plant"], "no_valid_contour", "NO_PLANT", metrics, roi_info)

    area = float(cv2.contourArea(cnt))
    total_area = float(sum(cv2.contourArea(c) for c in contours))
    fragmentation_ratio = float(total_area / area) if area > 1e-6 else 0.0

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / hull_area) if hull_area > 1e-6 else 0.0

    x, y, bw, bh = cv2.boundingRect(cnt)
    bbox_center_x = x + bw / 2.0
    bbox_center_y = y + bh / 2.0

    roi_w = roi_info["width"]
    roi_h = roi_info["height"]
    margin = int(QUALITY_THRESHOLDS["border_margin_px"])

    touches_border = (
        x <= margin
        or y <= margin
        or (x + bw) >= (roi_w - margin)
        or (y + bh) >= (roi_h - margin)
    )

    offcenter_ratio = float(
        np.sqrt(
            ((bbox_center_x - roi_w / 2.0) / max(roi_w, 1)) ** 2
            + ((bbox_center_y - roi_h / 2.0) / max(roi_h, 1)) ** 2
        )
    )

    green_ratio = mean_green_ratio(roi, mask)
    shadow = bool(is_shadowy(mask, roi))

    metrics.update({
        "largest_contour_area": area,
        "total_contour_area": total_area,
        "fragmentation_ratio": fragmentation_ratio,
        "solidity": solidity,
        "bbox": {
            "x": int(x + roi_info["x0"]),
            "y": int(y + roi_info["y0"]),
            "w": int(bw),
            "h": int(bh),
        },
        "bbox_roi": {
            "x": int(x),
            "y": int(y),
            "w": int(bw),
            "h": int(bh),
        },
        "touches_border": bool(touches_border),
        "offcenter_ratio": offcenter_ratio,
        "green_ratio": green_ratio,
        "shadow": shadow,
    })

    if area < min_contour_area:
        return _reject(view, str(path), codes["too_small"], "plant_area_too_small", "NO_PLANT", metrics, roi_info)

    side_fragmentation_warning = False
    if fragmentation_ratio > QUALITY_THRESHOLDS["max_fragmentation_ratio"]:
        if (
            view in ("right", "left")
            and fragmentation_ratio
            <= QUALITY_THRESHOLDS["side_fragmentation_warning_max"]
        ):
            side_fragmentation_warning = True
            metrics["side_fragmentation_warning"] = True
            metrics["side_fragmentation_policy"] = (
                "usable_with_warning_if_remaining_quality_checks_pass"
            )
        else:
            return _reject(
                view,
                str(path),
                codes["fragmented"],
                "fragmented_mask",
                "PARTIAL_PLANT",
                metrics,
                roi_info,
            )

    if solidity < QUALITY_THRESHOLDS["min_solidity"]:
        return _reject(view, str(path), codes["fragmented"], "low_solidity", "PARTIAL_PLANT", metrics, roi_info)

    if green_ratio < QUALITY_THRESHOLDS["min_green_ratio"]:
        return _reject(view, str(path), codes["low_dominance"], "low_green_dominance", "BAD_IMAGE", metrics, roi_info)

    if touches_border and view == "center":
        if (
            QUALITY_THRESHOLDS.get("center_border_soft_accept_enabled", True)
            and offcenter_ratio <= QUALITY_THRESHOLDS["center_border_soft_offcenter_ratio_max"]
        ):
            metrics["soft_center_border_accept"] = True
            metrics["soft_center_border_policy"] = "border_touch_kept_as_warning"
            return _accept_with_warning(
                view,
                str(path),
                codes["ok"],
                "center_border_touch_but_usable",
                "PARTIAL_BUT_USABLE_CENTER",
                metrics,
                roi_info,
            )

        return _reject(
            view,
            str(path),
            codes["border"],
            "plant_touches_roi_border",
            "PARTIAL_PLANT",
            metrics,
            roi_info,
        )

    if touches_border and view in ("right", "left"):
        return {
            "view": view,
            "image_path": str(path),
            "usable": True,
            "status": "ACCEPTED_WITH_WARNINGS",
            "code": codes["ok"],
            "label": "PARTIAL_COVERAGE_VALID",
            "reason": "side_partial_coverage_valid",
            "metrics": metrics,
            "roi": roi_info,
        }

    if offcenter_ratio > QUALITY_THRESHOLDS["offcenter_ratio_max"]:
        return _reject(view, str(path), codes["offcenter"], "plant_off_center", "PARTIAL_PLANT", metrics, roi_info)

    if side_fragmentation_warning:
        return _accept_with_warning(
            view,
            str(path),
            codes["ok"],
            "side_fragmentation_within_warning_range",
            "PARTIAL_COVERAGE_VALID",
            metrics,
            roi_info,
        )

    return {
        "view": view,
        "image_path": str(path),
        "usable": True,
        "status": "ACCEPTED",
        "code": codes["ok"],
        "label": "FULL_PLANT",
        "reason": "quality_ok",
        "metrics": metrics,
        "roi": roi_info,
    }


def evaluate_multiview_quality(images: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """
    Evaluate center/right/left images and return a compact multi-view
    quality-gate block.
    """
    views = {
        "center": evaluate_view_quality(images.get("center"), "center"),
        "right": evaluate_view_quality(images.get("right"), "right"),
        "left": evaluate_view_quality(images.get("left"), "left"),
    }

    usable_view_count = sum(1 for item in views.values() if item.get("usable"))
    rejected_views = [
        name for name, item in views.items()
        if not item.get("usable")
    ]

    center_usable = bool(views["center"].get("usable"))
    side_usable_count = sum(
        1 for name in ("right", "left")
        if views[name].get("usable")
    )

    has_warnings = any(
        item.get("status") == "ACCEPTED_WITH_WARNINGS"
        for item in views.values()
        if item.get("usable")
    )

    if center_usable and side_usable_count == 2:
        final_decision = "ACCEPT_WITH_WARNINGS" if has_warnings else "ACCEPT"
    elif center_usable and side_usable_count >= 1:
        final_decision = "ACCEPT_WITH_WARNINGS"
    elif center_usable:
        final_decision = "RECAPTURE_RECOMMENDED"
    else:
        final_decision = "REJECT"

    return {
        "phase": "PHASE_2_RULE_BASED_QUALITY_GATE",
        "quality_gate_enabled": True,
        "quality_decision_mode": "RULE_BASED_LOGGING_ONLY",
        "quality_gate_version": QUALITY_GATE_VERSION,
        "thresholds": dict(QUALITY_THRESHOLDS),
        "final_decision": final_decision,
        "usable_view_count": usable_view_count,
        "rejected_views": rejected_views,
        "has_warnings": has_warnings,
        "center_preview_used": True,
        "side_preview_used": True,
        "views": views,
        "notes": {
            "logging_only": True,
            "recapture_enabled": False,
            "final_status_controlled_by_main": True,
        },
    }