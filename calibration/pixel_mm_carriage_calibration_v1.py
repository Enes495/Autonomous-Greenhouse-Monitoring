#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pixel_mm_carriage_calibration_v1.py

Interactive, traceable calibration of horizontal image scale (mm/px) using:

1. A rigid, physically measured magenta square marker.
2. Operator-confirmed carriage displacement measurements at signed coordinates.
3. Automatic return-to-centre and marker revalidation.
4. Ten automatic bidirectional position sweeps by default.
5. Direction-specific and pooled linear regressions of marker centre (px)
   against carriage displacement (mm).

The script deliberately separates:
- carriage displacement accuracy,
- marker-detection noise,
- image-scale calibration,
- direction-dependent hysteresis,
- centre-return repeatability,
- marker-size cross-check,
- optional ToF distance stability.

Expected local project modules:
- motion_stepper.py
- arm.py
- optionally tof_sensor.py

The calibration result is valid only for the tested camera mode, arm pose,
marker plane, and camera-to-marker distance. It is not a general 3-D camera
calibration and it should not be used as an absolute vertical z-axis scale.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from settings import DATA_ROOT, SETTINGS
from motion_stepper import Stepper

try:
    from arm import Arm
except Exception as exc:  # surfaced later when arm is enabled
    Arm = None  # type: ignore
    ARM_IMPORT_ERROR = repr(exc)
else:
    ARM_IMPORT_ERROR = None


SCRIPT_VERSION = "PIXEL_MM_CARRIAGE_CALIBRATION_V1"
SCHEMA_VERSION = "PIXEL_MM_CARRIAGE_CALIBRATION_RESULTS_V1"

DEFAULT_REFERENCE_POSE = {
    0: 700,
    1: 2350,
    2: 1400,
    3: 1650,
    4: 1250,
}

CAMERA_PROPERTY_IDS = {
    "frame_width": cv2.CAP_PROP_FRAME_WIDTH,
    "frame_height": cv2.CAP_PROP_FRAME_HEIGHT,
    "fps": cv2.CAP_PROP_FPS,
    "fourcc": cv2.CAP_PROP_FOURCC,
    "brightness": cv2.CAP_PROP_BRIGHTNESS,
    "contrast": cv2.CAP_PROP_CONTRAST,
    "saturation": cv2.CAP_PROP_SATURATION,
    "hue": cv2.CAP_PROP_HUE,
    "gain": cv2.CAP_PROP_GAIN,
    "exposure": cv2.CAP_PROP_EXPOSURE,
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "white_balance_blue_u": cv2.CAP_PROP_WHITE_BALANCE_BLUE_U,
    "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "focus": cv2.CAP_PROP_FOCUS,
    "autofocus": cv2.CAP_PROP_AUTOFOCUS,
    "zoom": cv2.CAP_PROP_ZOOM,
}

# Generic helpers

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def session_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return None if not math.isfinite(v) else v
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(payload), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def file_sha256(path: Path) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None


def parse_float_text(text: str) -> float:
    return float(text.strip().replace(",", "."))


def parse_int_list(text: str) -> List[int]:
    values: List[int] = []
    for token in text.split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    if not values:
        raise ValueError("At least one integer value is required.")
    return values


def parse_float_list(text: str) -> List[float]:
    values: List[float] = []
    for token in text.split(","):
        token = token.strip()
        if token:
            values.append(parse_float_text(token))
    if not values:
        raise ValueError("At least one numeric value is required.")
    return values


def parse_pose(text: str) -> Dict[int, int]:
    values = parse_int_list(text)
    if len(values) != 5:
        raise ValueError("Reference pose must contain exactly five pulse values.")
    return {index: int(value) for index, value in enumerate(values)}


def median_or_none(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.median(clean)) if clean else None


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.mean(clean)) if clean else None


def stdev_or_none(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.stdev(clean)) if len(clean) >= 2 else (0.0 if len(clean) == 1 else None)


def mad_or_none(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    med = statistics.median(clean)
    return float(statistics.median(abs(v - med) for v in clean))


def rmse(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return float(math.sqrt(sum(v * v for v in clean) / len(clean)))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_list = list(rows)
    if fieldnames is None:
        names: List[str] = []
        seen = set()
        for row in rows_list:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    names.append(str(key))
        fieldnames = names
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows_list:
            flat = {}
            for key in fieldnames:
                value = row.get(key)
                if isinstance(value, (dict, list, tuple)):
                    flat[key] = json.dumps(json_safe(value), ensure_ascii=False)
                else:
                    flat[key] = value
            writer.writerow(flat)


def prompt_text(message: str, default: Optional[str] = None, allow_empty: bool = True) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        response = input(f"{message}{suffix}: ").strip()
        if response:
            return response
        if default is not None:
            return default
        if allow_empty:
            return ""
        print("A value is required.")


def prompt_float(message: str, default: Optional[float] = None) -> float:
    while True:
        default_text = None if default is None else f"{default:g}"
        response = prompt_text(message, default=default_text, allow_empty=False)
        try:
            return parse_float_text(response)
        except Exception:
            print("Enter a numeric value, for example 10.25 or -10.25.")


def prompt_yes_no(message: str, default: bool = True) -> bool:
    suffix = "Y/n" if default else "y/N"
    while True:
        response = input(f"{message} [{suffix}]: ").strip().lower()
        if not response:
            return default
        if response in {"y", "yes", "e", "evet"}:
            return True
        if response in {"n", "no", "h", "hayir", "hayır"}:
            return False
        print("Enter y or n.")


class EventLogger:
    def __init__(self, path: Path, session_id: str):
        self.path = path
        self.session_id = session_id

    def log(self, event: str, **payload: Any) -> None:
        record = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "timestamp_utc": utc_now_iso(),
            "timestamp_local": local_now_iso(),
            "monotonic_s": time.monotonic(),
            "event": event,
            **payload,
        }
        append_jsonl(self.path, record)

# Camera and marker detection

def read_camera_properties(cap: cv2.VideoCapture) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for name, prop_id in CAMERA_PROPERTY_IDS.items():
        try:
            raw = float(cap.get(prop_id))
            values[name] = raw if math.isfinite(raw) else None
        except Exception as exc:
            values[name] = None
            values[f"{name}_error"] = repr(exc)
    fourcc_int = values.get("fourcc")
    if fourcc_int is not None:
        try:
            fourcc_value = int(round(float(fourcc_int)))
            values["fourcc_text"] = "".join(chr((fourcc_value >> (8 * i)) & 0xFF) for i in range(4))
        except Exception:
            values["fourcc_text"] = None
    return values


def open_camera(args: argparse.Namespace) -> Tuple[cv2.VideoCapture, Dict[str, Any]]:
    backend = cv2.CAP_V4L2 if args.use_v4l2 else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera_index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"Camera index {args.camera_index} could not be opened.")

    if args.use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.height))
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    for _ in range(max(1, int(args.camera_warmup_frames))):
        cap.read()
        time.sleep(0.02)

    props = read_camera_properties(cap)
    print(
        "[CAMERA] accepted mode: "
        f"{int(round(props.get('frame_width') or 0))}x{int(round(props.get('frame_height') or 0))} "
        f"@ {props.get('fps')} fps, FOURCC={props.get('fourcc_text')}"
    )
    return cap, props


def capture_frame(cap: cv2.VideoCapture, flush_frames: int) -> np.ndarray:
    frame: Optional[np.ndarray] = None
    for _ in range(max(0, int(flush_frames))):
        ok, candidate = cap.read()
        if ok and candidate is not None:
            frame = candidate
    for _ in range(3):
        ok, candidate = cap.read()
        if ok and candidate is not None:
            frame = candidate
            break
        time.sleep(0.05)
    if frame is None:
        raise RuntimeError("camera_read_failed")
    return frame


def detect_magenta_marker(frame: np.ndarray, args: argparse.Namespace) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    h, w = frame.shape[:2]
    x0 = max(0, min(w - 1, int(round(w * float(args.marker_roi_x_min)))))
    x1 = max(x0 + 1, min(w, int(round(w * float(args.marker_roi_x_max)))))
    y0 = max(0, min(h - 1, int(round(h * float(args.marker_roi_y_min)))))
    y1 = max(y0 + 1, min(h, int(round(h * float(args.marker_roi_y_max)))))

    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array(
        [int(args.marker_h_min), int(args.marker_s_min), int(args.marker_v_min)],
        dtype=np.uint8,
    )
    upper = np.array([int(args.marker_h_max), 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[Tuple[float, np.ndarray]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area >= float(args.marker_min_area_px):
            candidates.append((area, contour))

    debug = frame.copy()
    cv2.rectangle(debug, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1)
    mask_full = np.zeros((h, w), dtype=np.uint8)
    mask_full[y0:y1, x0:x1] = mask

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mean_v = float(np.mean(hsv_full[:, :, 2]))
    overexposed_fraction = float(np.mean(hsv_full[:, :, 2] >= 250))

    result: Dict[str, Any] = {
        "valid": False,
        "reason": "marker_not_found",
        "frame_width_px": int(w),
        "frame_height_px": int(h),
        "center_x_px": None,
        "center_y_px": None,
        "bbox_x_px": None,
        "bbox_y_px": None,
        "bbox_w_px": None,
        "bbox_h_px": None,
        "rotated_width_px": None,
        "rotated_height_px": None,
        "rotated_angle_deg": None,
        "area_px": None,
        "perimeter_px": None,
        "circularity": None,
        "solidity": None,
        "aspect_ratio": None,
        "border_contact": None,
        "candidate_count": int(len(candidates)),
        "blur_variance": blur_variance,
        "mean_value": mean_v,
        "overexposed_fraction": overexposed_fraction,
        "roi": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
    }

    if candidates:
        area, contour = max(candidates, key=lambda item: item[0])
        bx, by, bw, bh = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        perimeter = float(cv2.arcLength(contour, True))
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 1e-9 else None
        circularity = float(4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 1e-9 else None
        aspect = float(bw / bh) if bh > 0 else None
        border = bool(
            bx <= 1
            or by <= 1
            or bx + bw >= mask.shape[1] - 1
            or by + bh >= mask.shape[0] - 1
        )
        rect = cv2.minAreaRect(contour)
        (rcx, rcy), (rw, rh), angle = rect
        if moments["m00"] > 1e-9:
            cx = float(moments["m10"] / moments["m00"] + x0)
            cy = float(moments["m01"] / moments["m00"] + y0)
            valid = bool(
                not border
                and aspect is not None
                and float(args.marker_aspect_min) <= aspect <= float(args.marker_aspect_max)
                and solidity is not None
                and solidity >= float(args.marker_min_solidity)
            )
            result.update(
                {
                    "valid": valid,
                    "reason": "MARKER_SELECTED" if valid else "marker_geometry_invalid",
                    "center_x_px": cx,
                    "center_y_px": cy,
                    "bbox_x_px": int(bx + x0),
                    "bbox_y_px": int(by + y0),
                    "bbox_w_px": int(bw),
                    "bbox_h_px": int(bh),
                    "rotated_width_px": float(rw),
                    "rotated_height_px": float(rh),
                    "rotated_angle_deg": float(angle),
                    "area_px": area,
                    "perimeter_px": perimeter,
                    "circularity": circularity,
                    "solidity": solidity,
                    "aspect_ratio": aspect,
                    "border_contact": border,
                }
            )

            cv2.rectangle(
                debug,
                (bx + x0, by + y0),
                (bx + x0 + bw, by + y0 + bh),
                (0, 0, 0),
                2,
            )
            cv2.drawMarker(
                debug,
                (int(round(cx)), int(round(cy))),
                (0, 0, 0),
                cv2.MARKER_CROSS,
                24,
                2,
            )
            text = f"{result['reason']} x={cx:.2f} y={cy:.2f} w={bw} h={bh}"
            cv2.putText(
                debug,
                text,
                (max(5, bx + x0), max(20, by + y0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2,
            )

    return result, debug, mask_full


def save_marker_capture(
    cap: cv2.VideoCapture,
    out_dir: Path,
    label: str,
    args: argparse.Namespace,
    flush_frames: int,
    event_logger: EventLogger,
    context: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    started_utc = utc_now_iso()
    started_monotonic = time.monotonic()
    try:
        frame = capture_frame(cap, flush_frames)
        metrics, debug, mask = detect_magenta_marker(frame, args)
        raw_path = out_dir / f"{label}_raw.jpg"
        debug_path = out_dir / f"{label}_debug.jpg"
        mask_path = out_dir / f"{label}_mask.png"
        cv2.imwrite(str(raw_path), frame)
        cv2.imwrite(str(debug_path), debug)
        cv2.imwrite(str(mask_path), mask)
        ended_monotonic = time.monotonic()
        metrics.update(
            {
                "label": label,
                "timestamp_utc": started_utc,
                "capture_duration_s": ended_monotonic - started_monotonic,
                "camera_properties": read_camera_properties(cap),
                "context": json_safe(context),
                "paths": {
                    "raw_image": str(raw_path),
                    "debug_image": str(debug_path),
                    "mask_image": str(mask_path),
                },
                "hashes": {
                    "raw_sha256": file_sha256(raw_path),
                    "debug_sha256": file_sha256(debug_path),
                    "mask_sha256": file_sha256(mask_path),
                },
            }
        )
        metrics_path = out_dir / f"{label}_metrics.json"
        atomic_write_json(metrics_path, metrics)
        metrics["paths"]["metrics_json"] = str(metrics_path)
        event_logger.log(
            "marker_frame_captured",
            label=label,
            valid=metrics.get("valid"),
            reason=metrics.get("reason"),
            center_x_px=metrics.get("center_x_px"),
            center_y_px=metrics.get("center_y_px"),
            context=context,
            paths=metrics.get("paths"),
        )
        return metrics
    except Exception as exc:
        failure = {
            "valid": False,
            "reason": "capture_exception",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "label": label,
            "timestamp_utc": started_utc,
            "context": json_safe(context),
            "paths": {},
        }
        atomic_write_json(out_dir / f"{label}_metrics.json", failure)
        event_logger.log("marker_frame_capture_failed", label=label, error=repr(exc), context=context)
        return failure


def capture_marker_group(
    cap: cv2.VideoCapture,
    out_dir: Path,
    label_prefix: str,
    frame_count: int,
    args: argparse.Namespace,
    event_logger: EventLogger,
    context: Dict[str, Any],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for index in range(1, int(frame_count) + 1):
        flush = int(args.post_move_flush_frames) if index == 1 else int(args.inter_frame_flush_frames)
        row = save_marker_capture(
            cap,
            out_dir,
            f"{label_prefix}_{index:02d}",
            args,
            flush,
            event_logger,
            {**context, "frame_index": index},
        )
        rows.append(row)
        if index < frame_count:
            time.sleep(float(args.inter_frame_delay_s))

    valid = [row for row in rows if bool(row.get("valid"))]
    xs = [float(row["center_x_px"]) for row in valid if row.get("center_x_px") is not None]
    ys = [float(row["center_y_px"]) for row in valid if row.get("center_y_px") is not None]
    ws = [float(row["bbox_w_px"]) for row in valid if row.get("bbox_w_px") is not None]
    hs = [float(row["bbox_h_px"]) for row in valid if row.get("bbox_h_px") is not None]
    areas = [float(row["area_px"]) for row in valid if row.get("area_px") is not None]
    result = {
        "frame_count": int(frame_count),
        "valid_count": len(valid),
        "valid_fraction": len(valid) / int(frame_count) if frame_count else None,
        "median_center_x_px": median_or_none(xs),
        "median_center_y_px": median_or_none(ys),
        "center_x_std_px": stdev_or_none(xs),
        "center_y_std_px": stdev_or_none(ys),
        "median_bbox_w_px": median_or_none(ws),
        "median_bbox_h_px": median_or_none(hs),
        "bbox_w_std_px": stdev_or_none(ws),
        "bbox_h_std_px": stdev_or_none(hs),
        "median_area_px": median_or_none(areas),
        "frames": rows,
    }
    if result["median_bbox_w_px"] not in (None, 0):
        result["marker_width_mm_per_px"] = float(args.marker_width_mm) / float(result["median_bbox_w_px"])
    else:
        result["marker_width_mm_per_px"] = None
    if result["median_bbox_h_px"] not in (None, 0):
        result["marker_height_mm_per_px"] = float(args.marker_height_mm) / float(result["median_bbox_h_px"])
    else:
        result["marker_height_mm_per_px"] = None
    return result


def marker_group_passes(group: Dict[str, Any], args: argparse.Namespace) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if int(group.get("valid_count", 0)) < int(args.marker_required_valid_frames):
        reasons.append("insufficient_valid_marker_frames")
    x_std = group.get("center_x_std_px")
    y_std = group.get("center_y_std_px")
    if x_std is None or float(x_std) > float(args.marker_baseline_std_max_px):
        reasons.append("marker_center_x_unstable")
    if y_std is None or float(y_std) > float(args.marker_baseline_std_max_px):
        reasons.append("marker_center_y_unstable")
    if group.get("median_bbox_w_px") is None or group.get("median_bbox_h_px") is None:
        reasons.append("marker_size_unavailable")
    return len(reasons) == 0, reasons

# Optional ToF

class OptionalToF:
    def __init__(self, enabled: bool, event_logger: EventLogger):
        self.enabled_requested = bool(enabled)
        self.sensor = None
        self.open_error: Optional[str] = None
        self.event_logger = event_logger
        if not enabled:
            return
        try:
            from tof_sensor import ToFSensor

            self.sensor = ToFSensor(
                distance_mode="short",
                timing_budget_ms=50,
                intermeas_ms=60,
                samples=7,
                sample_delay_s=0.03,
            )
            event_logger.log("tof_opened", backend=getattr(self.sensor, "backend_name", None))
        except Exception as exc:
            self.open_error = repr(exc)
            self.sensor = None
            event_logger.log("tof_open_failed", error=self.open_error)
            print(f"[TOF][WARN] Optional ToF unavailable: {exc}")

    def read_group(self, samples: int = 7) -> Dict[str, Any]:
        if self.sensor is None:
            return {
                "attempted": self.enabled_requested,
                "available": False,
                "open_error": self.open_error,
                "samples_mm": [],
                "median_mm": None,
            }
        rows: List[Dict[str, Any]] = []
        values: List[float] = []
        for index in range(1, int(samples) + 1):
            try:
                value, meta = self.sensor.read_mm_synced_with_meta()
                values.append(float(value))
                rows.append({"index": index, "success": True, "value_mm": value, "meta": meta})
            except Exception as exc:
                rows.append({"index": index, "success": False, "error": repr(exc)})
            time.sleep(0.02)
        result = {
            "attempted": True,
            "available": True,
            "samples_requested": int(samples),
            "valid_count": len(values),
            "samples_mm": values,
            "median_mm": median_or_none(values),
            "mean_mm": mean_or_none(values),
            "std_mm": stdev_or_none(values),
            "rows": rows,
            "backend_module": getattr(self.sensor, "backend_module", None),
            "backend_name": getattr(self.sensor, "backend_name", None),
        }
        self.event_logger.log("tof_group_read", result=result)
        return result

    def close(self) -> None:
        if self.sensor is not None:
            try:
                self.sensor.close()
            except Exception as exc:
                self.event_logger.log("tof_close_failed", error=repr(exc))

# Stepper movement recording

@dataclass
class MoveRecord:
    move_index: int
    stage: str
    run_index: Optional[int]
    direction_label: Optional[str]
    target_commanded_mm: float
    start_software_mm: float
    requested_delta_mm: float
    requested_pulses: int
    applied_delta_mm: float
    end_software_mm: float
    pps: float
    start_time_utc: str
    end_time_utc: str
    duration_s: float
    success: bool
    error: Optional[str]


class RecordingStepper:
    def __init__(self, stepper: Stepper, event_logger: EventLogger, movement_rows: List[Dict[str, Any]]):
        self.stepper = stepper
        self.event_logger = event_logger
        self.movement_rows = movement_rows
        self.move_index = 0

    def get_pos_mm(self) -> float:
        return self.stepper.get_pos_mm()

    def set_pos_mm(self, value: float) -> None:
        self.stepper.set_pos_mm(value)
        self.event_logger.log("stepper_position_set", value_mm=value)

    def move_to(
        self,
        target_mm: float,
        pps: float,
        stage: str,
        run_index: Optional[int] = None,
        direction_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.move_index += 1
        start = float(self.stepper.get_pos_mm())
        requested_delta = float(target_mm - start)
        requested_pulses = int(round(abs(requested_delta) * float(self.stepper.steps_per_mm)))
        start_time = utc_now_iso()
        t0 = time.monotonic()
        success = True
        error = None
        try:
            self.stepper.move_mm(requested_delta, pps=float(pps))
        except Exception as exc:
            success = False
            error = repr(exc)
        end = float(self.stepper.get_pos_mm())
        applied_delta = end - start
        row = MoveRecord(
            move_index=self.move_index,
            stage=stage,
            run_index=run_index,
            direction_label=direction_label,
            target_commanded_mm=float(target_mm),
            start_software_mm=start,
            requested_delta_mm=requested_delta,
            requested_pulses=requested_pulses,
            applied_delta_mm=applied_delta,
            end_software_mm=end,
            pps=float(pps),
            start_time_utc=start_time,
            end_time_utc=utc_now_iso(),
            duration_s=time.monotonic() - t0,
            success=success,
            error=error,
        )
        payload = asdict(row)
        self.movement_rows.append(payload)
        self.event_logger.log("stepper_move", move=payload)
        if not success:
            raise RuntimeError(f"Stepper movement failed: {error}")
        return payload

# Regression and statistics

def linear_regression(x_values: Sequence[float], y_values: Sequence[float]) -> Dict[str, Any]:
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 2 or np.ptp(x) <= 1e-12:
        return {"success": False, "reason": "insufficient_or_constant_x", "n": int(len(x))}
    design = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = slope * x + intercept
    residuals = y - predicted
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
    rmse_value = float(math.sqrt(ss_res / len(x)))
    mm_per_px = float(1.0 / abs(slope)) if abs(float(slope)) > 1e-12 else None
    px_per_mm = float(abs(slope))

    slope_se = None
    slope_ci95 = None
    if len(x) > 2:
        sxx = float(np.sum((x - np.mean(x)) ** 2))
        if sxx > 1e-12:
            sigma2 = ss_res / (len(x) - 2)
            slope_se = float(math.sqrt(sigma2 / sxx))
            slope_ci95 = [float(slope - 1.96 * slope_se), float(slope + 1.96 * slope_se)]

    return {
        "success": True,
        "n": int(len(x)),
        "slope_signed_px_per_mm": float(slope),
        "px_per_mm": px_per_mm,
        "intercept_px": float(intercept),
        "mm_per_px": mm_per_px,
        "r_squared": r_squared,
        "rmse_px": rmse_value,
        "mae_px": float(np.mean(np.abs(residuals))),
        "max_abs_residual_px": float(np.max(np.abs(residuals))),
        "slope_standard_error": slope_se,
        "slope_ci95_signed_px_per_mm": slope_ci95,
        "x_min_mm": float(np.min(x)),
        "x_max_mm": float(np.max(x)),
        "predicted_px": predicted.tolist(),
        "residuals_px": residuals.tolist(),
    }


def bootstrap_mm_per_px(
    x_values: Sequence[float],
    y_values: Sequence[float],
    iterations: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 4:
        return {"success": False, "reason": "insufficient_samples"}
    rng = np.random.default_rng(seed)
    values: List[float] = []
    n = len(x)
    for _ in range(int(iterations)):
        indices = rng.integers(0, n, size=n)
        xb = x[indices]
        yb = y[indices]
        if np.ptp(xb) <= 1e-9:
            continue
        fit = linear_regression(xb, yb)
        if fit.get("success") and fit.get("mm_per_px") is not None:
            values.append(float(fit["mm_per_px"]))
    if not values:
        return {"success": False, "reason": "bootstrap_failed"}
    arr = np.asarray(values, dtype=float)
    return {
        "success": True,
        "iterations_requested": int(iterations),
        "iterations_valid": int(len(arr)),
        "median_mm_per_px": float(np.median(arr)),
        "mean_mm_per_px": float(np.mean(arr)),
        "ci95_mm_per_px": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "std_mm_per_px": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def manual_carriage_analysis(rows: Sequence[Dict[str, Any]], steps_per_mm: float) -> Dict[str, Any]:
    accepted = [row for row in rows if row.get("accepted") and row.get("measured_position_mm") is not None]
    commanded = [float(row["commanded_position_mm"]) for row in accepted]
    measured = [float(row["measured_position_mm"]) for row in accepted]
    errors = [m - c for m, c in zip(measured, commanded)]

    incremental_rows: List[Dict[str, Any]] = []
    previous: Optional[Dict[str, Any]] = None
    for row in accepted:
        if previous is not None:
            command_delta = float(row["commanded_position_mm"]) - float(previous["commanded_position_mm"])
            measured_delta = float(row["measured_position_mm"]) - float(previous["measured_position_mm"])
            signed_pulses = int(round(command_delta * float(steps_per_mm)))
            observed_ppmm = abs(signed_pulses / measured_delta) if abs(measured_delta) > 1e-9 else None
            incremental_rows.append(
                {
                    "from_step": previous.get("verification_step"),
                    "to_step": row.get("verification_step"),
                    "commanded_delta_mm": command_delta,
                    "measured_delta_mm": measured_delta,
                    "signed_pulses": signed_pulses,
                    "observed_pulses_per_mm": observed_ppmm,
                    "direction": "positive" if command_delta > 0 else "negative" if command_delta < 0 else "zero",
                }
            )
        previous = row

    fit = linear_regression(commanded, measured) if len(accepted) >= 2 else {"success": False}
    return {
        "accepted_count": len(accepted),
        "bias_mm": mean_or_none(errors),
        "mae_mm": mean_or_none([abs(value) for value in errors]),
        "rmse_mm": rmse(errors),
        "std_error_mm": stdev_or_none(errors),
        "max_abs_error_mm": max((abs(value) for value in errors), default=None),
        "zero_return_errors_mm": [
            float(row["measured_position_mm"])
            for row in accepted
            if abs(float(row["commanded_position_mm"])) < 1e-9
        ],
        "measured_vs_commanded_regression": fit,
        "incremental_rows": incremental_rows,
        "observed_pulses_per_mm_median": median_or_none(
            [
                float(row["observed_pulses_per_mm"])
                for row in incremental_rows
                if row.get("observed_pulses_per_mm") is not None
            ]
        ),
        "observed_pulses_per_mm_by_direction": {
            direction: median_or_none(
                [
                    float(row["observed_pulses_per_mm"])
                    for row in incremental_rows
                    if row.get("direction") == direction and row.get("observed_pulses_per_mm") is not None
                ]
            )
            for direction in ("positive", "negative")
        },
    }


def estimated_actual_position(commanded_mm: float, manual_analysis: Dict[str, Any]) -> float:
    fit = manual_analysis.get("measured_vs_commanded_regression", {})
    if fit.get("success"):
        slope = float(fit["slope_signed_px_per_mm"])
        intercept = float(fit["intercept_px"])
        # Here y was measured mm and x was commanded mm. Field names are generic.
        return slope * float(commanded_mm) + intercept
    return float(commanded_mm)


def analyse_automatic_measurements(
    position_rows: Sequence[Dict[str, Any]],
    manual_analysis: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    valid = [
        row
        for row in position_rows
        if row.get("measurement_valid")
        and row.get("median_center_x_px") is not None
        and row.get("commanded_position_mm") is not None
    ]
    for row in valid:
        row["estimated_actual_position_mm"] = estimated_actual_position(
            float(row["commanded_position_mm"]), manual_analysis
        )

    commanded = [float(row["commanded_position_mm"]) for row in valid]
    estimated = [float(row["estimated_actual_position_mm"]) for row in valid]
    centers = [float(row["median_center_x_px"]) for row in valid]

    pooled_commanded = linear_regression(commanded, centers)
    pooled_estimated = linear_regression(estimated, centers)
    pooled_estimated["bootstrap"] = bootstrap_mm_per_px(
        estimated,
        centers,
        iterations=int(args.bootstrap_iterations),
        seed=int(args.random_seed),
    )

    by_direction: Dict[str, Any] = {}
    for direction in ("negative_to_positive", "positive_to_negative"):
        subset = [row for row in valid if row.get("direction_label") == direction]
        by_direction[direction] = {
            "commanded_regression": linear_regression(
                [float(row["commanded_position_mm"]) for row in subset],
                [float(row["median_center_x_px"]) for row in subset],
            ),
            "estimated_actual_regression": linear_regression(
                [float(row["estimated_actual_position_mm"]) for row in subset],
                [float(row["median_center_x_px"]) for row in subset],
            ),
            "n": len(subset),
        }

    # Directional hysteresis at the same coordinate.
    hysteresis_rows: List[Dict[str, Any]] = []
    unique_positions = sorted(set(float(row["commanded_position_mm"]) for row in valid))
    for position in unique_positions:
        negative_to_positive = [
            float(row["median_center_x_px"])
            for row in valid
            if float(row["commanded_position_mm"]) == position
            and row.get("direction_label") == "negative_to_positive"
        ]
        positive_to_negative = [
            float(row["median_center_x_px"])
            for row in valid
            if float(row["commanded_position_mm"]) == position
            and row.get("direction_label") == "positive_to_negative"
        ]
        a = mean_or_none(negative_to_positive)
        b = mean_or_none(positive_to_negative)
        difference = (b - a) if a is not None and b is not None else None
        hysteresis_rows.append(
            {
                "commanded_position_mm": position,
                "negative_to_positive_mean_x_px": a,
                "positive_to_negative_mean_x_px": b,
                "positive_to_negative_minus_negative_to_positive_px": difference,
                "absolute_hysteresis_px": abs(difference) if difference is not None else None,
                "n_negative_to_positive": len(negative_to_positive),
                "n_positive_to_negative": len(positive_to_negative),
            }
        )

    hysteresis_values = [
        float(row["absolute_hysteresis_px"])
        for row in hysteresis_rows
        if row.get("absolute_hysteresis_px") is not None
    ]

    width_scales = [
        float(row["marker_width_mm_per_px"])
        for row in valid
        if row.get("marker_width_mm_per_px") is not None
    ]
    height_scales = [
        float(row["marker_height_mm_per_px"])
        for row in valid
        if row.get("marker_height_mm_per_px") is not None
    ]

    regression_scale = pooled_estimated.get("mm_per_px")
    marker_width_scale = median_or_none(width_scales)
    scale_difference_percent = None
    if regression_scale is not None and marker_width_scale not in (None, 0):
        scale_difference_percent = 100.0 * (
            float(marker_width_scale) - float(regression_scale)
        ) / float(regression_scale)

    return {
        "valid_position_measurement_count": len(valid),
        "pooled_commanded_position_regression": pooled_commanded,
        "pooled_estimated_actual_position_regression": pooled_estimated,
        "direction_regressions": by_direction,
        "direction_hysteresis_by_position": hysteresis_rows,
        "mean_absolute_direction_hysteresis_px": mean_or_none(hysteresis_values),
        "median_absolute_direction_hysteresis_px": median_or_none(hysteresis_values),
        "max_absolute_direction_hysteresis_px": max(hysteresis_values, default=None),
        "marker_width_scale_median_mm_per_px": marker_width_scale,
        "marker_width_scale_std_mm_per_px": stdev_or_none(width_scales),
        "marker_height_scale_median_mm_per_px": median_or_none(height_scales),
        "marker_height_scale_std_mm_per_px": stdev_or_none(height_scales),
        "marker_vs_regression_scale_difference_percent": scale_difference_percent,
        "position_rows": list(position_rows),
    }


def create_plots(
    out_dir: Path,
    position_rows: Sequence[Dict[str, Any]],
    analysis: Dict[str, Any],
) -> Dict[str, Optional[str]]:
    paths: Dict[str, Optional[str]] = {
        "regression_plot": None,
        "residual_plot": None,
        "hysteresis_plot": None,
        "marker_scale_plot": None,
    }
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return paths

    valid = [
        row
        for row in position_rows
        if row.get("measurement_valid")
        and row.get("estimated_actual_position_mm") is not None
        and row.get("median_center_x_px") is not None
    ]
    if not valid:
        return paths

    x = np.asarray([float(row["estimated_actual_position_mm"]) for row in valid])
    y = np.asarray([float(row["median_center_x_px"]) for row in valid])
    fit = analysis.get("pooled_estimated_actual_position_regression", {})

    plt.figure(figsize=(8, 5))
    for direction, marker in (("negative_to_positive", "o"), ("positive_to_negative", "x")):
        subset = [row for row in valid if row.get("direction_label") == direction]
        if subset:
            plt.scatter(
                [float(row["estimated_actual_position_mm"]) for row in subset],
                [float(row["median_center_x_px"]) for row in subset],
                marker=marker,
                label=direction,
                alpha=0.75,
            )
    if fit.get("success"):
        x_line = np.linspace(float(np.min(x)), float(np.max(x)), 200)
        y_line = float(fit["slope_signed_px_per_mm"]) * x_line + float(fit["intercept_px"])
        plt.plot(x_line, y_line, label="pooled linear fit")
    plt.xlabel("Estimated actual carriage position (mm)")
    plt.ylabel("Marker centre x (px)")
    plt.title("Pixel-to-millimetre calibration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = out_dir / "pixel_vs_mm_regression.png"
    plt.savefig(path, dpi=180)
    plt.close()
    paths["regression_plot"] = str(path)

    if fit.get("success"):
        predicted = float(fit["slope_signed_px_per_mm"]) * x + float(fit["intercept_px"])
        residual = y - predicted
        plt.figure(figsize=(8, 5))
        plt.scatter(x, residual, alpha=0.75)
        plt.axhline(0.0, linewidth=1)
        plt.xlabel("Estimated actual carriage position (mm)")
        plt.ylabel("Regression residual (px)")
        plt.title("Calibration residuals")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        path = out_dir / "regression_residuals.png"
        plt.savefig(path, dpi=180)
        plt.close()
        paths["residual_plot"] = str(path)

    hysteresis = analysis.get("direction_hysteresis_by_position", [])
    hysteresis_valid = [row for row in hysteresis if row.get("absolute_hysteresis_px") is not None]
    if hysteresis_valid:
        plt.figure(figsize=(8, 5))
        plt.plot(
            [float(row["commanded_position_mm"]) for row in hysteresis_valid],
            [float(row["absolute_hysteresis_px"]) for row in hysteresis_valid],
            marker="o",
        )
        plt.xlabel("Commanded carriage position (mm)")
        plt.ylabel("Direction hysteresis (px)")
        plt.title("Forward/reverse image-space hysteresis")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        path = out_dir / "direction_hysteresis.png"
        plt.savefig(path, dpi=180)
        plt.close()
        paths["hysteresis_plot"] = str(path)

    scale_rows = [
        row
        for row in valid
        if row.get("marker_width_mm_per_px") is not None
    ]
    if scale_rows:
        plt.figure(figsize=(8, 5))
        plt.scatter(
            [float(row["commanded_position_mm"]) for row in scale_rows],
            [float(row["marker_width_mm_per_px"]) for row in scale_rows],
            alpha=0.75,
        )
        plt.xlabel("Commanded carriage position (mm)")
        plt.ylabel("Marker-width scale (mm/px)")
        plt.title("Marker-size scale across image positions")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        path = out_dir / "marker_width_scale.png"
        plt.savefig(path, dpi=180)
        plt.close()
        paths["marker_scale_plot"] = str(path)

    return paths

# Interactive phases

def collect_operator_metadata(args: argparse.Namespace) -> Dict[str, Any]:
    print("\n========== OPERATOR AND MARKER INFORMATION ==========")
    operator = prompt_text("Operator name or initials", default=args.operator)
    marker_id = prompt_text("Marker identifier", default=args.marker_id)
    marker_width = prompt_float("Measured horizontal marker width (mm)", default=args.marker_width_mm)
    marker_height = prompt_float("Measured vertical marker height (mm)", default=args.marker_height_mm)
    instrument = prompt_text("Carriage measurement instrument", default=args.measurement_instrument)
    uncertainty = prompt_float(
        "Estimated carriage measurement uncertainty, +/- mm",
        default=args.measurement_uncertainty_mm,
    )
    notes = prompt_text("Setup notes (optional)", default="", allow_empty=True)
    return {
        "operator": operator,
        "marker_id": marker_id,
        "marker_width_mm": marker_width,
        "marker_height_mm": marker_height,
        "measurement_instrument": instrument,
        "measurement_uncertainty_mm": uncertainty,
        "setup_notes": notes,
    }


def initial_marker_setup(
    cap: cv2.VideoCapture,
    args: argparse.Namespace,
    session_dir: Path,
    event_logger: EventLogger,
    stage_label: str,
) -> Dict[str, Any]:
    attempt = 0
    while True:
        attempt += 1
        print(
            "\nPrepare the rigid 58 mm magenta marker at the plant plane. "
            "Keep it flat, stationary, and approximately perpendicular to the camera."
        )
        input("Verify collision clearance and marker visibility, then press ENTER: ")
        group = capture_marker_group(
            cap,
            session_dir / stage_label / f"attempt_{attempt:02d}",
            "marker_check",
            int(args.marker_baseline_frames),
            args,
            event_logger,
            {"stage": stage_label, "attempt": attempt},
        )
        passed, reasons = marker_group_passes(group, args)
        group["passed"] = passed
        group["failure_reasons"] = reasons
        print(
            f"[MARKER] valid={group['valid_count']}/{group['frame_count']} "
            f"centre_std=({group.get('center_x_std_px')}, {group.get('center_y_std_px')}) "
            f"bbox=({group.get('median_bbox_w_px')} x {group.get('median_bbox_h_px')}) px"
        )
        event_logger.log("marker_setup_check", stage=stage_label, attempt=attempt, result=group)
        if passed:
            return group
        print(f"[MARKER][FAIL] {', '.join(reasons)}")
        action = prompt_text("Action: retry / abort", default="retry").strip().lower()
        if action in {"abort", "a", "q", "quit"}:
            raise RuntimeError("Operator aborted after marker setup failure.")


def operator_measurement_prompt(
    verification_step: int,
    target_mm: float,
    software_mm: float,
    default_uncertainty_mm: float,
    event_logger: EventLogger,
) -> Dict[str, Any]:
    attempt = 0
    while True:
        attempt += 1
        print("\n--------------------------------------------------")
        print(f"Verification step:          {verification_step}")
        print(f"Commanded signed position:  {target_mm:+.3f} mm")
        print(f"Software position:          {software_mm:+.3f} mm")
        print("Measure the carriage position relative to the original zero reference.")
        measured = prompt_float("Measured signed position (mm)")
        uncertainty = prompt_float(
            "Measurement uncertainty, +/- mm",
            default=default_uncertainty_mm,
        )
        error = measured - target_mm
        print(f"Measured-commanded error:   {error:+.3f} mm")
        action = prompt_text(
            "Confirm [y], re-enter [r], add note then confirm [n], or abort [q]",
            default="y",
        ).strip().lower()
        note = ""
        if action in {"n", "note"}:
            note = prompt_text("Measurement note", default="")
            action = "y"
        record = {
            "verification_step": int(verification_step),
            "entry_attempt": int(attempt),
            "commanded_position_mm": float(target_mm),
            "software_position_mm": float(software_mm),
            "measured_position_mm": float(measured),
            "measurement_uncertainty_mm": float(uncertainty),
            "measurement_error_mm": float(error),
            "operator_action": action,
            "note": note,
            "timestamp_utc": utc_now_iso(),
        }
        event_logger.log("operator_carriage_measurement_entry", record=record)
        if action in {"y", "yes", "e", "evet"}:
            record["accepted"] = True
            return record
        if action in {"q", "quit", "abort", "a"}:
            raise RuntimeError("Operator aborted during carriage verification.")
        print("Measurement was not accepted. Re-enter the value.")


def run_manual_carriage_verification(
    recording_stepper: RecordingStepper,
    cap: cv2.VideoCapture,
    tof: OptionalToF,
    args: argparse.Namespace,
    session_dir: Path,
    event_logger: EventLogger,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n========== PHASE 1: OPERATOR-CONFIRMED CARRIAGE VERIFICATION ==========")
    print(
        "The carriage will visit signed coordinates. At each coordinate, measure the actual "
        "position relative to the original zero and confirm the value."
    )
    positions = parse_float_list(args.verification_positions_mm)
    if any(abs(position) > float(args.absolute_position_limit_mm) for position in positions):
        raise ValueError("A verification position exceeds the configured absolute safety limit.")

    rows: List[Dict[str, Any]] = []
    previous_measured: Optional[float] = None
    previous_commanded: Optional[float] = None
    for step_index, target in enumerate(positions, start=1):
        move = recording_stepper.move_to(
            target,
            pps=float(args.verification_pps),
            stage="manual_verification",
        )
        time.sleep(float(args.move_settle_s))
        group = capture_marker_group(
            cap,
            session_dir / "01_manual_carriage_verification" / f"step_{step_index:02d}_{target:+.0f}mm",
            "verification_marker",
            int(args.verification_marker_frames),
            args,
            event_logger,
            {"stage": "manual_verification", "step": step_index, "target_mm": target},
        )
        tof_group = tof.read_group(int(args.tof_samples))
        operator_record = operator_measurement_prompt(
            step_index,
            target,
            recording_stepper.get_pos_mm(),
            float(args.measurement_uncertainty_mm),
            event_logger,
        )
        if previous_measured is not None and previous_commanded is not None:
            operator_record["measured_increment_mm"] = (
                float(operator_record["measured_position_mm"]) - previous_measured
            )
            operator_record["commanded_increment_mm"] = float(target - previous_commanded)
        else:
            operator_record["measured_increment_mm"] = None
            operator_record["commanded_increment_mm"] = None
        operator_record.update(
            {
                "move": move,
                "marker_group": group,
                "tof_group": tof_group,
                "marker_valid_count": group.get("valid_count"),
                "marker_median_center_x_px": group.get("median_center_x_px"),
                "marker_median_center_y_px": group.get("median_center_y_px"),
                "marker_median_bbox_w_px": group.get("median_bbox_w_px"),
                "marker_median_bbox_h_px": group.get("median_bbox_h_px"),
                "tof_median_mm": tof_group.get("median_mm"),
            }
        )
        rows.append(operator_record)
        previous_measured = float(operator_record["measured_position_mm"])
        previous_commanded = float(target)
        write_csv(session_dir / "operator_carriage_verification.csv", rows)
        atomic_write_json(
            session_dir / "checkpoint.json",
            {
                "stage": "manual_carriage_verification",
                "completed_steps": len(rows),
                "last_commanded_position_mm": target,
                "last_software_position_mm": recording_stepper.get_pos_mm(),
                "rows": rows,
            },
        )

    analysis = manual_carriage_analysis(rows, float(args.steps_per_mm))
    write_csv(
        session_dir / "operator_incremental_movement_analysis.csv",
        analysis.get("incremental_rows", []),
    )
    atomic_write_json(session_dir / "manual_carriage_analysis.json", analysis)

    print("\n========== MANUAL CARRIAGE VERIFICATION SUMMARY ==========")
    print(f"Bias:              {analysis.get('bias_mm')} mm")
    print(f"MAE:               {analysis.get('mae_mm')} mm")
    print(f"RMSE:              {analysis.get('rmse_mm')} mm")
    print(f"Maximum abs error: {analysis.get('max_abs_error_mm')} mm")
    print(f"Observed pulses/mm:{analysis.get('observed_pulses_per_mm_median')}")

    fit = analysis.get("measured_vs_commanded_regression", {})
    criteria = {
        "max_abs_error_ok": (
            analysis.get("max_abs_error_mm") is not None
            and float(analysis["max_abs_error_mm"]) <= float(args.verification_max_abs_error_mm)
        ),
        "rmse_ok": (
            analysis.get("rmse_mm") is not None
            and float(analysis["rmse_mm"]) <= float(args.verification_max_rmse_mm)
        ),
        "r_squared_ok": (
            fit.get("r_squared") is not None
            and float(fit["r_squared"]) >= float(args.verification_min_r_squared)
        ),
    }
    criteria["automatic_pass"] = all(criteria.values())
    analysis["acceptance_criteria"] = criteria
    atomic_write_json(session_dir / "manual_carriage_analysis.json", analysis)

    if criteria["automatic_pass"]:
        print("[CARRIAGE] Automatic acceptance criteria passed.")
    else:
        print(f"[CARRIAGE][WARN] Acceptance criteria not fully met: {criteria}")
        phrase = prompt_text(
            "Type RETRY to restart later, OVERRIDE to continue, or ABORT",
            default="ABORT",
        ).strip().upper()
        if phrase == "RETRY":
            raise RuntimeError("Manual carriage verification requires repetition.")
        if phrase != "OVERRIDE":
            raise RuntimeError("Operator did not approve carriage verification.")
        analysis["operator_override"] = True
        event_logger.log("manual_carriage_verification_overridden", criteria=criteria)
    return rows, analysis


def compare_marker_groups(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    dx = None
    dy = None
    width_change_percent = None
    height_change_percent = None
    if baseline.get("median_center_x_px") is not None and current.get("median_center_x_px") is not None:
        dx = float(current["median_center_x_px"]) - float(baseline["median_center_x_px"])
    if baseline.get("median_center_y_px") is not None and current.get("median_center_y_px") is not None:
        dy = float(current["median_center_y_px"]) - float(baseline["median_center_y_px"])
    if baseline.get("median_bbox_w_px") not in (None, 0) and current.get("median_bbox_w_px") is not None:
        width_change_percent = 100.0 * (
            float(current["median_bbox_w_px"]) - float(baseline["median_bbox_w_px"])
        ) / float(baseline["median_bbox_w_px"])
    if baseline.get("median_bbox_h_px") not in (None, 0) and current.get("median_bbox_h_px") is not None:
        height_change_percent = 100.0 * (
            float(current["median_bbox_h_px"]) - float(baseline["median_bbox_h_px"])
        ) / float(baseline["median_bbox_h_px"])
    passed, group_reasons = marker_group_passes(current, args)
    reasons = list(group_reasons)
    if dx is None or abs(dx) > float(args.recenter_max_center_error_px):
        reasons.append("recenter_x_error_too_large")
    if dy is None or abs(dy) > float(args.recenter_max_center_error_px):
        reasons.append("recenter_y_error_too_large")
    if width_change_percent is None or abs(width_change_percent) > float(args.recenter_max_size_change_percent):
        reasons.append("marker_width_change_too_large")
    if height_change_percent is None or abs(height_change_percent) > float(args.recenter_max_size_change_percent):
        reasons.append("marker_height_change_too_large")
    return {
        "passed": passed and not reasons,
        "failure_reasons": reasons,
        "center_delta_x_px": dx,
        "center_delta_y_px": dy,
        "width_change_percent": width_change_percent,
        "height_change_percent": height_change_percent,
    }


def run_recenter_check(
    recording_stepper: RecordingStepper,
    cap: cv2.VideoCapture,
    tof: OptionalToF,
    baseline_marker: Dict[str, Any],
    args: argparse.Namespace,
    session_dir: Path,
    event_logger: EventLogger,
) -> Dict[str, Any]:
    print("\n========== PHASE 2: RETURN TO CENTRE AND MARKER REVALIDATION ==========")
    recording_stepper.move_to(0.0, float(args.measurement_pps), "recenter_before_automatic")
    time.sleep(float(args.move_settle_s))

    measured_zero = prompt_float("Measure the signed carriage position after automatic return to zero (mm)")
    zero_confirmed = prompt_yes_no(
        f"Measured zero-return error is {measured_zero:+.3f} mm. Confirm this measurement?",
        default=True,
    )
    if not zero_confirmed:
        raise RuntimeError("Operator rejected zero-return measurement.")

    current_marker = capture_marker_group(
        cap,
        session_dir / "02_recenter_marker_check",
        "recenter_marker",
        int(args.marker_baseline_frames),
        args,
        event_logger,
        {"stage": "recenter_marker_check"},
    )
    tof_group = tof.read_group(int(args.tof_samples))
    comparison = compare_marker_groups(baseline_marker, current_marker, args)
    zero_ok = abs(float(measured_zero)) <= float(args.recenter_max_measured_zero_error_mm)
    comparison["measured_zero_position_mm"] = measured_zero
    comparison["measured_zero_ok"] = zero_ok
    comparison["tof_group"] = tof_group
    comparison["baseline_marker"] = baseline_marker
    comparison["current_marker"] = current_marker
    comparison["passed"] = bool(comparison["passed"] and zero_ok)
    if not zero_ok:
        comparison["failure_reasons"].append("measured_zero_return_error_too_large")

    atomic_write_json(session_dir / "recenter_marker_check.json", comparison)
    event_logger.log("recenter_marker_check", result=comparison)

    print(
        f"[RECENTER] marker delta x/y = "
        f"{comparison.get('center_delta_x_px')}, {comparison.get('center_delta_y_px')} px; "
        f"measured zero = {measured_zero:+.3f} mm"
    )
    if comparison["passed"]:
        print("[RECENTER] Marker and carriage revalidation passed.")
        return comparison

    print(f"[RECENTER][FAIL] {comparison['failure_reasons']}")
    phrase = prompt_text("Type RETRY, OVERRIDE, or ABORT", default="ABORT").strip().upper()
    if phrase == "OVERRIDE":
        comparison["operator_override"] = True
        event_logger.log("recenter_check_overridden", reasons=comparison["failure_reasons"])
        return comparison
    if phrase == "RETRY":
        return run_recenter_check(
            recording_stepper,
            cap,
            tof,
            baseline_marker,
            args,
            session_dir,
            event_logger,
        )
    raise RuntimeError("Recenter marker check was not approved.")


def summarise_position_group(
    group: Dict[str, Any],
    run_index: int,
    point_index: int,
    direction_label: str,
    target_mm: float,
    software_mm: float,
    tof_group: Dict[str, Any],
    move_record: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    valid = int(group.get("valid_count", 0)) >= int(args.measurement_required_valid_frames)
    return {
        "run_index": int(run_index),
        "point_index": int(point_index),
        "direction_label": direction_label,
        "commanded_position_mm": float(target_mm),
        "software_position_mm": float(software_mm),
        "measurement_valid": valid,
        "invalid_reason": None if valid else "insufficient_valid_marker_frames",
        "frame_count": group.get("frame_count"),
        "valid_frame_count": group.get("valid_count"),
        "valid_fraction": group.get("valid_fraction"),
        "median_center_x_px": group.get("median_center_x_px"),
        "median_center_y_px": group.get("median_center_y_px"),
        "center_x_std_px": group.get("center_x_std_px"),
        "center_y_std_px": group.get("center_y_std_px"),
        "median_bbox_w_px": group.get("median_bbox_w_px"),
        "median_bbox_h_px": group.get("median_bbox_h_px"),
        "bbox_w_std_px": group.get("bbox_w_std_px"),
        "bbox_h_std_px": group.get("bbox_h_std_px"),
        "median_area_px": group.get("median_area_px"),
        "marker_width_mm_per_px": group.get("marker_width_mm_per_px"),
        "marker_height_mm_per_px": group.get("marker_height_mm_per_px"),
        "tof_median_mm": tof_group.get("median_mm"),
        "tof_std_mm": tof_group.get("std_mm"),
        "move_index": move_record.get("move_index"),
        "move_requested_delta_mm": move_record.get("requested_delta_mm"),
        "move_applied_delta_mm": move_record.get("applied_delta_mm"),
        "move_requested_pulses": move_record.get("requested_pulses"),
        "move_duration_s": move_record.get("duration_s"),
        "timestamp_utc": utc_now_iso(),
        "frame_group": group,
        "tof_group": tof_group,
        "move": move_record,
    }


def run_automatic_measurements(
    recording_stepper: RecordingStepper,
    cap: cv2.VideoCapture,
    tof: OptionalToF,
    args: argparse.Namespace,
    session_dir: Path,
    event_logger: EventLogger,
    manual_analysis: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("\n========== PHASE 3: AUTOMATIC PIXEL/MM MEASUREMENTS ==========")
    print(
        f"The script will perform {args.automatic_runs} complete bidirectional sweeps. "
        "Each sweep measures all configured coordinates and returns to zero."
    )
    input("Verify the measurement area is clear, then press ENTER to start automatic measurements: ")

    base_positions = sorted(set(parse_float_list(args.measurement_positions_mm)))
    if any(abs(position) > float(args.absolute_position_limit_mm) for position in base_positions):
        raise ValueError("A measurement position exceeds the configured absolute safety limit.")
    if 0.0 not in base_positions:
        base_positions.append(0.0)
        base_positions = sorted(base_positions)

    position_rows: List[Dict[str, Any]] = []
    center_return_rows: List[Dict[str, Any]] = []

    for run_index in range(1, int(args.automatic_runs) + 1):
        if run_index % 2 == 1:
            sequence = list(base_positions)
            direction_label = "negative_to_positive"
        else:
            sequence = list(reversed(base_positions))
            direction_label = "positive_to_negative"

        print(f"\n[AUTO] Run {run_index}/{args.automatic_runs}: {direction_label}")
        event_logger.log(
            "automatic_run_started",
            run_index=run_index,
            direction_label=direction_label,
            positions=sequence,
        )

        for point_index, target in enumerate(sequence, start=1):
            print(
                f"[AUTO] run={run_index:02d} point={point_index:02d}/{len(sequence):02d} "
                f"target={target:+.1f} mm"
            )
            move = recording_stepper.move_to(
                target,
                float(args.measurement_pps),
                stage="automatic_measurement",
                run_index=run_index,
                direction_label=direction_label,
            )
            time.sleep(float(args.move_settle_s))

            attempt = 0
            while True:
                attempt += 1
                group = capture_marker_group(
                    cap,
                    session_dir
                    / "03_automatic_measurements"
                    / f"run_{run_index:02d}_{direction_label}"
                    / f"point_{point_index:02d}_{target:+.0f}mm"
                    / f"capture_attempt_{attempt:02d}",
                    "marker",
                    int(args.frames_per_position),
                    args,
                    event_logger,
                    {
                        "stage": "automatic_measurement",
                        "run_index": run_index,
                        "point_index": point_index,
                        "direction_label": direction_label,
                        "target_mm": target,
                        "capture_attempt": attempt,
                    },
                )
                if int(group.get("valid_count", 0)) >= int(args.measurement_required_valid_frames):
                    break
                if attempt <= int(args.automatic_capture_retries):
                    print("[AUTO][WARN] Marker frames insufficient; retrying capture automatically.")
                    time.sleep(0.5)
                    continue
                action = prompt_text(
                    "Marker remains invalid. retry / skip / abort",
                    default="retry",
                ).strip().lower()
                event_logger.log(
                    "operator_marker_loss_action",
                    run_index=run_index,
                    point_index=point_index,
                    target_mm=target,
                    action=action,
                    group=group,
                )
                if action in {"abort", "a", "q"}:
                    raise RuntimeError("Operator aborted after persistent marker loss.")
                if action in {"skip", "s"}:
                    break
                attempt = 0

            tof_group = tof.read_group(int(args.tof_samples))
            row = summarise_position_group(
                group,
                run_index,
                point_index,
                direction_label,
                target,
                recording_stepper.get_pos_mm(),
                tof_group,
                move,
                args,
            )
            row["estimated_actual_position_mm"] = estimated_actual_position(target, manual_analysis)
            position_rows.append(row)

            # Frame-level CSV rows are written incrementally.
            frame_rows: List[Dict[str, Any]] = []
            for frame in group.get("frames", []):
                frame_rows.append(
                    {
                        "run_index": run_index,
                        "point_index": point_index,
                        "direction_label": direction_label,
                        "commanded_position_mm": target,
                        "estimated_actual_position_mm": row["estimated_actual_position_mm"],
                        "frame_index": frame.get("context", {}).get("frame_index"),
                        "valid": frame.get("valid"),
                        "reason": frame.get("reason"),
                        "center_x_px": frame.get("center_x_px"),
                        "center_y_px": frame.get("center_y_px"),
                        "bbox_w_px": frame.get("bbox_w_px"),
                        "bbox_h_px": frame.get("bbox_h_px"),
                        "area_px": frame.get("area_px"),
                        "solidity": frame.get("solidity"),
                        "aspect_ratio": frame.get("aspect_ratio"),
                        "blur_variance": frame.get("blur_variance"),
                        "mean_value": frame.get("mean_value"),
                        "overexposed_fraction": frame.get("overexposed_fraction"),
                        "timestamp_utc": frame.get("timestamp_utc"),
                        "raw_image": frame.get("paths", {}).get("raw_image"),
                        "debug_image": frame.get("paths", {}).get("debug_image"),
                        "mask_image": frame.get("paths", {}).get("mask_image"),
                        "metrics_json": frame.get("paths", {}).get("metrics_json"),
                        "raw_sha256": frame.get("hashes", {}).get("raw_sha256"),
                    }
                )
            existing_frame_csv = session_dir / "automatic_frame_measurements.csv"
            # Rewrite from accumulated frame rows stored in position records to preserve atomic completeness.
            all_frame_rows: List[Dict[str, Any]] = []
            for stored in position_rows:
                for frame in stored.get("frame_group", {}).get("frames", []):
                    all_frame_rows.append(
                        {
                            "run_index": stored.get("run_index"),
                            "point_index": stored.get("point_index"),
                            "direction_label": stored.get("direction_label"),
                            "commanded_position_mm": stored.get("commanded_position_mm"),
                            "estimated_actual_position_mm": stored.get("estimated_actual_position_mm"),
                            "frame_index": frame.get("context", {}).get("frame_index"),
                            "valid": frame.get("valid"),
                            "reason": frame.get("reason"),
                            "center_x_px": frame.get("center_x_px"),
                            "center_y_px": frame.get("center_y_px"),
                            "bbox_w_px": frame.get("bbox_w_px"),
                            "bbox_h_px": frame.get("bbox_h_px"),
                            "rotated_width_px": frame.get("rotated_width_px"),
                            "rotated_height_px": frame.get("rotated_height_px"),
                            "area_px": frame.get("area_px"),
                            "perimeter_px": frame.get("perimeter_px"),
                            "circularity": frame.get("circularity"),
                            "solidity": frame.get("solidity"),
                            "aspect_ratio": frame.get("aspect_ratio"),
                            "blur_variance": frame.get("blur_variance"),
                            "mean_value": frame.get("mean_value"),
                            "overexposed_fraction": frame.get("overexposed_fraction"),
                            "timestamp_utc": frame.get("timestamp_utc"),
                            "camera_properties": frame.get("camera_properties"),
                            "raw_image": frame.get("paths", {}).get("raw_image"),
                            "debug_image": frame.get("paths", {}).get("debug_image"),
                            "mask_image": frame.get("paths", {}).get("mask_image"),
                            "metrics_json": frame.get("paths", {}).get("metrics_json"),
                            "raw_sha256": frame.get("hashes", {}).get("raw_sha256"),
                            "debug_sha256": frame.get("hashes", {}).get("debug_sha256"),
                            "mask_sha256": frame.get("hashes", {}).get("mask_sha256"),
                        }
                    )
            write_csv(existing_frame_csv, all_frame_rows)
            write_csv(
                session_dir / "automatic_position_summary.csv",
                [
                    {key: value for key, value in stored.items() if key not in {"frame_group", "tof_group", "move"}}
                    for stored in position_rows
                ],
            )
            atomic_write_json(
                session_dir / "checkpoint.json",
                {
                    "stage": "automatic_measurement",
                    "completed_runs": run_index - 1,
                    "current_run": run_index,
                    "completed_points_current_run": point_index,
                    "last_commanded_position_mm": target,
                    "last_software_position_mm": recording_stepper.get_pos_mm(),
                    "position_rows": position_rows,
                },
            )

        # Independent zero return check after every sweep.
        move_zero = recording_stepper.move_to(
            0.0,
            float(args.measurement_pps),
            stage="automatic_run_zero_return",
            run_index=run_index,
            direction_label=direction_label,
        )
        time.sleep(float(args.move_settle_s))
        zero_group = capture_marker_group(
            cap,
            session_dir / "03_automatic_measurements" / f"run_{run_index:02d}_{direction_label}" / "zero_return",
            "zero_return_marker",
            int(args.zero_return_frames),
            args,
            event_logger,
            {"stage": "automatic_zero_return", "run_index": run_index, "direction_label": direction_label},
        )
        zero_tof = tof.read_group(int(args.tof_samples))
        zero_row = {
            "run_index": run_index,
            "direction_label": direction_label,
            "software_position_mm": recording_stepper.get_pos_mm(),
            "median_center_x_px": zero_group.get("median_center_x_px"),
            "median_center_y_px": zero_group.get("median_center_y_px"),
            "center_x_std_px": zero_group.get("center_x_std_px"),
            "center_y_std_px": zero_group.get("center_y_std_px"),
            "median_bbox_w_px": zero_group.get("median_bbox_w_px"),
            "median_bbox_h_px": zero_group.get("median_bbox_h_px"),
            "valid_frame_count": zero_group.get("valid_count"),
            "tof_median_mm": zero_tof.get("median_mm"),
            "move": move_zero,
            "marker_group": zero_group,
            "tof_group": zero_tof,
            "timestamp_utc": utc_now_iso(),
        }
        center_return_rows.append(zero_row)
        write_csv(
            session_dir / "automatic_zero_return_checks.csv",
            [
                {key: value for key, value in row.items() if key not in {"move", "marker_group", "tof_group"}}
                for row in center_return_rows
            ],
        )
        event_logger.log("automatic_run_completed", run_index=run_index, zero_return=zero_row)

    recording_stepper.move_to(0.0, float(args.measurement_pps), "final_return_to_zero")
    return position_rows, center_return_rows

# Report and environment

def environment_snapshot(script_path: Path) -> Dict[str, Any]:
    packages: Dict[str, Any] = {}
    for module_name, module in (("python", None), ("numpy", np), ("opencv", cv2)):
        if module_name == "python":
            packages[module_name] = sys.version
        else:
            packages[module_name] = getattr(module, "__version__", None)
    return {
        "timestamp_utc": utc_now_iso(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "working_directory": os.getcwd(),
        "script_path": str(script_path),
        "script_sha256": file_sha256(script_path),
        "packages": packages,
        "environment_variables": {
            key: os.environ.get(key)
            for key in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE", "VIRTUAL_ENV")
        },
    }


def create_text_report(
    path: Path,
    session_id: str,
    manual_analysis: Dict[str, Any],
    automatic_analysis: Dict[str, Any],
    center_return_rows: Sequence[Dict[str, Any]],
    final_status: str,
) -> None:
    fit = automatic_analysis.get("pooled_estimated_actual_position_regression", {})
    lines = [
        f"Session: {session_id}",
        f"Script: {SCRIPT_VERSION}",
        f"Final status: {final_status}",
        "",
        "Manual carriage verification",
        f"  Bias mm: {manual_analysis.get('bias_mm')}",
        f"  MAE mm: {manual_analysis.get('mae_mm')}",
        f"  RMSE mm: {manual_analysis.get('rmse_mm')}",
        f"  Max abs error mm: {manual_analysis.get('max_abs_error_mm')}",
        f"  Observed pulses/mm: {manual_analysis.get('observed_pulses_per_mm_median')}",
        "",
        "Pixel/mm calibration",
        f"  Valid position groups: {automatic_analysis.get('valid_position_measurement_count')}",
        f"  Signed slope px/mm: {fit.get('slope_signed_px_per_mm')}",
        f"  Absolute px/mm: {fit.get('px_per_mm')}",
        f"  mm/px: {fit.get('mm_per_px')}",
        f"  R squared: {fit.get('r_squared')}",
        f"  RMSE px: {fit.get('rmse_px')}",
        f"  Bootstrap 95% CI mm/px: {fit.get('bootstrap', {}).get('ci95_mm_per_px')}",
        f"  Marker-width median mm/px: {automatic_analysis.get('marker_width_scale_median_mm_per_px')}",
        f"  Marker-vs-regression difference %: {automatic_analysis.get('marker_vs_regression_scale_difference_percent')}",
        "",
        "Direction hysteresis",
        f"  Mean absolute px: {automatic_analysis.get('mean_absolute_direction_hysteresis_px')}",
        f"  Maximum absolute px: {automatic_analysis.get('max_absolute_direction_hysteresis_px')}",
        "",
        "Zero-return checks",
        f"  Count: {len(center_return_rows)}",
        f"  X centre std px: {stdev_or_none([float(row['median_center_x_px']) for row in center_return_rows if row.get('median_center_x_px') is not None])}",
        f"  Y centre std px: {stdev_or_none([float(row['median_center_y_px']) for row in center_return_rows if row.get('median_center_y_px') is not None])}",
        "",
        "Interpretation note",
        "  This calibration is valid only for the recorded camera mode, arm pose, marker plane,",
        "  and camera-to-marker distance. Vertical image error remains an image-space framing",
        "  metric unless separately calibrated with independent vertical physical displacement.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Main

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Operator-confirmed carriage and marker pixel/mm calibration."
    )
    parser.add_argument(
        "--output-dir",
        default=str(DATA_ROOT / "validation" / "pixel_mm_calibration"),
    )
    parser.add_argument("--operator", default=SETTINGS["operator_id"])
    parser.add_argument("--marker-id", default="MAGENTA_SQUARE_58MM")
    parser.add_argument("--marker-width-mm", type=float, default=58.0)
    parser.add_argument("--marker-height-mm", type=float, default=58.0)
    parser.add_argument("--measurement-instrument", default="steel ruler / digital caliper")
    parser.add_argument("--measurement-uncertainty-mm", type=float, default=0.5)

    parser.add_argument("--camera-index", type=int, default=SETTINGS["camera_index"])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--use-mjpg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-v4l2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--camera-warmup-frames", type=int, default=30)
    parser.add_argument("--post-move-flush-frames", type=int, default=20)
    parser.add_argument("--inter-frame-flush-frames", type=int, default=2)
    parser.add_argument("--inter-frame-delay-s", type=float, default=0.10)

    parser.add_argument("--arm-port", default=SETTINGS["arm_port"])
    parser.add_argument("--arm-baud", type=int, default=SETTINGS["arm_baud"])
    parser.add_argument("--reference-pose-us", default="700,2350,1400,1650,1250")
    parser.add_argument("--no-arm", action="store_true")
    parser.add_argument("--arm-settle-s", type=float, default=1.5)

    parser.add_argument("--steps-per-mm", type=float, default=SETTINGS["steps_per_mm"])
    parser.add_argument("--stepper-ena-pin", type=int, default=SETTINGS["ena_pin"])
    parser.add_argument("--stepper-dir-pin", type=int, default=SETTINGS["dir_pin"])
    parser.add_argument("--stepper-pul-pin", type=int, default=SETTINGS["pul_pin"])
    parser.add_argument("--stepper-dir-fwd-is", type=int, default=SETTINGS["dir_fwd_is"])
    parser.add_argument("--stepper-invert-enable", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--absolute-position-limit-mm", type=float, default=50.0)
    parser.add_argument("--verification-pps", type=float, default=120.0)
    parser.add_argument("--measurement-pps", type=float, default=120.0)
    parser.add_argument("--move-settle-s", type=float, default=0.8)

    parser.add_argument(
        "--verification-positions-mm",
        default="10,20,30,40,0,-10,-20,-30,-40,0",
        help="Signed coordinates visited during operator-confirmed carriage verification.",
    )
    parser.add_argument(
        "--measurement-positions-mm",
        default="-40,-30,-20,-10,0,10,20,30,40",
    )
    parser.add_argument("--automatic-runs", type=int, default=10)
    parser.add_argument("--frames-per-position", type=int, default=5)
    parser.add_argument("--zero-return-frames", type=int, default=5)
    parser.add_argument("--verification-marker-frames", type=int, default=3)
    parser.add_argument("--automatic-capture-retries", type=int, default=2)
    parser.add_argument("--measurement-required-valid-frames", type=int, default=4)

    parser.add_argument("--marker-baseline-frames", type=int, default=5)
    parser.add_argument("--marker-required-valid-frames", type=int, default=4)
    parser.add_argument("--marker-baseline-std-max-px", type=float, default=2.5)
    parser.add_argument("--marker-h-min", type=int, default=135)
    parser.add_argument("--marker-h-max", type=int, default=179)
    parser.add_argument("--marker-s-min", type=int, default=70)
    parser.add_argument("--marker-v-min", type=int, default=50)
    parser.add_argument("--marker-min-area-px", type=float, default=500.0)
    parser.add_argument("--marker-aspect-min", type=float, default=0.65)
    parser.add_argument("--marker-aspect-max", type=float, default=1.35)
    parser.add_argument("--marker-min-solidity", type=float, default=0.75)
    parser.add_argument("--marker-roi-x-min", type=float, default=0.05)
    parser.add_argument("--marker-roi-x-max", type=float, default=0.95)
    parser.add_argument("--marker-roi-y-min", type=float, default=0.05)
    parser.add_argument("--marker-roi-y-max", type=float, default=0.95)

    parser.add_argument("--verification-max-abs-error-mm", type=float, default=2.0)
    parser.add_argument("--verification-max-rmse-mm", type=float, default=1.5)
    parser.add_argument("--verification-min-r-squared", type=float, default=0.995)
    parser.add_argument("--recenter-max-measured-zero-error-mm", type=float, default=2.0)
    parser.add_argument("--recenter-max-center-error-px", type=float, default=5.0)
    parser.add_argument("--recenter-max-size-change-percent", type=float, default=5.0)

    parser.add_argument("--use-tof", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tof-samples", type=int, default=7)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.automatic_runs < 1:
        parser.error("--automatic-runs must be at least 1")
    if args.frames_per_position < 3:
        parser.error("--frames-per-position must be at least 3")
    if args.measurement_required_valid_frames > args.frames_per_position:
        parser.error("--measurement-required-valid-frames cannot exceed --frames-per-position")

    session_id = f"PIXEL_MM_CAL_{session_stamp()}"
    session_dir = Path(args.output_dir).expanduser().resolve() / session_id
    session_dir.mkdir(parents=True, exist_ok=False)
    event_logger = EventLogger(session_dir / "events.jsonl", session_id)
    script_path = Path(__file__).resolve()

    # Copy the exact executing script into the immutable session record.
    try:
        shutil.copy2(script_path, session_dir / script_path.name)
    except Exception:
        pass

    operator_metadata = collect_operator_metadata(args)
    args.marker_width_mm = float(operator_metadata["marker_width_mm"])
    args.marker_height_mm = float(operator_metadata["marker_height_mm"])
    args.measurement_uncertainty_mm = float(operator_metadata["measurement_uncertainty_mm"])

    reference_pose = parse_pose(args.reference_pose_us)
    config = {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "session_id": session_id,
        "created_at_utc": utc_now_iso(),
        "created_at_local": local_now_iso(),
        "arguments": vars(args),
        "operator_metadata": operator_metadata,
        "reference_pose_us": reference_pose,
        "calibration_scope": {
            "axis": "horizontal_image_x",
            "primary_method": "operator_verified_carriage_displacement_regression",
            "cross_check": "known_marker_width",
            "not_valid_for": [
                "absolute_vertical_z_axis",
                "different_camera_resolution_without_recalibration",
                "different_camera_to_marker_distance_without_validation",
                "different_arm_camera_pose_without validation",
            ],
        },
    }
    atomic_write_json(session_dir / "configuration.json", config)
    atomic_write_json(session_dir / "environment.json", environment_snapshot(script_path))
    event_logger.log("session_started", configuration=config)

    print("\n========== PIXEL/MM CARRIAGE CALIBRATION ==========")
    print(f"Session:       {session_id}")
    print(f"Output:        {session_dir}")
    print(f"Marker:        {args.marker_width_mm:.3f} x {args.marker_height_mm:.3f} mm")
    print(f"Manual check:  {args.verification_positions_mm} mm")
    print(f"Auto positions:{args.measurement_positions_mm} mm")
    print(f"Auto runs:     {args.automatic_runs}")
    print("===================================================\n")

    cap: Optional[cv2.VideoCapture] = None
    arm = None
    stepper: Optional[Stepper] = None
    tof: Optional[OptionalToF] = None
    movement_rows: List[Dict[str, Any]] = []
    final_status = "FAILED"
    error_payload: Optional[Dict[str, Any]] = None
    manual_rows: List[Dict[str, Any]] = []
    manual_analysis: Dict[str, Any] = {}
    baseline_marker: Dict[str, Any] = {}
    recenter_check: Dict[str, Any] = {}
    position_rows: List[Dict[str, Any]] = []
    center_return_rows: List[Dict[str, Any]] = []
    automatic_analysis: Dict[str, Any] = {}
    plot_paths: Dict[str, Any] = {}

    try:
        cap, accepted_camera = open_camera(args)
        atomic_write_json(session_dir / "camera_start_properties.json", accepted_camera)
        event_logger.log("camera_opened", properties=accepted_camera)

        if not args.no_arm:
            if Arm is None:
                raise RuntimeError(f"arm.py import failed: {ARM_IMPORT_ERROR}")
            arm = Arm(args.arm_port, args.arm_baud, dry_run=bool(args.dry_run))
            arm.open()
            print("[SETUP] Moving arm HOME -> fixed calibration reference pose.")
            arm.goto_home(time_ms=1200)
            time.sleep(float(args.arm_settle_s))
            arm.goto_us(reference_pose, time_ms=1200)
            time.sleep(float(args.arm_settle_s))
            event_logger.log("arm_reference_pose_commanded", reference_pose_us=reference_pose)

        stepper = Stepper(
            steps_per_mm=float(args.steps_per_mm),
            ena_pin=int(args.stepper_ena_pin),
            dir_pin=int(args.stepper_dir_pin),
            pul_pin=int(args.stepper_pul_pin),
            dir_fwd_is=int(args.stepper_dir_fwd_is),
            invert_enable=bool(args.stepper_invert_enable),
            dry_run=bool(args.dry_run),
        )
        stepper.enable()
        recording_stepper = RecordingStepper(stepper, event_logger, movement_rows)

        print(
            "Place the carriage at the physical centre reference. Align your ruler/caliper zero "
            "with a fixed carriage datum. Do not define software zero until the physical reference is ready."
        )
        input("When the physical zero and marker are ready, press ENTER: ")
        recording_stepper.set_pos_mm(0.0)

        tof = OptionalToF(bool(args.use_tof), event_logger)

        baseline_marker = initial_marker_setup(
            cap,
            args,
            session_dir,
            event_logger,
            "00_initial_marker_setup",
        )
        baseline_tof = tof.read_group(int(args.tof_samples))
        baseline_marker["tof_group"] = baseline_tof
        atomic_write_json(session_dir / "initial_marker_baseline.json", baseline_marker)

        manual_rows, manual_analysis = run_manual_carriage_verification(
            recording_stepper,
            cap,
            tof,
            args,
            session_dir,
            event_logger,
        )

        recenter_check = run_recenter_check(
            recording_stepper,
            cap,
            tof,
            baseline_marker,
            args,
            session_dir,
            event_logger,
        )

        position_rows, center_return_rows = run_automatic_measurements(
            recording_stepper,
            cap,
            tof,
            args,
            session_dir,
            event_logger,
            manual_analysis,
        )

        automatic_analysis = analyse_automatic_measurements(position_rows, manual_analysis, args)
        atomic_write_json(session_dir / "automatic_calibration_analysis.json", automatic_analysis)
        write_csv(
            session_dir / "direction_hysteresis_by_position.csv",
            automatic_analysis.get("direction_hysteresis_by_position", []),
        )
        plot_paths = create_plots(session_dir, position_rows, automatic_analysis)

        final_marker = capture_marker_group(
            cap,
            session_dir / "04_final_marker_check",
            "final_marker",
            int(args.marker_baseline_frames),
            args,
            event_logger,
            {"stage": "final_marker_check"},
        )
        final_comparison = compare_marker_groups(baseline_marker, final_marker, args)
        final_comparison["baseline_marker"] = baseline_marker
        final_comparison["final_marker"] = final_marker
        atomic_write_json(session_dir / "final_marker_check.json", final_comparison)

        final_status = "COMPLETE"
        event_logger.log("session_completed", automatic_analysis=automatic_analysis)

    except KeyboardInterrupt:
        final_status = "INTERRUPTED"
        error_payload = {
            "type": "KeyboardInterrupt",
            "message": "Operator interrupted the calibration.",
            "traceback": traceback.format_exc(),
        }
        event_logger.log("session_interrupted", error=error_payload)
        print("\n[INTERRUPTED] Calibration stopped by operator.")
    except Exception as exc:
        final_status = "FAILED"
        error_payload = {
            "type": type(exc).__name__,
            "message": str(exc),
            "repr": repr(exc),
            "traceback": traceback.format_exc(),
        }
        event_logger.log("session_failed", error=error_payload)
        print(f"\n[ERROR] {exc}")
    finally:
        if movement_rows:
            write_csv(session_dir / "stepper_movement_log.csv", movement_rows)
        if stepper is not None:
            try:
                stepper.disable()
            except Exception as exc:
                event_logger.log("stepper_disable_failed", error=repr(exc))
            try:
                stepper.cleanup()
            except Exception as exc:
                event_logger.log("stepper_cleanup_failed", error=repr(exc))
        if arm is not None:
            try:
                arm.goto_home(time_ms=1200)
            except Exception as exc:
                event_logger.log("arm_home_cleanup_failed", error=repr(exc))
            try:
                arm.close()
            except Exception as exc:
                event_logger.log("arm_close_failed", error=repr(exc))
        if tof is not None:
            tof.close()
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

        master = {
            "schema_version": SCHEMA_VERSION,
            "script_version": SCRIPT_VERSION,
            "session_id": session_id,
            "final_status": final_status,
            "created_at_utc": config["created_at_utc"],
            "completed_at_utc": utc_now_iso(),
            "configuration": config,
            "initial_marker_baseline": baseline_marker,
            "manual_carriage_rows": manual_rows,
            "manual_carriage_analysis": manual_analysis,
            "recenter_check": recenter_check,
            "automatic_position_rows": position_rows,
            "automatic_center_return_rows": center_return_rows,
            "automatic_calibration_analysis": automatic_analysis,
            "plot_paths": plot_paths,
            "movement_rows": movement_rows,
            "error": error_payload,
            "output_files": {
                "configuration_json": str(session_dir / "configuration.json"),
                "environment_json": str(session_dir / "environment.json"),
                "events_jsonl": str(session_dir / "events.jsonl"),
                "operator_carriage_verification_csv": str(session_dir / "operator_carriage_verification.csv"),
                "manual_carriage_analysis_json": str(session_dir / "manual_carriage_analysis.json"),
                "automatic_position_summary_csv": str(session_dir / "automatic_position_summary.csv"),
                "automatic_frame_measurements_csv": str(session_dir / "automatic_frame_measurements.csv"),
                "automatic_calibration_analysis_json": str(session_dir / "automatic_calibration_analysis.json"),
                "stepper_movement_log_csv": str(session_dir / "stepper_movement_log.csv"),
            },
        }
        atomic_write_json(session_dir / f"{session_id}_master.json", master)
        create_text_report(
            session_dir / "calibration_summary.txt",
            session_id,
            manual_analysis,
            automatic_analysis,
            center_return_rows,
            final_status,
        )
        atomic_write_json(
            session_dir / "checkpoint.json",
            {
                "stage": "finished",
                "final_status": final_status,
                "completed_at_utc": utc_now_iso(),
                "error": error_payload,
            },
        )

    print("\n========== CALIBRATION FINISHED ==========")
    print(f"status: {final_status}")
    print(f"output: {session_dir}")
    if automatic_analysis:
        fit = automatic_analysis.get("pooled_estimated_actual_position_regression", {})
        print(f"mm_per_px: {fit.get('mm_per_px')}")
        print(f"px_per_mm: {fit.get('px_per_mm')}")
        print(f"R^2:       {fit.get('r_squared')}")
        print(f"95% CI:    {fit.get('bootstrap', {}).get('ci95_mm_per_px')}")
    print("==========================================")
    return 0 if final_status == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
