#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
joint_pair_roi_calibration.py

Simple centre-pose calibration script.

Goal:
- Go to PLANT pose.
- Keep base fixed.
- Move only joint 1 and joint 2 as a coupled pair.
- Use live camera + ROI overlay.
- Find the best relationship:
      joint2_delta = -ratio * joint1_delta
- Save example poses while testing.
- Press M / type "tamam" equivalent to save FINAL and finish.

Run only after the automatic session has finished.
"""

import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import cv2

from settings import DATA_ROOT, SETTINGS
from arm import Arm, HOME_POSITIONS, PLANT_POSITIONS, MIN_US, MAX_US

# USER CONFIG

CAMERA_INDEX = SETTINGS["camera_index"]
ARM_PORT = SETTINGS["arm_port"]
ARM_BAUD = SETTINGS["arm_baud"]

OUTPUT_BASE_DIR = DATA_ROOT / "_joint_pair_ratio_calibration"

LIVE_WIDTH = 1280
LIVE_HEIGHT = 720
LIVE_FPS = 10

MOVE_TIME_MS = 700

# Start settings for the pair test.
JOINT1_STEP_US_DEFAULT = 10
RATIO_DEFAULT = 1.0
RATIO_STEP_DEFAULT = 0.10

# Section 2 base is usually different in your current setup.
SECTION_BASE_SUGGESTION_US = {
    1: int(PLANT_POSITIONS[0]),
    2: 2450,
    3: int(PLANT_POSITIONS[0]),
}

# ROI used for visual checking.
CENTER_ROI = {
    "x0_frac": 0.06,
    "x1_frac": 0.94,
    "y0_frac": 0.16,
    "y1_frac": 0.88,
}

TARGET_FRAC_X = 0.50
TARGET_FRAC_Y = 0.52

CHANNEL_NAMES = {
    0: "base",
    1: "joint1",
    2: "joint2",
    3: "wrist_pitch",
    4: "wrist_rotate",
}

# BASIC HELPERS

def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def clamp_us(ch: int, value: int) -> int:
    return max(int(MIN_US[ch]), min(int(MAX_US[ch]), int(value)))


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip()) or "plant"


def prompt_int(text: str, default: Optional[int] = None) -> int:
    while True:
        suffix = f" [{default}]" if default is not None else ""
        value = input(text + suffix + ": ").strip()
        if not value and default is not None:
            return int(default)
        try:
            return int(value)
        except Exception:
            print("[ERR] Enter an integer.")


def prompt_text(text: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(text + suffix + ": ").strip()
    return value if value else default


def pose_named(pose: Dict[int, int]) -> Dict[str, int]:
    return {CHANNEL_NAMES[ch]: int(pose[ch]) for ch in sorted(pose)}


def get_frame(cap, flush: int = 2):
    frame = None
    for _ in range(max(1, int(flush))):
        ok, frame = cap.read()
        if not ok:
            frame = None
        time.sleep(0.02)
    return frame


def set_camera_live_mode(cap):
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, LIVE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, LIVE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, LIVE_FPS)
    time.sleep(0.25)

    return {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
    }


def draw_overlay(
    frame,
    pose: Dict[int, int],
    start_pose: Dict[int, int],
    joint1_step_us: int,
    ratio: float,
    ratio_step: float,
    plant_label: str,
    last_move: str,
):
    out = frame.copy()
    h, w = out.shape[:2]

    # ROI rectangle
    x0 = int(w * CENTER_ROI["x0_frac"])
    x1 = int(w * CENTER_ROI["x1_frac"])
    y0 = int(h * CENTER_ROI["y0_frac"])
    y1 = int(h * CENTER_ROI["y1_frac"])
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 180, 255), 3)

    # Target cross
    tx = int(w * TARGET_FRAC_X)
    ty = int(h * TARGET_FRAC_Y)
    cv2.line(out, (tx - 28, ty), (tx + 28, ty), (0, 255, 0), 2)
    cv2.line(out, (tx, ty - 28), (tx, ty + 28), (0, 255, 0), 2)
    cv2.putText(out, "target", (tx + 10, ty - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    j1_offset = int(pose[1] - start_pose[1])
    j2_offset = int(pose[2] - start_pose[2])
    effective_ratio = None
    if j1_offset != 0:
        effective_ratio = -float(j2_offset) / float(j1_offset)

    if effective_ratio is None:
        effective_ratio_text = "n/a"
    else:
        effective_ratio_text = f"{effective_ratio:.3f}"

    next_j1_plus = joint1_step_us
    next_j2_plus = int(round(-ratio * joint1_step_us))
    next_j1_minus = -joint1_step_us
    next_j2_minus = int(round(+ratio * joint1_step_us))

    lines = [
        f"JOINT PAIR ROI TEST | {plant_label}",
        f"base fixed={pose[0]} | joint1={pose[1]} | joint2={pose[2]} | wrist_pitch={pose[3]} | wrist_rotate={pose[4]}",
        f"offset from PLANT: joint1={j1_offset:+d} us | joint2={j2_offset:+d} us | effective_ratio={effective_ratio_text}",
        f"current rule: joint2_delta = -ratio * joint1_delta | ratio={ratio:.2f} | step={joint1_step_us} us",
        f"W: joint1 {next_j1_plus:+d}, joint2 {next_j2_plus:+d} | S: joint1 {next_j1_minus:+d}, joint2 {next_j2_minus:+d}",
        f"E/R: ratio -/+ {ratio_step:.2f} | +/-: joint1 step | C: save | M: TAMAM save final + exit | P: plant pose | O: home | X: exit",
        f"last_move: {last_move}",
    ]

    y = 32
    for line in lines:
        cv2.putText(out, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 0), 4)
        cv2.putText(out, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)
        y += 30

    return out


def append_csv(csv_path: Path, row: Dict[str, object]):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()

    fields = [
        "index",
        "timestamp",
        "status",
        "plant_label",
        "note",
        "base",
        "joint1",
        "joint2",
        "wrist_pitch",
        "wrist_rotate",
        "joint1_offset_from_plant",
        "joint2_offset_from_plant",
        "configured_ratio",
        "effective_ratio",
        "joint1_step_us",
        "raw_image",
        "overlay_image",
        "json_path",
    ]

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_record(
    out_dir: Path,
    csv_path: Path,
    index: int,
    status: str,
    plant_label: str,
    note: str,
    pose: Dict[int, int],
    start_pose: Dict[int, int],
    configured_ratio: float,
    joint1_step_us: int,
    frame,
    overlay,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = now_tag()
    prefix = f"{index:03d}_{status}_{safe_name(plant_label)}_{tag}"

    raw_path = out_dir / f"{prefix}_raw.jpg"
    overlay_path = out_dir / f"{prefix}_overlay.jpg"
    json_path = out_dir / f"{prefix}_pose.json"

    cv2.imwrite(str(raw_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
    cv2.imwrite(str(overlay_path), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    j1_offset = int(pose[1] - start_pose[1])
    j2_offset = int(pose[2] - start_pose[2])
    effective_ratio = None
    if j1_offset != 0:
        effective_ratio = -float(j2_offset) / float(j1_offset)

    payload = {
        "index": int(index),
        "timestamp": tag,
        "status": status,
        "plant_label": plant_label,
        "note": note,
        "arm_pose_us": pose_named(pose),
        "plant_start_pose_us": pose_named(start_pose),
        "joint_offsets_from_plant_us": {
            "joint1": j1_offset,
            "joint2": j2_offset,
        },
        "configured_ratio": float(configured_ratio),
        "effective_ratio_from_offsets": effective_ratio,
        "joint1_step_us": int(joint1_step_us),
        "formula": "joint2_delta = -ratio * joint1_delta",
        "roi": CENTER_ROI,
        "target_frac": {
            "x": TARGET_FRAC_X,
            "y": TARGET_FRAC_Y,
        },
        "paths": {
            "raw_image": str(raw_path),
            "overlay_image": str(overlay_path),
            "json_path": str(json_path),
        },
    }

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    append_csv(csv_path, {
        "index": int(index),
        "timestamp": tag,
        "status": status,
        "plant_label": plant_label,
        "note": note,
        "base": pose[0],
        "joint1": pose[1],
        "joint2": pose[2],
        "wrist_pitch": pose[3],
        "wrist_rotate": pose[4],
        "joint1_offset_from_plant": j1_offset,
        "joint2_offset_from_plant": j2_offset,
        "configured_ratio": float(configured_ratio),
        "effective_ratio": "" if effective_ratio is None else float(effective_ratio),
        "joint1_step_us": int(joint1_step_us),
        "raw_image": str(raw_path),
        "overlay_image": str(overlay_path),
        "json_path": str(json_path),
    })

    print(f"[SAVE] {status}: {json_path}")


def goto_pose(arm: Arm, pose: Dict[int, int], move_time_ms: int = MOVE_TIME_MS):
    safe_pose = {ch: clamp_us(ch, pose[ch]) for ch in pose}
    print("[ARM] goto", pose_named(safe_pose))
    arm.goto_us(safe_pose, time_ms=int(move_time_ms))
    pose.update(safe_pose)


def apply_pair_move(
    arm: Arm,
    pose: Dict[int, int],
    joint1_delta_us: int,
    ratio: float,
    move_time_ms: int = MOVE_TIME_MS,
):
    joint2_delta_us = int(round(-float(ratio) * float(joint1_delta_us)))

    new_j1 = clamp_us(1, pose[1] + int(joint1_delta_us))
    new_j2 = clamp_us(2, pose[2] + int(joint2_delta_us))

    actual_j1_delta = new_j1 - pose[1]
    actual_j2_delta = new_j2 - pose[2]

    print(
        "[PAIR] "
        f"joint1 {pose[1]} -> {new_j1} ({actual_j1_delta:+d}), "
        f"joint2 {pose[2]} -> {new_j2} ({actual_j2_delta:+d}), "
        f"ratio={ratio:.3f}"
    )

    arm.goto_us({1: new_j1, 2: new_j2}, time_ms=int(move_time_ms))

    pose[1] = new_j1
    pose[2] = new_j2

    return (
        f"joint1 {actual_j1_delta:+d} us, "
        f"joint2 {actual_j2_delta:+d} us, ratio={ratio:.3f}"
    )


def main():
    print("\n========== JOINT1-JOINT2 ROI CALIBRATION ==========")
    print("This script only tests the relation between joint1 and joint2.")
    print("Formula: joint2_delta = -ratio * joint1_delta")
    print("Base stays fixed after the start plant pose.")
    print("Run only after the automatic session has finished.\n")

    section_id = prompt_int("Section ID", default=1)
    plant_label = prompt_text("Plant label/test name", default=f"S{section_id}P_test")

    suggested_base = SECTION_BASE_SUGGESTION_US.get(section_id, int(PLANT_POSITIONS[0]))
    base_us = prompt_int("Base pulse", default=suggested_base)

    joint1_step_us = prompt_int("Joint1 step us", default=JOINT1_STEP_US_DEFAULT)
    ratio = float(prompt_text("Initial ratio", default=str(RATIO_DEFAULT)))
    ratio_step = float(prompt_text("Ratio step", default=str(RATIO_STEP_DEFAULT)))

    out_dir = OUTPUT_BASE_DIR / f"CAL_{now_tag()}_{safe_name(plant_label)}"
    csv_path = out_dir / "joint_pair_index.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[OUT] {out_dir}")

    cap = None
    arm = None

    try:
        print("[CAM] opening camera...")
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")

        cam_mode = set_camera_live_mode(cap)
        print("[CAM]", cam_mode)

        print("[ARM] opening serial...")
        arm = Arm(port=ARM_PORT, baud=ARM_BAUD, dry_run=False)
        arm.open()

        plant_pose = dict(PLANT_POSITIONS)
        plant_pose[0] = int(base_us)

        print("[PLANT POSE]", pose_named(plant_pose))
        answer = input("Move to PLANT pose now? Type YES: ").strip()
        if answer != "YES":
            print("[STOP] Not moving. Exiting for safety.")
            return

        pose = dict(plant_pose)
        goto_pose(arm, pose, move_time_ms=1200)
        start_pose = dict(pose)

        print("\n[KEYS]")
        print("  W = joint1 +step, joint2 follows ratio")
        print("  S = joint1 -step, joint2 follows ratio")
        print("  E/R = ratio -/+")
        print("  +/- = joint1 step -/+")
        print("  C = save example")
        print("  M = TAMAM: save FINAL and exit")
        print("  P = return to start PLANT pose")
        print("  O = HOME")
        print("  X = exit without final save")

        has_display = bool(os.environ.get("DISPLAY"))
        if not has_display:
            raise RuntimeError("No DISPLAY found. Use Pi desktop / Pi Connect GUI for this calibration script.")

        index = 1
        last_move = "none"
        note = ""

        while True:
            frame = get_frame(cap, flush=1)
            if frame is None:
                print("[WARN] camera frame failed")
                time.sleep(0.2)
                continue

            overlay = draw_overlay(
                frame=frame,
                pose=pose,
                start_pose=start_pose,
                joint1_step_us=joint1_step_us,
                ratio=ratio,
                ratio_step=ratio_step,
                plant_label=plant_label,
                last_move=last_move,
            )

            cv2.imshow("JOINT1-JOINT2 ROI CALIBRATION", overlay)
            key = cv2.waitKey(30) & 0xFF

            if key == 255:
                continue

            ch = chr(key).lower()

            if ch == "x":
                print("[EXIT] no final save")
                break

            elif ch == "w":
                last_move = apply_pair_move(
                    arm=arm,
                    pose=pose,
                    joint1_delta_us=+joint1_step_us,
                    ratio=ratio,
                )

            elif ch == "s":
                last_move = apply_pair_move(
                    arm=arm,
                    pose=pose,
                    joint1_delta_us=-joint1_step_us,
                    ratio=ratio,
                )

            elif ch == "e":
                ratio -= ratio_step
                last_move = f"ratio changed to {ratio:.3f}"

            elif ch == "r":
                ratio += ratio_step
                last_move = f"ratio changed to {ratio:.3f}"

            elif ch in ("+", "="):
                joint1_step_us = min(100, joint1_step_us + 5)
                last_move = f"joint1_step_us changed to {joint1_step_us}"

            elif ch == "-":
                joint1_step_us = max(1, joint1_step_us - 5)
                last_move = f"joint1_step_us changed to {joint1_step_us}"

            elif ch == "p":
                pose = dict(start_pose)
                goto_pose(arm, pose, move_time_ms=1200)
                last_move = "returned to start PLANT pose"

            elif ch == "o":
                home_pose = dict(HOME_POSITIONS)
                goto_pose(arm, home_pose, move_time_ms=1200)
                pose = dict(home_pose)
                last_move = "HOME"

            elif ch == "c":
                note = input("Note for this saved example: ").strip()
                live_frame = get_frame(cap, flush=5)
                if live_frame is None:
                    live_frame = frame
                live_overlay = draw_overlay(
                    frame=live_frame,
                    pose=pose,
                    start_pose=start_pose,
                    joint1_step_us=joint1_step_us,
                    ratio=ratio,
                    ratio_step=ratio_step,
                    plant_label=plant_label,
                    last_move=last_move,
                )
                save_record(
                    out_dir=out_dir,
                    csv_path=csv_path,
                    index=index,
                    status="EXAMPLE",
                    plant_label=plant_label,
                    note=note,
                    pose=pose,
                    start_pose=start_pose,
                    configured_ratio=ratio,
                    joint1_step_us=joint1_step_us,
                    frame=live_frame,
                    overlay=live_overlay,
                )
                index += 1

            elif ch == "m":
                note = input("Final note / TAMAM note: ").strip()
                live_frame = get_frame(cap, flush=5)
                if live_frame is None:
                    live_frame = frame
                live_overlay = draw_overlay(
                    frame=live_frame,
                    pose=pose,
                    start_pose=start_pose,
                    joint1_step_us=joint1_step_us,
                    ratio=ratio,
                    ratio_step=ratio_step,
                    plant_label=plant_label,
                    last_move="FINAL TAMAM",
                )
                save_record(
                    out_dir=out_dir,
                    csv_path=csv_path,
                    index=index,
                    status="FINAL_TAMAM",
                    plant_label=plant_label,
                    note=note,
                    pose=pose,
                    start_pose=start_pose,
                    configured_ratio=ratio,
                    joint1_step_us=joint1_step_us,
                    frame=live_frame,
                    overlay=live_overlay,
                )
                print("[TAMAM] Final pose saved.")
                break

            else:
                last_move = f"unknown key: {repr(ch)}"

        print("[DONE] saved folder:", out_dir)

    finally:
        if arm is not None:
            try:
                answer = input("Send arm HOME before exit? y/N: ").strip().lower()
                if answer == "y":
                    arm.goto_home(time_ms=1200)
            except Exception as exc:
                print("[WARN] HOME failed:", exc)
            try:
                arm.close()
            except Exception:
                pass

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
