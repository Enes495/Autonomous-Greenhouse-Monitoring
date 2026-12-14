"""Reconstructed nearest-neighbour background matching (symmetric +/-60 s).
Write derived sidecars only; never modify immutable acquisition events.
"""
import argparse
import json
import math
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

WINDOW_S = 60
VERSION = "BACKGROUND_MATCH_RECONSTRUCTED_V1"
AIR_KEYS = ("co2", "air_temp", "air_humidity")


def parse_utc(value):
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else None
    except ValueError:
        return None


def reference_time(event):
    # Manual capture stores the snapshot in multiview_summary rather than position_summary.
    for snapshot in ((event.get("position_summary") or {}).get("center_capture"),
                     (event.get("multiview_summary") or {}).get("center_capture_position")):
        if isinstance(snapshot, dict) and snapshot.get("stage") == "CENTER_IMAGE_CAPTURED":
            dt = parse_utc(snapshot.get("timestamp"))
            if dt is not None:
                return dt
    return None


def valid_record(row, greenhouse_id):
    if (row.get("service_status") != "OK" or row.get("air_valid") is not True
            or row.get("greenhouse_id") != greenhouse_id or not row.get("record_id")):
        return False
    air = row.get("air") or {}
    return all(isinstance(air.get(k), (int, float)) and not isinstance(air[k], bool)
               and math.isfinite(air[k]) for k in AIR_KEYS) and parse_utc(row.get("timestamp")) is not None


def match(event, records, now=None):
    now = now or datetime.now(timezone.utc)
    ref = reference_time(event)
    output = {"algorithm_version": VERSION, "event_id": event.get("event_id"),
              "plant_id": event.get("plant_id"), "session_id": event.get("session_id"),
              "reference_timestamp": ref.isoformat() if ref else None,
              "reference_source": "successful_center_capture_snapshot", "window_seconds_each_side": WINDOW_S,
              "status": "NO_REFERENCE", "used": False, "sync_valid": False, "matched_record_id": None,
              "matched_timestamp": None, "delta_t_sec": None, "absolute_delta_t_sec": None,
              "air": dict.fromkeys(AIR_KEYS), "generated_at": now.isoformat()}
    if ref is None:
        return output
    if now < ref + timedelta(seconds=WINDOW_S):
        output.update(status="PENDING_WINDOW", sync_valid=None)
        return output
    candidates = []
    for row in records:
        if not valid_record(row, event.get("greenhouse_id")):
            continue
        timestamp = parse_utc(row["timestamp"])
        delta = (timestamp - ref).total_seconds()
        if abs(delta) <= WINDOW_S:
            # Earlier sample wins an exact tie; record ID resolves identical timestamps.
            candidates.append((abs(delta), timestamp, str(row["record_id"]), delta, row))
    if not candidates:
        output["status"] = "NO_MATCH"
        return output
    _, stamp, _, delta, row = min(candidates, key=lambda x: x[:3])
    output.update(status="MATCHED", used=True, sync_valid=True, matched_record_id=row["record_id"],
                  matched_timestamp=stamp.isoformat(), delta_t_sec=delta, absolute_delta_t_sec=abs(delta),
                  air={k: row["air"][k] for k in AIR_KEYS})
    return output


def atomic_write(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_records(folder):
    records = []
    for path in sorted(folder.glob("background_air_*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        records.append(row)
                except ValueError:
                    print(f"[MATCH][WARN] Invalid JSON at {path.name}:{line_no}")
    return records


def match_directory(data_root, *, wait=False, include_legacy=False, greenhouse_id="GREENHOUSE_01"):
    events = []
    for path in sorted(data_root.rglob("*_event.json")):
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
            mode = event.get("acquisition_mode")
            if mode != "full" and not (include_legacy and mode is None):
                continue
            # Original event schema does not include greenhouse_id. Use the installation ID explicitly.
            event.setdefault("greenhouse_id", greenhouse_id)
            events.append((path, event))
        except (OSError, ValueError, AttributeError) as exc:
            print(f"[MATCH][WARN] Cannot read {path}: {exc}")
    if wait:
        refs = [reference_time(event) for _, event in events]
        refs = [ref for ref in refs if ref is not None]
        if refs:
            remaining = (max(refs) + timedelta(seconds=WINDOW_S) - datetime.now(timezone.utc)).total_seconds()
            if 0 < remaining <= WINDOW_S:
                print(f"[MATCH] Closing the last symmetric window ({remaining:.1f} s); hardware is not controlled here.")
                time.sleep(remaining + 0.1)
    records = load_records(data_root / "_background")
    counts = Counter()
    for path, event in events:
        result = match(event, records)
        out = path.with_name(path.name.removesuffix("_event.json") + "_background_match.json")
        atomic_write(out, result)
        counts[result["status"]] += 1
    print("[MATCH]", dict(counts))
    return counts


def main():
    from settings import FULL_DATA_ROOT, SETTINGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=FULL_DATA_ROOT)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--include-legacy", action="store_true", help="Explicitly match older events without acquisition_mode")
    args = parser.parse_args()
    match_directory(args.data_root, wait=args.wait, include_legacy=args.include_legacy,
                    greenhouse_id=SETTINGS["greenhouse_id"])


if __name__ == "__main__":
    main()
