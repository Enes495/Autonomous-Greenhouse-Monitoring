#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
greenhouse_sync.py

Purpose:
- Scan external storage for final immutable *_event.json records.
- Upload pending plant-event records to cloud services.
- Keep upload as a separate operational layer.
- Never modify acquisition truth.

Phase 1 sync policy:
- Truth source is *_event.json
- Mutable upload bookkeeping is stored in a sidecar:
      *_event.sync.json
- Images are uploaded to Storage
- Event payload is uploaded to RTDB
- Continuous background records are NOT synced here yet
- Background matching is NOT performed here

Important:
- Upload failure must not invalidate acquisition truth.
- If upload fails, the record remains pending and can be retried later.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator

from upload_media import upload_file_to_storage
from greenhouse_uploader import upload_event_payload

from settings import DATA_ROOT
BASE_DIR = str(DATA_ROOT)

# HELPERS

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iter_event_files(base_dir: str) -> Iterator[str]:
    """
    Yield final immutable event JSON files under BASE_DIR.
    Excludes sync sidecar files.
    """
    for root, _, files in os.walk(base_dir):
        for fname in files:
            if fname.endswith("_event.json") and not fname.endswith("_event.sync.json"):
                yield os.path.join(root, fname)


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _guess_content_type(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    return "application/octet-stream"


def _sync_sidecar_path(event_path: str) -> str:
    """
    Convert:
        ..._event.json
    into:
        ..._event.sync.json
    """
    return event_path[:-5] + ".sync.json"


def _default_sync_state(event_record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "event_id": event_record.get("event_id"),
        "status": "pending",
        "uploaded_at": None,
        "last_error": None,
        "attempt_count": 0,
    }


def _load_sync_state(event_path: str, event_record: Dict[str, Any]) -> Dict[str, Any]:
    sidecar_path = _sync_sidecar_path(event_path)

    if os.path.isfile(sidecar_path):
        try:
            sync_state = _load_json(sidecar_path)
        except Exception as exc:
            print(f"[SYNC][WARN] Failed to read sync sidecar, resetting: {sidecar_path} -> {exc}")
            sync_state = _default_sync_state(event_record)
    else:
        sync_state = _default_sync_state(event_record)

    sync_state.setdefault("event_id", event_record.get("event_id"))
    sync_state.setdefault("status", "pending")
    sync_state.setdefault("uploaded_at", None)
    sync_state.setdefault("last_error", None)
    sync_state.setdefault("attempt_count", 0)

    return sync_state


def _save_sync_state(event_path: str, sync_state: Dict[str, Any]) -> None:
    sidecar_path = _sync_sidecar_path(event_path)
    _save_json(sidecar_path, sync_state)


def _extract_image_artifacts(event_record: Dict[str, Any]) -> Dict[str, str]:
    artifacts = event_record.get("artifacts", {}) or {}
    images = artifacts.get("images", {}) or {}

    return {
        "center": images.get("center"),
        "right": images.get("right"),
        "left": images.get("left"),
    }


def _upload_images_for_event(plant_id: str, image_artifacts: Dict[str, str]):
    image_urls = {}
    image_ids = {}

    for view_name, img_path in image_artifacts.items():
        if not img_path:
            image_urls[view_name] = None
            image_ids[view_name] = None
            continue

        if not os.path.isfile(img_path):
            print(f"[SYNC][WARN] Missing image artifact, skipping: {img_path}")
            image_urls[view_name] = None
            image_ids[view_name] = None
            continue

        ctype = _guess_content_type(img_path)
        image_id = Path(img_path).stem
        image_ids[view_name] = image_id

        up = upload_file_to_storage(img_path, plant_id, ctype)
        image_urls[view_name] = up["url"]

    return image_urls, image_ids


def _build_cloud_payload(event_record: Dict[str, Any], image_urls: Dict[str, str], image_ids: Dict[str, str]):
    """
    Build the RTDB payload from final event record.

    Phase 1:
    - soil / leaf / par come from event sensor-binding path
    - air is NOT injected here from event sensors
    - background sync is not handled here yet
    """
    artifacts = event_record.get("artifacts", {}) or {}

    sensors_json_path = artifacts.get("sensors_json")
    sensors_payload = None
    if sensors_json_path and os.path.isfile(sensors_json_path):
        try:
            sensors_payload = _load_json(sensors_json_path)
        except Exception as exc:
            print(f"[SYNC][WARN] Failed to read sensors JSON: {sensors_json_path} -> {exc}")

    soil = {}
    leaf = {}
    par = {}

    if isinstance(sensors_payload, dict):
        soil = sensors_payload.get("soil", {}) or {}
        leaf = sensors_payload.get("leaf", {}) or {}
        par = sensors_payload.get("par", {}) or {}

    payload = {
        "event_id": event_record.get("event_id"),
        "session_id": event_record.get("session_id"),
        "session_type": event_record.get("session_type"),
        "timestamp": event_record.get("end_time") or event_record.get("start_time"),
        "ts_tag": event_record.get("ts_tag"),
        "section_id": event_record.get("section_id"),
        "plant_id": event_record.get("plant_id"),
        "plant_index": event_record.get("plant_index"),
        "final_status": event_record.get("final_status", {}),
        "sensor_binding": event_record.get("sensor_binding", {}),
        "multiview_summary": event_record.get("multiview_summary", {}),
        "soil": soil,
        "leaf": leaf,
        "par": par,
        "media": image_urls,
        "media_ids": image_ids,
        "background_sync": {
            "implemented": False,
            "status": "NOT_IMPLEMENTED",
        },
    }

    return payload

# MAIN SYNC

def sync_pending_records(base_dir: str = BASE_DIR) -> None:
    count_total = 0
    count_done = 0
    count_error = 0

    for event_path in _iter_event_files(base_dir):
        count_total += 1

        try:
            event_record = _load_json(event_path)
        except Exception as exc:
            print(f"[SYNC][ERR] Failed to read event file: {event_path} -> {exc}")
            count_error += 1
            continue

        sync_state = _load_sync_state(event_path, event_record)
        status = sync_state.get("status", "pending")
        plant_id = event_record.get("plant_id", "UNKNOWN")

        if status == "done":
            continue

        print(f"[SYNC] Pending event: {event_path}")

        try:
            sync_state["attempt_count"] = int(sync_state.get("attempt_count", 0)) + 1

            image_artifacts = _extract_image_artifacts(event_record)
            image_urls, image_ids = _upload_images_for_event(plant_id, image_artifacts)

            firebase_payload = _build_cloud_payload(
                event_record=event_record,
                image_urls=image_urls,
                image_ids=image_ids,
            )

            upload_event_payload(plant_id, firebase_payload)

            sync_state["status"] = "done"
            sync_state["uploaded_at"] = utc_now_iso()
            sync_state["last_error"] = None

            _save_sync_state(event_path, sync_state)

            print(f"[SYNC] OK -> {event_path}")
            count_done += 1

        except Exception as exc:
            print(f"[SYNC][ERR] {event_path} -> {exc}")
            sync_state["status"] = "pending"
            sync_state["last_error"] = str(exc)

            try:
                _save_sync_state(event_path, sync_state)
            except Exception as save_exc:
                print(f"[SYNC][WARN] Failed to update sync sidecar: {save_exc}")

            count_error += 1

    print(f"[SYNC] Completed. total={count_total}, done={count_done}, error={count_error}")


if __name__ == "__main__":
    sync_pending_records()