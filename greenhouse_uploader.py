#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
greenhouse_uploader.py

Purpose:
- Upload plant-event payloads to Firebase Realtime Database.
- Serve as an operational upload helper only.
- Never mutate local acquisition truth.

Phase 1 policy:
- Upload input is a final event-derived payload.
- This module does not build acquisition truth.
- This module does not read raw hardware directly.
- Air / continuous background data is not required here.
"""

from typing import Dict, Any

from firebase_admin import db

from firebase_client import ensure_firebase

# HELPERS

def _validate_event_payload(payload: Dict[str, Any]) -> None:
    required_fields = [
        "event_id",
        "session_id",
        "session_type",
        "timestamp",
        "ts_tag",
        "section_id",
        "plant_id",
        "plant_index",
        "final_status",
        "sensor_binding",
        "multiview_summary",
        "media",
        "media_ids",
    ]

    missing = [field for field in required_fields if field not in payload]
    if missing:
        raise RuntimeError(f"Event payload missing required fields: {missing}")

    plant_id = payload.get("plant_id")
    if not isinstance(plant_id, str) or not plant_id.strip():
        raise RuntimeError("Event payload contains invalid plant_id.")

    event_id = payload.get("event_id")
    if not isinstance(event_id, str) or not event_id.strip():
        raise RuntimeError("Event payload contains invalid event_id.")


def _plant_events_ref(plant_id: str):
    """
    Phase 1 RTDB layout:
        /plants/{plant_id}/events/{event_id}
    """
    return db.reference(f"plants/{plant_id}/events")

# PUBLIC API

def upload_event_payload(plant_id: str, payload: Dict[str, Any]) -> None:
    """
    Upload one final event-derived payload to RTDB.

    Parameters:
    - plant_id: plant identifier such as S1P1
    - payload: final cloud payload derived from *_event.json

    Raises:
    - RuntimeError on validation or upload failure
    """
    ensure_firebase()
    _validate_event_payload(payload)

    payload_plant_id = payload.get("plant_id")
    if payload_plant_id != plant_id:
        raise RuntimeError(
            f"Plant ID mismatch between function argument and payload: "
            f"{plant_id!r} != {payload_plant_id!r}"
        )

    event_id = payload["event_id"]

    try:
        ref = _plant_events_ref(plant_id).child(event_id)
        ref.set(payload)
        print(f"[UPLOADER] Event uploaded: plant_id={plant_id}, event_id={event_id}")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to upload event payload for plant_id={plant_id}, event_id={event_id}: {exc}"
        ) from exc