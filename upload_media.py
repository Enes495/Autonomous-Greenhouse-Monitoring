#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
upload_media.py

Purpose:
- Upload media artifacts to Firebase Storage.
- Return upload metadata to the caller.
- Act only as an operational transport helper.

Phase 1 policy:
- This module does NOT build acquisition truth.
- This module does NOT write RTDB event payloads.
- This module does NOT mutate local event records.
- Optional media indexing in RTDB is not implemented here.
"""

import os
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional
from urllib.parse import quote

from firebase_client import ensure_firebase, get_storage_bucket, get_storage_bucket_name

# HELPERS

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _download_url_with_token(bucket_name: str, object_path: str, token: str) -> str:
    return (
        f"https://firebasestorage.googleapis.com/v0/b/"
        f"{bucket_name}/o/{quote(object_path, safe='')}?alt=media&token={token}"
    )


def _guess_default_content_type(local_path: str) -> str:
    ext = os.path.splitext(local_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    return "application/octet-stream"

# PUBLIC API

def upload_file_to_storage(
    local_path: str,
    plant_id: str,
    content_type: Optional[str] = None,
) -> Dict[str, object]:
    """
    Upload one local file to Firebase Storage.

    Parameters:
    - local_path: local filesystem path
    - plant_id: plant identifier such as S1P1
    - content_type: optional MIME type

    Returns:
        {
            "path": storage object path,
            "url": download url,
            "size": uploaded object size,
            "contentType": content type,
            "uploadedAt": ISO timestamp,
            "fileName": original file name,
        }
    """
    ensure_firebase()

    if not isinstance(plant_id, str) or not plant_id.strip():
        raise RuntimeError("upload_file_to_storage() requires a valid plant_id string.")

    if not os.path.isfile(local_path):
        raise FileNotFoundError(local_path)

    bucket = get_storage_bucket()
    bucket_name = get_storage_bucket_name()

    now = datetime.now(timezone.utc)
    year = now.strftime("%Y")
    month = now.strftime("%m")
    file_name = os.path.basename(local_path)

    object_path = f"media/{plant_id}/{year}/{month}/{file_name}"
    blob = bucket.blob(object_path)

    effective_content_type = content_type or _guess_default_content_type(local_path)

    try:
        blob.upload_from_filename(local_path, content_type=effective_content_type)

        token = str(uuid.uuid4())
        blob.metadata = {"firebaseStorageDownloadTokens": token}
        blob.patch()

        url = _download_url_with_token(bucket_name, object_path, token)

        result = {
            "path": object_path,
            "url": url,
            "size": blob.size,
            "contentType": effective_content_type,
            "uploadedAt": utc_now_iso(),
            "fileName": file_name,
        }

        print(
            f"[MEDIA] Uploaded: plant_id={plant_id}, "
            f"file={file_name}, path={object_path}"
        )
        return result

    except Exception as exc:
        raise RuntimeError(
            f"Failed to upload media file for plant_id={plant_id}, "
            f"local_path={local_path}: {exc}"
        ) from exc