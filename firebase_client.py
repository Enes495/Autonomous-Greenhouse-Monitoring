#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
firebase_client.py

Purpose:
- Provide a single shared Firebase initialization point.
- Prevent conflicting default-app initialization across modules.
- Expose helpers for Realtime Database and Storage usage.

Phase 1 policy:
- One default Firebase app per process.
- Both RTDB and Storage must be configured together here.
- Other modules must not call firebase_admin.initialize_app() directly.
"""

import os
from typing import Optional

import firebase_admin
from firebase_admin import credentials, db, storage

# CONFIGURATION

SERVICE_ACCOUNT_PATH = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
DATABASE_URL = os.environ.get("GREENHOUSE_FIREBASE_DATABASE_URL", "")
STORAGE_BUCKET = os.environ.get("GREENHOUSE_FIREBASE_STORAGE_BUCKET", "")

_firebase_initialized = False

# VALIDATION

def _validate_config() -> None:
    if not DATABASE_URL or "YOUR_PROJECT_ID" in DATABASE_URL:
        raise RuntimeError(
            "Firebase DATABASE_URL is still a placeholder. "
            "Set the real Realtime Database URL in firebase_client.py."
        )

    if not STORAGE_BUCKET or "YOUR_PROJECT_ID" in STORAGE_BUCKET:
        raise RuntimeError(
            "Firebase STORAGE_BUCKET is still a placeholder. "
            "Set the real Storage bucket name in firebase_client.py."
        )

    if not SERVICE_ACCOUNT_PATH:
        raise RuntimeError("Firebase SERVICE_ACCOUNT_PATH is empty.")

# PUBLIC API

def ensure_firebase() -> None:
    """
    Initialize the shared default Firebase app once per process.
    """
    global _firebase_initialized

    if _firebase_initialized:
        return

    _validate_config()

    if not firebase_admin._apps:
        cred = credentials.Certificate(SERVICE_ACCOUNT_PATH)
        firebase_admin.initialize_app(
            cred,
            {
                "databaseURL": DATABASE_URL,
                "storageBucket": STORAGE_BUCKET,
            },
        )

    _firebase_initialized = True
    print("[FIREBASE] Shared Firebase app initialized.")


def get_rtdb_root():
    """
    Return RTDB root reference.
    """
    ensure_firebase()
    return db.reference("/")


def get_storage_bucket():
    """
    Return configured Firebase Storage bucket.
    """
    ensure_firebase()
    return storage.bucket()


def get_database_url() -> str:
    ensure_firebase()
    return DATABASE_URL


def get_storage_bucket_name() -> str:
    ensure_firebase()
    return STORAGE_BUCKET