#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import signal
import time
import fcntl
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
from settings import FULL_DATA_ROOT, SETTINGS

# OPTIONAL IMPORT FROM CENTRAL ERROR CODES

try:
    from error_codes import BG_E01, BG_E02, BG_E03, BG_E04, BG_E05
except ImportError:
    # Fallback only if central file is not importable on this device.
    BG_E01 = "BG_E01"  # Continuous sensor timeout
    BG_E02 = "BG_E02"  # Invalid packet
    BG_E03 = "BG_E03"  # Outlier detected
    BG_E04 = "BG_E04"  # Sensor unavailable
    BG_E05 = "BG_E05"  # Write failure

# CONFIGURATION / CONSTANTS

GREENHOUSE_ID = SETTINGS["greenhouse_id"]


BACKGROUND_BASE_DIR = FULL_DATA_ROOT / "_background"
BACKGROUND_FILE_PREFIX = "background_air"

BACKGROUND_BASE_DIR.mkdir(parents=True, exist_ok=True)

READ_INTERVAL_S = 30.0
STARTUP_STABILIZE_S = 5.0
READY_POLL_TIMEOUT_S = 3.0
READY_POLL_STEP_S = 0.5

I2C_DEVICE = SETTINGS["i2c_device"]
SERVICE_VERSION = "1.0.0"

RUNNING = True
I2C_LOCK_PATH = "/tmp/greenhouse_i2c.lock"
MAX_CONSECUTIVE_TIMEOUTS = 2
RECOVERY_DELAY_S = 1.0

# EXCEPTIONS

class BackgroundServiceError(Exception):
    pass


class ContinuousSensorTimeoutError(BackgroundServiceError):
    pass


class InvalidPacketError(BackgroundServiceError):
    pass


class OutlierDetectedError(BackgroundServiceError):
    pass


class SensorUnavailableError(BackgroundServiceError):
    pass


class WriteFailureError(BackgroundServiceError):
    pass

# SMALL HELPERS

@contextmanager
def i2c_bus_lock():
    """Cross-process lock for all access to /dev/i2c-1."""
    with open(I2C_LOCK_PATH, "a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def ts_tag_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def make_record_id() -> str:
    return f"BG_{ts_tag_now()}"


def ensure_background_dir() -> Path:
    BACKGROUND_BASE_DIR.mkdir(parents=True, exist_ok=True)
    return BACKGROUND_BASE_DIR


def build_background_log_path(now: datetime) -> Path:
    ensure_background_dir()
    file_name = f"{BACKGROUND_FILE_PREFIX}_{now.strftime('%Y%m%d')}.jsonl"
    return BACKGROUND_BASE_DIR / file_name


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
    except Exception as exc:
        raise WriteFailureError(str(exc)) from exc

# SIGNAL HANDLING

def _handle_stop_signal(signum, frame):
    global RUNNING
    print(f"[BACKGROUND] Stop signal received: {signum}")
    RUNNING = False

# ERROR CLASSIFICATION

def classify_error(exc: Exception) -> str:
    if isinstance(exc, ContinuousSensorTimeoutError):
        return BG_E01

    if isinstance(exc, InvalidPacketError):
        return BG_E02

    if isinstance(exc, OutlierDetectedError):
        return BG_E03

    if isinstance(exc, SensorUnavailableError):
        return BG_E04

    if isinstance(exc, WriteFailureError):
        return BG_E05

    # No unofficial BG_E99 here.
    # Unknown errors are folded into sensor unavailable for Phase 1.
    return BG_E04

# AIR SENSOR VALUE HELPERS

def _co2_to_float(co2_obj):
    for attr in ("value", "ppm", "co2", "co2_ppm"):
        if hasattr(co2_obj, attr):
            try:
                return float(getattr(co2_obj, attr))
            except Exception as exc:
                raise InvalidPacketError(f"Invalid CO2 attribute value: {exc}") from exc

    try:
        return float(co2_obj)
    except Exception:
        text = str(co2_obj)
        for token in text.replace(",", " ").split():
            try:
                return float(token)
            except ValueError:
                continue

    raise InvalidPacketError(f"CO2 value is not numeric: {co2_obj!r}")


def _temp_to_float(temp_obj):
    try:
        if hasattr(temp_obj, "degrees_celsius"):
            return float(temp_obj.degrees_celsius)
        return float(temp_obj)
    except Exception as exc:
        raise InvalidPacketError(f"Invalid temperature value: {exc}") from exc


def _rh_to_float(rh_obj):
    try:
        if hasattr(rh_obj, "percent_rh"):
            return float(rh_obj.percent_rh)
        return float(rh_obj)
    except Exception as exc:
        raise InvalidPacketError(f"Invalid humidity value: {exc}") from exc


def validate_air_block(air_block: Dict[str, float]) -> Dict[str, float]:
    co2 = air_block["co2"]
    air_temp = air_block["air_temp"]
    air_humidity = air_block["air_humidity"]

    # These ranges are operational sanity bounds, not agronomic target ranges.
    if not (0.0 <= co2 <= 10000.0):
        raise OutlierDetectedError(f"CO2 outlier detected: {co2}")

    if not (-20.0 <= air_temp <= 80.0):
        raise OutlierDetectedError(f"Air temperature outlier detected: {air_temp}")

    if not (0.0 <= air_humidity <= 100.0):
        raise OutlierDetectedError(f"Air humidity outlier detected: {air_humidity}")

    return air_block

# SCD4x SERVICE SESSION

class BackgroundAirSensorSession:
    def __init__(self, i2c_device: str):
        self.i2c_device = i2c_device
        self._transceiver = None
        self._connection = None
        self._scd4x = None
        self._started = False

    def open(self) -> None:
        try:
            from sensirion_i2c_driver.linux_i2c_transceiver import LinuxI2cTransceiver
            from sensirion_i2c_driver.connection import I2cConnection
            from sensirion_i2c_scd import Scd4xI2cDevice
        except Exception as exc:
            raise SensorUnavailableError(f"SCD4x driver import failed: {exc}") from exc

        try:
            with i2c_bus_lock():
                self._transceiver = LinuxI2cTransceiver(self.i2c_device)
                self._transceiver.__enter__()

                self._connection = I2cConnection(self._transceiver)
                self._scd4x = Scd4xI2cDevice(self._connection)

                try:
                    self._scd4x.stop_periodic_measurement()
                    time.sleep(0.5)
                except Exception:
                    pass

                self._scd4x.reinit()
                time.sleep(0.5)
                self._scd4x.start_periodic_measurement()
                self._started = True

            print("[BACKGROUND] SCD4x periodic measurement started.")
            time.sleep(STARTUP_STABILIZE_S)

        except Exception as exc:
            raise SensorUnavailableError(f"Failed to initialize SCD4x session: {exc}") from exc

    def close(self) -> None:
        try:
            if self._scd4x is not None and self._started:
                with i2c_bus_lock():
                    self._scd4x.stop_periodic_measurement()
                print("[BACKGROUND] SCD4x periodic measurement stopped.")
        except Exception as exc:
            print(f"[BACKGROUND][WARN] Failed to stop SCD4x cleanly: {exc}")

        try:
            if self._transceiver is not None:
                self._transceiver.__exit__(None, None, None)
        except Exception as exc:
            print(f"[BACKGROUND][WARN] Failed to close I2C transceiver cleanly: {exc}")

        self._started = False
        self._scd4x = None
        self._connection = None
        self._transceiver = None

    def read_air_block(self) -> Dict[str, float]:
        if self._scd4x is None:
            raise SensorUnavailableError("SCD4x session is not initialized")

        deadline = time.time() + READY_POLL_TIMEOUT_S
        ready = False

        while time.time() < deadline:
            try:
                with i2c_bus_lock():
                    if self._scd4x.get_data_ready_status():
                        ready = True
                        break
            except Exception as exc:
                raise SensorUnavailableError(f"Failed while checking data-ready status: {exc}") from exc

            time.sleep(READY_POLL_STEP_S)

        if not ready:
            raise ContinuousSensorTimeoutError("SCD4x data not ready within timeout")

        try:
            with i2c_bus_lock():
                co2_val, temp_obj, rh_obj = self._scd4x.read_measurement()
        except Exception as exc:
            msg = str(exc).lower()
            if "crc" in msg or "packet" in msg:
                raise InvalidPacketError(f"SCD4x invalid packet: {exc}") from exc
            raise SensorUnavailableError(f"SCD4x read failed: {exc}") from exc

        air_block = {
            "co2": _co2_to_float(co2_val),
            "air_temp": _temp_to_float(temp_obj),
            "air_humidity": _rh_to_float(rh_obj),
        }

        return validate_air_block(air_block)

# RECORD BUILDERS

def build_ok_record(air_block: Dict[str, float]) -> Dict[str, Any]:
    return {
        "record_id": make_record_id(),
        "timestamp": utc_now_iso(),
        "sensor_mode": "CONTINUOUS_BACKGROUND",
        "greenhouse_id": GREENHOUSE_ID,
        "service_version": SERVICE_VERSION,
        "service_status": "OK",
        "air_valid": True,
        "air": air_block,
    }


def build_error_record(exc: Exception) -> Dict[str, Any]:
    return {
        "record_id": make_record_id(),
        "timestamp": utc_now_iso(),
        "sensor_mode": "CONTINUOUS_BACKGROUND",
        "greenhouse_id": GREENHOUSE_ID,
        "service_version": SERVICE_VERSION,
        "service_status": "ERROR",
        "air_valid": False,
        "error": {
            "code": classify_error(exc),
            "type": type(exc).__name__,
            "message": str(exc),
        },
        "air": {
            "co2": None,
            "air_temp": None,
            "air_humidity": None,
        },
    }

# MAIN LOOP

def run_service() -> None:
    print("[BACKGROUND] Continuous background service started.")

    sensor_session = BackgroundAirSensorSession(I2C_DEVICE)

    try:
        sensor_session.open()
        consecutive_timeouts = 0

        while RUNNING:
            cycle_started = time.time()
            now = utc_now()
            log_path = build_background_log_path(now)

            try:
                air_block = sensor_session.read_air_block()
            except Exception as read_exc:
                error_record = build_error_record(read_exc)

                if isinstance(read_exc, ContinuousSensorTimeoutError):
                    consecutive_timeouts += 1
                else:
                    consecutive_timeouts = 0

                try:
                    append_jsonl(log_path, error_record)
                except Exception as write_exc:
                    print(
                        "[BACKGROUND][ERR] "
                        f"read_error={type(read_exc).__name__}: {read_exc} | "
                        f"error_record_write_failed={type(write_exc).__name__}: {write_exc}"
                    )
                else:
                    print(f"[BACKGROUND][ERR] {type(read_exc).__name__}: {read_exc}")

                if (
                    isinstance(read_exc, ContinuousSensorTimeoutError)
                    and consecutive_timeouts >= MAX_CONSECUTIVE_TIMEOUTS
                    and RUNNING
                ):
                    print(
                        "[BACKGROUND][RECOVERY] "
                        f"{consecutive_timeouts} consecutive SCD4x timeouts; "
                        "restarting sensor session."
                    )
                    try:
                        sensor_session.close()
                    except Exception as recovery_close_exc:
                        print(
                            "[BACKGROUND][RECOVERY][WARN] "
                            f"close failed: {type(recovery_close_exc).__name__}: "
                            f"{recovery_close_exc}"
                        )

                    time.sleep(RECOVERY_DELAY_S)
                    sensor_session = BackgroundAirSensorSession(I2C_DEVICE)

                    try:
                        sensor_session.open()
                    except Exception as recovery_open_exc:
                        print(
                            "[BACKGROUND][RECOVERY][ERR] "
                            f"reopen failed: {type(recovery_open_exc).__name__}: "
                            f"{recovery_open_exc}"
                        )
                    else:
                        print("[BACKGROUND][RECOVERY] SCD4x session restored.")

                    consecutive_timeouts = 0

            else:
                consecutive_timeouts = 0
                ok_record = build_ok_record(air_block)

                try:
                    append_jsonl(log_path, ok_record)
                except Exception as write_exc:
                    print(f"[BACKGROUND][ERR] {type(write_exc).__name__}: {write_exc}")
                else:
                    print(
                        "[BACKGROUND][OK] "
                        f"co2={air_block['co2']} "
                        f"air_temp={air_block['air_temp']} "
                        f"air_humidity={air_block['air_humidity']}"
                    )

            elapsed = time.time() - cycle_started
            sleep_s = max(0.0, READ_INTERVAL_S - elapsed)

            if sleep_s > 0:
                time.sleep(sleep_s)

    finally:
        sensor_session.close()
        print("[BACKGROUND] Continuous background service stopped.")

# DIRECT ENTRY POINT

def main():
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    run_service()


if __name__ == "__main__":
    main()