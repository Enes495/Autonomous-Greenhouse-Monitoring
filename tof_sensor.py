#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tof_sensor.py

Purpose:
- Provide a portable VL53L1X wrapper for simple ToF distance reads.
- Support:
    * synchronous read with data-ready polling when available
    * median filtering across multiple samples
    * basic backend portability
    * low-level debug reads for troubleshooting

Phase 1 notes:
- This wrapper is still open-loop from the system perspective.
- It does not prove physical alignment by itself; it only provides distance reads.
- Backend portability is supported, but the selected backend is recorded explicitly.
- Sensor read failures are surfaced as exceptions instead of silent NaN-only behavior.

Public API:
- ToFSensor(...)
- read_mm()
- read_mm_synced()
- read_mm_median()
- read_mm_synced_with_meta()
- read_mm_median_with_meta()
- debug_raw_reads()
- close()
"""

import time
import fcntl
from contextlib import contextmanager
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

import qwiic_vl53l1x

I2C_LOCK_PATH = "/tmp/greenhouse_i2c.lock"
TOF_READY_POLL_STEP_S = 0.02


@contextmanager
def i2c_bus_lock():
    """Cross-process lock shared with the background sensor service."""
    with open(I2C_LOCK_PATH, "a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


class ToFSensor:
    def __init__(
        self,
        distance_mode: str = "short",
        timing_budget_ms: int = 50,
        intermeas_ms: int = 60,
        samples: int = 7,
        sample_delay_s: float = 0.03,
        ready_timeout_s: float = 1.5,
    ):
        self.distance_mode = str(distance_mode).lower()
        self.timing_budget_ms = int(timing_budget_ms)
        self.intermeas_ms = int(intermeas_ms)
        self.samples = int(samples)
        self.sample_delay_s = float(sample_delay_s)
        self.ready_timeout_s = float(ready_timeout_s)

        self._dev = None
        self.backend_name = None
        self.backend_module = None
        self.backend_has_data_ready = False
        self.is_open = False

        self._open_device()

    # Backend open / config

    def _open_device(self) -> None:
        try:
            with i2c_bus_lock():
                self._dev = qwiic_vl53l1x.QwiicVL53L1X(address=0x29)
            self.backend_module = "qwiic_vl53l1x"
            self.backend_name = "QwiicVL53L1X"

            ret = None
            for attempt in range(1, 4):
                with i2c_bus_lock():
                    ret = self._dev.sensor_init()
                print(f"[TOF] sensor_init() attempt={attempt}/3 -> {ret}")

                if ret in (None, 0):
                    break

                time.sleep(0.5)

            if ret not in (None, 0):
                print(
                    f"[TOF][WARN] sensor_init returned {ret}; "
                    "continuing for diagnostics, but readings may be invalid."
                )

            try:
                with i2c_bus_lock():
                    sid = self._dev.get_sensor_id()
                print(f"[TOF] sensor_id = 0x{sid:04X}")
            except Exception as exc:
                print(f"[TOF][WARN] get_sensor_id failed: {exc!r}")

            self._apply_configuration()
            with i2c_bus_lock():
                self._dev.start_ranging()

            self.backend_has_data_ready = hasattr(self._dev, "check_for_data_ready")
            self.is_open = True

            print(
                "[TOF] Opened successfully: "
                f"backend_module={self.backend_module}, "
                f"backend_name={self.backend_name}, "
                f"distance_mode={self.distance_mode}, "
                f"timing_budget_ms={self.timing_budget_ms}, "
                f"intermeas_ms={self.intermeas_ms}, "
                f"data_ready_support={self.backend_has_data_ready}"
            )

        except Exception as exc:
            self._dev = None
            self.backend_name = None
            self.backend_module = None
            self.backend_has_data_ready = False
            self.is_open = False
            raise RuntimeError(f"Failed to initialize ToF sensor backend: {exc}") from exc

    def _map_distance_mode(self, mode: str) -> int:
        mode = mode.lower()
        if mode == "short":
            return 1
        if mode == "medium":
            return 2
        if mode == "long":
            return 2
        return 1

    def _apply_configuration(self) -> None:
        if self._dev is None:
            raise RuntimeError("ToF device is not initialized.")

        try:
            with i2c_bus_lock():
                self._dev.set_distance_mode(self._map_distance_mode(self.distance_mode))
        except Exception as exc:
            print(f"[TOF][WARN] set_distance_mode failed: {exc!r}")

        try:
            with i2c_bus_lock():
                self._dev.set_inter_measurement_in_ms(int(self.intermeas_ms))
        except Exception as exc:
            print(f"[TOF][WARN] set_inter_measurement_in_ms failed: {exc!r}")

        try:
            with i2c_bus_lock():
                self._dev.set_timing_budget_in_ms(int(self.timing_budget_ms))
        except Exception as exc:
            print(f"[TOF][WARN] set_timing_budget_in_ms failed: {exc!r}")

    # Internal read helpers

    def _require_open(self) -> None:
        if not self.is_open or self._dev is None:
            raise RuntimeError("ToF sensor is not open.")

    def _data_ready_poll(self) -> bool:
        if self._dev is None:
            return False

        try:
            if hasattr(self._dev, "check_for_data_ready"):
                with i2c_bus_lock():
                    return bool(self._dev.check_for_data_ready())
        except Exception:
            return False

        return False

    def _clear_int(self) -> None:
        if self._dev is None:
            return
        try:
            if hasattr(self._dev, "clear_interrupt"):
                with i2c_bus_lock():
                    self._dev.clear_interrupt()
        except Exception:
            pass

    def _read_raw_mm(self) -> Optional[float]:
        self._require_open()

        if hasattr(self._dev, "get_distance"):
            with i2c_bus_lock():
                d = self._dev.get_distance()
        else:
            raise RuntimeError("ToF backend does not expose a supported distance read method.")

        if d is None:
            return None

        try:
            value = float(d)
        except Exception as exc:
            raise RuntimeError(f"ToF distance value is not numeric: {d!r}") from exc

        if value != value:  # NaN check
            return None

        if value <= 0:
            return None

        return value

    # Public reads

    def read_mm(self) -> float:
        """
        Immediate raw distance read.
        Raises if measurement is unavailable.
        """
        value = self._read_raw_mm()
        if value is None:
            raise RuntimeError("ToF measurement unavailable.")
        return value

    def read_mm_synced(self) -> float:
        """
        Wait for data-ready if supported, then read one value.
        Raises on timeout or unavailable measurement.
        """
        value, _meta = self.read_mm_synced_with_meta()
        return value

    def read_mm_synced_with_meta(self) -> Tuple[float, Dict[str, Any]]:
        """
        Synchronous read with compact metadata.
        """
        self._require_open()

        ready_wait_s = 0.0

        if self.backend_has_data_ready:
            t0 = time.time()
            ready = self._data_ready_poll()

            while not ready:
                ready_wait_s = time.time() - t0
                if ready_wait_s >= self.ready_timeout_s:
                    raise RuntimeError(
                        f"ToF data-ready timeout after {self.ready_timeout_s:.3f} s"
                    )
                time.sleep(TOF_READY_POLL_STEP_S)
                ready = self._data_ready_poll()
        else:
            time.sleep(max(0.0, self.intermeas_ms / 1000.0))
            ready_wait_s = max(0.0, self.intermeas_ms / 1000.0)

        value = self._read_raw_mm()
        self._clear_int()

        if value is None:
            raise RuntimeError("ToF synchronous measurement unavailable.")

        meta = {
            "backend_module": self.backend_module,
            "backend_name": self.backend_name,
            "data_ready_used": bool(self.backend_has_data_ready),
            "ready_wait_s": float(ready_wait_s),
            "value_mm": float(value),
        }
        return float(value), meta

    def debug_raw_reads(self, n: int = 20, delay_s: float = 0.2) -> List[Dict[str, Any]]:
        """
        Low-level diagnostic read loop.

        This deliberately avoids the median wrapper so you can see:
        - data_ready
        - raw distance
        - range status
        - direct backend errors
        """
        self._require_open()

        records: List[Dict[str, Any]] = []

        for i in range(1, int(n) + 1):
            rec: Dict[str, Any] = {
                "i": int(i),
                "data_ready": None,
                "distance_mm": None,
                "range_status": None,
                "error": None,
            }

            try:
                if hasattr(self._dev, "check_for_data_ready"):
                    try:
                        with i2c_bus_lock():
                            rec["data_ready"] = bool(self._dev.check_for_data_ready())
                    except Exception as exc:
                        rec["data_ready"] = f"ERR: {exc}"

                if hasattr(self._dev, "get_distance"):
                    try:
                        with i2c_bus_lock():
                            d = self._dev.get_distance()
                        rec["distance_mm"] = None if d is None else float(d)
                    except Exception as exc:
                        rec["error"] = f"get_distance failed: {exc}"

                if hasattr(self._dev, "get_range_status"):
                    try:
                        with i2c_bus_lock():
                            rec["range_status"] = self._dev.get_range_status()
                    except Exception as exc:
                        rec["range_status"] = f"ERR: {exc}"

                self._clear_int()

            except Exception as exc:
                rec["error"] = str(exc)

            print(
                f"[TOF-DBG] {rec['i']:02d} "
                f"ready={rec['data_ready']} "
                f"distance={rec['distance_mm']} "
                f"status={rec['range_status']} "
                f"error={rec['error']}"
            )

            records.append(rec)
            time.sleep(float(delay_s))

        return records

    def read_mm_median(self) -> float:
        """
        Read multiple synchronized samples and return median distance in mm.
        Raises if no valid samples are available.
        """
        value, _meta = self.read_mm_median_with_meta()
        return value

    def read_mm_median_with_meta(self) -> Tuple[float, Dict[str, Any]]:
        """
        Read multiple synchronized samples and return:
        - median value
        - compact metadata with raw sample list and valid sample count
        """
        self._require_open()

        raw_samples: List[Optional[float]] = []
        valid_samples: List[float] = []
        sample_errors: List[Optional[str]] = []

        sample_count = max(1, int(self.samples))

        for i in range(sample_count):
            try:
                value, _sample_meta = self.read_mm_synced_with_meta()
                raw_samples.append(float(value))
                valid_samples.append(float(value))
                sample_errors.append(None)
            except Exception as exc:
                raw_samples.append(None)
                sample_errors.append(str(exc))

            if i < sample_count - 1:
                time.sleep(max(0.0, self.sample_delay_s))

        if not valid_samples:
            raise RuntimeError(
                "ToF median read failed: no valid samples. "
                f"sample_errors={sample_errors}"
            )

        median_value = float(median(valid_samples))

        meta = {
            "backend_module": self.backend_module,
            "backend_name": self.backend_name,
            "samples_requested": int(sample_count),
            "samples_valid": int(len(valid_samples)),
            "samples_invalid": int(sample_count - len(valid_samples)),
            "raw_samples_mm": raw_samples,
            "sample_errors": sample_errors,
            "median_mm": float(median_value),
        }
        return median_value, meta

    # Close

    def close(self) -> None:
        if self._dev is None:
            self.is_open = False
            return

        try:
            if hasattr(self._dev, "stop_ranging"):
                with i2c_bus_lock():
                    self._dev.stop_ranging()
        except Exception as exc:
            print(f"[TOF][WARN] stop_ranging failed: {exc}")

        self._dev = None
        self.is_open = False
        print("[TOF] Closed.")
