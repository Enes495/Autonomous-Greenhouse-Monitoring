#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
greenhouse_sensors.py

Purpose:
- Read Phase 1 event-driven plant sensors only.
- Save sensor data for each plant into:
      .../section{n}/S{n}P{m}/
- Produce:
      S{n}P{m}_{ts_tag}_sensors.json
      S{n}P{m}_sensors_master.xlsx

Phase 1 architecture:
- This module reads event-driven plant sensors only:
    * soil
    * leaf humidity / leaf temperature
    * PAR
- Continuous background sensors are NOT handled here.
- Atmospheric matching is handled by background_matching.py after acquisition.
- Final immutable event JSON is written by greenhouse_main.py.

Excel note:
- Excel output is auxiliary only.
- It is not the truth source.
- Failure to write Excel must not invalidate acquisition truth.
"""

import json
import datetime as dt
from pathlib import Path
import time
import re
import zipfile

from settings import SETTINGS
import serial
from serial.serialutil import SerialException
from openpyxl import Workbook, load_workbook

# HELPERS

def make_plant_id(section_id: int, plant_index: int) -> str:
    return f"S{section_id}P{plant_index}"


def _append_row_to_master_excel(excel_path: Path, flat_row: dict):
    excel_path = Path(excel_path)

    if excel_path.exists():
        try:
            wb = load_workbook(excel_path)
        except zipfile.BadZipFile:
            ts = time.strftime("%Y%m%d_%H%M%S")
            bad = excel_path.with_suffix(excel_path.suffix + f".corrupt_{ts}")
            excel_path.rename(bad)
            print(f"[SENSORS][WARN] Corrupt master xlsx quarantined -> {bad}")
            wb = Workbook()

        ws = wb.active
        header_cells = ws[1]
        headers = [cell.value for cell in header_cells]

        for key in flat_row.keys():
            if key not in headers:
                headers.append(key)
                ws.cell(row=1, column=len(headers)).value = key

        row_values = [flat_row.get(col, None) for col in headers]
        ws.append(row_values)
    else:
        wb = Workbook()
        ws = wb.active
        headers = list(flat_row.keys())
        ws.append(headers)
        ws.append([flat_row[k] for k in headers])

    wb.save(str(excel_path))
    print(f"[SENSORS] Plant master Excel updated: {excel_path}")

# SOIL (ESP32 / Bluetooth / "SOIL" output)

BT_PORT = SETTINGS["soil_port"]
BT_BAUD = 115200
BT_TIMEOUT = 5.0


def _parse_soil_line(line: str):
    sensors = {}
    parts = [p.strip() for p in line.split("|") if p.strip()]

    for part in parts:
        match = re.match(r"Sensor\s+(\d+)\s*->\s*(.*)", part)
        if not match:
            continue

        sensor_id = int(match.group(1))
        rest = match.group(2)

        data = {
            "soil_moisture": None,
            "soil_temp": None,
            "soil_ec": None,
            "soil_ph": None,
            "soil_n": None,
            "soil_p": None,
            "soil_k": None,
        }

        for chunk in rest.split(";"):
            chunk = chunk.strip()
            if not chunk or ":" not in chunk:
                continue

            key, value = chunk.split(":", 1)
            key = key.strip()
            value = value.strip()

            try:
                number = float(value.split()[0])
            except Exception:
                continue

            key_lower = key.lower()
            if key_lower.startswith("moisture"):
                data["soil_moisture"] = number
            elif key_lower.startswith("temp"):
                data["soil_temp"] = number
            elif key.upper().startswith("EC"):
                data["soil_ec"] = number
            elif key_lower.startswith("ph"):
                data["soil_ph"] = number
            elif key == "N":
                data["soil_n"] = number
            elif key == "P":
                data["soil_p"] = number
            elif key == "K":
                data["soil_k"] = number

        sensors[sensor_id] = data

    return sensors


def _read_soil_for_section(section_id: int) -> dict:
    if section_id not in (1, 2, 3):
        raise ValueError("section_id must be 1, 2, or 3")

    target_sensor = section_id

    with serial.Serial(BT_PORT, BT_BAUD, timeout=BT_TIMEOUT) as ser:
        for command in ["PING", "ID?"]:
            ser.write((command + "\n").encode())
            ser.flush()
            time.sleep(0.5)
            _ = ser.readline().decode(errors="ignore").strip()

        ser.write(("SOIL\n").encode())
        ser.flush()
        time.sleep(1.0)
        line = ser.readline().decode(errors="ignore").strip()

    if not line:
        raise RuntimeError("SOIL response is empty")

    all_sensors = _parse_soil_line(line)
    if target_sensor not in all_sensors:
        raise RuntimeError(f"SOIL output does not contain Sensor {target_sensor}")

    raw = all_sensors[target_sensor]
    soil = {
        "soil_temp": raw["soil_temp"],
        "soil_moist": raw["soil_moisture"],
        "soil_ec": raw["soil_ec"],
        "soil_ph": raw["soil_ph"],
        "soil_n": raw["soil_n"],
        "soil_p": raw["soil_p"],
        "soil_k": raw["soil_k"],
    }

    print(f"[SOIL] Section {section_id} -> Sensor {target_sensor}: {soil}")
    return soil

# DEFAULT BLOCKS

def _default_soil():
    return {
        "soil_temp": None,
        "soil_moist": None,
        "soil_ec": None,
        "soil_ph": None,
        "soil_n": None,
        "soil_p": None,
        "soil_k": None,
    }


def _default_leaf_par():
    return {
        "leaf_temp": None,
        "leaf_rh": None,
        "par_wm2": None,
        "par_umol": None,
    }

# LEAF + PAR (RS485)

def _crc16_modbus(data: bytes) -> bytes:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if (crc & 1) else (crc >> 1)
    return bytes([crc & 0xFF, (crc >> 8) & 0xFF])


def _req(addr: int, fn: int, reg: int, count: int = 1) -> bytes:
    frame = bytes([
        addr,
        fn,
        (reg >> 8) & 0xFF,
        reg & 0xFF,
        (count >> 8) & 0xFF,
        count & 0xFF,
    ])
    return frame + _crc16_modbus(frame)


def _drain(ser: serial.Serial, silent_ms=200):
    ser.reset_input_buffer()
    last = time.monotonic()

    while True:
        waiting = ser.in_waiting
        if waiting:
            ser.read(waiting)
            last = time.monotonic()

        if (time.monotonic() - last) * 1000 >= silent_ms:
            break

        time.sleep(0.01)


def _read_u16(ser: serial.Serial, addr: int, fn: int, reg: int, timeout=1.3, tries=2):
    for _ in range(tries):
        ser.timeout = timeout
        _drain(ser, 150)
        ser.write(_req(addr, fn, reg, 1))
        ser.flush()

        resp = ser.read(7)
        if (
            len(resp) == 7
            and resp[0] == addr
            and resp[1] == fn
            and resp[2] == 0x02
            and _crc16_modbus(resp[:-2]) == resp[-2:]
        ):
            return (resp[3] << 8) | resp[4]

        time.sleep(0.08)

    return None


RS485_PORT = SETTINGS["leaf_par_port"]
RS485_BAUD = 4800

LEAF_ID, LEAF_FN = 5, 0x04
REG_LEAF_WET = 0x0000
REG_LEAF_TMP = 0x0001
LEAF_WET_SCALE = 10.0
LEAF_TEMP_SCALE = 10.0

PAR_ID, PAR_FN, PAR_REG = 3, 0x03, 0x0000
PAR_TO_UMOL = 4.57


def _read_leaf_par_block() -> dict:
    with serial.Serial(
        RS485_PORT,
        RS485_BAUD,
        bytesize=8,
        parity=serial.PARITY_NONE,
        stopbits=1,
        timeout=1.5,
    ) as ser:
        wet_raw = _read_u16(ser, LEAF_ID, LEAF_FN, REG_LEAF_WET, timeout=1.5, tries=3)
        temp_raw = _read_u16(ser, LEAF_ID, LEAF_FN, REG_LEAF_TMP, timeout=1.5, tries=3)

        leaf_rh = (wet_raw / LEAF_WET_SCALE) if wet_raw is not None else None
        leaf_temp = (temp_raw / LEAF_TEMP_SCALE) if temp_raw is not None else None

        print(f"[LEAF] raw_wet={wet_raw} raw_tmp={temp_raw} -> wet={leaf_rh} tmp={leaf_temp}")

        time.sleep(0.5)

        par_raw = _read_u16(ser, PAR_ID, PAR_FN, PAR_REG, timeout=1.5, tries=3)
        par_wm2 = float(par_raw) if par_raw is not None else None
        par_umol = par_wm2 * PAR_TO_UMOL if par_wm2 is not None else None

    data = {
        "leaf_rh": leaf_rh,
        "leaf_temp": leaf_temp,
        "par_wm2": par_wm2,
        "par_umol": par_umol,
    }
    print(f"[LEAF+PAR] {data}")
    return data

# EVENT-DRIVEN SENSOR READ (PHASE 1)

def _read_event_sensors_phase1(section_id: int):
    """
    Phase 1 event-only sensor read.

    This is NOT the final sensor architecture.
    Continuous background sensors and matching are handled outside this module.

    Reads:
    - soil
    - leaf
    - PAR
    """
    try:
        soil = _read_soil_for_section(section_id)
    except SerialException as exc:
        print(f"[SOIL][WARN] Soil sensor serial open failed: {exc}")
        soil = _default_soil()
    except Exception as exc:
        print(f"[SOIL][ERR] Soil read failed: {type(exc).__name__}: {exc}")
        soil = _default_soil()

    try:
        leaf_par = _read_leaf_par_block()
    except Exception as exc:
        print(f"[LEAF+PAR][ERR] Leaf/PAR read failed: {type(exc).__name__}: {exc}")
        leaf_par = _default_leaf_par()

    leaf = {
        "leaf_temp": leaf_par.get("leaf_temp"),
        "leaf_rh": leaf_par.get("leaf_rh"),
    }
    par = {
        "par_wm2": leaf_par.get("par_wm2"),
        "par_umol": leaf_par.get("par_umol"),
    }

    sensor_status = {
        "soil_ok": all(value is not None for value in soil.values()) if soil else False,
        "leaf_ok": all(value is not None for value in leaf.values()) if leaf else False,
        "par_ok": all(value is not None for value in par.values()) if par else False,
    }

    return soil, leaf, par, sensor_status

# PUBLIC ENTRY POINT

def collect_sensors(
    section_id: int,
    plant_index: int,
    ts_tag: str,
    plant_dir: Path,
    image_artifacts: dict,
):
    """
    Read Phase 1 event-driven plant sensors and save:
    - sensors JSON
    - plant-level master Excel

    Parameters:
    - section_id: numeric section index
    - plant_index: numeric plant index inside the section
    - ts_tag: event timestamp tag
    - plant_dir: directory for plant artifacts
    - image_artifacts: image artifact mapping (center/right/left/roi_debug)

    Returns:
        payload, json_path, excel_path
    """
    plant_str = make_plant_id(section_id, plant_index)

    plant_dir = Path(plant_dir)
    plant_dir.mkdir(parents=True, exist_ok=True)

    soil, leaf, par, sensor_status = _read_event_sensors_phase1(section_id)
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()

    image_info = {}
    for label, path_value in image_artifacts.items():
        if path_value:
            path_obj = Path(path_value)
            image_info[label] = {
                "id": path_obj.stem,
                "path": str(path_obj),
            }
        else:
            image_info[label] = {
                "id": None,
                "path": None,
            }

    payload = {
        "section_id": section_id,
        "plant_index": plant_index,
        "plant_id": plant_str,
        "timestamp": timestamp,
        "ts_tag": ts_tag,
        "sensor_mode": "PHASE_1_EVENT_ONLY",
        "background_match": {
            "implemented": True,
            "status": "DEFERRED_TO_SIDECAR",
            "sidecar_name": f"{plant_str}_{ts_tag}_background_match.json",
        },
        "sensor_status": sensor_status,
        "soil": soil,
        "leaf": leaf,
        "par": par,
        "images": image_info,
    }

    json_path = plant_dir / f"{plant_str}_{ts_tag}_sensors.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(f"[SENSORS] JSON saved: {json_path}")

    excel_path = plant_dir / f"{plant_str}_sensors_master.xlsx"
    try:
        flat = {
            "section_id": section_id,
            "plant_index": plant_index,
            "plant_id": plant_str,
            "timestamp": timestamp,
            "ts_tag": ts_tag,
            "sensor_mode": "PHASE_1_EVENT_ONLY",
            "soil_ok": sensor_status["soil_ok"],
            "leaf_ok": sensor_status["leaf_ok"],
            "par_ok": sensor_status["par_ok"],
            **{f"soil_{key}": value for key, value in soil.items()},
            **{f"leaf_{key}": value for key, value in leaf.items()},
            **{f"par_{key}": value for key, value in par.items()},
        }

        for label, info in image_info.items():
            flat[f"img_{label}_id"] = info["id"]
            flat[f"img_{label}_path"] = info["path"]

        _append_row_to_master_excel(excel_path, flat)

    except Exception as exc:
        print(f"[SENSORS][WARN] Excel save failed ({type(exc).__name__}): {exc}")
        excel_path = None

    return payload, json_path, excel_path