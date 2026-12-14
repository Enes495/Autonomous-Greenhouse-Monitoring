"""Portable installation settings; acquisition thresholds remain in their source modules."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "data_root": "~/greenhouse_data",
    "profiles_dir": "profiles",
    "greenhouse_id": "GREENHOUSE_01",
    "operator_id": "SYSTEMD",
    "camera_index": 0,
    "arm_port": "/dev/ttyUSB0",
    "arm_baud": 9600,
    "soil_port": "/dev/rfcomm0",
    "leaf_par_port": "/dev/serial0",
    "i2c_device": "/dev/i2c-1",
    "steps_per_mm": 8.0,
    "scan_pps": 280,
    "move_pps": 400,
    "ena_pin": 17,
    "dir_pin": 27,
    "pul_pin": 22,
    "dir_fwd_is": 0,
    "num_sections": 3,
    "plants_per_section": 3,
    "section_shift_mm": {"1": 1030.0, "2": 1020.0},
}
CONFIG_PATH = Path(os.environ.get("GREENHOUSE_CONFIG", str(ROOT / "config.json"))).expanduser().resolve()
SETTINGS = dict(DEFAULTS)
if CONFIG_PATH.exists():
    supplied = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    SETTINGS.update(supplied)
elif "GREENHOUSE_CONFIG" in os.environ:
    raise FileNotFoundError(CONFIG_PATH)


def resolve_path(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


ACQUISITION_MODE = os.environ.get("GREENHOUSE_MODE", "full")
if ACQUISITION_MODE not in ("imaging", "full"):
    raise ValueError("GREENHOUSE_MODE must be imaging or full")
BASE_ROOT = resolve_path(SETTINGS["data_root"])
FULL_DATA_ROOT = BASE_ROOT / "full_system"
DATA_ROOT = FULL_DATA_ROOT if ACQUISITION_MODE == "full" else BASE_ROOT / "imaging_only"
PROFILES_DIR = resolve_path(SETTINGS["profiles_dir"])

# This implementation encodes the original three-section geometry.
if type(SETTINGS["num_sections"]) is not int or not 1 <= SETTINGS["num_sections"] <= 3:
    raise ValueError("num_sections must be 1..3; other layouts require validated controller changes")
if type(SETTINGS["plants_per_section"]) is not int or SETTINGS["plants_per_section"] < 1:
    raise ValueError("plants_per_section must be a positive integer")
if any(str(i) not in SETTINGS["section_shift_mm"] or float(SETTINGS["section_shift_mm"][str(i)]) <= 0 for i in range(1, SETTINGS["num_sections"])):
    raise ValueError("Provide a positive calibrated shift for each section transition")
