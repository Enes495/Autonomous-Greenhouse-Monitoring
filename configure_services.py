"""Render local systemd units without installing or starting them."""
import argparse
import getpass
import re
import sys
from pathlib import Path
from settings import ROOT, CONFIG_PATH, FULL_DATA_ROOT, SETTINGS


def quote(value):
    value = str(value)
    if any(c in value for c in ('\n', '\r', '\x00')):
        raise ValueError("Invalid systemd path")
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%') + '"'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esp32-mac", required=True, help="Paired ESP32 Bluetooth Classic MAC address")
    args = parser.parse_args()
    if not re.fullmatch(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}", args.esp32_mac):
        parser.error("Invalid MAC address")
    if SETTINGS["soil_port"] != "/dev/rfcomm0":
        parser.error("The supplied RFCOMM service uses /dev/rfcomm0. Adjust the service manually for other ports.")
    if not CONFIG_PATH.is_file():
        parser.error("Copy config.example.json to config.json and check the settings first.")
    output = ROOT / ".local-services"
    output.mkdir(exist_ok=True)
    substitutions = {
        "@USER@": getpass.getuser(), "@ROOT@": quote(ROOT),
        "@PYTHON@": quote(sys.executable), "@SCRIPT@": quote(ROOT / "greenhouse_background_service.py"),
        "@CONFIG_ENV@": quote(f"GREENHOUSE_CONFIG={CONFIG_PATH}"), "@MAC@": args.esp32_mac.upper(),
    }
    for template in sorted((ROOT / "services").glob("*.service.in")):
        rendered = template.read_text(encoding="utf-8")
        for key, val in substitutions.items():
            rendered = rendered.replace(key, val)
        path = output / template.name.removesuffix(".in")
        path.write_text(rendered, encoding="utf-8")
        print(path)
    print("No system services were installed or started.")
    print("Background output:", FULL_DATA_ROOT / "_background")


if __name__ == "__main__":
    main()
