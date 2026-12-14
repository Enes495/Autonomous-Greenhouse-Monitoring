"""Select an acquisition mode before importing hardware modules."""
import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("imaging", "full"))
    parser.add_argument("--config", type=Path, help="Override config.json")
    parser.add_argument("--check", action="store_true", help="Print configuration and check device paths; no hardware motion")
    args = parser.parse_args()
    os.environ["GREENHOUSE_MODE"] = args.mode
    if args.config:
        os.environ["GREENHOUSE_CONFIG"] = str(args.config.expanduser().resolve())
    from settings import SETTINGS, DATA_ROOT, PROFILES_DIR
    print(f"Mode: {args.mode}\nData: {DATA_ROOT}\nProfiles: {PROFILES_DIR}")
    devices = [SETTINGS["arm_port"], SETTINGS["i2c_device"], f"/dev/video{SETTINGS['camera_index']}"]
    if args.mode == "full":
        devices += [SETTINGS["soil_port"], SETTINGS["leaf_par_port"]]
    missing = [p for p in devices if not Path(p).exists()]
    if missing:
        print("Missing device paths: " + ", ".join(missing))
    if args.check:
        import importlib.util
        names = ["cv2", "numpy", "serial", "RPi.GPIO", "qwiic_vl53l1x"]
        if args.mode == "full":
            names += ["openpyxl", "sensirion_i2c_driver", "sensirion_i2c_scd"]
        unavailable = []
        for name in names:
            try:
                if importlib.util.find_spec(name) is None:
                    unavailable.append(name)
            except (ImportError, ModuleNotFoundError):
                unavailable.append(name)
        print("Missing modules:", unavailable)
        print("Static device/module presence only; no hardware test performed.")
        return int(bool(missing or unavailable))
    if missing:
        raise SystemExit("Connect/configure the required devices first.")
    print("WARNING: live hardware. Verify physical rail zero, travel clearance, arm pose, wiring, and an accessible emergency power cut-off.")
    print("Keep people clear of all moving parts. Do not run another motion controller concurrently.")
    if input("Type START to enable the acquisition menu: ").strip() != "START":
        return 0
    from greenhouse_main import main as acquisition_main
    acquisition_main()
    if args.mode == "full":
        from background_matching import match_directory
        match_directory(DATA_ROOT, wait=True, greenhouse_id=SETTINGS["greenhouse_id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
