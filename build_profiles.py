"""Export V3 profiles to a new directory using the supplied learning algorithm."""
import argparse
import json
from pathlib import Path
from section_topology_manager_smart_v3 import build_topology_v3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True, help="New directory; never overwrite supplied profiles")
    a = p.parse_args()
    profiles = build_topology_v3(a.data_root)
    if not profiles:
        raise SystemExit("No eligible FULL-session transitions found.")
    a.output_dir.mkdir(parents=True, exist_ok=False)
    for section, profile in profiles.items():
        path = a.output_dir / f"section{section}_topology_v3.json"
        path.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
