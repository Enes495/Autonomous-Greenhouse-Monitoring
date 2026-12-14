import ast
import json
import re
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import background_matching as bm
import error_codes
from smart_monitor_controller_smart_v1 import _find_transition

ROOT = Path(__file__).resolve().parents[1]
T = datetime(2026, 7, 22, 12, tzinfo=timezone.utc)


def event():
    return {"event_id": "synthetic", "plant_id": "S1P1", "greenhouse_id": "GREENHOUSE_01", "acquisition_mode": "full",
            "position_summary": {"center_capture": {"stage": "CENTER_IMAGE_CAPTURED", "timestamp": T.isoformat()}}}


def row(delta, name, valid=True):
    return {"record_id": name, "timestamp": (T + timedelta(seconds=delta)).isoformat(),
            "greenhouse_id": "GREENHOUSE_01", "service_status": "OK", "air_valid": valid,
            "air": {"co2": 500, "air_temp": 20, "air_humidity": 70}}


def isolated_functions(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, "exec"), scope)
    return scope


class MatchingTests(unittest.TestCase):
    def test_nearest_valid_both_directions(self):
        result = bm.match(event(), [row(-20, "earlier"), row(5, "invalid", False), row(10, "later")], T + timedelta(seconds=61))
        self.assertEqual(result["matched_record_id"], "later")
        self.assertEqual(result["delta_t_sec"], 10)

    def test_inclusive_boundary_and_tie(self):
        result = bm.match(event(), [row(60, "later"), row(-60, "earlier"), row(61, "out")], T + timedelta(seconds=61))
        self.assertEqual(result["matched_record_id"], "earlier")
        self.assertEqual(result["delta_t_sec"], -60)

    def test_missing_or_invalid(self):
        self.assertEqual(bm.match(event(), [row(61, "out"), row(0, "bad", False)], T + timedelta(seconds=61))["status"], "NO_MATCH")
        self.assertEqual(bm.match({}, [], T)["status"], "NO_REFERENCE")

    def test_pending(self):
        self.assertEqual(bm.match(event(), [row(0, "now")], T + timedelta(seconds=59))["status"], "PENDING_WINDOW")

    def test_manual_reference(self):
        e = event(); e["multiview_summary"] = {"center_capture_position": e.pop("position_summary")["center_capture"]}
        self.assertEqual(bm.reference_time(e), T)

    def test_sidecar_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp); (p / "_background").mkdir()
            original = p / "S1P1_event.json"; original.write_text(json.dumps(event()))
            (p / "_background/background_air_test.jsonl").write_text(json.dumps(row(10,"r"))+"\n")
            before = original.read_bytes()
            bm.match_directory(p)
            self.assertEqual(original.read_bytes(), before)
            self.assertEqual(json.loads((p / "S1P1_background_match.json").read_text())["matched_record_id"], "r")


class InterfaceTests(unittest.TestCase):
    def test_esp32_protocol_parser(self):
        scope = isolated_functions("greenhouse_sensors.py", {"_parse_soil_line"}, {"re": re})
        line = "Sensor 1 -> Moisture:35.2 %; Temp:22.4 C; EC:450 uS/cm; pH:6.5; N:25 mg/kg; P:18 mg/kg; K:30 mg/kg; | Sensor 2 -> Read ERR; | Sensor 3 -> Moisture:30; Temp:20; EC:100; pH:7; N:5; P:8; K:9; | "
        parsed = scope["_parse_soil_line"](line)
        self.assertEqual(set(parsed), {1,2,3})
        self.assertEqual(parsed[1]["soil_moisture"], 35.2)
        self.assertTrue(all(v is None for v in parsed[2].values()))
        self.assertEqual(parsed[3]["soil_k"], 9)

    def test_imaging_and_full_status(self):
        scope = dict(vars(error_codes)); scope.update(Optional=Optional, Dict=Dict, Any=Any, Path=Path, ACQUISITION_MODE="imaging")
        f = isolated_functions("greenhouse_main.py", {"build_sensor_binding_block", "resolve_final_status"}, scope)
        binding = f["build_sensor_binding_block"](None, None)
        self.assertEqual(binding["status"], "NOT_APPLICABLE")
        ctx = SimpleNamespace(sensor_binding=binding, recovery_summary={})
        self.assertEqual(f["resolve_final_status"](ctx, {"capture_phase_status":"SUCCESS"})["status"], "SUCCESS")
        scope["ACQUISITION_MODE"] = "full"
        self.assertEqual(f["build_sensor_binding_block"](None,None)["status"], "FAILED")

    def test_profile_preference_and_fallback(self):
        row_v2, path = _find_transition(ROOT / "profiles", 1, "S1P1", "S1P2")
        self.assertIsNotNone(row_v2); self.assertTrue(path.name.endswith("v2.json"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "section1_topology_v3.json"
            p.write_bytes((ROOT / "profiles" / p.name).read_bytes())
            row_v3, path = _find_transition(p.parent, 1, "S1P1", "S1P2")
            self.assertIsNotNone(row_v3); self.assertTrue(path.name.endswith("v3.json"))


if __name__ == "__main__":
    unittest.main()
