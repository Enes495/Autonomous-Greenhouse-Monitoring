# Autonomous greenhouse monitoring

Research software for human-supervised, plant-level RGB imaging and multimodal sensor acquisition using a Raspberry Pi, rail-guided carriage and robotic arm. This release is a portable adaptation of the supplied greenhouse implementation, not a verified byte-for-byte archive of the complete experimental deployment. See [release notes](docs/RELEASE_NOTES.md) before using it for replication or citation.

## 1. Choose an acquisition mode

| Mode | Command | Required hardware |
|---|---|---|
| Imaging only | `python run.py --mode imaging` | UVC RGB camera, rail/stepper, robotic arm, VL53L1X ToF, Raspberry Pi |
| Full system | `python run.py --mode full` | Imaging hardware plus three soil sensors/ESP32, leaf and PAR RS485 sensors, and SCD41 atmospheric sensor |

Imaging-only means **robotic imaging without environmental sensors**, not a USB-camera-only application. Both modes use the same acquisition pipeline: visual scan, stable HIT, lock, carriage targeting, arm alignment, ToF control, centre/right/left capture, quality evaluation, identity evidence and release/transition. Full mode adds the environmental sensor acquisition and atmospheric matching. Firebase is optional and never contacted by either acquisition command.

**Safety:** This is experimental, open-loop robotics software. The carriage position is inferred from commanded steps; software HOME is not a physical limit-switch measurement. Servo pulse state is commanded, not encoder-confirmed. Establish a safe physical zero, inspect all travel/arm limits, secure the robot and plant clearance, and provide an accessible emergency power cut-off. Do not operate unsupervised or run multiple motion controllers concurrently. Do not run the calibration tools while acquisition is active. Recalibrate before using a different camera, arm, rail geometry or installation. A successful static check is not a hardware safety certification.

## 2. Hardware and connections

Original installation defaults (adjust to your hardware before operating):

| Device | Interface / configuration |
|---|---|
| Raspberry Pi 4B | Linux, Python 3.13.5 |
| UVC RGB camera | camera index 0 (`/dev/video0` by default) |
| Lynxmotion AL5D / SSC-32U | `/dev/ttyUSB0`, 9600 baud |
| NEMA23 / TB6600 | BCM ENA 17, DIR 27, PUL 22; 8 steps/mm; forward DIR level 0 |
| VL53L1X | I²C, 0x29; short range, 50 ms timing budget, 60 ms intermeasurement period |
| ESP32 soil gateway | Bluetooth Classic SPP, `/dev/rfcomm0`, 115200 host serial; RS485 4800 8N1; IDs 1–3 |
| Leaf and PAR sensors | `/dev/serial0`, 4800 8N1; leaf ID 5/function 4, PAR ID 3/function 3 |
| SCD41 | I²C `/dev/i2c-1`, CO₂, temperature and relative humidity; 30 s logger |

The RS485 soil bus is separate from the leaf/PAR bus. Use appropriate RS485 transceivers, termination, common reference, and sensor/driver power supplies. Do not connect RS485 or external motor/sensor supply voltages directly to Raspberry Pi or ESP32 GPIO. GPIO numbering is BCM. The ToF driver uses the Qwiic backend and its default Linux I²C bus; the `i2c_device` setting is for the background logger and the preflight check, not an arbitrary ToF bus selector. SHT85 is not used in this release.

## 3. Installation on Raspberry Pi

Extract the release archive, open a terminal in its repository directory, and verify the Python version:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip --version
cp config.example.json config.json
```

The supplied environment reported Python 3.13.5. The requirements use the recorded direct dependency versions; platform-specific installation has not been reproduced in the release environment. If a pinned wheel is unavailable, document and validate any alternative rather than silently substituting versions. The complete reported environment is preserved in `docs/experiment_environment.txt`.

On Raspberry Pi OS, enable I²C and the serial hardware (disable the serial login console if using the UART for sensors) via `sudo raspi-config`. Reboot if prompted. Install the OS packages required by your OS for I²C, serial and camera support. A typical Debian/Raspberry Pi OS installation is:

```bash
sudo apt update
sudo apt install python3-venv i2c-tools v4l-utils bluez libgl1
```

Make sure the non-root running account has permission to access `/dev/video*`, `/dev/ttyUSB*`, `/dev/serial0`, `/dev/rfcomm0`, `/dev/i2c-*` and GPIO. Depending on your distribution, this may require membership in `video`, `dialout`, `i2c`, and `gpio` groups; log out and back in after changing membership. Check `command -v rfcomm` for full mode; if unavailable, install the distribution package that provides the BlueZ RFCOMM utility. Do not run the entire application as root to bypass permissions.

Install only the mode you intend to use:

```bash
# Imaging only
python -m pip install -r requirements-imaging.txt
# OR full system
python -m pip install -r requirements.txt
```

### Configuration

Edit `config.json`. Set the camera/serial devices, GPIO pins, calibrated steps/mm, scan and move speeds, data root, profile directory, section shifts, and operator/greenhouse identifier. Relative paths are resolved relative to the repository. Default data root is `~/greenhouse_data`; the two modes use separate data and runtime-state directories. The controller has the original three-section geometry and section-2 reversal logic; changes to layout require validation. Use a new profile directory for a new installation rather than assuming the supplied learned transitions fit it.

Other research parameters remain in the original modules rather than being silently changed: `arm.py` (pulse ranges and poses), `center_and_shoot_test.py` (segmentation, lock, alignment, ToF and final capture), `carriage_targeting.py`, `carriage_release.py`, `plant_catcher.py`, `side_view_controller.py`, `quality_gate.py`, and the identity and transition controllers. The supplied runtime opens the camera using its existing/default analysis mode; the release does **not** enforce a new analysis resolution. Check the actual camera mode with `v4l2-ctl --device=/dev/video0 --all` and validate it before a session.

To use a different config file, pass `--config /path/to/config.json` to `run.py`; for other commands set `GREENHOUSE_CONFIG` to the absolute path. Use the same config for acquisition and background services. The default `config.json` is ignored by Git.

## 4. Additional setup for full mode

### ESP32 firmware

Open `firmware/esp32_soil/esp32_soil.ino` in Arduino IDE, install the ESP32 Arduino board support, and select a board supporting **Bluetooth Classic SPP** (e.g. original ESP32; do not assume ESP32-S3/C3 supports SPP). Flash only after verifying board, pin mapping and sensor datasheet. RX2=16, TX2=17, 4800 baud; the supplied code assumes an automatically directed RS485 transceiver (`USE_DIR_CTRL=false`); set this to true only for a transceiver requiring the wired DE/RE control on GPIO4. Check sensor IDs 1, 2, 3 on the soil bus. The legacy scaling function is deliberately preserved and must be verified against the sensor datasheet; see release notes.

Pair and trust the ESP32 with the Raspberry Pi using `bluetoothctl` (enable the controller, scan, pair and trust the actual device address). Use your own device MAC; no deployment-specific MAC address is included.

### Generate and install services

From the activated virtual environment, with `config.json` already edited:

```bash
python configure_services.py --esp32-mac YOUR_ESP32_MAC
```

Replace `YOUR_ESP32_MAC` with the actual six-octet Bluetooth MAC. This renders two local service files under `.local-services/`; it does not install them. Review the generated user, executable, paths and MAC before running:

```bash
sudo install -m 0644 .local-services/esp32-rfcomm.service /etc/systemd/system/
sudo install -m 0644 .local-services/greenhouse-background.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now esp32-rfcomm.service greenhouse-background.service
systemctl status esp32-rfcomm.service greenhouse-background.service
journalctl -u greenhouse-background.service -n 30 --no-pager
```

The RFCOMM service reconnects after failure, and the atmosphere service logs one record every 30 seconds. Both retain the original 10-second restart intervals. Do not overwrite existing service units without reviewing/backing up your installation. Stop an obsolete soil logger before running the full acquisition mode, because it may compete for the same RFCOMM port. The background and ToF Python modules share an I²C lock at `/tmp/greenhouse_i2c.lock`; run under the same user or ensure compatible permissions.

To stop the services: `sudo systemctl stop greenhouse-background.service esp32-rfcomm.service`. Keep the background service running through the end of the final matching window during a full session.

## 5. Calibrate and check

These scripts move physical hardware. Read their prompts and verify movement clearance first. Run from the repository root:

```bash
python -m calibration.pixel_mm_carriage_calibration_v1 --help
python -m calibration.pixel_mm_carriage_calibration_v1
python -m calibration.tof_calibration_test --help
python -m calibration.tof_calibration_test
python -m calibration.shoulder_calibrate
python -m calibration.arm_pose_roi_calibration
```

The pixel/mm tool uses a physically measured magenta marker and bidirectional rail sweeps; its scale is valid only for the measured pose, plane, distance and camera mode. The ToF tool compares physical measurements with commanded targets and repeated sensor readings. The shoulder and coupled-joint ROI tools help establish local pulse-motion mappings. Calibration output does not automatically overwrite research thresholds; review and apply the appropriate results explicitly. The arm ROI tool requires a desktop display.

Preflight and offline unit tests (no motion):

```bash
python -m unittest discover -s tests -v
python run.py --mode imaging --check
# Or, for full mode after services have started:
python run.py --mode full --check
```

The check verifies device-path and package presence, not electrical connectivity or motion. Before first acquisition, manually verify the direction of short rail movements and arm clearance in the original operator-controlled flow. A missing required device blocks the launcher.

## 6. Run acquisition

```bash
python run.py --mode imaging
# OR
python run.py --mode full
```

Review the configuration and type `START` only when the hardware is safe. The original menu then offers automatic session, manual mode, HOME, continuation from a selected plant and checkpoint recovery. Recovery and continuation rely on the actual physical carriage position; do not resume from an assumed location after loss of power. Do not treat the program's software zero as a physical limit.

Outputs are stored in `~/greenhouse_data/imaging_only/` or `~/greenhouse_data/full_system/` unless configured otherwise. Each mode has its own session/checkpoint and runtime-state files. Typical plant outputs are centre/right/left images, previews, masks and diagnostic metrics, `*_event.json`, decision and transition JSON. Full mode also writes `*_sensors.json`, plant-level Excel records and `_background/background_air_YYYYMMDD.jsonl`. Imaging-only sensor fields explicitly report `NOT_APPLICABLE` rather than fabricated successful sensor reads. Its session success counters are not directly comparable to full-system sensor completeness.

### Background matching (full mode)

The reconstructed matcher selects the nearest **valid** atmospheric record within ±60 seconds of the successful centre-capture snapshot (inclusive; 120 seconds total). CO₂, temperature and RH are taken from the same record. Exact time ties select the earlier record. Failed centre captures have no reference; no valid sample yields `NO_MATCH`. A not-yet-closed window yields `PENDING_WINDOW` unless waiting is requested. There is no interpolation or synthetic fill. The full launcher calls the matcher after normal exit of acquisition (including any remaining window wait after motion has ended); the background service must continue logging during this period.

The matcher writes `*_background_match.json` beside each event; it never overwrites immutable event JSON or historical sensor records. The event's background binding points to the derived sidecar. Original soil/leaf/PAR completeness semantics are unchanged; the atmospheric matching status is separate. If acquisition is interrupted, run matching again afterwards:

```bash
python background_matching.py --wait
```

To match a separate archive explicitly, use `--data-root /path/to/archive --include-legacy --wait`; set the correct greenhouse identifier in the config. The matcher reads the archive's `_background` JSONL files and writes only sidecars. The reconstructed implementation has not been compared against the unavailable original matching script.

## 7. Transition profiles

`profiles/` contains the six supplied installation-specific JSON profiles: V2 for the existing log-only transition validator and V3 for dynamic bridge recommendations. Both original sets are retained. The supplied V3 learning algorithm is used for new profiles; the release wrapper exports them to a **new** directory without replacing existing profiles:

```bash
python build_profiles.py --data-root "$HOME/greenhouse_data/full_system" --output-dir profiles_new
```

This uses only eligible FULL-session event records and companion release/advance records according to the original V3 rules (including the recorded explicit historical exclusion). Inspect and validate the generated profiles before setting `profiles_dir` to `profiles_new`. If V2 is absent, the log-only validator can read the V3 metric schema; the original V2 behavior is preserved when V2 is available. Do not assume a learned profile transfers to another greenhouse.

## 8. Optional Firebase sync

No credentials, personal project identifiers, or automatic cloud calls are shipped. Only if cloud transport is needed, install `requirements-cloud.txt` (the Firebase SDK version was not present in the supplied environment, so this extra is unpinned), create your own Firebase project and store its service account key **outside this repository**. Set the variables below to your own values:

```bash
python -m pip install -r requirements-cloud.txt
export GOOGLE_APPLICATION_CREDENTIALS=/secure/path/to/your-key.json
export GREENHOUSE_FIREBASE_DATABASE_URL='https://YOUR_DATABASE_URL'
export GREENHOUSE_FIREBASE_STORAGE_BUCKET='YOUR_BUCKET_NAME'
GREENHOUSE_MODE=full python greenhouse_sync.py
```

Run only with records you are authorized to upload. The optional original sync layer uploads event-derived data and selected media, writes sync sidecars, and may create token-bearing download URLs. It does not automatically upload the reconstructed atmospheric sidecar. Cloud functions were not live-tested and the core pipeline does not require them.

## 9. Repository layout

```text
run.py                         Explicit mode selection and preflight
settings.py, config.example.json
                               Installation configuration
greenhouse_main.py             Session orchestration
center_and_shoot_test.py       Supplied adaptive acquisition implementation
arm.py, motion_stepper.py      Hardware control
plant_catcher.py, quality_gate.py, tof_sensor.py
carriage_targeting.py, carriage_release.py, side_view_controller.py
section_entry_guard.py, plant_identity_validator_v1.py
smart_* / dynamic_bridge_*     Transition and identity support
profiles/                      Supplied learned JSON profiles
build_profiles.py              V3 profile export
firmware/                      ESP32 Bluetooth soil gateway
services/                      systemd templates
calibration/                   Four calibration tools
background_matching.py         Derived atmospheric matching
requirements*.txt              Mode-specific dependencies
tests/                         Offline unit tests
docs/                          Release notes and provenance
```

## 10. Publication and reuse

Review [release notes](docs/RELEASE_NOTES.md) and verify the acquisition settings against the actual reported trial before linking this release to a manuscript. This repository contains software and learned transition parameters, not the raw experimental images or complete measurement dataset. No license or manuscript DOI has been invented; obtain the appropriate author/institutional licensing decision and add the final citation before public distribution. A public GitHub repository is publicly discoverable; a private repository is not accessible merely by sharing its URL. Review the journal's code-availability requirements before choosing access settings.
