# Release notes — repository adaptation V1

## Provenance and scope

The primary supplied acquisition sources are `greenhouse_main_test(8).py` (renamed `greenhouse_main.py`) and `center_and_shoot_test(9).py` (canonicalized to `center_and_shoot_test.py`). `source_mapping.json` lists all retained Python source names and SHA-256 hashes of the supplied originals. These were selected because they contain the advanced carriage, adaptive acquisition, identity and transition modules. Their correspondence to the final manuscript experiment has not been independently verified. Original files were not modified.

The release preserves numerical acquisition thresholds and geometry defaults from the supplied sources. It does not silently substitute previously discussed calibration values. The supplied profiles are copied byte-for-byte. New integration code is explicitly marked; this archive is not a claim that these new adapters were run during the experiment.

## Important unresolved experiment-version differences

| Parameter | Supplied runtime source (retained) | Earlier project values to verify against original experimental records |
|---|---|---|
| ToF target | 300 mm ±30 mm | 380 or 450 mm, depending on protocol |
| Pixel-to-mm X/Y proxy | 0.35 | Horizontal calibration estimate 0.6016808; not necessarily the same physical proxy |
| Final stored centre and side frame request | 1920×1080 at 15 fps | 3280×2464 at 5 fps |
| Carriage targeting cumulative correction limit | 90 mm | 75 mm |
| Analysis camera mode | Existing camera mode; no forced 640×480/30 in the selected launcher | Earlier project notes mention 640×480 at 30 fps |

The right value for the publication cannot be inferred from recency of a file name. Verify against the exact Raspberry Pi deployment, experimental event logs and calibration records before publishing or describing the archive as the experimental version. No value in this table has been changed to resolve these discrepancies.

## Changes made for distribution

- Normalized file names, removed decorative separator comments and stale commented local path alternatives, removed the redundant actuating demo entry point, and kept meaningful scientific and safety comments. Original internal phase/version labels remain where they are part of the source schema.
- Added explicit imaging/full mode launcher, preflight and operator confirmation, installation settings, data-path portability, mode-specific output directories, and status handling. Imaging-only disables environmental acquisition without misrepresenting skipped sensors as successful. The full-mode original sensor status policy is retained; background completeness is reported separately.
- Added reconstructed background matching with a symmetric ±60-second window confirmed by the author. Selected the successful centre-capture snapshot as the UTC reference, used earlier samples for exact ties, and wrote sidecars to preserve immutable event and sensor records. The original unavailable matching code is not claimed to have been recovered. This is a post-acquisition reconstruction rather than a change to historical metrics.
- Added V3 profile export entry point. Retained both supplied profile sets because the legacy validator originally reads V2 and the bridge uses V3. Added V3 fallback for the log-only validator only when the requested V2 file does not exist. Historical V3 exclusion rules remain unchanged.
- Added systemd service templates and rendering helper with local user, paths and Bluetooth MAC. Preserved service commands and restart timing; omitted the real deployment address. SCD41 supplies atmospheric CO₂, temperature and RH; no SHT85 driver is required.
- Added the second supplied ESP32 firmware (Bluetooth, three sensors). Hardened the receive buffer and rejected incomplete register responses instead of returning zero-filled measurements. Preserved original hardware pins, protocol, command names, IDs, timeout, inter-sensor delay and `scale10or100` conversion. This legacy value-dependent scaling is a scientific risk and differs from the separately supplied direct USB-RS485 logger. Sensor datasheet verification is required before changing scaling. Temperature signedness should also be checked against the exact register map. No hardware/firmware test or proof of exact historical firmware version is available.
- Corrected the shoulder calibration script's `Arm` constructor and method keyword arguments to match the supplied `arm.py`. Other calibration logic and numerical defaults are retained. All calibration tools require safe operator-supervised hardware testing.
- Optional Firebase transport retained but sanitized: removed deployment-specific project endpoints and credential paths, fixed initially-true initialization flag, and supplied environment-based configuration. No live upload was performed. Firebase SDK version is not recorded; it remains an optional unpinned dependency. Firebase is not required by acquisition.
- Preserved original dependency snapshot; split direct installation requirements by mode. The release was not installed on the Raspberry Pi, and OS package availability was not independently verified.

## Excluded from the archive

Superseded acquisition entry points (`greenhouse_main.py` older source, `center_and_shoot.py`, `center_test.py`), the redundant background service copy, standalone ToF diagnostic, standalone continuous soil-only loggers (Bluetooth and temporary direct USB-RS485), destructive Firebase plant-ID migration, Windows-specific profile export manifests, source-private deployment credentials, private data and generated caches. The soil-only loggers are not needed by either requested acquisition mode; the full pipeline uses `greenhouse_sensors.py` for event-driven soil collection. No raw experimental dataset or personal system credentials are included.

## Verification and limitations

Static Python parsing and compilation were performed in Python 3.13.5. Sixteen retained source modules were AST-identical to their supplied originals, and all 73 retained top-level acquisition functions were AST-identical. All six profile JSONs were byte-identical. Nine offline tests passed, covering matcher behavior, parser protocol, mode status and V2/V3 profile lookup. No GPIO/servo movement, camera acquisition, I²C/RS485 communication, ESP32 compilation/flashing, complete dependency installation, systemd start, cloud upload, or physical safety test was performed. These tests do not establish performance equivalence to the manuscript. The current package should be treated as a review candidate until validated on hardware and against the experiment records.

No license has been chosen without authorization. Before public release, the authors should verify rights, license and citation information, and rotate the previously shared Firebase key (not included here).
