#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shoulder_calibrate_portable.py — Shoulder için µs/mm kalibrasyonu (iki yönlü ölçüm).
Akış:
  - Arm.open → PLANT
  - D0 ölç (median)
  - Shoulder +Δpulse → Dp
  - Shoulder −Δpulse (D0'dan −Δ değil; Dp'den −2Δ ile D0-Δ hedeflenir) → Dn
  - Eğimleri hesapla ve ortala:
        k_pos = +Δpulse / (Dp - D0)
        k_neg = −Δpulse / (Dn - D0)
        SHOULDER_US_PER_MM ≈ (k_pos + k_neg) / 2
  - Eski pulse'a geri dön
"""

import time
from settings import SETTINGS
from arm import Arm
from tof_sensor import ToFSensor

DELTA_PULSE = 150          # µs — omuzda anlamlı fark görmen için öneri
PLANT_T_MS  = 1500
WAIT_S      = 0.6
SAMPLES     = 9
SAMPLE_DELAY= 0.04

def main():
    arm = Arm(port=SETTINGS["arm_port"], baud=SETTINGS["arm_baud"])
    tof = ToFSensor(distance_mode="short",
                            timing_budget_ms=50,
                            intermeas_ms=60,
                            samples=SAMPLES,
                            sample_delay_s=SAMPLE_DELAY)

    arm.open()
    print("[CAL] go PLANT...")
    arm.goto_plant_pose(time_ms=PLANT_T_MS)

    # Shoulder mevcut pulse
    p0 = arm.get_last_pulse(1)
    if p0 is None:
        raise RuntimeError("Shoulder state yok; goto_plant_pose başarısız mı?")

    time.sleep(WAIT_S)
    D0 = tof.read_mm_median()
    print(f"[CAL] D0 = {D0:.1f} mm")

    # +Δ
    p_plus = p0 + DELTA_PULSE
    print(f"[CAL] Shoulder +{DELTA_PULSE} µs → {p_plus}")
    arm.set_pulse(1, p_plus, time_ms=900)
    time.sleep(WAIT_S)
    Dp = tof.read_mm_median()
    print(f"[CAL] Dp = {Dp:.1f} mm")

    # −Δ (D0'dan −Δ hedeflemek için p_minus = p0 − DELTA_PULSE)
    p_minus = p0 - DELTA_PULSE
    print(f"[CAL] Shoulder −{DELTA_PULSE} µs → {p_minus}")
    arm.set_pulse(1, p_minus, time_ms=900)
    time.sleep(WAIT_S)
    Dn = tof.read_mm_median()
    print(f"[CAL] Dn = {Dn:.1f} mm")

    # Son olarak eski pulse'a dön
    print("[CAL] restore shoulder →", p0)
    arm.set_pulse(1, p0, time_ms=900)

    # Hesaplar
    delta_p = float(DELTA_PULSE)
    k_pos = None
    k_neg = None

    if Dp != D0:
        k_pos = (+delta_p) / (Dp - D0)   # us/mm
    if Dn != D0:
        k_neg = (-delta_p) / (Dn - D0)   # us/mm

    print("\n[CAL] ---- RESULTS ----")
    if k_pos is not None:
        print(f"k_pos (us/mm) = {k_pos:.3f}")
    else:
        print("k_pos hesaplanamadı (Dp≈D0). DELTA_PULSE'i büyütmeyi veya sensör hizasını kontrol et.")
    if k_neg is not None:
        print(f"k_neg (us/mm) = {k_neg:.3f}")
    else:
        print("k_neg hesaplanamadı (Dn≈D0).")

    if (k_pos is not None) and (k_neg is not None):
        k_avg = 0.5*(k_pos + k_neg)
        print(f"\nSHOULDER_US_PER_MM (önerilen) = {k_avg:.3f}")
        print("→ arm.py içinde:  SHOULDER_US_PER_MM =", f"{k_avg:.3f}")
    elif k_pos is not None:
        print(f"\nSHOULDER_US_PER_MM (tek yön) = {k_pos:.3f}")
    elif k_neg is not None:
        print(f"\nSHOULDER_US_PER_MM (tek yön) = {k_neg:.3f}")
    else:
        print("\n[CAL][ERR] D farkı ölçülemedi. Sensör hizasını ve DELTA_PULSE’i kontrol et.")

    tof.close()
    arm.close()
    print("\n[CAL] done.")

if __name__ == "__main__":
    main()