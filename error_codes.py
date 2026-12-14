#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# PHASE 1 ACTIVE CODES


# System / initialization

SYS_E01 = "SYS_E01"  # Camera initialization failure
SYS_E02 = "SYS_E02"  # Rail initialization failure
SYS_E03 = "SYS_E03"  # Arm initialization failure
SYS_E04 = "SYS_E04"  # ToF initialization failure
SYS_E05 = "SYS_E05"  # Soil sensor initialization failure
SYS_E06 = "SYS_E06"  # PAR sensor initialization failure
SYS_E07 = "SYS_E07"  # Storage path failure
SYS_E08 = "SYS_E08"  # Low disk space
SYS_E09 = "SYS_E09"  # Background sensor service unavailable

# Acquisition failures

ACQ_E01 = "ACQ_E01"  # Missed plant after recovery
ACQ_E02 = "ACQ_E02"  # Alignment failure
ACQ_E03 = "ACQ_E03"  # Distance alignment failure

# Candidate verification rejects

CV_R01 = "CV_R01"  # Low vegetation fraction or low mask area
CV_R02 = "CV_R02"  # Fragmented mask
CV_R03 = "CV_R03"  # Out of expected zone
CV_R04 = "CV_R04"  # Weak dominance
CV_R05 = "CV_R05"  # Unstable candidate
CV_R06 = "CV_R06"  # Shadow-dominant candidate
CV_R07 = "CV_R07"  # Low solidity

# Sensor binding and sensor read errors

SNS_E01 = "SNS_E01"  # No nearby background record
SNS_E02 = "SNS_E02"  # Background record too old
SNS_E03 = "SNS_E03"  # Background record invalid
SNS_E11 = "SNS_E11"  # Soil read failure
SNS_E12 = "SNS_E12"  # PAR read failure
SNS_E13 = "SNS_E13"  # Incomplete soil packet
SNS_E14 = "SNS_E14"  # Invalid soil range
SNS_E15 = "SNS_E15"  # Invalid PAR range
SNS_E16 = "SNS_E16"  # Leaf sensor read failure
SNS_E17 = "SNS_E17"  # Invalid leaf range or incomplete leaf packet

# Sensor binding status

SB_S01 = "SB_S01"  # Full sensor bind ok
SB_S02 = "SB_S02"  # Background match ok, event sensors partial
SB_S03 = "SB_S03"  # Background match only

SB_E01 = "SB_E01"  # Background match fail
SB_E02 = "SB_E02"  # Event sensor fail
SB_E03 = "SB_E03"  # Sensor bind partial or failed

# Multi-view status

MV_S01 = "MV_S01"  # Full valid triplet
MV_S02 = "MV_S02"  # Partial valid triplet
MV_S03 = "MV_S03"  # Center only valid
MV_S04 = "MV_S04"  # Low confidence triplet
MV_S05 = "MV_S05"  # Recapture recommended

# Plant final success status

PL_S01 = "PL_S01"  # Full success
PL_S02 = "PL_S02"  # Partial success
PL_S03 = "PL_S03"  # Recovered after retry

# Plant final failure status

PL_E01 = "PL_E01"  # Failed: no candidate
PL_E02 = "PL_E02"  # Failed: verification
PL_E03 = "PL_E03"  # Failed: alignment
PL_E04 = "PL_E04"  # Failed: distance
PL_E05 = "PL_E05"  # Failed: quality
PL_E06 = "PL_E06"  # Failed: multi-view
PL_E07 = "PL_E07"  # Failed: sensor binding
PL_E08 = "PL_E08"  # Missed plant

# I/O and persistence errors

IO_E01 = "IO_E01"  # Image write failure
IO_E02 = "IO_E02"  # Mask write failure
IO_E03 = "IO_E03"  # JSON write failure
IO_E04 = "IO_E04"  # Excel or master file update failure
IO_E05 = "IO_E05"  # Audit log write failure
IO_E06 = "IO_E06"  # Path creation failure

# RESERVED FOR PHASE 2


# Center preview / quality success

IQ_S01 = "IQ_S01"  # Center image quality ok
IQ_S02 = "IQ_S02"  # Center image usable with warning
IQ_S03 = "IQ_S03"  # Center image recaptured successfully

# Center preview / quality rejects

IQ_R01 = "IQ_R01"  # Blur
IQ_R02 = "IQ_R02"  # Too dark
IQ_R03 = "IQ_R03"  # Overexposed
IQ_R04 = "IQ_R04"  # Too small
IQ_R05 = "IQ_R05"  # Too large
IQ_R06 = "IQ_R06"  # Off-center
IQ_R07 = "IQ_R07"  # Fragmented
IQ_R08 = "IQ_R08"  # Low coverage
IQ_R09 = "IQ_R09"  # Unknown failure
IQ_R10 = "IQ_R10"  # Center plant touches ROI or image border
IQ_R11 = "IQ_R11"  # No plant detected in center preview
IQ_R12 = "IQ_R12"  # Low vegetation dominance in center preview

# RESERVED FOR PHASE 3


# Side-view quality success

SV_S01 = "SV_S01"  # Side-view quality ok
SV_S02 = "SV_S02"  # Side-view usable with warning
SV_S03 = "SV_S03"  # Side-view recaptured successfully

# Side-view rejects

SV_R01 = "SV_R01"  # Side-view blur
SV_R02 = "SV_R02"  # Side-view too dark
SV_R03 = "SV_R03"  # Side-view overexposed
SV_R04 = "SV_R04"  # Side-view too small
SV_R05 = "SV_R05"  # Side-view too large
SV_R06 = "SV_R06"  # Side-view off-center
SV_R07 = "SV_R07"  # Side-view fragmented
SV_R08 = "SV_R08"  # Side-view low coverage
SV_R09 = "SV_R09"  # Side-view unknown failure
SV_R10 = "SV_R10"  # Side-view plant touches ROI or image border
SV_R11 = "SV_R11"  # No plant detected in side-view
SV_R12 = "SV_R12"  # Low vegetation dominance in side-view

# RESERVED / OPTIONAL OPERATIONAL LAYER


# Background service errors

BG_E01 = "BG_E01"  # Continuous sensor timeout
BG_E02 = "BG_E02"  # Invalid packet
BG_E03 = "BG_E03"  # Outlier detected
BG_E04 = "BG_E04"  # Sensor unavailable
BG_E05 = "BG_E05"  # Write failure

# CODE DESCRIPTIONS

CODE_DESCRIPTIONS = {
    # System / initialization
    SYS_E01: "Camera initialization failure",
    SYS_E02: "Rail initialization failure",
    SYS_E03: "Arm initialization failure",
    SYS_E04: "ToF initialization failure",
    SYS_E05: "Soil sensor initialization failure",
    SYS_E06: "PAR sensor initialization failure",
    SYS_E07: "Storage path failure",
    SYS_E08: "Low disk space",
    SYS_E09: "Background sensor service unavailable",

    # Acquisition failures
    ACQ_E01: "Missed plant after recovery",
    ACQ_E02: "Alignment failure",
    ACQ_E03: "Distance alignment failure",

    # Candidate verification rejects
    CV_R01: "Low vegetation fraction or low mask area",
    CV_R02: "Fragmented mask",
    CV_R03: "Out of expected zone",
    CV_R04: "Weak dominance",
    CV_R05: "Unstable candidate",
    CV_R06: "Shadow-dominant candidate",
    CV_R07: "Low solidity",

    # Sensor errors
    SNS_E01: "No nearby background record",
    SNS_E02: "Background record too old",
    SNS_E03: "Background record invalid",
    SNS_E11: "Soil read failure",
    SNS_E12: "PAR read failure",
    SNS_E13: "Incomplete soil packet",
    SNS_E14: "Invalid soil range",
    SNS_E15: "Invalid PAR range",
    SNS_E16: "Leaf sensor read failure",
    SNS_E17: "Invalid leaf range or incomplete leaf packet",

    # Sensor binding status
    SB_S01: "Full sensor bind ok",
    SB_S02: "Background match ok, event sensors partial",
    SB_S03: "Background match only",
    SB_E01: "Background match fail",
    SB_E02: "Event sensor fail",
    SB_E03: "Sensor bind partial or failed",

    # Multi-view status
    MV_S01: "Full valid triplet",
    MV_S02: "Partial valid triplet",
    MV_S03: "Center only valid",
    MV_S04: "Low confidence triplet",
    MV_S05: "Recapture recommended",

    # Plant final status
    PL_S01: "Full success",
    PL_S02: "Partial success",
    PL_S03: "Recovered after retry",
    PL_E01: "Failed: no candidate",
    PL_E02: "Failed: verification",
    PL_E03: "Failed: alignment",
    PL_E04: "Failed: distance",
    PL_E05: "Failed: quality",
    PL_E06: "Failed: multi-view",
    PL_E07: "Failed: sensor binding",
    PL_E08: "Missed plant",

    # I/O and persistence
    IO_E01: "Image write failure",
    IO_E02: "Mask write failure",
    IO_E03: "JSON write failure",
    IO_E04: "Excel or master file update failure",
    IO_E05: "Audit log write failure",
    IO_E06: "Path creation failure",

    # Phase 2 reserved
    IQ_S01: "Center image quality ok",
    IQ_S02: "Center image usable with warning",
    IQ_S03: "Center image recaptured successfully",
    IQ_R01: "Blur",
    IQ_R02: "Too dark",
    IQ_R03: "Overexposed",
    IQ_R04: "Too small",
    IQ_R05: "Too large",
    IQ_R06: "Off-center",
    IQ_R07: "Fragmented",
    IQ_R08: "Low coverage",
    IQ_R09: "Unknown failure",
    IQ_R10: "Center plant touches ROI or image border",
    IQ_R11: "No plant detected in center preview",
    IQ_R12: "Low vegetation dominance in center preview",

    # Phase 3 reserved
    SV_S01: "Side-view quality ok",
    SV_S02: "Side-view usable with warning",
    SV_S03: "Side-view recaptured successfully",
    SV_R01: "Side-view blur",
    SV_R02: "Side-view too dark",
    SV_R03: "Side-view overexposed",
    SV_R04: "Side-view too small",
    SV_R05: "Side-view too large",
    SV_R06: "Side-view off-center",
    SV_R07: "Side-view fragmented",
    SV_R08: "Side-view low coverage",
    SV_R09: "Side-view unknown failure",
    SV_R10: "Side-view plant touches ROI or image border",
    SV_R11: "No plant detected in side-view",
    SV_R12: "Low vegetation dominance in side-view",

    # Optional operational layer
    BG_E01: "Continuous sensor timeout",
    BG_E02: "Invalid packet",
    BG_E03: "Outlier detected",
    BG_E04: "Sensor unavailable",
    BG_E05: "Write failure",
}


def get_code_description(code: str) -> str:
    """
    Return the human-readable description for a code.
    """
    return CODE_DESCRIPTIONS.get(code, "Unknown code")


def is_error_code(code: str) -> bool:
    """
    Return True if the code belongs to an error family.
    """
    if not code:
        return False

    return (
        code.startswith("SYS_E")
        or code.startswith("ACQ_E")
        or code.startswith("SNS_E")
        or code.startswith("SB_E")
        or code.startswith("PL_E")
        or code.startswith("IO_E")
        or code.startswith("BG_E")
    )


def is_reject_code(code: str) -> bool:
    """
    Return True if the code belongs to a reject family.
    """
    if not code:
        return False

    return (
        code.startswith("CV_R")
        or code.startswith("IQ_R")
        or code.startswith("SV_R")
    )


def is_success_code(code: str) -> bool:
    """
    Return True if the code belongs to a success/status family.
    """
    if not code:
        return False

    return (
        code.startswith("MV_S")
        or code.startswith("SB_S")
        or code.startswith("PL_S")
        or code.startswith("IQ_S")
        or code.startswith("SV_S")
    )