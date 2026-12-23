"""Paths and protocol constants. Every constant here was fixed before looking at results unless
the comment says otherwise."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
FIGURES = REPO / "figures"

# Raw data lives outside the repo (never committed). Default: ~/wesad-data, override with WESAD_DIR.
DATA_ROOT = Path(os.environ.get("WESAD_DIR", Path.home() / "wesad-data"))
WESAD_URL = "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"

# Subjects shipped in WESAD (S1 and S12 were discarded by the dataset authors: sensor malfunction).
SUBJECTS = [f"S{i}" for i in range(2, 18) if i != 12]

# Sampling rates (WESAD readme)
FS_CHEST = 700
FS_BVP = 64
FS_ACC = 32
FS_EDA = 4
FS_TEMP = 4

# Labels in the synchronised pickle (700 Hz)
LABELS = {0: "transient", 1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
STUDY_LABELS = (1, 2, 3)

# Windowing: 120 s windows (Task Force 1996: >= 2 min for LF power), 30 s step.
WIN_S = 120
STEP_S = 30
# A window is "labelled" only if every chest-label sample inside it has the same label.
LABEL_PURITY = 1.0

# PPG beat detector. Chosen on the two development subjects S2 and S3 only, among
# band {(0.5,8), (0.5,3), (0.7,3.5)} x fiducial {peak, foot} x refine {no, yes}
# (scripts/select_ppg_config.py, results/ppg_config_selection.json; ties broken by list order,
# i.e. the simpler variant without refinement). Agreement is reported for all subjects and
# separately for the 13 subjects not used in this choice.
PPG_BAND = (0.5, 8.0)
PPG_FIDUCIAL = "foot"
PPG_REFINE = False
DEV_SUBJECTS = ("S2", "S3")

# Inter-beat-interval plausibility (30..200 bpm) and successive-difference rule
IBI_MIN_S = 0.3
IBI_MAX_S = 2.0
IBI_LOCAL_DEV = 0.20      # reject IBI deviating > 20 % from the median of its 5-beat neighbourhood
HRV_MIN_COVERAGE = 0.70   # time-domain HRV needs >= 70 % of the window covered by accepted IBIs
FREQ_MIN_COVERAGE = 0.80  # LF/HF needs >= 80 % coverage and a window >= 120 s
FREQ_MIN_WIN_S = 120
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.40)
RESAMPLE_HZ = 4.0

# Motion: 1 s epochs of wrist ACC; an epoch is "moving" if the SD of |acc| exceeds this (in g).
# E4 ACC units are 1/64 g. 0.05 g was fixed a priori (typical still-wrist noise is < 0.01 g).
MOTION_EPOCH_S = 1.0
MOTION_SD_G = 0.05
E4_ACC_PER_G = 64.0

# EDA
EDA_LOWPASS_HZ = 1.0
EDA_TONIC_HZ = 0.05
SCR_MIN_AMP_US = 0.01

# Personal calibration: first 5 min of the baseline condition, excluded from evaluation.
CALIB_S = 300

SEED = 0
