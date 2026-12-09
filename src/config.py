"""Project-wide constants (paths, seed, column names).

Owner: Romain CAILLET (Module 1 - data & preprocessing)
"""
from pathlib import Path

# Paths are relative to the repository root, so the project runs on any machine.
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
# Outputs are grouped by milestone: week2/ for Weeks 1-2 (scripts 01-03), week3/ for Week 3 (scripts 04-05),
# week4/ for Week 4 (scripts 06-07: frozen model and single holdout evaluation).
FIG_DIR = ROOT / "figures" / "week2"
RES_DIR = ROOT / "results" / "week2"
FIG_W3_DIR = ROOT / "figures" / "week3"
RES_W3_DIR = ROOT / "results" / "week3"
FIG_W4_DIR = ROOT / "figures" / "week4"
RES_W4_DIR = ROOT / "results" / "week4"

SEED = 42          # single seed used everywhere (split, CV, models)
TEST_SIZE = 0.20   # 80 / 20 stratified hold-out, test set locked until week 4

TARGET = "Machine failure"
ID_COLS = ["UDI", "Product ID"]                 # identifiers: dropped
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # NEVER inputs (leakage)
CAT_COLS = ["Type"]
RAW_NUM_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
