from pathlib import Path

# Paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
ZIP_FILE = PROJECT_DIR / "data" / "data.zip"
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FEATURE_FILE = PROJECT_DIR / "data" / "features.pkl"
PREDICTION_DIR = PROJECT_DIR / "data" / "predictions"
TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"

# Dataset
ZIP_ROOT = "PPG_FieldStudy"
SUBJECTS = [f"S{number}" for number in range(1, 16)]

# Sampling rates stated in the official readme.
PPG_HZ = 64
ACC_HZ = 32
ACTIVITY_HZ = 4
ECG_HZ = 700

# Sliding windows (s)
WINDOW_LENGTH_S = 8
WINDOW_SHIFT_S = 2

# Filter and spectrum
BAND_HZ = (0.5, 4.0)      # 30 to 240 bpm
FILTER_ORDER = 2
SPECTRUM_LENGTH_S = 60    # windows are zero-padded to 60 s, one point per bpm

# Spectral baselines
HR_RANGE_BPM = (40, 200)          # an estimate can only fall in this range
MOTION_TOLERANCE_BPM = 60 / WINDOW_LENGTH_S  # resolution of an 8 s window: 7.5 bpm

# Values tried for method (c). They are chosen on the training subjects only.
MOTION_THRESHOLDS_G = [0.02, 0.05, 0.1, 0.2]
ACC_PEAK_HEIGHTS = [0.3, 0.5, 0.7]
PPG_PEAK_HEIGHTS = [0.1, 0.3, 0.5]

# Memory: the current window and the 15 before it, which start up to 30 s earlier
MEMORY_WINDOWS = 30 // WINDOW_SHIFT_S + 1

# Gradient boosting
MODEL_TREES = 200
LEARNING_RATE = 0.05
MIN_WINDOWS_PER_LEAF = 100
INNER_GROUPS = 5
INNER_WINDOW_STEP = 4             # one window in four: these do not overlap
MODEL_TARGETS = ["absolute", "correction"]
MODEL_LEAVES = [7, 31]

# Reliability
RELIABILITY_LEAVES = 31
MAIN_COVERAGE = 0.8               # part of the windows that is kept

# Recalibration
MOVEMENT_CODES = [2, 3, 4, 7]     # stairs, table soccer, cycling, walking
GAP_S = 60                        # between the calibration and the evaluation

# Activity codes
ACTIVITIES = {
    0: "transition",
    1: "sitting",
    2: "stairs",
    3: "table_soccer",
    4: "cycling",
    5: "driving",
    6: "lunch",
    7: "walking",
    8: "working",
}

SEED = 42

BOOTSTRAP_SAMPLES = 10_000