from pathlib import Path

# Paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
ZIP_FILE = PROJECT_DIR / "data" / "data.zip"
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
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