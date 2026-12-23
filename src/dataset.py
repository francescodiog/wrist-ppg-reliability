import pickle
import numpy as np
from src import config

def load_subject(subject):
    with open(config.RAW_DIR / f"{subject}.pkl", "rb") as file:
        raw = pickle.load(file, encoding="latin1")
    return {
        "ppg": np.asarray(raw["signal"]["wrist"]["BVP"], dtype=float).ravel(),
        "acc": np.asarray(raw["signal"]["wrist"]["ACC"], dtype=float),
        "ecg": np.asarray(raw["signal"]["chest"]["ECG"], dtype=float).ravel(),
        "rpeaks": np.asarray(raw["rpeaks"]).ravel().astype(int),
        "hr": np.asarray(raw["label"], dtype=float).ravel(),
        "activity": np.asarray(raw["activity"]).ravel().astype(int),
    }