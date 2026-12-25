"""Loads the trained bundle once and serves predictions (shared by dashboard and API)."""
import gzip
import pickle
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "collab trained"
MODEL_PATH = ARTIFACTS / "models" / "car_price_model.pkl.gz"


@lru_cache(maxsize=1)
def load_bundle(path: Path = MODEL_PATH) -> dict:
    with open(path, "rb") as f:
        if f.read(2) != b"\x1f\x8b":
            raise RuntimeError("Model file is invalid. Copy car_price_model.pkl.gz from your Drive folder.")
    with gzip.open(path, "rb") as f:
        return pickle.load(f)  # only load model files you trained yourself


def predict(car: dict) -> dict:
    bundle = load_bundle()
    return bundle["predict"](bundle, car)
