"""Konstanta dan path proyek. Satu-satunya tempat untuk mengubah pengaturan global."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"

RAW_COMMENTS = DATA_DIR / "comments_raw.csv"
VIDEOS_MASTER = DATA_DIR / "videos_master_list.csv"
REVIEW_FILE = DATA_DIR / "anotasi_review.xlsx"
ANNOT_DIR = DATA_DIR / "annotasi"
GOLD_FILE = DATA_DIR / "gold_standard.csv"
EXPERIMENT_DIR = REPORT_DIR / "experiments"
MODEL_DIR = ROOT / "models"
CACHE_DIR = ROOT / ".cache"
SELECTED_MODEL_FILE = DATA_DIR / "selected_model.json"
PREDICTIONS_FILE = DATA_DIR / "predictions_all.csv"
PILOT_V1 = DATA_DIR / "arsip" / "pilot_v1_anotasi_manual.csv"

LABELS = ["Positif", "Netral", "Negatif"]
PALETTE = {"Positif": "#2ecc71", "Netral": "#95a5a6", "Negatif": "#e74c3c"}
PERIODS = ["2011-2016", "2017-2020", "2021-2023", "2024-2026"]

# Batas tahun (inklusif) tiap periode, untuk memeriksa konsistensi kolom video_period.
PERIOD_BOUNDS = {
    "2011-2016": (2011, 2016),
    "2017-2020": (2017, 2020),
    "2021-2023": (2021, 2023),
    "2024-2026": (2024, 2026),
}

RANDOM_STATE = 42

# Kolom flag opsional pada anotasi (untuk analisis sarkasme/error di tahap berikutnya).
FLAGS = ["Sarkasme", "Tidak relevan", "Bahasa asing", "Tidak jelas"]
