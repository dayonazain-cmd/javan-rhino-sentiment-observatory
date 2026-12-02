"""Gabungkan label A, B, dan adjudikasi menjadi data/gold_standard.csv.

    python scripts/04_build_gold.py
"""
import pandas as pd

from sentimen.annotation import build_gold, load_annotator_file
from sentimen.config import ANNOT_DIR, GOLD_FILE, LABELS


def main() -> None:
    a = load_annotator_file(ANNOT_DIR / "annotator_A.xlsx")
    b = load_annotator_file(ANNOT_DIR / "annotator_B.xlsx")
    adj_path = ANNOT_DIR / "adjudikasi.xlsx"
    adj = pd.read_excel(adj_path) if adj_path.exists() else None

    gold = build_gold(a, b, adj)
    gold.to_csv(GOLD_FILE, index=False)
    print(f"Tersimpan: {GOLD_FILE} ({len(gold)} baris)\n")
    print(gold["sumber"].value_counts().to_string())
    print("\nDistribusi label:\n" + gold["label"].value_counts().reindex(LABELS, fill_value=0).to_string())
    print("\nPer periode:\n" + pd.crosstab(gold["video_period"], gold["label"]).to_string())
    if (gold["sumber"] == "tunggal").any():
        print("\nCatatan: baris 'tunggal' hanya dilabeli satu annotator. Laporkan ini di metodologi.")


if __name__ == "__main__":
    main()
