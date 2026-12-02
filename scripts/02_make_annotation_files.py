"""Buat file anotasi untuk Annotator A (semua baris) dan B (subset tumpang-tindih).

    python scripts/02_make_annotation_files.py --overlap 300
"""
import argparse

import pandas as pd

from sentimen.annotation import make_annotator_frames, write_annotation_xlsx
from sentimen.config import ANNOT_DIR, REVIEW_FILE


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap", type=int, default=300, help="jumlah komentar yang dilabeli kedua annotator")
    ap.add_argument("--force", action="store_true", help="timpa file yang sudah ada (HATI-HATI: label hilang)")
    args = ap.parse_args()

    review = pd.read_excel(REVIEW_FILE)
    a, b = make_annotator_frames(review, n_overlap=args.overlap)
    for name, df in (("annotator_A.xlsx", a), ("annotator_B.xlsx", b)):
        path = ANNOT_DIR / name
        if path.exists() and not args.force:
            print(f"SKIP {path} sudah ada (pakai --force untuk menimpa).")
            continue
        write_annotation_xlsx(df, path)
        print(f"Tersimpan: {path} ({len(df)} baris)")


if __name__ == "__main__":
    main()
