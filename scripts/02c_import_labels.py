"""Masukkan label hasil ekspor alat anotasi ke file Excel annotator.

    python scripts/02c_import_labels.py --annotator A --csv ~/Downloads/label_annotator_A.csv
"""
import argparse
from pathlib import Path

from sentimen.annotation_tool import import_labels
from sentimen.config import ANNOT_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", required=True, choices=["A", "B"])
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--force", action="store_true", help="timpa sel Excel yang sudah terisi dengan nilai berbeda")
    args = ap.parse_args()

    xlsx = ANNOT_DIR / f"annotator_{args.annotator}.xlsx"
    stats = import_labels(xlsx, args.csv, force=args.force)
    print(f"{xlsx.name}: {stats['diisi']} label baru diisi, {stats['sama']} sudah sama, "
          f"{stats['ditimpa']} ditimpa, {stats['bentrok']} bentrok (dilewati).")
    if stats["bentrok"]:
        print("Ada isian Excel yang berbeda dengan CSV. Pakai --force jika CSV yang benar.")


if __name__ == "__main__":
    main()
