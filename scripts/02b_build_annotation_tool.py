"""Buat alat anotasi HTML untuk annotator A dan B (dibuka langsung di browser, offline).

    python scripts/02b_build_annotation_tool.py
"""
import pandas as pd

from sentimen.annotation_tool import build_tool_html
from sentimen.config import ANNOT_DIR


def main() -> None:
    for who in ("A", "B"):
        xlsx = ANNOT_DIR / f"annotator_{who}.xlsx"
        if not xlsx.exists():
            print(f"SKIP: {xlsx} belum ada (jalankan scripts/02_make_annotation_files.py)")
            continue
        out = build_tool_html(pd.read_excel(xlsx), who, ANNOT_DIR / f"alat_anotasi_{who}.html")
        print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
