"""Hitung kesepakatan A vs B, tulis laporan, dan buat file adjudikasi.

    python scripts/03_agreement.py
"""
from sentimen.annotation import agreement, disagreements, load_annotator_file, write_annotation_xlsx
from sentimen.config import ANNOT_DIR, REPORT_DIR


def main() -> None:
    a = load_annotator_file(ANNOT_DIR / "annotator_A.xlsx")
    b = load_annotator_file(ANNOT_DIR / "annotator_B.xlsx")
    print(f"Terlabeli A: {len(a)} | B: {len(b)}")

    r = agreement(a, b)
    lo, hi = r["kappa_ci95"]
    lines = ["# Inter-Annotator Agreement\n",
             f"- Komentar dilabeli keduanya: **{r['n']}**",
             f"- Persen sepakat: **{r['persen_sepakat']:.1%}**",
             f"- Cohen's kappa: **{r['kappa']:.3f}** (95% CI bootstrap {lo:.3f} - {hi:.3f}), kategori: {r['interpretasi']}",
             f"- Weighted kappa (linear, Negatif<Netral<Positif): {r['kappa_weighted']:.3f}",
             "\n## Confusion matrix (A vs B)\n", r["confusion"].to_markdown(),
             "\n## Distribusi label\n", f"A: {r['distribusi_A'].to_dict()}", f"\nB: {r['distribusi_B'].to_dict()}",
             "\n## Per periode\n", r["per_periode"].round(3).to_markdown() if len(r["per_periode"]) else "(n per periode < 10)"]
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "inter_annotator_agreement.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]))

    d = disagreements(a, b)
    path = ANNOT_DIR / "adjudikasi.xlsx"
    if path.exists():
        print(f"\n{path} sudah ada, tidak ditimpa (hapus manual bila ingin dibuat ulang).")
    else:
        write_annotation_xlsx(d, path)
        print(f"\nTersimpan: {path} ({len(d)} komentar berbeda label)")


if __name__ == "__main__":
    main()
