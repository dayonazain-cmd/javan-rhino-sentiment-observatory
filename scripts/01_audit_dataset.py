"""Audit dataset -> reports/data_audit.md. Jalankan dari root proyek:

    python scripts/01_audit_dataset.py
"""
import pandas as pd

from sentimen import audit
from sentimen.config import REPORT_DIR, REVIEW_FILE
from sentimen.data import load_comments


def to_md(df: pd.DataFrame) -> str:
    return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    comments = load_comments()
    sample = pd.read_excel(REVIEW_FILE)

    ov = audit.overview(comments)
    mismatch = audit.period_consistency(comments)

    parts = ["# Audit Dataset\n", "## 1. Ringkasan\n"]
    parts += [f"- **{k}**: {v}" for k, v in ov.items()]
    parts += ["\n## 2. Komposisi per periode\n", to_md(audit.period_table(comments)),
              "\n## 3. Konsistensi periode vs tahun publikasi video\n",
              f"Video dengan periode tidak cocok: **{len(mismatch)}**\n",
              to_md(mismatch) if len(mismatch) else "",
              "\n## 4. Kualitas teks per periode\n", to_md(audit.text_quality(comments)),
              "\n## 5. Konsentrasi akun (10 teratas)\n", to_md(audit.author_concentration(comments)),
              "\n## 6. Konsentrasi video (10 teratas)\n", to_md(audit.video_concentration(comments)),
              "\n## 7. Representativitas sampel anotasi\n",
              to_md(audit.sample_representativeness(comments, sample)),
              "\n## 8. Distribusi label lexicon pada sampel (%)\n", to_md(audit.lexicon_distribution(sample)),
              "\n> Label lexicon hanya tebakan awal. Distribusi ini bukan distribusi sentimen sebenarnya.\n"]

    out = REPORT_DIR / "data_audit.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
