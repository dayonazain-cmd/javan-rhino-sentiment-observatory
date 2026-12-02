"""Tahap 1.3: evaluasi pelabelan lexicon terhadap gold standard.

    python scripts/04b_evaluate_lexicon.py
"""
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from sentimen.baselines import lexicon_baseline
from sentimen.config import GOLD_FILE, LABELS, PERIODS, REPORT_DIR
from sentimen.metrics import bootstrap_ci, confusion_df, macro_f1, per_class_report


def evaluate(gold: pd.DataFrame, name: str) -> tuple[list[str], pd.DataFrame]:
    y = gold["label"]
    pred = pd.Series(lexicon_baseline(gold["text_original"]), index=gold.index)
    f1, lo, hi = bootstrap_ci(y, pred)
    per_period = pd.DataFrame({p: {"n": int((gold["video_period"] == p).sum()),
                                   "macro_f1": macro_f1(y[gold["video_period"] == p], pred[gold["video_period"] == p]),
                                   "akurasi": float((y == pred)[gold["video_period"] == p].mean())}
                               for p in PERIODS}).T
    md = [f"## {name} (n={len(gold)})\n",
          f"- Macro-F1: **{f1:.3f}** (CI 95% {lo:.3f} - {hi:.3f})",
          f"- Akurasi: {(y == pred).mean():.1%}",
          f"- Cohen's kappa lexicon vs gold: **{cohen_kappa_score(y, pred):.3f}**",
          "\n" + per_class_report(y, pred).round(3).to_markdown(),
          "\n" + confusion_df(y, pred).to_markdown(),
          "\nPer periode:\n\n" + per_period.round(3).to_markdown(),
          f"\nDistribusi prediksi lexicon: {pred.value_counts().reindex(LABELS, fill_value=0).to_dict()}",
          f"Distribusi gold: {y.value_counts().reindex(LABELS, fill_value=0).to_dict()}\n"]
    return md, gold.assign(prediksi_lexicon=pred)


def main() -> None:
    gold = pd.read_csv(GOLD_FILE)
    md = ["# Evaluasi Pelabelan Lexicon vs Gold Standard\n",
          "Lexicon dinilai pada teks asli. Sub-himpunan *dua annotator* (sepakat + adjudikasi) lebih andal "
          "daripada label tunggal, sehingga dilaporkan terpisah sebagai uji kepekaan.\n"]
    part, scored = evaluate(gold, "Seluruh gold standard")
    md += part
    double = gold[gold["sumber"].isin(["sepakat", "adjudikasi"])].reset_index(drop=True)
    if len(double) >= 30:
        md += evaluate(double, "Hanya label dua annotator")[0]

    errors = scored[scored["label"] != scored["prediksi_lexicon"]]
    REPORT_DIR.mkdir(exist_ok=True)
    errors[["comment_id", "video_period", "label", "prediksi_lexicon", "flag", "text_original"]] \
        .to_csv(REPORT_DIR / "lexicon_errors.csv", index=False)
    md.append("Daftar kesalahan lexicon: `reports/lexicon_errors.csv` (bahan untuk memperbaiki aturan atau error analysis).")
    (REPORT_DIR / "lexicon_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
