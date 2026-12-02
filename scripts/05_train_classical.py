"""Level 1: benchmark TF-IDF + NB/LR/SVM dengan nested CV, bootstrap CI, dan MLflow.

    python scripts/05_train_classical.py            # butuh data/gold_standard.csv
    python scripts/05_train_classical.py --smoke    # label lexicon, HANYA uji kode
    python scripts/05_train_classical.py --quick    # hanya varian 'emoji' + fitur 'word'
"""
import argparse
from datetime import datetime

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sentimen import tracking
from sentimen.baselines import lexicon_baseline, majority_baseline
from sentimen.config import LABELS, PERIODS, REPORT_DIR
from sentimen.data import TEXT_VARIANTS, load_modeling_data
from sentimen.metrics import (bootstrap_ci, confusion_df, macro_f1, paired_bootstrap_diff,
                              per_class_report)
from sentimen.modeling import FEATURE_SETS, MODEL_SPECS, nested_cv_predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="pakai label lexicon (bukan hasil penelitian)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    df = load_modeling_data("smoke" if args.smoke else "gold")
    y = df["label"]
    print(f"{len(df)} komentar | label: {y.value_counts().reindex(LABELS, fill_value=0).to_dict()}")

    variants = ["emoji"] if args.quick else list(TEXT_VARIANTS)
    feature_sets = ["word"] if args.quick else list(FEATURE_SETS)
    use_mlflow = tracking.init("klasik-level1" + ("-SMOKE" if args.smoke else "")) and not args.no_mlflow

    rows, oof_all = [], {}
    for variant in variants:
        for fs in feature_sets:
            for model in MODEL_SPECS:
                key = f"{model}/{variant}/{fs}"
                res = nested_cv_predict(df[variant], y, model, fs, keep_emoji=(variant == "emoji"))
                f1, lo, hi = bootstrap_ci(y, res["oof"])
                oof_all[key] = res["oof"]
                rows.append({"config": key, "model": model, "teks": variant, "fitur": fs,
                             "macro_f1": f1, "ci_lo": lo, "ci_hi": hi,
                             "f1_fold_mean": res["fold_f1"].mean(), "f1_fold_std": res["fold_f1"].std(),
                             "accuracy": (res["oof"] == y.to_numpy()).mean()})
                with tracking.run(key, {"model": model, "teks": variant, "fitur": fs,
                                        "best_params": res["best_params"], "smoke": args.smoke},
                                  enabled=use_mlflow) as log:
                    log({"macro_f1": f1, "ci_lo": lo, "ci_hi": hi, "f1_fold_std": res["fold_f1"].std()})
                print(f"{key:28s} macro-F1 {f1:.3f} [{lo:.3f}, {hi:.3f}]")

    result = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)

    # Baseline pembanding (tanpa pelatihan)
    base = {"majority": majority_baseline(y, len(y)), "lexicon": lexicon_baseline(df["text_original"])}
    base_rows = []
    for name, pred in base.items():
        f1, lo, hi = bootstrap_ci(y, pred)
        base_rows.append({"baseline": name, "macro_f1": f1, "ci_lo": lo, "ci_hi": hi,
                          "accuracy": (pd.Series(pred) == y).mean()})
    base_df = pd.DataFrame(base_rows)

    # Model terbaik: perbandingan berpasangan, per kelas, per periode, error
    best = result.loc[0, "config"]
    best_pred = pd.Series(oof_all[best], index=df.index)
    comp = []
    for _, r in result.iloc[1:].iterrows():
        d = paired_bootstrap_diff(y, best_pred, oof_all[r["config"]])
        comp.append({"vs": r["config"], **d})
    comp_df = pd.DataFrame(comp)
    comp_lex = paired_bootstrap_diff(y, best_pred, base["lexicon"])

    per_period = pd.Series({p: macro_f1(y[df["video_period"] == p], best_pred[df["video_period"] == p])
                            for p in PERIODS}, name="macro_f1")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out = REPORT_DIR / "experiments" / (("SMOKE_" if args.smoke else "") + f"klasik_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "hasil.csv", index=False)
    pd.DataFrame({"comment_id": df["comment_id"], "label": y, **oof_all}).to_csv(out / "oof_predictions.csv", index=False)
    err = df.assign(prediksi=best_pred)[lambda d: d["label"] != d["prediksi"]]
    err[["comment_id", "video_period", "label", "prediksi", "text_original"]].to_csv(out / "error_model_terbaik.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion_df(y, best_pred), annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(f"Out-of-fold: {best}")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    warn = ("> **PERINGATAN: LABEL LEXICON (SMOKE TEST). Angka di bawah hanya menunjukkan seberapa baik model "
            "meniru lexicon. JANGAN dilaporkan sebagai hasil penelitian.**\n\n" if args.smoke else "")
    md = [f"# Benchmark Klasik (Level 1)\n\n{warn}"
          f"Data: {len(df)} komentar. Protokol: nested CV 5x3, prediksi out-of-fold, CI 95% bootstrap (2000x).\n",
          "## Hasil semua konfigurasi\n", result.round(3).to_markdown(index=False),
          "\n## Baseline tanpa pelatihan\n", base_df.round(3).to_markdown(index=False),
          f"\n## Model terbaik: `{best}`\n", per_class_report(y, best_pred).round(3).to_markdown(),
          "\n### Macro-F1 per periode\n", per_period.round(3).to_frame().to_markdown(),
          "\n### Selisih macro-F1 terbaik vs konfigurasi lain (paired bootstrap)\n",
          comp_df.round(3).to_markdown(index=False),
          f"\nTerbaik vs lexicon: selisih {comp_lex['diff']:.3f} (CI {comp_lex['lo']:.3f} s.d. {comp_lex['hi']:.3f})\n",
          "\n## Catatan metodologis\n",
          f"- {len(result)} konfigurasi dibandingkan pada data yang sama; memilih yang terbaik di antara banyak "
          "pilihan cenderung sedikit optimistis. Konfirmasi dengan data anotasi baru bila memungkinkan.",
          "- Konfigurasi yang CI selisihnya mencakup 0 tidak dapat dibedakan secara statistik; pilih yang lebih sederhana.",
          "- Daftar kesalahan model terbaik ada di `error_model_terbaik.csv` untuk error analysis."]
    (out / "laporan.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nTerbaik: {best}\nLaporan: {out / 'laporan.md'}")


if __name__ == "__main__":
    main()
