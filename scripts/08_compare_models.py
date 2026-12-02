"""Bandingkan semua model, pilih model akhir (aturan parsimoni), tulis laporan Phase 2.

    python scripts/08_compare_models.py          # membaca reports/experiments/* (non-SMOKE)
    python scripts/08_compare_models.py --smoke  # hanya folder SMOKE_* (uji kode)
"""
import argparse
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sentimen.baselines import lexicon_baseline, majority_baseline
from sentimen.comparison import comparison_table, discover, hard_examples, per_period_f1, select_model
from sentimen.config import DATA_DIR, EXPERIMENT_DIR, FIG_DIR, REPORT_DIR
from sentimen.data import load_modeling_data
from sentimen.metrics import bootstrap_ci


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    tag = "SMOKE_" if args.smoke else ""

    base, probas = discover(EXPERIMENT_DIR, smoke=args.smoke)
    meta = load_modeling_data("smoke" if args.smoke else "gold").set_index("comment_id").loc[base["comment_id"]]
    table = comparison_table(base, probas, args.n_boot)
    sel = select_model(base, table, args.n_boot)
    models = list(table["model"])
    y = base["label"]

    refs = []
    for name, pred in {"majority": majority_baseline(y, len(y)),
                       "lexicon": lexicon_baseline(meta["text_original"])}.items():
        f1, lo, hi = bootstrap_ci(y, pred, n_boot=args.n_boot)
        refs.append({"baseline": name, "macro_f1": f1, "ci_lo": lo, "ci_hi": hi})

    top = list(dict.fromkeys([sel["key"], sel["best_by_f1"], *models[:4]]))
    hard = hard_examples(base, models[:4])
    hard = hard.assign(text_original=meta["text_original"].reindex(hard["comment_id"]).values,
                       periode=meta["video_period"].reindex(hard["comment_id"]).values)

    REPORT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    hard.to_csv(REPORT_DIR / f"{tag}hard_examples.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 1.5))
    t = table.iloc[::-1]
    ax.barh(t["model"], t["macro_f1"], xerr=[t["macro_f1"] - t["ci_lo"], t["ci_hi"] - t["macro_f1"]], color="#4c78a8", capsize=3)
    ax.axvline(refs[1]["macro_f1"], color="#e45756", ls="--", label="lexicon")
    ax.set_xlabel("Macro-F1 (CI 95% bootstrap)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{tag}phase2_model_comparison.png", dpi=150)
    plt.close(fig)

    warn = ("> **SMOKE TEST: label lexicon dan/atau prediksi sintetis. JANGAN dilaporkan.**\n\n" if args.smoke else "")
    md = [f"# Phase 2: Perbandingan Model\n\n{warn}Data: {len(y)} komentar gold standard. Semua model dievaluasi "
          "dengan fold identik; CI 95% bootstrap 2000x.\n",
          "## Hasil\n", table.round(3).to_markdown(index=False),
          "\n## Baseline\n", pd.DataFrame(refs).round(3).to_markdown(index=False),
          f"\n## Model terpilih\n\n**{sel['key']}**. {sel['reason']}\n",
          "### Selisih terhadap model terbaik (paired bootstrap)\n",
          sel["comparisons"].round(3).to_markdown(index=False),
          "\n### Macro-F1 per periode\n", per_period_f1(base, meta["video_period"], top).round(3).to_markdown(),
          f"\n## Komentar yang salah di semua {min(4, len(models))} model teratas: {len(hard)} ({len(hard) / len(y):.1%})\n",
          "Daftar di `reports/hard_examples.csv`. Tinjau manual: sarkasme, label ambigu, atau kesalahan anotasi?\n",
          "## Catatan metodologis\n",
          f"- {len(table)} model dibandingkan pada data yang sama; memilih yang terbaik di antara banyak pilihan "
          "cenderung sedikit optimistis. Aturan parsimoni menguranginya, tidak menghilangkannya.",
          "- ECE hanya tersedia untuk model dengan probabilitas (transformer). Makin kecil makin terkalibrasi.",
          "- Model LLM bersifat non-deterministik antar versi; catat nama dan tanggal model pada laporan."]
    (REPORT_DIR / f"{tag}phase2_model_comparison.md").write_text("\n".join(md), encoding="utf-8")

    row = table.set_index("model").loc[sel["key"]]
    (DATA_DIR / f"{tag}selected_model.json").write_text(json.dumps(
        {"key": sel["key"], "macro_f1": row["macro_f1"], "ci": [row["ci_lo"], row["ci_hi"]],
         "reason": sel["reason"], "smoke": args.smoke}, indent=2, ensure_ascii=False))
    print(table[["model", "macro_f1", "ci_lo", "ci_hi", "ece"]].round(3).to_string(index=False))
    print(f"\nTerpilih: {sel['key']}\n{sel['reason']}")


if __name__ == "__main__":
    main()
