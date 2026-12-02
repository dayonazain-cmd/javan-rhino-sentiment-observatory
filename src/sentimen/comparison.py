"""Perbandingan lintas level model (klasik, transformer, LLM) dan pemilihan model akhir.

Semua model harus dievaluasi pada gold standard yang sama dengan fold yang sama, sehingga prediksi
out-of-fold mereka dapat digabung per comment_id dan dibandingkan secara berpasangan.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LABELS, PERIODS
from .metrics import (bootstrap_ci, expected_calibration_error, macro_f1, paired_bootstrap_diff,
                      per_class_report)

ID_COLS = ("comment_id", "label")


# ----------------------------------------------------------------------------- pengumpulan hasil
def discover(exp_dir: Path, smoke: bool = False) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Gabungkan semua oof_predictions.csv di `exp_dir` (satu kolom per konfigurasi).

    smoke=False mengabaikan folder SMOKE_*; smoke=True hanya memakai folder SMOKE_*.
    Folder PARTIAL_* (uji sebagian data) selalu diabaikan. Bila kunci sama muncul lagi, yang
    lebih baru (urutan nama folder) menang. Return (tabel prediksi, {kunci: DataFrame probabilitas}).
    """
    base, probas = None, {}
    for d in sorted(p for p in Path(exp_dir).iterdir() if p.is_dir()):
        if "PARTIAL_" in d.name or d.name.startswith("SMOKE_") != smoke:
            continue
        f = d / "oof_predictions.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        keys = [c for c in df.columns if c not in ID_COLS]
        if base is None:
            base = df
        else:
            base = base.drop(columns=[k for k in keys if k in base.columns])
            m = base.merge(df, on="comment_id", how="inner", suffixes=("", "_baru"))
            if (m["label"] != m["label_baru"]).any():
                raise ValueError(f"Label gold berbeda antara eksperimen sebelumnya dan {d.name}. "
                                 "Semua eksperimen harus memakai gold_standard.csv yang sama.")
            base = m.drop(columns=["label_baru"])
        pf = d / "oof_proba.csv"
        if pf.exists() and len(keys) == 1:
            probas[keys[0]] = pd.read_csv(pf).set_index("comment_id")
    if base is None:
        raise FileNotFoundError(f"Tidak ada oof_predictions.csv di {exp_dir}")
    return base, probas


def complexity_rank(key: str) -> float:
    """Urutan kerumitan untuk aturan parsimoni: NB < LR/SVM < IndoBERT < LLM."""
    if key.upper().startswith("LLM"):
        return 5.0
    if "BERT" in key.upper():
        return 4.0
    fam = {"NB": 1.0, "LR": 2.0, "SVM": 2.0}.get(key.split("/")[0], 3.0)
    return fam + (0.1 if "char" in key else 0.0)


# ----------------------------------------------------------------------------- tabel perbandingan
def comparison_table(base: pd.DataFrame, probas: dict, n_boot: int = 2000) -> pd.DataFrame:
    y = base["label"]
    rows = []
    for key in [c for c in base.columns if c not in ID_COLS]:
        f1, lo, hi = bootstrap_ci(y, base[key], n_boot=n_boot)
        pc = per_class_report(y, base[key])["f1-score"]
        row = {"model": key, "kerumitan": complexity_rank(key), "macro_f1": f1, "ci_lo": lo, "ci_hi": hi,
               "akurasi": float((y == base[key]).mean()),
               **{f"f1_{l}": float(pc[l]) for l in LABELS}, "ece": np.nan}
        if key in probas:
            p = probas[key].reindex(base["comment_id"])[[f"p_{l}" for l in LABELS]].to_numpy()
            row["ece"] = expected_calibration_error(y, p)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def select_model(base: pd.DataFrame, table: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Aturan parsimoni: pilih model TERSEDERHANA yang tidak terbukti lebih buruk dari model terbaik.

    "Tidak terbukti lebih buruk" = CI 95% bootstrap berpasangan untuk (terbaik - kandidat) mencakup 0.
    Kerumitan bukan tujuan: transformer/LLM hanya dipilih bila unggul yang signifikan.
    """
    y, best = base["label"], table.loc[0, "model"]
    comps = []
    for key in table["model"]:
        d = {"diff": 0.0, "lo": 0.0, "hi": 0.0, "p_approx": 1.0} if key == best \
            else paired_bootstrap_diff(y, base[best], base[key], n_boot=n_boot)
        comps.append({"model": key, "kerumitan": complexity_rank(key), **d, "setara_terbaik": d["lo"] <= 0})
    comp = pd.DataFrame(comps).merge(table[["model", "macro_f1"]], on="model")
    eligible = comp[comp["setara_terbaik"]].sort_values(["kerumitan", "macro_f1"], ascending=[True, False])
    chosen = eligible.iloc[0]["model"]
    reason = (f"`{chosen}` terbaik secara parsimoni: macro-F1 {table.set_index('model').loc[chosen, 'macro_f1']:.3f}"
              + ("" if chosen == best else f", tidak terbukti lebih buruk dari `{best}` "
                 f"({table.set_index('model').loc[best, 'macro_f1']:.3f}) tetapi lebih sederhana")
              + ".")
    return {"key": chosen, "best_by_f1": best, "reason": reason, "comparisons": comp}


def per_period_f1(base: pd.DataFrame, periods: pd.Series, keys: list[str]) -> pd.DataFrame:
    p = periods.reindex(base["comment_id"]).to_numpy()
    return pd.DataFrame({k: {per: macro_f1(base["label"][p == per], base[k][p == per]) for per in PERIODS}
                         for k in keys})


def hard_examples(base: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Komentar yang salah diprediksi SEMUA model di `keys`: kandidat label ambigu, sarkasme, atau noise."""
    wrong = np.column_stack([base[k] != base["label"] for k in keys]).all(axis=1)
    return base.loc[wrong, ["comment_id", "label", *keys]]
