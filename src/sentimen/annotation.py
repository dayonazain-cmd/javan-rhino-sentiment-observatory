"""Anotasi manual: pembuatan file annotator, pembacaan, kesepakatan, adjudikasi, gold standard."""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .config import FLAGS, LABELS, PERIODS, RANDOM_STATE

ORDINAL = ["Negatif", "Netral", "Positif"]  # urutan untuk weighted kappa
ANNOTATOR_COLS = ["comment_id", "video_period", "video_title", "text_original", "sentimen", "flag", "catatan"]


# --------------------------------------------------------------------------- pembuatan file
def make_annotator_frames(review: pd.DataFrame, n_overlap: int = 300,
                          seed: int = RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annotator A melabeli semua baris; annotator B melabeli subset `n_overlap` baris
    (stratified per periode). Label lexicon SENGAJA tidak disertakan agar tidak
    memengaruhi annotator (anchoring bias)."""
    base = review[["comment_id", "video_period", "video_title", "text_original"]].copy()
    for col in ("sentimen", "flag", "catatan"):
        base[col] = ""

    per_period = max(n_overlap // base["video_period"].nunique(), 1)
    subset = pd.concat([
        g.sample(n=min(per_period, len(g)), random_state=seed)
        for _, g in base.groupby("video_period")
    ])

    a = base.sample(frac=1, random_state=seed).reset_index(drop=True)
    b = subset.sample(frac=1, random_state=seed + 1).reset_index(drop=True)  # urutan berbeda
    return a[ANNOTATOR_COLS], b[ANNOTATOR_COLS]


def write_annotation_xlsx(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, index=False)
    wb = load_workbook(path)
    ws = wb.active
    ws.freeze_panes = "A2"
    header = [c.value for c in ws[1]]
    last = ws.max_row

    def dropdown(col_name, options):
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        letter = ws.cell(1, header.index(col_name) + 1).column_letter
        dv.add(f"{letter}2:{letter}{last}")

    if "sentimen" in header:
        dropdown("sentimen", LABELS)
    if "flag" in header:
        dropdown("flag", FLAGS)
    if "label_final" in header:
        dropdown("label_final", LABELS)
    for name, width in {"text_original": 70, "video_title": 40, "catatan": 30}.items():
        if name in header:
            ws.column_dimensions[ws.cell(1, header.index(name) + 1).column_letter].width = width
    wb.save(path)


# --------------------------------------------------------------------------- pembacaan
def load_annotator_file(path: Path) -> pd.DataFrame:
    """Baca file annotator. Mengembalikan baris berlabel valid, indeks = comment_id."""
    df = pd.read_excel(path)
    label = df["sentimen"].astype("string").str.strip().str.capitalize()
    invalid = df.loc[label.notna() & ~label.isin(LABELS), "comment_id"]
    if len(invalid):
        raise ValueError(f"{len(invalid)} label tidak valid di {path} (contoh id: {invalid.iloc[0]}). "
                         f"Hanya boleh: {LABELS}")
    df["label"] = label.where(label.isin(LABELS))
    if df["comment_id"].duplicated().any():
        raise ValueError(f"comment_id duplikat di {path}")
    return df.dropna(subset=["label"]).set_index("comment_id")


# --------------------------------------------------------------------------- kesepakatan
def interpret_kappa(k: float) -> str:
    """Skala Landis & Koch (1977), dalam bahasa Indonesia."""
    if np.isnan(k):
        return "tidak terhitung"
    for batas, nama in [(0.0, "buruk"), (0.20, "sangat lemah"), (0.40, "lemah"),
                        (0.60, "sedang"), (0.80, "baik")]:
        if k <= batas:
            return nama
    return "sangat baik"


def _bootstrap_kappa(a: pd.Series, b: pd.Series, n_boot: int = 2000, seed: int = RANDOM_STATE):
    rng = np.random.default_rng(seed)
    a, b, n = a.to_numpy(), b.to_numpy(), len(a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(a[idx]) | set(b[idx])) > 1:
            vals.append(cohen_kappa_score(a[idx], b[idx]))
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Kesepakatan pada baris yang dilabeli KEDUA annotator."""
    ids = a.index.intersection(b.index)
    if len(ids) < 2:
        raise ValueError("Kurang dari 2 komentar yang dilabeli kedua annotator.")
    la, lb = a.loc[ids, "label"], b.loc[ids, "label"]
    kappa = cohen_kappa_score(la, lb)
    lo, hi = _bootstrap_kappa(la, lb)
    per_period = {}
    for p in PERIODS:
        pid = [i for i in ids if a.loc[i, "video_period"] == p]
        if len(pid) >= 10:
            per_period[p] = {"n": len(pid), "persen_sepakat": float((a.loc[pid, "label"] == b.loc[pid, "label"]).mean()),
                             "kappa": float(cohen_kappa_score(a.loc[pid, "label"], b.loc[pid, "label"]))}
    return {
        "n": len(ids),
        "persen_sepakat": float((la == lb).mean()),
        "kappa": float(kappa), "kappa_ci95": (float(lo), float(hi)),
        "kappa_weighted": float(cohen_kappa_score(la, lb, labels=ORDINAL, weights="linear")),
        "interpretasi": interpret_kappa(kappa),
        "confusion": pd.DataFrame(confusion_matrix(la, lb, labels=LABELS),
                                  index=[f"A:{l}" for l in LABELS], columns=[f"B:{l}" for l in LABELS]),
        "per_periode": pd.DataFrame(per_period).T,
        "distribusi_A": la.value_counts().reindex(LABELS, fill_value=0),
        "distribusi_B": lb.value_counts().reindex(LABELS, fill_value=0),
    }


# --------------------------------------------------------------------------- adjudikasi & gold
def disagreements(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Daftar komentar yang labelnya berbeda, siap diadjudikasi."""
    ids = a.index.intersection(b.index)
    ids = [i for i in ids if a.loc[i, "label"] != b.loc[i, "label"]]
    out = a.loc[ids, ["video_period", "video_title", "text_original"]].copy()
    out["label_A"], out["label_B"] = a.loc[ids, "label"], b.loc[ids, "label"]
    out["catatan_A"], out["catatan_B"] = a.loc[ids, "catatan"], b.loc[ids, "catatan"]
    out["label_final"], out["catatan_adjudikasi"] = "", ""
    return out.reset_index()


def build_gold(a: pd.DataFrame, b: pd.DataFrame, adjud: pd.DataFrame | None = None) -> pd.DataFrame:
    """Gabungkan label menjadi gold standard.

    sumber = 'sepakat'    -> A dan B sama
             'adjudikasi' -> A dan B beda, diputuskan lewat label_final
             'tunggal'    -> hanya dilabeli A (belum ada pembanding)
    Baris berbeda label yang belum diadjudikasi TIDAK dimasukkan.
    """
    rows = []
    adj = {} if adjud is None else (adjud.dropna(subset=["label_final"])
                                    .assign(label_final=lambda d: d["label_final"].astype(str).str.strip().str.capitalize())
                                    .query("label_final in @LABELS").set_index("comment_id")["label_final"].to_dict())
    for cid, row in a.iterrows():
        if cid in b.index:
            if row["label"] == b.loc[cid, "label"]:
                label, src = row["label"], "sepakat"
            elif cid in adj:
                label, src = adj[cid], "adjudikasi"
            else:
                continue
        else:
            label, src = row["label"], "tunggal"
        rows.append({"comment_id": cid, "video_period": row["video_period"],
                     "text_original": row["text_original"], "label": label, "sumber": src,
                     "flag": row.get("flag") if pd.notna(row.get("flag")) else ""})
    return pd.DataFrame(rows)
