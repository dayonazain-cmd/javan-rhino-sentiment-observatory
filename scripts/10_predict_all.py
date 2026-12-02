"""Terapkan model final pada SELURUH komentar -> data/predictions_all.csv (bahan Phase 3).

    python scripts/10_predict_all.py

Kolom `prediksi` adalah keluaran MODEL, bukan label manusia. Label manusia ada di `label_gold`
(hanya untuk komentar yang masuk gold standard). Jangan mencampurkan keduanya dalam analisis.
"""
import argparse
import json

import joblib
import pandas as pd

from sentimen.config import DATA_DIR, GOLD_FILE, LABELS, MODEL_DIR, PREDICTIONS_FILE
from sentimen.data import load_comments, text_for_variant
from sentimen.modeling import predict_proba_ordered


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tag = "SMOKE_" if args.smoke else ""

    sel = json.loads((DATA_DIR / f"{tag}selected_model.json").read_text())
    comments = load_comments()

    if "BERT" in sel["key"].upper():
        from sentimen.transformer import predict_texts
        prefix = "indobertweet" if "tweet" in sel["key"].lower() else "indobert"
        runs = sorted(MODEL_DIR.glob(f"{prefix}_*/sentimen_meta.json"))
        if not runs:
            raise SystemExit(f"Belum ada model final di {MODEL_DIR}. Latih dulu di GPU:\n"
                             f"  python scripts/06_finetune_transformer.py --model {prefix} --final")
        run = runs[-1].parent
        proba = pd.DataFrame(predict_texts(run, comments["text_original"].tolist()), columns=LABELS)
    elif sel["key"].startswith("LLM"):
        raise SystemExit("Model terpilih adalah LLM. Terapkan lewat API secara terpisah (perhatikan biaya).")
    else:
        model_path = MODEL_DIR / f"{tag}final_classical.joblib"
        if not model_path.exists():
            raise SystemExit(f"{model_path} belum ada. Jalankan scripts/09_train_final_model.py dulu.")
        bundle = joblib.load(model_path)
        X = text_for_variant(comments["text_original"], bundle["variant"])
        proba = predict_proba_ordered(bundle["model"], X).reset_index(drop=True)

    out = comments[["comment_id", "video_id", "video_period", "published_at", "like_count"]].reset_index(drop=True)
    out["prediksi"] = proba.idxmax(axis=1).values
    out["keyakinan"] = proba.max(axis=1).values
    for l in LABELS:
        out[f"p_{l}"] = proba[l].values
    gold = pd.read_csv(GOLD_FILE)[["comment_id", "label"]].rename(columns={"label": "label_gold"}) if GOLD_FILE.exists() else None
    if gold is not None:
        out = out.merge(gold, on="comment_id", how="left")
    out["model"] = sel["key"]

    path = DATA_DIR / f"{tag}predictions_all.csv" if args.smoke else PREDICTIONS_FILE
    out.to_csv(path, index=False)
    print(f"Tersimpan: {path} ({len(out)} komentar, model {sel['key']})")
    print(pd.crosstab(out["video_period"], out["prediksi"], normalize="index").round(3).to_string())


if __name__ == "__main__":
    main()
