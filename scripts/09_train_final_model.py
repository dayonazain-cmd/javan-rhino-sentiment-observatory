"""Latih model terpilih (hasil 08) pada seluruh gold standard dan simpan.

    python scripts/09_train_final_model.py
"""
import argparse
import json

import joblib

from sentimen.config import DATA_DIR, MODEL_DIR
from sentimen.data import load_modeling_data
from sentimen.modeling import fit_final_classical, parse_key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tag = "SMOKE_" if args.smoke else ""

    sel = json.loads((DATA_DIR / f"{tag}selected_model.json").read_text())
    key = sel["key"]
    if key.startswith("LLM"):
        print(f"Model terpilih {key} adalah LLM via API; tidak ada model untuk disimpan. "
              "Pertimbangkan biaya jika diterapkan ke seluruh komentar.")
        return
    if "BERT" in key.upper():
        m = "indobertweet" if "tweet" in key.lower() else "indobert"
        print(f"Model terpilih {key}. Latih final di GPU:\n  python scripts/06_finetune_transformer.py --model {m} --final")
        return

    _, variant, _ = parse_key(key)
    df = load_modeling_data("smoke" if args.smoke else "gold")
    est, params = fit_final_classical(df[variant], df["label"], key)
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{tag}final_classical.joblib"
    joblib.dump({"model": est, "key": key, "variant": variant, "best_params": params,
                 "n_train": len(df), "smoke": args.smoke}, path)
    print(f"Tersimpan: {path} | {key} | {params} | n={len(df)}")


if __name__ == "__main__":
    main()
