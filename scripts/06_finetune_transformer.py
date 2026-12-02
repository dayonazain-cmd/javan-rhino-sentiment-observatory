"""Level 2: fine-tuning IndoBERT / IndoBERTweet. Jalankan di GPU (Colab/Kaggle).

    python scripts/06_finetune_transformer.py --model indobertweet
    python scripts/06_finetune_transformer.py --model both --epochs 4 --lr 2e-5
    python scripts/06_finetune_transformer.py --model indobertweet --final    # latih final untuk inferensi

Proses dapat dilanjutkan: fold yang sudah selesai (fold_k.npz) dilewati.
"""
import argparse

import pandas as pd

from sentimen import tracking
from sentimen.config import EXPERIMENT_DIR, LABELS, MODEL_DIR
from sentimen.data import load_modeling_data
from sentimen.metrics import bootstrap_ci, expected_calibration_error
from sentimen.transformer import HF_MODELS, TrainConfig, proba_to_labels, run_cv, train_final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=[*HF_MODELS, "both"], default="indobertweet")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-folds", type=int, default=None, help="batasi jumlah fold (untuk uji cepat)")
    ap.add_argument("--smoke", action="store_true", help="label lexicon, hanya uji kode (bukan hasil)")
    ap.add_argument("--final", action="store_true", help="latih pada seluruh gold dan simpan ke models/")
    args = ap.parse_args()

    df = load_modeling_data("smoke" if args.smoke else "gold")
    y = df["label"]
    use_mlflow = tracking.init("transformer-level2" + ("-SMOKE" if args.smoke else ""))
    models = list(HF_MODELS) if args.model == "both" else [args.model]

    for m in models:
        cfg = TrainConfig(model_key=m, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, max_len=args.max_len)
        name = ("SMOKE_" if args.smoke else "") + "transformer_" + cfg.run_name
        out = EXPERIMENT_DIR / name

        if args.final:
            path = train_final(df, cfg, MODEL_DIR / cfg.run_name, args.device)
            print(f"Model final tersimpan: {path}")
            continue

        proba = run_cv(df, cfg, out, args.device, max_folds=args.max_folds)
        if pd.isna(proba).any():
            print(f"{cfg.key}: belum semua fold selesai; jalankan ulang untuk melanjutkan.")
            continue

        pred = proba_to_labels(proba)
        f1, lo, hi = bootstrap_ci(y, pred)
        ece = expected_calibration_error(y, proba)
        pd.DataFrame({"comment_id": df["comment_id"], "label": y, cfg.key: pred}).to_csv(out / "oof_predictions.csv", index=False)
        pd.DataFrame(proba, columns=[f"p_{l}" for l in LABELS]).assign(comment_id=df["comment_id"].values) \
            .to_csv(out / "oof_proba.csv", index=False)
        with tracking.run(cfg.key, vars(cfg), enabled=use_mlflow) as log:
            log({"macro_f1": f1, "ci_lo": lo, "ci_hi": hi, "ece": ece})
        print(f"{cfg.key}: macro-F1 {f1:.3f} [{lo:.3f}, {hi:.3f}] | ECE {ece:.3f} -> {out}")


if __name__ == "__main__":
    main()
