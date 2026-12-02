"""Level 3: benchmark LLM zero-shot / few-shot pada gold standard.

    export ANTHROPIC_API_KEY=...            # atau isi di .env
    python scripts/07_llm_benchmark.py --mode both --dry-run      # hitung perkiraan biaya, tanpa memanggil API
    python scripts/07_llm_benchmark.py --mode both                # jalankan (respons di-cache; aman diulang)
    python scripts/07_llm_benchmark.py --mode zero --limit 50     # uji kecil dulu
"""
import argparse
import os

import pandas as pd
from dotenv import load_dotenv

from sentimen import tracking
from sentimen.config import EXPERIMENT_DIR, ROOT
from sentimen.data import load_modeling_data
from sentimen.llm import DEFAULT_MODEL, AnthropicClient, ResponseCache, build_prompts, classify, estimate_cost
from sentimen.metrics import bootstrap_ci


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero", "few", "both"], default="both")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", DEFAULT_MODEL))
    ap.add_argument("--k-per-class", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="hanya N komentar pertama (uji kecil; hasil TIDAK untuk laporan)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    df = load_modeling_data("smoke" if args.smoke else "gold")
    modes = ["zero", "few"] if args.mode == "both" else [args.mode]
    all_prompts = {m: build_prompts(df, m, args.k_per_class) for m in modes}   # few-shot dibangun dari SELURUH df (fold utuh)
    if args.limit:
        df = df.iloc[:args.limit]
        all_prompts = {m: p[:args.limit] for m, p in all_prompts.items()}

    for m, prompts in all_prompts.items():
        print(f"[{m}] {estimate_cost(prompts)}")
    if args.dry_run:
        return

    client = AnthropicClient(args.model)
    cache = ResponseCache()
    use_mlflow = tracking.init("llm-level3" + ("-SMOKE" if args.smoke else ""))
    tag = ("SMOKE_" if args.smoke else "") + ("PARTIAL_" if args.limit else "")

    for m, prompts in all_prompts.items():
        res = classify(prompts, client, cache, args.workers, progress=lambda i, n: print(f"  {i}/{n}"))
        key = f"LLM-{m}shot/{args.model}"
        y = df["label"].reset_index(drop=True)
        f1, lo, hi = bootstrap_ci(y, res["pred"])
        fail = 1 - res["parse_ok"].mean()
        out = EXPERIMENT_DIR / f"{tag}llm_{m}_{args.model}"
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"comment_id": df["comment_id"].values, "label": y, key: res["pred"]}).to_csv(out / "oof_predictions.csv", index=False)
        res.assign(comment_id=df["comment_id"].values).to_csv(out / "respons_mentah.csv", index=False)
        with tracking.run(key, {"mode": m, "model": args.model, "k": args.k_per_class}, enabled=use_mlflow) as log:
            log({"macro_f1": f1, "ci_lo": lo, "ci_hi": hi, "parse_fail": fail})
        print(f"{key}: macro-F1 {f1:.3f} [{lo:.3f}, {hi:.3f}] | gagal parse {fail:.1%} -> {out}")


if __name__ == "__main__":
    main()
