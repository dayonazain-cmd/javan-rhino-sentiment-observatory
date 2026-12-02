"""Level 2: fine-tuning IndoBERT / IndoBERTweet dengan penanganan class imbalance.

Protokol IDENTIK dengan Level 1 agar hasilnya dapat dibandingkan secara berpasangan:
  * fold luar = `modeling.outer_folds` (5-fold stratified, seed sama);
  * di dalam tiap fold, 10% data latih dipisah sebagai validasi untuk early stopping dan pemilihan
    epoch. Fold uji TIDAK pernah dipakai untuk memilih apa pun;
  * loss dibobot berbanding terbalik dengan frekuensi kelas;
  * hasil tiap fold disimpan ke disk, jadi proses yang terputus (mis. sesi Colab habis) bisa dilanjutkan.

Impor torch/transformers dilakukan malas (di dalam fungsi) supaya bagian logika tetap bisa diuji
tanpa GPU. Bagian yang butuh torch ditandai [TORCH].
"""
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import LABELS, RANDOM_STATE
from .metrics import macro_f1
from .modeling import outer_folds
from .preprocessing import prepare_for_bert

HF_MODELS = {
    "indobert": "indobenchmark/indobert-base-p1",
    "indobertweet": "indolem/indobertweet-base-uncased",
}


@dataclass
class TrainConfig:
    model_key: str = "indobertweet"
    max_len: int = 128
    batch_size: int = 16
    epochs: int = 4
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    val_frac: float = 0.1
    patience: int = 2
    seed: int = RANDOM_STATE

    @property
    def hf_name(self) -> str:
        return HF_MODELS[self.model_key]

    @property
    def run_name(self) -> str:
        return f"{self.model_key}_lr{self.lr:g}_ep{self.epochs}_bs{self.batch_size}"

    @property
    def key(self) -> str:
        """Nama kolom pada oof_predictions.csv dan tabel perbandingan."""
        return {"indobert": "IndoBERT/ft", "indobertweet": "IndoBERTweet/ft"}[self.model_key]


# ----------------------------------------------------------------------------- logika murni (tanpa torch)
def encode_labels(y) -> np.ndarray:
    idx = {l: i for i, l in enumerate(LABELS)}
    return np.array([idx[v] for v in y], dtype=np.int64)


def class_weights(y_int: np.ndarray, k: int = len(LABELS)) -> np.ndarray:
    """Bobot kelas = n / (k * jumlah_kelas). Kelas langka mendapat bobot lebih besar; rata-rata ~1."""
    counts = np.bincount(y_int, minlength=k)
    return len(y_int) / (k * np.maximum(counts, 1))


def split_train_val(train_idx: np.ndarray, y_int: np.ndarray, val_frac: float, seed: int):
    """Pisahkan data latih fold menjadi (fit, validasi), stratified. Return dua array indeks global."""
    fit, val = train_test_split(train_idx, test_size=val_frac, stratify=y_int[train_idx], random_state=seed)
    return np.sort(fit), np.sort(val)


def proba_to_labels(proba: np.ndarray) -> np.ndarray:
    return np.array(LABELS, dtype=object)[proba.argmax(axis=1)]


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- [TORCH] pelatihan
def _batches(n: int, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size]


def _predict_proba(model, tok, texts: list[str], cfg: TrainConfig, device: str) -> np.ndarray:
    """[TORCH] Probabilitas softmax (n, 3) dengan urutan kolom = LABELS."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for b in _batches(len(texts), cfg.batch_size * 2, False, np.random.default_rng(0)):
            enc = tok([texts[i] for i in b], truncation=True, max_length=cfg.max_len,
                      padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def _train(fit_texts, fit_y, val_texts, val_y, cfg: TrainConfig, device: str):
    """[TORCH] Fine-tuning satu model. Return (model, tokenizer, info) dengan bobot epoch validasi terbaik."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    use_amp = device == "cuda"

    tok = AutoTokenizer.from_pretrained(cfg.hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.hf_name, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(params, lr=cfg.lr)
    steps_per_epoch = int(np.ceil(len(fit_texts) / cfg.batch_size))
    total = steps_per_epoch * cfg.epochs
    sched = get_linear_schedule_with_warmup(optim, int(cfg.warmup_ratio * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights(fit_y), dtype=torch.float, device=device))
    y_t = torch.tensor(fit_y, dtype=torch.long)

    best_f1, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for b in _batches(len(fit_texts), cfg.batch_size, True, rng):
            enc = tok([fit_texts[i] for i in b], truncation=True, max_length=cfg.max_len,
                      padding=True, return_tensors="pt").to(device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), y_t[b].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item() * len(b)

        val_pred = _predict_proba(model, tok, val_texts, cfg, device).argmax(axis=1)
        val_f1 = macro_f1([LABELS[i] for i in val_y], [LABELS[i] for i in val_pred])
        history.append({"epoch": epoch, "train_loss": running / len(fit_texts), "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, tok, {"best_epoch": best_epoch, "val_macro_f1": best_f1, "history": history}


def _free() -> None:
    """Kosongkan cache GPU. Pemanggil harus `del` model/tokenizer lebih dulu."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_cv(df: pd.DataFrame, cfg: TrainConfig, out_dir: Path, device: str = "auto",
           n_outer: int = 5, max_folds: int | None = None, log=print) -> np.ndarray:
    """[TORCH] Prediksi out-of-fold (probabilitas, n x 3) untuk seluruh `df`. Dapat dilanjutkan."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    if device == "cpu":
        log("PERINGATAN: berjalan di CPU. Fine-tuning akan sangat lambat; gunakan GPU (Colab/Kaggle).")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    texts = df["text_original"].map(prepare_for_bert).tolist()
    y_int = encode_labels(df["label"])
    proba = np.full((len(df), len(LABELS)), np.nan)

    for k, (tr, te) in enumerate(outer_folds(df["label"], n_outer, cfg.seed)):
        if max_folds is not None and k >= max_folds:
            break
        f = out_dir / f"fold_{k}.npz"
        if f.exists():
            z = np.load(f)
            proba[z["test_idx"]] = z["proba"]
            log(f"fold {k}: dilewati (sudah ada)")
            continue
        fit, val = split_train_val(tr, y_int, cfg.val_frac, cfg.seed)
        model, tok, info = _train([texts[i] for i in fit], y_int[fit], [texts[i] for i in val], y_int[val], cfg, device)
        p = _predict_proba(model, tok, [texts[i] for i in te], cfg, device)
        np.savez(f, test_idx=te, proba=p, best_epoch=info["best_epoch"], val_macro_f1=info["val_macro_f1"])
        proba[te] = p
        fold_f1 = macro_f1(df["label"].iloc[te], proba_to_labels(p))
        log(f"fold {k}: epoch terbaik {info['best_epoch']}, val F1 {info['val_macro_f1']:.3f}, test F1 {fold_f1:.3f}")
        del model, tok
        _free()
    return proba


def train_final(df: pd.DataFrame, cfg: TrainConfig, save_dir: Path, device: str = "auto") -> Path:
    """[TORCH] Latih pada SELURUH gold standard (10% untuk validasi) dan simpan untuk inferensi."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    texts = df["text_original"].map(prepare_for_bert).tolist()
    y_int = encode_labels(df["label"])
    fit, val = split_train_val(np.arange(len(df)), y_int, cfg.val_frac, cfg.seed)
    model, tok, info = _train([texts[i] for i in fit], y_int[fit], [texts[i] for i in val], y_int[val], cfg, device)
    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    (save_dir / "sentimen_meta.json").write_text(json.dumps(
        {"labels": LABELS, "config": asdict(cfg), "best_epoch": info["best_epoch"],
         "val_macro_f1": info["val_macro_f1"], "n_train": int(len(fit))}, indent=2))
    return save_dir


def predict_texts(model_dir: Path, texts: list[str], device: str = "auto", batch_size: int = 64) -> np.ndarray:
    """[TORCH] Probabilitas (n, 3) dari model hasil `train_final`."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "sentimen_meta.json").read_text())
    assert meta["labels"] == LABELS, "urutan label model tidak sama dengan config.LABELS"
    device = resolve_device(device)
    cfg = TrainConfig(**meta["config"])
    cfg.batch_size = batch_size // 2
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    return _predict_proba(model, tok, [prepare_for_bert(t) for t in texts], cfg, device)
