"""Baseline tanpa pelatihan: pembanding wajib sebelum model apa pun dianggap berguna."""
import pandas as pd

from .lexicon import prelabel


def majority_baseline(y_train_like: pd.Series, n: int) -> list[str]:
    return [y_train_like.value_counts().idxmax()] * n


def lexicon_baseline(texts: pd.Series) -> list[str]:
    """Prediksi lexicon pada teks asli (tanpa pelatihan)."""
    return [prelabel(t) for t in texts]
