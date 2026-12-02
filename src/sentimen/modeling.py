"""Level 1: TF-IDF + model klasik, dievaluasi dengan nested cross-validation.

Protokol:
  * Lingkar luar (5-fold stratified) menghasilkan prediksi out-of-fold untuk SETIAP komentar,
    sehingga seluruh gold standard dipakai sebagai data uji tanpa kebocoran.
  * Lingkar dalam (3-fold) memilih hyperparameter hanya dari data latih tiap fold luar.
  * TF-IDF ada di dalam Pipeline, jadi di-fit ulang pada tiap fold.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import RANDOM_STATE
from .metrics import macro_f1
from .preprocessing import TOKEN_PATTERN_EMOJI


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: callable
    grid: dict


MODEL_SPECS = {
    "NB": ModelSpec("NB", lambda: ComplementNB(), {"clf__alpha": [0.1, 0.3, 1.0]}),
    "LR": ModelSpec("LR", lambda: LogisticRegression(class_weight="balanced", max_iter=2000,
                                                      random_state=RANDOM_STATE),
                    {"clf__C": [0.3, 1.0, 3.0, 10.0]}),
    "SVM": ModelSpec("SVM", lambda: LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
                     {"clf__C": [0.1, 0.3, 1.0]}),
}
FEATURE_SETS = ("word", "word+char")


def build_features(feature_set: str, keep_emoji: bool):
    """TF-IDF kata (unigram+bigram), opsional digabung n-gram karakter (tahan salah ketik/slang)."""
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=TOKEN_PATTERN_EMOJI if keep_emoji else r"(?u)\b\w\w+\b")
    if feature_set == "word":
        return word
    if feature_set == "word+char":
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        return FeatureUnion([("word", word), ("char", char)])
    raise ValueError(f"feature_set harus salah satu dari {FEATURE_SETS}")


def build_pipeline(model: str, feature_set: str, keep_emoji: bool) -> Pipeline:
    spec = MODEL_SPECS[model]
    return Pipeline([("tfidf", build_features(feature_set, keep_emoji)), ("clf", spec.factory())])


def outer_folds(y, n_outer: int = 5, seed: int = RANDOM_STATE) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold lingkar luar yang DIPAKAI BERSAMA oleh semua level model (klasik, transformer, LLM),
    sehingga prediksi out-of-fold mereka dapat dibandingkan secara berpasangan."""
    skf = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def nested_cv_predict(X: pd.Series, y: pd.Series, model: str, feature_set: str, keep_emoji: bool,
                      n_outer: int = 5, n_inner: int = 3, seed: int = RANDOM_STATE) -> dict:
    """Prediksi out-of-fold + skor per fold + hyperparameter terpilih."""
    spec = MODEL_SPECS[model]
    oof = np.empty(len(y), dtype=object)
    fold_f1, best_params = [], []

    for tr, te in outer_folds(y, n_outer, seed):
        search = GridSearchCV(
            build_pipeline(model, feature_set, keep_emoji), spec.grid, scoring="f1_macro",
            cv=StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed), n_jobs=-1)
        search.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = search.predict(X.iloc[te])
        fold_f1.append(macro_f1(y.iloc[te], oof[te]))
        best_params.append(search.best_params_)

    return {"oof": oof, "fold_f1": np.array(fold_f1), "best_params": best_params}


# ----------------------------------------------------------------------------- model final
def parse_key(key: str) -> tuple[str, str, str]:
    """'LR/emoji/word+char' -> ('LR', 'emoji', 'word+char')."""
    model, variant, feature_set = key.split("/")
    if model not in MODEL_SPECS or feature_set not in FEATURE_SETS:
        raise ValueError(f"Kunci model klasik tidak dikenal: {key}")
    return model, variant, feature_set


def fit_final_classical(X: pd.Series, y: pd.Series, key: str, seed: int = RANDOM_STATE, cv: int = 5):
    """Latih model klasik terpilih pada SELURUH gold standard.

    Hyperparameter dipilih dengan CV 5-fold. Model tanpa predict_proba (LinearSVC) dibungkus
    kalibrasi sigmoid agar keluaran akhirnya tetap berupa probabilitas yang bermakna.
    """
    from sklearn.calibration import CalibratedClassifierCV

    model, variant, feature_set = parse_key(key)
    search = GridSearchCV(build_pipeline(model, feature_set, variant == "emoji"), MODEL_SPECS[model].grid,
                          scoring="f1_macro", cv=StratifiedKFold(cv, shuffle=True, random_state=seed), n_jobs=-1)
    search.fit(X, y)
    est = search.best_estimator_
    if not hasattr(est, "predict_proba"):
        est = CalibratedClassifierCV(est, cv=cv, method="sigmoid").fit(X, y)
    return est, search.best_params_


def predict_proba_ordered(est, X) -> pd.DataFrame:
    """Probabilitas dengan kolom berurutan sesuai config.LABELS (scikit-learn mengurutkan kelas alfabetis)."""
    from .config import LABELS
    return pd.DataFrame(est.predict_proba(X), columns=list(est.classes_), index=getattr(X, "index", None))[LABELS]
