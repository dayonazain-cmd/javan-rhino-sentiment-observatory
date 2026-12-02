import numpy as np
import pandas as pd
import pytest

from sentimen.metrics import bootstrap_ci, macro_f1, paired_bootstrap_diff
from sentimen.modeling import nested_cv_predict
from sentimen.preprocessing import clean_text_emoji


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    y = ["Positif", "Netral", "Negatif", "Negatif", "Positif", "Netral"]
    p = ["Positif", "Negatif", "Negatif", "Netral", "Positif", "Netral"]
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, labels=["Positif", "Netral", "Negatif"], average="macro"))


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.choice(["Positif", "Netral", "Negatif"], 200)
    p = np.where(rng.random(200) < 0.7, y, rng.choice(["Positif", "Netral", "Negatif"], 200))
    f1, lo, hi = bootstrap_ci(y, p, n_boot=500)
    assert lo <= f1 <= hi


def test_paired_diff_detects_better_model():
    rng = np.random.default_rng(2)
    y = rng.choice(["Positif", "Netral", "Negatif"], 300)
    good = np.where(rng.random(300) < 0.9, y, "Netral")
    bad = rng.choice(["Positif", "Netral", "Negatif"], 300)
    d = paired_bootstrap_diff(y, good, bad, n_boot=500)
    assert d["diff"] > 0.3 and d["lo"] > 0 and d["p_approx"] < 0.05


def test_emoji_kept_and_modifiers_removed():
    assert clean_text_emoji("Mantap👍🏻 banget😂😂") == "mantap 👍 banget 😂 😂"
    assert clean_text_emoji("🙏") == "🙏"
    assert clean_text_emoji(float("nan")) == ""


def test_nested_cv_learns_separable_data():
    pos = ["bagus sekali dukung", "mantap hebat setuju", "salut bagus keren"] * 12
    neg = ["tolak bodoh korupsi", "jelek buruk tolak", "kecewa gagal bodoh"] * 12
    net = ["badak ada di ujung kulon", "video ini tentang habitat", "lokasi taman nasional jawa"] * 12
    X = pd.Series(pos + neg + net)
    y = pd.Series(["Positif"] * len(pos) + ["Negatif"] * len(neg) + ["Netral"] * len(net))
    res = nested_cv_predict(X, y, "LR", "word", keep_emoji=False, n_outer=3, n_inner=2)
    assert macro_f1(y.to_numpy(), res["oof"]) > 0.9 and len(res["best_params"]) == 3
