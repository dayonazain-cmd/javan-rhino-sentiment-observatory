import numpy as np
import pandas as pd
import pytest

from sentimen import llm
from sentimen.comparison import comparison_table, complexity_rank, discover, hard_examples, select_model
from sentimen.config import LABELS
from sentimen.metrics import expected_calibration_error
from sentimen.modeling import fit_final_classical, outer_folds, predict_proba_ordered
from sentimen.transformer import TrainConfig, class_weights, proba_to_labels, split_train_val


def _gold(n=150, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.choice(LABELS, n, p=[.25, .35, .4])
    periods = ["2011-2016", "2017-2020", "2021-2023", "2024-2026"]
    return pd.DataFrame({
        "comment_id": [f"c{i}" for i in range(n)], "label": labels,
        "text_original": [f"komentar unik nomor {i} {l}" for i, l in enumerate(labels)],
        "video_title": "judul", "video_period": [periods[i % 4] for i in range(n)]})


# ------------------------------------------------------------------ fold, bobot, kalibrasi
def test_outer_folds_cover_each_item_once_and_are_deterministic():
    y = _gold()["label"]
    folds = outer_folds(y)
    all_test = np.concatenate([te for _, te in folds])
    assert sorted(all_test) == list(range(len(y)))
    assert all(len(set(tr) & set(te)) == 0 for tr, te in folds)
    assert all((a[1] == b[1]).all() for a, b in zip(folds, outer_folds(y)))


def test_class_weights_favor_rare_class():
    w = class_weights(np.array([0] * 70 + [1] * 20 + [2] * 10))
    assert w[2] > w[1] > w[0] and w.mean() > 0


def test_split_train_val_is_stratified_and_disjoint():
    df = _gold(200)
    y_int = np.array([LABELS.index(l) for l in df["label"]])
    tr = np.arange(0, 160)
    fit, val = split_train_val(tr, y_int, 0.1, seed=1)
    assert set(fit).isdisjoint(val) and set(fit) | set(val) == set(tr)
    assert set(y_int[val]) == set(y_int[fit])        # semua kelas ada di validasi


def test_proba_to_labels_and_ece():
    p = np.array([[.9, .05, .05], [.1, .8, .1], [.1, .1, .8]])
    assert list(proba_to_labels(p)) == ["Positif", "Netral", "Negatif"]
    y = ["Positif", "Netral", "Negatif"]
    assert expected_calibration_error(y, np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]])) == pytest.approx(0)
    over = expected_calibration_error(["Negatif", "Positif", "Netral"], p)   # yakin 80-90% tapi salah semua
    assert over > 0.7
    assert TrainConfig("indobert").key == "IndoBERT/ft" and "lr2e-05" in TrainConfig().run_name


# ------------------------------------------------------------------ LLM
class FakeClient:
    model = "fake"

    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        text = user.split("Komentar:")[-1]
        for l in LABELS:
            if l in text:
                return f'{{"label": "{l}"}}'
        return "tidak tahu"


@pytest.mark.parametrize("raw,expected", [
    ('{"label": "Positif"}', "Positif"), ('Jawaban: {"label":"negatif"}', "Negatif"),
    ("Netral", "Netral"), ("antara positif dan negatif", None), ("", None), ('{"label": "Bagus"}', None)])
def test_parse_label(raw, expected):
    assert llm.parse_label(raw) == expected


def test_fewshot_examples_never_leak_the_evaluated_item():
    df = _gold(150)
    prompts = llm.build_prompts(df, "few", k_per_class=3)
    for i, p in enumerate(prompts):
        shots, target = p.split("Labeli komentar berikut.")
        assert df["text_original"].iloc[i] not in shots, "komentar yang dinilai muncul sebagai contoh"
        assert df["text_original"].iloc[i] in target
    assert "Contoh komentar" not in llm.build_prompts(df, "zero")[0]


def test_classify_uses_cache_and_flags_parse_failures(tmp_path):
    df = _gold(30)
    prompts = llm.build_prompts(df, "zero")
    prompts[0] = llm.build_user_prompt("zzz tanpa label", "judul")
    client, cache = FakeClient(), llm.ResponseCache(tmp_path / "c.jsonl")
    r1 = llm.classify(prompts, client, cache, workers=2)
    first = client.calls
    r2 = llm.classify(prompts, client, llm.ResponseCache(tmp_path / "c.jsonl"), workers=2)   # cache dibaca ulang dari disk
    assert client.calls == first and list(r1["pred"]) == list(r2["pred"])
    assert not r1["parse_ok"].iloc[0] and r1["pred"].iloc[0] == "Netral" and r1["parse_ok"].iloc[1:].all()
    assert llm.estimate_cost(prompts)["n_panggilan"] == 30


# ------------------------------------------------------------------ perbandingan dan pemilihan model
def _preds(y, acc, seed):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(len(y)) < acc, y, rng.choice(LABELS, len(y)))


def test_parsimony_prefers_simple_model_when_difference_is_not_significant():
    y = _gold(600)["label"].to_numpy()
    base = pd.DataFrame({"comment_id": [f"c{i}" for i in range(600)], "label": y,
                         "LR/emoji/word": _preds(y, .80, 1), "IndoBERTweet/ft": _preds(y, .81, 2)})
    table = comparison_table(base, {}, n_boot=300)
    sel = select_model(base, table, n_boot=300)
    assert sel["key"] == "LR/emoji/word"


def test_complex_model_chosen_when_significantly_better():
    y = _gold(600)["label"].to_numpy()
    base = pd.DataFrame({"comment_id": [f"c{i}" for i in range(600)], "label": y,
                         "LR/emoji/word": _preds(y, .55, 1), "IndoBERTweet/ft": _preds(y, .93, 2)})
    sel = select_model(base, comparison_table(base, {}, n_boot=300), n_boot=300)
    assert sel["key"] == "IndoBERTweet/ft"
    assert complexity_rank("NB/clean/word") < complexity_rank("LR/clean/word+char") < complexity_rank("IndoBERTweet/ft") < complexity_rank("LLM-fewshot/x")
    assert len(hard_examples(base, ["LR/emoji/word", "IndoBERTweet/ft"])) < 60


def test_discover_merges_runs_and_skips_smoke_and_partial(tmp_path):
    y = _gold(40)[["comment_id", "label"]]
    for name, col in [("klasik_1", "LR/a"), ("transformer_x", "BERT/ft"), ("SMOKE_klasik", "S/x"), ("PARTIAL_llm", "P/x")]:
        d = tmp_path / name
        d.mkdir()
        y.assign(**{col: y["label"]}).to_csv(d / "oof_predictions.csv", index=False)
    base, probas = discover(tmp_path)
    assert {"LR/a", "BERT/ft"} <= set(base.columns) and not {"S/x", "P/x"} & set(base.columns)
    assert list(discover(tmp_path, smoke=True)[0].columns) == ["comment_id", "label", "S/x"]
    bad = tmp_path / "klasik_2"
    bad.mkdir()
    y.assign(**{"LR/b": y["label"]}).assign(label="Netral").to_csv(bad / "oof_predictions.csv", index=False)
    with pytest.raises(ValueError, match="Label gold berbeda"):
        discover(tmp_path)


def test_final_classical_returns_ordered_probabilities():
    pos, neg, net = ["bagus dukung mantap"] * 15, ["tolak bodoh korupsi"] * 15, ["habitat ujung kulon"] * 15
    X = pd.Series(pos + neg + net)
    y = pd.Series(["Positif"] * 15 + ["Negatif"] * 15 + ["Netral"] * 15)
    for key in ("LR/clean/word", "SVM/clean/word"):             # SVM tak punya predict_proba -> dikalibrasi
        est, _ = fit_final_classical(X, y, key, cv=3)
        proba = predict_proba_ordered(est, pd.Series(["bagus dukung", "tolak bodoh"]))
        assert list(proba.columns) == LABELS
        assert proba.idxmax(axis=1).tolist() == ["Positif", "Negatif"]


def test_modeling_data_has_columns_needed_by_llm_and_models():
    from sentimen.data import load_modeling_data
    df = load_modeling_data("smoke")
    assert {"comment_id", "video_title", "video_period", "text_original", "label", "clean", "emoji", "stem"} <= set(df.columns)
    assert llm.build_prompts(df.head(10), "zero")[0].startswith("Labeli komentar")   # regresi: dulu KeyError video_title
