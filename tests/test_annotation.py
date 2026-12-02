import pandas as pd
import pytest

from sentimen import annotation as an


def _review(n=40):
    periods = ["2011-2016", "2017-2020", "2021-2023", "2024-2026"]
    return pd.DataFrame({
        "comment_id": [f"c{i}" for i in range(n)],
        "video_period": [periods[i % 4] for i in range(n)],
        "video_title": "judul", "text_original": [f"teks {i}" for i in range(n)],
        "sentimen_lexicon": "Netral",
    })


def _frame(ids, labels, period="2024-2026"):
    return pd.DataFrame({"label": labels, "video_period": period, "text_original": "x",
                         "video_title": "t", "catatan": "", "flag": ""},
                        index=pd.Index(ids, name="comment_id"))


def test_frames_hide_lexicon_and_overlap_is_subset():
    a, b = an.make_annotator_frames(_review(), n_overlap=8)
    assert "sentimen_lexicon" not in a.columns and len(a) == 40 and len(b) == 8
    assert set(b["comment_id"]) <= set(a["comment_id"])


def test_agreement_perfect_and_interpret():
    ids = [f"c{i}" for i in range(12)]
    labels = ["Positif", "Netral", "Negatif"] * 4
    r = an.agreement(_frame(ids, labels), _frame(ids, labels))
    assert r["kappa"] == pytest.approx(1.0) and r["persen_sepakat"] == 1.0
    assert an.interpret_kappa(0.5) == "sedang" and an.interpret_kappa(0.9) == "sangat baik"


def test_disagreements_and_gold_sources():
    ids = ["c1", "c2", "c3", "c4"]
    a = _frame(ids, ["Positif", "Negatif", "Netral", "Positif"])
    b = _frame(ids[:3], ["Positif", "Netral", "Netral"])
    d = an.disagreements(a, b)
    assert list(d["comment_id"]) == ["c2"]

    sebelum = an.build_gold(a, b, d)            # belum diadjudikasi -> c2 tidak masuk
    assert "c2" not in set(sebelum["comment_id"])
    d["label_final"] = "negatif"                # normalisasi huruf kecil
    gold = an.build_gold(a, b, d).set_index("comment_id")
    assert gold.loc["c2", "sumber"] == "adjudikasi" and gold.loc["c2", "label"] == "Negatif"
    assert gold.loc["c4", "sumber"] == "tunggal" and gold.loc["c1", "sumber"] == "sepakat"


def test_invalid_label_rejected(tmp_path):
    df = _review(4)[["comment_id", "video_period", "video_title", "text_original"]]
    df["sentimen"] = ["Positif", "Bagus", "", ""]
    df["flag"], df["catatan"] = "", ""
    p = tmp_path / "x.xlsx"
    an.write_annotation_xlsx(df, p)
    with pytest.raises(ValueError, match="tidak valid"):
        an.load_annotator_file(p)


def test_adjudication_file_can_be_written(tmp_path):
    a = _frame(["c1", "c2"], ["Positif", "Negatif"])
    b = _frame(["c1", "c2"], ["Positif", "Netral"])
    p = tmp_path / "adj.xlsx"
    an.write_annotation_xlsx(an.disagreements(a, b), p)
    assert list(pd.read_excel(p)["comment_id"]) == ["c2"]
