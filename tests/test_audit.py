import pandas as pd

from sentimen import audit


def _df():
    return pd.DataFrame({
        "comment_id": ["a", "b", "c"],
        "video_id": ["v1", "v1", "v2"],
        "video_title": ["t1", "t1", "t2"],
        "text_original": ["bagus", "bagus", None],
        "author_channel_id": ["u1", "u2", "u1"],
        "published_at": pd.to_datetime(["2020-01-01"] * 3, utc=True),
        "video_period": ["2017-2020", "2017-2020", "2024-2026"],
        "video_published_at": pd.to_datetime(["2018-05-01", "2018-05-01", "2019-01-01"], utc=True),
    })


def test_overview_counts():
    ov = audit.overview(_df())
    assert ov["n_komentar"] == 3 and ov["n_video"] == 2
    assert ov["n_teks_kosong"] == 1 and ov["n_teks_identik"] == 1


def test_period_consistency_flags_mismatch():
    bad = audit.period_consistency(_df())
    assert list(bad["video_id"]) == ["v2"]
