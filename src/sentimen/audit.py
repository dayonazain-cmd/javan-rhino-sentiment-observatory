"""Audit kualitas dataset (Phase 1). Setiap fungsi mengembalikan DataFrame/dict ringkas."""
import pandas as pd

from .config import PERIOD_BOUNDS, PERIODS
from .preprocessing import clean_text, count_emoji, guess_language


def overview(df: pd.DataFrame) -> dict:
    return {
        "n_komentar": len(df),
        "n_video": df["video_id"].nunique(),
        "n_akun": df["author_channel_id"].nunique(),
        "rentang_komentar": f'{df["published_at"].min():%Y-%m-%d} s.d. {df["published_at"].max():%Y-%m-%d}',
        "n_teks_kosong": int(df["text_original"].isna().sum()),
        "n_comment_id_duplikat": int(df["comment_id"].duplicated().sum()),
        "n_teks_identik": int(df["text_original"].duplicated().sum()),
    }


def period_table(df: pd.DataFrame) -> pd.DataFrame:
    """Jumlah komentar dan video per periode."""
    t = df.groupby("video_period").agg(komentar=("comment_id", "size"), video=("video_id", "nunique"))
    t["persen_komentar"] = (t["komentar"] / t["komentar"].sum() * 100).round(1)
    t["komentar_per_video"] = (t["komentar"] / t["video"]).round(1)
    return t.reindex(PERIODS)


def period_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Baris yang tahun publikasi videonya tidak cocok dengan label periodenya."""
    year = df["video_published_at"].dt.year

    def inside(row_period, row_year):
        lo, hi = PERIOD_BOUNDS[row_period]
        return lo <= row_year <= hi

    ok = [inside(p, y) for p, y in zip(df["video_period"], year)]
    return df.loc[[not v for v in ok], ["video_id", "video_title", "video_period", "video_published_at"]] \
             .drop_duplicates("video_id")


def text_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Statistik teks per periode: panjang, bahasa, emoji, komentar sangat pendek."""
    clean = df["text_original"].map(clean_text)
    n_words = clean.str.split().str.len()
    out = pd.DataFrame({
        "periode": df["video_period"],
        "n_kata": n_words,
        "pendek_le2": n_words <= 2,
        "kosong_setelah_clean": clean == "",
        "bahasa": clean.map(guess_language),
        "ada_emoji": df["text_original"].map(count_emoji) > 0,
    })
    g = out.groupby("periode")
    res = pd.DataFrame({
        "median_kata": g["n_kata"].median(),
        "persen_pendek_le2": (g["pendek_le2"].mean() * 100).round(1),
        "persen_kosong_setelah_clean": (g["kosong_setelah_clean"].mean() * 100).round(1),
        "persen_inggris": (g["bahasa"].apply(lambda s: (s == "en").mean()) * 100).round(1),
        "persen_emoji": (g["ada_emoji"].mean() * 100).round(1),
    })
    return res.reindex(PERIODS)


def author_concentration(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Akun paling aktif. Dominasi satu akun/bot dapat membiaskan analisis."""
    vc = df["author_channel_id"].value_counts()
    top_df = vc.head(top).rename("n_komentar").to_frame()
    top_df["persen"] = (top_df["n_komentar"] / len(df) * 100).round(2)
    top_df["author"] = df.drop_duplicates("author_channel_id").set_index("author_channel_id") \
                         .loc[top_df.index, "author"].values
    return top_df


def video_concentration(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    vc = df.groupby(["video_id", "video_title", "video_period"]).size().rename("n_komentar") \
           .sort_values(ascending=False).head(top).reset_index()
    vc["persen"] = (vc["n_komentar"] / len(df) * 100).round(1)
    return vc


def sample_representativeness(population: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Bandingkan sampel anotasi dengan populasi (panjang, like, share video) per periode."""
    pop = population.assign(n_kata=population["text_original"].map(lambda t: len(clean_text(t).split())))
    smp = sample.assign(n_kata=sample["text_original"].map(lambda t: len(clean_text(t).split())))
    rows = []
    for p in PERIODS:
        a, b = pop[pop["video_period"] == p], smp[smp["video_period"] == p]
        rows.append({
            "periode": p,
            "n_populasi": len(a), "n_sampel": len(b),
            "median_kata_pop": a["n_kata"].median(), "median_kata_sampel": b["n_kata"].median(),
            "median_like_pop": a["like_count"].median(), "median_like_sampel": b["like_count"].median(),
            "video_pop": a["video_id"].nunique(), "video_sampel": b["video_id"].nunique(),
        })
    return pd.DataFrame(rows).set_index("periode")


def lexicon_distribution(sample: pd.DataFrame) -> pd.DataFrame:
    """Distribusi label lexicon per periode (persen). Netral yang terlalu dominan = tanda lexicon lemah."""
    t = pd.crosstab(sample["video_period"], sample["sentimen_lexicon"], normalize="index") * 100
    return t.round(1).reindex(PERIODS)
