"""Pemuat data bersama (pengganti utils.py)."""
import pandas as pd

from .config import GOLD_FILE, LABELS, RAW_COMMENTS, REVIEW_FILE, VIDEOS_MASTER
from .preprocessing import clean_text, clean_text_emoji


def load_comments(path=RAW_COMMENTS) -> pd.DataFrame:
    """Komentar mentah, dengan kolom waktu sudah berupa datetime UTC."""
    df = pd.read_csv(path)
    for col in ("published_at", "updated_at", "video_published_at"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def load_videos(path=VIDEOS_MASTER) -> pd.DataFrame:
    return pd.read_csv(path)


def load_anotasi(label_source: str = "manual", path=REVIEW_FILE) -> pd.DataFrame:
    """File anotasi + kolom `label` siap pakai.

    'manual'  -> kolom `sentimen` (diisi manusia); baris kosong dibuang.
    'lexicon' -> kolom `sentimen_lexicon`; hanya untuk menguji alur kode.
    """
    kolom = {"manual": "sentimen", "lexicon": "sentimen_lexicon"}[label_source]
    df = pd.read_excel(path)
    label = df[kolom].astype("string").str.strip().str.capitalize()
    df["label"] = label.where(label.isin(LABELS))
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(str)
    df["text_final"] = df["text_final"].fillna("")
    if label_source == "lexicon":
        print("PERINGATAN: label lexicon hanya untuk uji kode, bukan hasil penelitian.")
    return df


TEXT_VARIANTS = {
    "clean": "huruf saja, emoji dibuang",
    "emoji": "huruf + emoji sebagai token",
    "stem": "stopword removal + stemming Sastrawi (emoji dibuang)",
}


def load_modeling_data(source: str = "gold") -> pd.DataFrame:
    """Dataset siap model: kolom comment_id, video_id, video_period, text_original,
    video_title, label, dan satu kolom per varian teks (`clean`, `emoji`, `stem`).

    source:
        'gold'  -> data/gold_standard.csv (untuk hasil yang boleh dilaporkan)
        'smoke' -> label lexicon, HANYA untuk menguji kode jalan. Jangan dilaporkan.
    """
    review = pd.read_excel(REVIEW_FILE)
    if source == "gold":
        if not GOLD_FILE.exists():
            raise FileNotFoundError(
                f"{GOLD_FILE} belum ada. Selesaikan anotasi (scripts/02-04) atau pakai --smoke.")
        gold = pd.read_csv(GOLD_FILE)
        df = gold.merge(review[["comment_id", "video_id", "video_title", "text_final"]], on="comment_id", how="left")
    elif source == "smoke":
        df = review.assign(label=review["sentimen_lexicon"])[
            ["comment_id", "video_id", "video_title", "video_period", "text_original", "text_final", "label"]]
    else:
        raise ValueError(source)

    df = df[df["label"].isin(LABELS)].reset_index(drop=True)
    df["clean"] = df["text_original"].map(clean_text)
    df["emoji"] = df["text_original"].map(clean_text_emoji)
    df["stem"] = df["text_final"].fillna("")
    return df.drop(columns=["text_final"])


def text_for_variant(texts: pd.Series, variant: str) -> pd.Series:
    """Terapkan varian teks pada teks asli komentar baru (untuk prediksi).

    'stem' memakai Sastrawi dan lambat (puluhan menit untuk >10 ribu komentar).
    """
    if variant == "clean":
        return texts.map(clean_text)
    if variant == "emoji":
        return texts.map(clean_text_emoji)
    if variant == "stem":
        from .preprocessing import stem_text
        return texts.map(lambda t: stem_text(clean_text(t)))
    raise ValueError(variant)
