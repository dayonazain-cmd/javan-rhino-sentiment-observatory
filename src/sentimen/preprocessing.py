"""Pembersihan teks komentar. Fungsi murni, tanpa efek samping, mudah diuji."""
import html
import re

import pandas as pd

SLANG = {
    "yg": "yang", "gak": "tidak", "ga": "tidak", "gk": "tidak", "tdk": "tidak",
    "gw": "saya", "gue": "saya", "gua": "saya", "ane": "saya", "sy": "saya",
    "aja": "saja", "tu": "itu", "udah": "sudah", "dah": "sudah", "sdh": "sudah",
    "bgt": "banget", "bngt": "banget", "dgn": "dengan", "utk": "untuk",
    "dr": "dari", "krn": "karena", "jg": "juga", "blm": "belum",
    "gmn": "bagaimana", "gimana": "bagaimana", "knp": "kenapa",
    "kalo": "kalau", "kl": "kalau", "tp": "tapi", "tpi": "tapi",
    "trs": "terus", "trus": "terus", "emg": "memang", "mmg": "memang",
    "orng": "orang", "org": "orang", "bikin": "buat", "pake": "pakai",
    "dll": "dan lain lain", "dsb": "dan sebagainya", "tsb": "tersebut",
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<.*?>")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    """Case folding, buang URL/HTML/non-huruf, normalisasi kata gaul."""
    if pd.isna(text):
        return ""
    text = html.unescape(str(text).lower())
    text = _URL.sub("", text)
    text = _TAG.sub("", text)
    text = _NON_ALPHA.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return " ".join(SLANG.get(token, token) for token in text.split())


_EMOJI_CHARS = "\U0001F300-\U0001FAFF\u2600-\u27BF\u2764"
_EMOJI_MODIFIERS = re.compile("[\uFE0F\u200d\U0001F3FB-\U0001F3FF]")  # variation selector, ZWJ, warna kulit
_NON_ALPHA_KEEP_EMOJI = re.compile(rf"[^a-z\s{_EMOJI_CHARS}]")
_EMOJI_SPLIT = re.compile(rf"([{_EMOJI_CHARS}])")


def clean_text_emoji(text) -> str:
    """Seperti clean_text, tetapi emoji dipertahankan sebagai token tersendiri.

    Emoji membawa sinyal sentimen (dan sarkasme: 😂 sangat sering di data ini). Bobotnya
    dipelajari model, bukan dipetakan manual. Penanda warna kulit dan ZWJ dibuang
    supaya 👍🏻 dan 👍 menjadi token yang sama.
    """
    if pd.isna(text):
        return ""
    text = html.unescape(str(text).lower())
    text = _EMOJI_MODIFIERS.sub("", text)
    text = _URL.sub("", text)
    text = _TAG.sub("", text)
    text = _NON_ALPHA_KEEP_EMOJI.sub(" ", text)
    text = _EMOJI_SPLIT.sub(r" \1 ", text)
    text = _SPACES.sub(" ", text).strip()
    return " ".join(SLANG.get(token, token) for token in text.split())


# Pola token untuk TfidfVectorizer: kata (>=2 huruf) ATAU satu emoji.
TOKEN_PATTERN_EMOJI = rf"(?u)\b\w\w+\b|[{_EMOJI_CHARS}]"


_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\u2764\uFE0F]"
)


def count_emoji(text) -> int:
    """Jumlah emoji dalam teks asli (emoji dibuang oleh clean_text, tapi membawa sinyal)."""
    return 0 if pd.isna(text) else len(_EMOJI.findall(str(text)))


_ID_HINT = {"yang", "dan", "di", "ini", "itu", "tidak", "untuk", "dengan", "dari", "ada",
            "saya", "kita", "jangan", "kalau", "sudah", "badak", "pemerintah", "banget"}
_EN_HINT = {"the", "and", "is", "are", "to", "of", "this", "that", "for", "with", "they",
            "rhino", "rhinos", "should", "was", "not", "have", "it", "in", "so"}


def guess_language(text_clean: str) -> str:
    """Heuristik bahasa berbasis kata fungsi: 'id', 'en', atau 'unk'.

    Sengaja sederhana (tanpa dependensi). Cukup untuk audit proporsi, TIDAK untuk
    memfilter data tanpa verifikasi manual.
    """
    tokens = set(text_clean.split())
    id_hits, en_hits = len(tokens & _ID_HINT), len(tokens & _EN_HINT)
    if id_hits == en_hits:
        return "unk"
    return "id" if id_hits > en_hits else "en"


def stem_text(text_clean: str, _cache={}) -> str:
    """Stopword removal + stemming Sastrawi (impor malas karena lambat dimuat)."""
    if not _cache:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

        _cache["stem"] = StemmerFactory().create_stemmer()
        _cache["stop"] = StopWordRemoverFactory().create_stop_word_remover()
    return _cache["stem"].stem(_cache["stop"].remove(text_clean))


_MENTION = re.compile(r"@\w+")


def prepare_for_bert(text, demojize: bool = True) -> str:
    """Input untuk IndoBERT/IndoBERTweet.

    Mengikuti konvensi IndoBERTweet: URL -> HTTPURL, @mention -> @USER, emoji -> teks Indonesia
    (kosakata BERT tidak memuat emoji). Huruf besar/kecil dan tanda baca dibiarkan; tokenizer yang menangani.
    """
    if pd.isna(text):
        return ""
    t = html.unescape(str(text))
    t = _URL.sub("HTTPURL", t)
    t = _MENTION.sub("@USER", t)
    t = _EMOJI_MODIFIERS.sub("", t)
    if demojize:
        import emoji
        t = emoji.demojize(t, language="id", delimiters=(" ", " ")).replace("_", " ")
    return _SPACES.sub(" ", t).strip()
