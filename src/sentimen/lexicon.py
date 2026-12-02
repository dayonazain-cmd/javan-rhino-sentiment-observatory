"""Pelabelan berbasis lexicon (baseline). Dipindahkan apa adanya dari notebook 03.

PENTING: keluaran modul ini adalah tebakan awal untuk mempercepat anotasi, BUKAN ground truth.
"""
import re

import pandas as pd

POSITIF = [
    'bagus', 'baik', 'setuju', 'sepakat', 'dukung', 'mendukung', 'semoga', 'mudah-mudahan',
    'mudah mudahan', 'berhasil', 'sukses', 'sukseskan', 'mantap', 'keren', 'hebat',
    'luar biasa', 'terima kasih', 'makasih', 'thanks', 'thx', 'apresiasi', 'respek', 'salut',
    'lanjutkan', 'teruskan', 'benar', 'tepat', 'bijak', 'baik sekali', 'bagus sekali',
    'perlu', 'harus', 'penting', 'lindungi', 'selamatkan', 'lestarikan', 'konservasi',
    'sadar', 'peduli', 'perhatian', 'amin', 'aamiin', 'aminn', 'alhamdulillah',
    'masya allah', 'subhanallah', 'good', 'nice', 'great', 'excellent',
]

NEGATIF = [
    # umpatan dan hinaan
    'bodoh', 'goblok', 'tolol', 'idiot', 'bangsat', 'anjing', 'kampret', 'anjir', 'anjay',
    'asw', 'asu', 'bego', 'dungu', 'sinting', 'edan', 'brengsek', 'keparat',
    # tuduhan
    'korup', 'korupsi', 'curang', 'bohong', 'dusta', 'tipu', 'penipu', 'tamak', 'serakah',
    'rakus', 'egois', 'zalim', 'kejam', 'pemerintah gagal', 'pemerintah salah', 'pemerintah bodoh',
    # penolakan
    'tidak setuju', 'menolak', 'tolak', 'nolak', 'protes', 'kecam', 'kritik', 'jangan',
    'stop', 'hentikan', 'batalkan', 'batal', 'copot', 'bubarkan',
    # emosi dan kondisi
    'kasihan', 'kasian', 'prihatin', 'miris', 'memalukan', 'malu', 'parah', 'sedih',
    'marah', 'kecewa', 'mengecewakan', 'menyedihkan', 'geram', 'muak', 'jijik', 'eman',
    'sayang sekali', 'rusak', 'hancur', 'mati', 'punah', 'habis', 'gagal',
    'pathetic', 'shame',
]

# Kata isu: bukan kata sentimen, tapi di domain ini biasanya muncul pada komentar kritis
NEGATIF_ISU = [
    'tambang', 'mining', 'investor', 'asing', 'china', 'cina', 'proyek', 'uang', 'duit',
    'bisnis', 'kapitalis', 'komersil', 'komersial', 'eksploitasi', 'rampas', 'jarah',
    'rezim', 'penguasa', 'pejabat', 'elit', 'oligarki', 'demi', 'dibalik', 'dibelakang',
    'skenario', 'konspirasi', 'demi uang', 'demi proyek', 'demi tambang',
    # Nama tokoh: pada data ini muncul hampir selalu di komentar kritis (diuji pada
    # 98 komentar berlabel manual dari versi 1: tanpa kata ini kecocokan turun 53% -> 41%)
    'hasyim', 'hasim', 'jokowi', 'prabowo',
]

NEGASI = {'tidak', 'bukan', 'jangan', 'belum', 'nggak', 'gak', 'tak'}
EMOJI_NEGATIF = ['🤬', '😡', '😠', '💩', '🤮', '👎', '😤', '💔', '😢']
EMOJI_POSITIF = ['❤', '👍', '🙏', '😍', '🔥', '✨']

POLA_SARKASME = re.compile(
    r'\b(?:mantap|bagus|hebat|pinter|jenius|cerdas)\s+(?:banget|sekali|bener|betul|amat|pol|bgt)\b')
KONTEKS_SARKASME = ['tambang', 'hasyim', 'pemerintah', 'pejabat', 'demi']


def kompilasi(kata_list):
    """Regex pencocok kata utuh. Kata pendek (<=4 huruf) harus persis; kata panjang boleh
    berakhiran imbuhan (mis. 'dukung' cocok dengan 'dukungan'). Ini mencegah 'asu' cocok
    dengan 'asuransi' atau 'amin' dengan 'examine'."""
    pola = [re.escape(k) + (r'\b' if len(k) <= 4 else r'\w*') for k in sorted(kata_list, key=len, reverse=True)]
    return re.compile(r'\b(?:' + '|'.join(pola) + ')')


RE_POSITIF = kompilasi(POSITIF)
RE_NEGATIF = kompilasi(NEGATIF + NEGATIF_ISU)
POSITIF_SATU_KATA = {k for k in POSITIF if ' ' not in k}


def skor_lexicon(teks):
    """Return (skor_positif, skor_negatif) untuk satu komentar."""
    if pd.isna(teks):
        return 0, 0
    asli, t = str(teks), str(teks).lower()

    pos = len(set(RE_POSITIF.findall(t)))
    neg = len(set(RE_NEGATIF.findall(t)))

    # Negasi: "tidak bagus" bukan positif
    tokens = re.findall(r'\w+', t)
    for kata, berikutnya in zip(tokens, tokens[1:]):
        if kata in NEGASI and berikutnya in POSITIF_SATU_KATA and pos > 0:
            pos -= 1
            neg += 1

    # Emoji
    if any(e in asli for e in EMOJI_NEGATIF):
        neg += 2
    if any(e in asli for e in EMOJI_POSITIF):
        pos += 2

    # Sarkasme: pujian berlebihan pada komentar yang menyinggung tambang/pemerintah
    if POLA_SARKASME.search(t) and any(k in t for k in KONTEKS_SARKASME):
        neg += 2
        pos = 0

    return pos, neg


def prelabel(teks):
    pos, neg = skor_lexicon(teks)
    if pos > neg:
        return 'Positif'
    if neg > pos:
        return 'Negatif'
    return 'Netral'
