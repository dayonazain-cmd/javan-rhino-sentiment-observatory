"""Konfigurasi dan fungsi bersama untuk notebook 04 dan 05."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path('data')
FIG_DIR = Path('figures')
REVIEW_FILE = DATA_DIR / 'anotasi_review.xlsx'

LABELS = ['Positif', 'Netral', 'Negatif']
PALETTE = {'Positif': '#2ecc71', 'Netral': '#95a5a6', 'Negatif': '#e74c3c'}
PERIODS = ['2011-2016', '2017-2020', '2021-2023', '2024-2026']


def load_anotasi(label_source='manual', path=REVIEW_FILE):
    """Baca file anotasi dan tambahkan kolom `label` yang siap dipakai.

    label_source:
        'manual'  -> kolom `sentimen`, diisi manusia. Baris yang masih kosong dibuang.
        'lexicon' -> kolom `sentimen_lexicon`, label otomatis. Hanya untuk menguji
                     alur kode, BUKAN untuk dilaporkan sebagai hasil penelitian.
    """
    kolom = {'manual': 'sentimen', 'lexicon': 'sentimen_lexicon'}[label_source]

    df = pd.read_excel(path)
    label = df[kolom].astype('string').str.strip().str.capitalize()
    df['label'] = label.where(label.isin(LABELS))
    df = df.dropna(subset=['label']).reset_index(drop=True)
    df['label'] = df['label'].astype(str)
    df['text_final'] = df['text_final'].fillna('')

    if label_source == 'lexicon':
        print('PERINGATAN: memakai label lexicon. Skor model hanya menunjukkan seberapa baik '
              'model meniru lexicon, bukan akurasi sentimen yang sebenarnya.')
    return df
