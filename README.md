# Analisis Sentimen Translokasi Badak Jawa

Analisis sentimen publik terhadap isu translokasi Badak Jawa (*Rhinoceros sondaicus*) dari komentar YouTube,
dibandingkan antar empat periode (2011-2016, 2017-2020, 2021-2023, 2024-2026).

<img src="assets/badak.jpeg" width="500" alt="Badak Jawa">

## Status

| Tahap | Status |
|---|---|
| Pengumpulan data | Selesai: 12.881 komentar dari 180 video |
| Sampel anotasi | Selesai: 1.200 komentar (300 per periode) |
| Label otomatis (lexicon) | Selesai, **hanya tebakan awal** |
| **Anotasi manual** | **Belum dikerjakan** (kolom `sentimen` di `data/anotasi_review.xlsx` kosong) |
| Pemodelan dan uji antar periode | Kode siap, **hasil belum boleh dilaporkan** sebelum anotasi manual |

Alasannya: model yang dilatih pada label lexicon hanya belajar meniru lexicon. Pada 98 komentar berlabel manual
dari versi awal proyek (`data/arsip/pilot_v1_anotasi_manual.csv`, satu video, 85% Negatif), lexicon hanya cocok
53% dengan label manusia.

## Alur

| Notebook | Isi | Keluaran |
|---|---|---|
| `01_scraping_videos.ipynb` | Cari video per keyword x periode, hapus duplikat, ambil statistik, saring relevansi | `data/videos_master_list.csv` |
| `02_scraping_comments.ipynb` | Ambil maks. 500 komentar per video relevan (bisa dilanjutkan) | `data/comments_raw.csv` |
| `03_preprocessing_labeling.ipynb` | Cleaning, sampling per periode, stemming, pre-label lexicon | `data/anotasi_review.xlsx` |
| `04_modeling.ipynb` | TF-IDF + Naive Bayes / SVM / Logistic Regression, uji chi-square antar periode | `figures/04_hasil_model.png` |
| `05_visualization.ipynb` | Distribusi, tren per periode, word cloud, kata teratas | `figures/05_*.png` |

Notebook 01-02 memakai YouTube API (kuota 10.000 unit/hari). Data hasilnya sudah ada di folder `data/`,
jadi notebook 03-05 bisa langsung dijalankan tanpa API key.

## Cara menjalankan

```bash
pip install -r requirements.txt
pip install -e .            # memasang paket src/sentimen
cp .env.example .env        # isi YOUTUBE_API_KEY (hanya perlu untuk notebook 01-02)
jupyter notebook
```

## Anotasi manual (gold standard)

Baca dulu `docs/PEDOMAN_ANOTASI.md`. Cara tercepat memakai **alat anotasi** (HTML offline, pintasan keyboard):

1. Buka `data/annotasi/alat_anotasi_A.html` di Chrome/Firefox. Tekan **1/2/3** (Positif/Netral/Negatif),
   **S/T/B/U** untuk flag, **←** untuk kembali, **N** ke komentar yang belum dilabeli.
   Progres tersimpan otomatis di browser; klik **Ekspor CSV** secara berkala sebagai cadangan.
2. Annotator B melakukan hal yang sama dengan `alat_anotasi_B.html`, **mandiri** (300 komentar).
3. Masukkan hasilnya ke Excel:

```bash
python scripts/02c_import_labels.py --annotator A --csv ~/Downloads/label_annotator_A.csv
python scripts/02c_import_labels.py --annotator B --csv ~/Downloads/label_annotator_B.csv
python scripts/03_agreement.py              # kappa + daftar komentar yang berbeda label
# isi kolom label_final di data/annotasi/adjudikasi.xlsx
python scripts/04_build_gold.py             # -> data/gold_standard.csv
python scripts/04b_evaluate_lexicon.py      # -> reports/lexicon_evaluation.md
python scripts/04c_phase1_status.py         # cek: Phase 1 sudah selesai?
```

Mengisi langsung di Excel (`annotator_A.xlsx`) tetap bisa. Alat dan Excel tidak boleh dipakai bergantian
untuk baris yang sama tanpa impor, supaya tidak ada label yang bentrok (impor melindungi dari penimpaan
kecuali memakai `--force`). Label lexicon dan periode sengaja **tidak ditampilkan** ke annotator.

Baris yang sudah terisi di Excel akan ikut dimuat ketika alat dibuat ulang (`scripts/02b_build_annotation_tool.py`).

## Keterbatasan yang perlu disebut di laporan

- Komentar diambil dengan urutan `relevance` (maks. 500 per video), jadi condong ke komentar populer, bukan sampel acak seluruh komentar.
- Sekitar 71% komentar berasal dari video periode 2024-2026. Sampel dibuat sama banyak per periode agar adil, tetapi komposisi video tiap periode tetap berbeda.
- Relevansi video disaring otomatis dari judul, lalu dikoreksi manual pada beberapa video.
- Stemming Sastrawi hanya tepat untuk bahasa Indonesia; sekitar 7% komentar berbahasa Inggris.
- Teks yang dipakai model membuang emoji, padahal emoji membawa sinyal sentimen.

## Struktur folder

```
.
|-- 01_scraping_videos.ipynb ... 05_visualization.ipynb
|-- utils.py                 # konstanta dan pemuat data bersama (notebook 04-05)
|-- data/
|   |-- videos_master_list.csv
|   |-- comments_raw.csv
|   |-- scrape_status_log.csv
|   |-- anotasi_review.xlsx
|   `-- arsip/pilot_v1_anotasi_manual.csv
|-- figures/                 # dibuat oleh notebook 04-05
`-- assets/badak.jpeg
```

## Author

Dayona Zain - https://github.com/dayonazain-cmd


## Pengembangan (mengikuti PROJECT_DEVELOPMENT_GUIDELINE)

| Tahap | Isi | Status |
|---|---|---|
| 1.1 | Struktur modular `src/sentimen`, tes, audit dataset (`reports/data_audit.md`) | Selesai |
| 1.2 | Pedoman, alat anotasi, kappa, adjudikasi, pembentuk gold standard | Kode selesai, **menunggu anotasi manual** |
| 1.3 | Evaluasi lexicon vs gold standard, pemeriksa status Phase 1 | Kode selesai, menunggu gold standard |
| 1.3 | Evaluasi lexicon terhadap gold standard | Menunggu 1.2 |
| 2.1 | Benchmark klasik: TF-IDF + NB/LR/SVM, nested CV, bootstrap CI, MLflow, ablasi emoji dan fitur karakter | Kode selesai, **menunggu gold standard** |
| 2.2 | Fine-tuning IndoBERT/IndoBERTweet (`06`, notebook Colab) | Kode selesai, **perlu GPU + gold standard** |
| 2.3 | Benchmark LLM zero/few-shot (`07`) | Kode selesai, **perlu API key + gold standard** |
| 2.4 | Perbandingan, pemilihan model (parsimoni), model final, prediksi seluruh data (`08`-`10`) | Kode selesai |

Audit: `python scripts/01_audit_dataset.py`. Tes: `pytest`.

## Benchmark klasik (Level 1)

```bash
python scripts/05_train_classical.py --smoke --quick   # uji kode dengan label lexicon (BUKAN hasil)
python scripts/05_train_classical.py                   # setelah data/gold_standard.csv ada
mlflow ui --backend-store-uri sqlite:///mlflow.db      # lihat perbandingan eksperimen
```

Keluaran di `reports/experiments/klasik_<waktu>/`: `laporan.md`, `hasil.csv`, `oof_predictions.csv`,
`error_model_terbaik.csv`, `confusion_matrix.png`. Protokol: nested CV (5 luar x 3 dalam), prediksi
out-of-fold untuk seluruh gold standard, CI 95% bootstrap, uji selisih berpasangan, baseline mayoritas dan lexicon.
Dimensi yang dibandingkan: model (NB/LR/SVM), teks (`clean`, `emoji`, `stem`), fitur (`word`, `word+char`).

## Phase 2: Model Development (urutan menjalankan)

Prasyarat: `data/gold_standard.csv` (hasil Phase 1; cek dengan `scripts/04c_phase1_status.py`).

```bash
python scripts/05_train_classical.py                    # Level 1 (CPU, beberapa menit)
# Level 2: di GPU. Paling mudah lewat notebooks/06_finetune_colab.ipynb
python scripts/06_finetune_transformer.py --model both
# Level 3: LLM via API (respons di-cache; aman diulang)
python scripts/07_llm_benchmark.py --mode both --dry-run   # lihat perkiraan biaya dulu
python scripts/07_llm_benchmark.py --mode both
# Bandingkan semua, pilih model akhir
python scripts/08_compare_models.py                     # -> reports/phase2_model_comparison.md, data/selected_model.json
python scripts/09_train_final_model.py                  # latih model terpilih pada seluruh gold
python scripts/10_predict_all.py                        # -> data/predictions_all.csv (bahan Phase 3)
```

Prinsip: semua level memakai **fold identik** (`modeling.outer_folds`) sehingga prediksi out-of-fold dapat
dibandingkan berpasangan. Model dipilih dengan **aturan parsimoni**: yang paling sederhana di antara model
yang tidak terbukti lebih buruk dari yang terbaik (CI bootstrap berpasangan mencakup 0). Contoh few-shot LLM
hanya diambil dari data latih fold bersangkutan. Hanya teks komentar dan judul video yang dikirim ke API LLM.
`prediksi` pada `predictions_all.csv` adalah keluaran model; label manusia ada di kolom `label_gold` terpisah.
