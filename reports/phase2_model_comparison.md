# Phase 2: Perbandingan Model

Data: 1200 komentar gold standard. Semua model dievaluasi dengan fold identik; CI 95% bootstrap 2000x.

## Hasil

| model          |   kerumitan |   macro_f1 |   ci_lo |   ci_hi |   akurasi |   f1_Positif |   f1_Netral |   f1_Negatif |   ece |
|:---------------|------------:|-----------:|--------:|--------:|----------:|-------------:|------------:|-------------:|------:|
| LR/emoji/word  |           2 |      0.779 |   0.754 |   0.804 |     0.807 |        0.773 |       0.85  |        0.714 |   nan |
| SVM/emoji/word |           2 |      0.771 |   0.745 |   0.798 |     0.804 |        0.765 |       0.849 |        0.7   |   nan |
| NB/emoji/word  |           1 |      0.701 |   0.672 |   0.728 |     0.721 |        0.713 |       0.764 |        0.625 |   nan |

## Baseline

| baseline   |   macro_f1 |   ci_lo |   ci_hi |
|:-----------|-----------:|--------:|--------:|
| majority   |      0.244 |   0.237 |   0.252 |
| lexicon    |      1     |   1     |   1     |

## Model terpilih

**LR/emoji/word**. `LR/emoji/word` terbaik secara parsimoni: macro-F1 0.779.

### Selisih terhadap model terbaik (paired bootstrap)

| model          |   kerumitan |   diff |     lo |    hi |   p_approx | setara_terbaik   |   macro_f1 |
|:---------------|------------:|-------:|-------:|------:|-----------:|:-----------------|-----------:|
| LR/emoji/word  |           2 |  0     |  0     | 0     |      1     | True             |      0.779 |
| SVM/emoji/word |           2 |  0.008 | -0.007 | 0.023 |      0.309 | True             |      0.771 |
| NB/emoji/word  |           1 |  0.078 |  0.054 | 0.102 |      0     | False            |      0.701 |

### Macro-F1 per periode

|           |   LR/emoji/word |   SVM/emoji/word |   NB/emoji/word |
|:----------|----------------:|-----------------:|----------------:|
| 2011-2016 |           0.796 |            0.793 |           0.671 |
| 2017-2020 |           0.792 |            0.778 |           0.71  |
| 2021-2023 |           0.762 |            0.748 |           0.689 |
| 2024-2026 |           0.708 |            0.715 |           0.643 |

## Komentar yang salah di semua 3 model teratas: 159 (13.2%)

Daftar di `reports/hard_examples.csv`. Tinjau manual: sarkasme, label ambigu, atau kesalahan anotasi?

## Catatan metodologis

- 3 model dibandingkan pada data yang sama; memilih yang terbaik di antara banyak pilihan cenderung sedikit optimistis. Aturan parsimoni menguranginya, tidak menghilangkannya.
- ECE hanya tersedia untuk model dengan probabilitas (transformer). Makin kecil makin terkalibrasi.
- Model LLM bersifat non-deterministik antar versi; catat nama dan tanggal model pada laporan.