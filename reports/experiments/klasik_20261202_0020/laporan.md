# Benchmark Klasik (Level 1)

Data: 1200 komentar. Protokol: nested CV 5x3, prediksi out-of-fold, CI 95% bootstrap (2000x).

## Hasil semua konfigurasi

| config         | model   | teks   | fitur   |   macro_f1 |   ci_lo |   ci_hi |   f1_fold_mean |   f1_fold_std |   accuracy |
|:---------------|:--------|:-------|:--------|-----------:|--------:|--------:|---------------:|--------------:|-----------:|
| LR/emoji/word  | LR      | emoji  | word    |      0.779 |   0.754 |   0.804 |          0.779 |         0.032 |      0.807 |
| SVM/emoji/word | SVM     | emoji  | word    |      0.771 |   0.745 |   0.798 |          0.771 |         0.022 |      0.804 |
| NB/emoji/word  | NB      | emoji  | word    |      0.701 |   0.672 |   0.728 |          0.701 |         0.017 |      0.721 |

## Baseline tanpa pelatihan

| baseline   |   macro_f1 |   ci_lo |   ci_hi |   accuracy |
|:-----------|-----------:|--------:|--------:|-----------:|
| majority   |      0.244 |   0.237 |   0.252 |      0.578 |
| lexicon    |      1     |   1     |   1     |      1     |

## Model terbaik: `LR/emoji/word`

|           |   precision |   recall |   f1-score |   support |
|:----------|------------:|---------:|-----------:|----------:|
| Positif   |       0.838 |    0.716 |      0.773 |       275 |
| Netral    |       0.836 |    0.866 |      0.85  |       693 |
| Negatif   |       0.692 |    0.737 |      0.714 |       232 |
| macro avg |       0.789 |    0.773 |      0.779 |      1200 |

### Macro-F1 per periode

|           |   macro_f1 |
|:----------|-----------:|
| 2011-2016 |      0.796 |
| 2017-2020 |      0.792 |
| 2021-2023 |      0.762 |
| 2024-2026 |      0.708 |

### Selisih macro-F1 terbaik vs konfigurasi lain (paired bootstrap)

| vs             |   diff |     lo |    hi |   p_approx |
|:---------------|-------:|-------:|------:|-----------:|
| SVM/emoji/word |  0.008 | -0.007 | 0.023 |      0.309 |
| NB/emoji/word  |  0.078 |  0.054 | 0.102 |      0     |

Terbaik vs lexicon: selisih -0.221 (CI -0.246 s.d. -0.196)


## Catatan metodologis

- 3 konfigurasi dibandingkan pada data yang sama; memilih yang terbaik di antara banyak pilihan cenderung sedikit optimistis. Konfirmasi dengan data anotasi baru bila memungkinkan.
- Konfigurasi yang CI selisihnya mencakup 0 tidak dapat dibedakan secara statistik; pilih yang lebih sederhana.
- Daftar kesalahan model terbaik ada di `error_model_terbaik.csv` untuk error analysis.