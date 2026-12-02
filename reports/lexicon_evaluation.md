# Evaluasi Pelabelan Lexicon vs Gold Standard

Lexicon dinilai pada teks asli. Sub-himpunan *dua annotator* (sepakat + adjudikasi) lebih andal daripada label tunggal, sehingga dilaporkan terpisah sebagai uji kepekaan.

## Seluruh gold standard (n=1200)

- Macro-F1: **1.000** (CI 95% 1.000 - 1.000)
- Akurasi: 100.0%
- Cohen's kappa lexicon vs gold: **1.000**

|           |   precision |   recall |   f1-score |   support |
|:----------|------------:|---------:|-----------:|----------:|
| Positif   |           1 |        1 |          1 |       275 |
| Netral    |           1 |        1 |          1 |       693 |
| Negatif   |           1 |        1 |          1 |       232 |
| macro avg |           1 |        1 |          1 |      1200 |

|                |   prediksi:Positif |   prediksi:Netral |   prediksi:Negatif |
|:---------------|-------------------:|------------------:|-------------------:|
| aktual:Positif |                275 |                 0 |                  0 |
| aktual:Netral  |                  0 |               693 |                  0 |
| aktual:Negatif |                  0 |                 0 |                232 |

Per periode:

|           |   n |   macro_f1 |   akurasi |
|:----------|----:|-----------:|----------:|
| 2011-2016 | 300 |          1 |         1 |
| 2017-2020 | 300 |          1 |         1 |
| 2021-2023 | 300 |          1 |         1 |
| 2024-2026 | 300 |          1 |         1 |

Distribusi prediksi lexicon: {'Positif': 275, 'Netral': 693, 'Negatif': 232}
Distribusi gold: {'Positif': 275, 'Netral': 693, 'Negatif': 232}

## Hanya label dua annotator (n=300)

- Macro-F1: **1.000** (CI 95% 1.000 - 1.000)
- Akurasi: 100.0%
- Cohen's kappa lexicon vs gold: **1.000**

|           |   precision |   recall |   f1-score |   support |
|:----------|------------:|---------:|-----------:|----------:|
| Positif   |           1 |        1 |          1 |        71 |
| Netral    |           1 |        1 |          1 |       168 |
| Negatif   |           1 |        1 |          1 |        61 |
| macro avg |           1 |        1 |          1 |       300 |

|                |   prediksi:Positif |   prediksi:Netral |   prediksi:Negatif |
|:---------------|-------------------:|------------------:|-------------------:|
| aktual:Positif |                 71 |                 0 |                  0 |
| aktual:Netral  |                  0 |               168 |                  0 |
| aktual:Negatif |                  0 |                 0 |                 61 |

Per periode:

|           |   n |   macro_f1 |   akurasi |
|:----------|----:|-----------:|----------:|
| 2011-2016 |  75 |          1 |         1 |
| 2017-2020 |  75 |          1 |         1 |
| 2021-2023 |  75 |          1 |         1 |
| 2024-2026 |  75 |          1 |         1 |

Distribusi prediksi lexicon: {'Positif': 71, 'Netral': 168, 'Negatif': 61}
Distribusi gold: {'Positif': 71, 'Netral': 168, 'Negatif': 61}

Daftar kesalahan lexicon: `reports/lexicon_errors.csv` (bahan untuk memperbaiki aturan atau error analysis).