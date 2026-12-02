# Laporan Phase 3

Total: **12,881**

## 1. Temporal & Event Study

| video_period   |   Negatif |   Netral |   Positif |
|:---------------|----------:|---------:|----------:|
| 2011-2016      |      11.9 |     72.4 |      15.7 |
| 2017-2020      |       8.1 |     58.1 |      33.9 |
| 2021-2023      |      20.1 |     61.9 |      18   |
| 2024-2026      |      40.1 |     50.5 |       9.4 |

Chi2=896.81, p=1.82e-195

| era        |   Negatif |   Netral |   Positif |
|:-----------|----------:|---------:|----------:|
| Pasca-2024 |      40.1 |     50.5 |       9.4 |
| Pra-2024   |      15.3 |     62.4 |      22.3 |

## 2. Topic Modeling

**Negatif:**
- Topik 1: badak, ujung, kulon, jangan, jawa, hasyim, pindah
- Topik 2: tambang, emas, demi, sawit, buka, ujung, kulon
- Topik 3: hasim, si, alas, purwo, pindah, pindahkan, prabowo
- Topik 4: manusia, serakah, punah, hewan, rakus, badak, alam

**Positif:**
- Topik 1: semoga, lestari, tetap, terus, terjaga, selalu, amin
- Topik 2: mantap, bang, pak, sangat, om, lanjutkan, indah
- Topik 3: badak, jawa, keren, ujung, kulon, banten, setuju
- Topik 4: alhamdulillah, salam, allah, sehat, bertambah, lahir, indonesia

## 3. ABSA & Stance

| aspects                  |   Negatif |   Netral |   Positif |    n |
|:-------------------------|----------:|---------:|----------:|-----:|
| Konservasi & Translokasi |      46.5 |     38   |      15.5 | 2921 |
| Pemerintah & Kebijakan   |      52.8 |     38   |       9.2 | 1417 |
| Populasi Badak           |      45.3 |     43.8 |      10.8 | 3884 |
| Tambang & Investor       |      81.9 |     14   |       4.1 | 1993 |
| Umum / Lainnya           |      13.4 |     71   |      15.6 | 5692 |

| stance            |   Persen |
|:------------------|---------:|
| Netral / Pengamat |     51.9 |
| Kontra / Menolak  |     34.2 |
| Pro / Mendukung   |     14   |

## 4. Engagement & Kanal

| prediksi   |   count |   mean |   median |   sum |
|:-----------|--------:|-------:|---------:|------:|
| Negatif    |    4241 |   2.86 |        0 | 12132 |
| Netral     |    6951 |   2.96 |        0 | 20556 |
| Positif    |    1689 |   2.84 |        0 |  4790 |

| jenis_kanal   |   Negatif |   Netral |   Positif |
|:--------------|----------:|---------:|----------:|
| Kanal Publik  |      33.4 |     53.8 |      12.8 |
| Kanal Resmi   |       8.8 |     60.1 |      31.1 |

| channel                         |   total |   pct_neg |   pct_pos |
|:--------------------------------|--------:|----------:|----------:|
| Kompas.com                      |     971 |      39.8 |       8   |
| Tuturut Munding                 |     716 |      46.5 |      10.2 |
| Tribunnews                      |     600 |      41   |       7.7 |
| METRO TV                        |     515 |      32.2 |       9.7 |
| Liputan6                        |     500 |      37.8 |       6.6 |
| Jaya Edutainment 2              |     500 |      51.2 |       9   |
| Gerald Vincent (geraldvincentt) |     500 |      38.2 |       7.2 |
| Stefano Sanjaya                 |     500 |       6   |      32   |

## 5. XAI

- **Negatif:** `punah` (5.79), `😢` (4.22), `jangan` (3.92), `tambang` (3.78), `hasim` (3.50), `kasihan` (2.73), `serakah` (2.40), `sedih` (2.36), `rakus` (2.08), `mati` (2.03)
- **Netral:** `ini` (1.16), `tahun` (1.07), `the` (1.06), `komen` (0.90), `hrs` (0.86), `kamu` (0.83), `coba` (0.82), `mana` (0.81), `you` (0.80), `hadir` (0.80)
- **Positif:** `semoga` (4.68), `bagus` (3.96), `harus` (3.91), `👍` (3.35), `alhamdulillah` (3.34), `keren` (3.30), `🙏` (3.20), `❤` (3.20), `mantap` (2.91), `😍` (2.17)