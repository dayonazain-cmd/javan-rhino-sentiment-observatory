# Audit Dataset

## 1. Ringkasan

- **n_komentar**: 12881
- **n_video**: 180
- **n_akun**: 11200
- **rentang_komentar**: 2013-10-03 s.d. 2026-12-01
- **n_teks_kosong**: 2
- **n_comment_id_duplikat**: 0
- **n_teks_identik**: 219

## 2. Komposisi per periode

| video_period   |   komentar |   video |   persen_komentar |   komentar_per_video |
|:---------------|-----------:|--------:|------------------:|---------------------:|
| 2011-2016      |        580 |      25 |               4.5 |                 23.2 |
| 2017-2020      |       1093 |      41 |               8.5 |                 26.7 |
| 2021-2023      |       2030 |      40 |              15.8 |                 50.8 |
| 2024-2026      |       9178 |      74 |              71.3 |                124   |

## 3. Konsistensi periode vs tahun publikasi video

Video dengan periode tidak cocok: **0**



## 4. Kualitas teks per periode

| periode   |   median_kata |   persen_pendek_le2 |   persen_kosong_setelah_clean |   persen_inggris |   persen_emoji |
|:----------|--------------:|--------------------:|------------------------------:|-----------------:|---------------:|
| 2011-2016 |             6 |                16.6 |                           1.2 |             22.6 |           13.8 |
| 2017-2020 |             7 |                15.4 |                           1.8 |              5   |           17.6 |
| 2021-2023 |             8 |                16.4 |                           5.5 |              0.5 |           32.1 |
| 2024-2026 |            10 |                 5.6 |                           0.6 |              0.4 |           20   |

## 5. Konsentrasi akun (10 teratas)

| author_channel_id        |   n_komentar |   persen | author                  |
|:-------------------------|-------------:|---------:|:------------------------|
| UC3cuGZMxQyCF9BBHS2-J8dA |           15 |     0.12 | @EgilGiano-vp5ju        |
| UCFo9EJzzTY4gjfxkFM8KemQ |           12 |     0.09 | @SabrinaNosableng-xh8fn |
| UCK7U6Bp1hrNuLEZ0TFl6S7Q |           12 |     0.09 | @hasanbasri6826         |
| UC5ZNVaBpSTctXpAPB2qQRgw |           10 |     0.08 | @rezaakbar9953          |
| UC5l2gpTo94NCJ_EFnvgS_Qw |           10 |     0.08 | @IstigfarAstagfirullah  |
| UCbT4wQhyxSwjQ3Tuvky9Qjw |            9 |     0.07 | @yusufajawaila1848      |
| UCbe1FAQ2r7K-s_8dc0fFB9w |            8 |     0.06 | @satria9703             |
| UC3DHoeZBbXnV7Gf6CZpXo-w |            8 |     0.06 | @proudjember            |
| UCKz28Lpr-TSdnpuVbVN0yAA |            8 |     0.06 | @Agus-i4l8s             |
| UCanO5k6aibGi8426vols7uw |            8 |     0.06 | @vaniginting9560        |

## 6. Konsentrasi video (10 teratas)

|    | video_id    | video_title                                                                                        | video_period   |   n_komentar |   persen |
|---:|:------------|:---------------------------------------------------------------------------------------------------|:---------------|-------------:|---------:|
|  0 | 58cMZVras1w | Badak Ujung Kulon mau diusir dan DIPINDAHIN? #shorts                                               | 2024-2026      |          500 |      3.9 |
|  1 | NbaCKTFWfRE | Perjalanan menuju JALAN TERAKHIR di UJUNG PULAU JAWA taman nasional ujung kulon badak bercula satu | 2021-2023      |          500 |      3.9 |
|  2 | JLm65FMxwvI | UJUNG KULON MENYIMPAN EMAS 1 TON? Ternyata Ini Alasan Badak Jawa Akan dipindah Ke Alas Purwo?      | 2024-2026      |          500 |      3.9 |
|  3 | KIKKkhTSDP0 | Tank Amfibi Marinir Muncul di Ujung Kulon, Picu Spekulasi Pemindahan Badak Jawa - [Metro Hari Ini] | 2024-2026      |          500 |      3.9 |
|  4 | fFQcLWPyfYE | Hashim Ungkap Alasan Badak Jawa Diusulkan Pindah dari Ujung Kulon ke Alas Purwo | Liputan 6        | 2024-2026      |          500 |      3.9 |
|  5 | pgHcpkHwGmU | BADAK PUTIH UTARA RESMI PUNAH?                                                                     | 2021-2023      |          500 |      3.9 |
|  6 | yEQTJI3mvUs | Badak Jawa dan Sumatera, satwa paling terancam punah. #hewan #hutan #fakta                         | 2021-2023      |          500 |      3.9 |
|  7 | vBPOpUTHFvI | pemindahan Badak Jawa harus di laksanakan rakyat gimana nih?                                       | 2024-2026      |          500 |      3.9 |
|  8 | tsEQRkD97gE | Badak Jawa Terancam Punah! Apakah Pindah Habitat Jadi Solusinya?                                   | 2024-2026      |          484 |      3.8 |
|  9 | NpJKGb6FVOw | Diah pitaloka ngegas kazih paham hasyim soal badak #rieke #hasyim #badakjawa                       | 2024-2026      |          481 |      3.7 |

## 7. Representativitas sampel anotasi

| periode   |   n_populasi |   n_sampel |   median_kata_pop |   median_kata_sampel |   median_like_pop |   median_like_sampel |   video_pop |   video_sampel |
|:----------|-------------:|-----------:|------------------:|---------------------:|------------------:|---------------------:|------------:|---------------:|
| 2011-2016 |          580 |        300 |                 6 |                    7 |                 0 |                    1 |          25 |             21 |
| 2017-2020 |         1093 |        300 |                 7 |                    8 |                 1 |                    1 |          41 |             25 |
| 2021-2023 |         2030 |        300 |                 8 |                    7 |                 0 |                    0 |          40 |             20 |
| 2024-2026 |         9178 |        300 |                10 |                   11 |                 0 |                    0 |          74 |             48 |

## 8. Distribusi label lexicon pada sampel (%)

| video_period   |   Negatif |   Netral |   Positif |
|:---------------|----------:|---------:|----------:|
| 2011-2016      |      10.7 |     69.3 |      20   |
| 2017-2020      |       8.3 |     57.3 |      34.3 |
| 2021-2023      |      20.3 |     56.7 |      23   |
| 2024-2026      |      38   |     47.7 |      14.3 |

> Label lexicon hanya tebakan awal. Distribusi ini bukan distribusi sentimen sebenarnya.
