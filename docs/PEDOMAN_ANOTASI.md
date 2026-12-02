# Pedoman Anotasi Sentimen

Versi 1.0. Berlaku untuk komentar YouTube tentang translokasi Badak Jawa.

## 1. Apa yang dilabeli

**Sentimen** = nada evaluatif komentar terhadap isu yang dibahas: rencana translokasi, pihak yang terlibat
(pemerintah, pejabat, pengelola taman nasional, investor), atau kondisi badak. Label diberikan berdasarkan
**apa yang ditulis**, bukan tebakan tentang niat penulis atau pendapat Anda sendiri tentang isunya.

> Sentimen bukan sama dengan sikap pro/kontra translokasi. Sikap (stance) dianalisis terpisah di Phase 3.
> Orang yang mendukung translokasi bisa menulis dengan nada marah, dan sebaliknya.

## 2. Tiga label

| Label | Pakai jika komentar... | Contoh ilustrasi |
|---|---|---|
| **Positif** | memuji, mendukung, mengapresiasi, berharap baik, mendoakan | "Semoga badaknya selamat dan berkembang biak, amin" |
| **Negatif** | menolak, mengkritik, menyalahkan, mengejek, mencurigai, kecewa, marah | "Katanya konservasi, ujungnya buat tambang" |
| **Netral** | memberi informasi, bertanya, atau tidak mengandung penilaian | "Habitat aslinya di Ujung Kulon kan?" |

## 3. Aturan untuk kasus sulit

| Kasus | Aturan |
|---|---|
| Doa dan harapan ("semoga selamat", "amin") | **Positif** |
| Ungkapan sedih/kasihan tanpa menyalahkan siapa pun ("kasihan badaknya") | **Netral**. Jika jelas menyalahkan pihak tertentu: **Negatif** |
| Pertanyaan biasa | **Netral** |
| Pertanyaan retoris yang menyindir ("emang pemerintah peduli?") | **Negatif** + flag `Sarkasme` |
| Sarkasme ("mantap banget pemerintah, demi tambang") | Label **makna sebenarnya** (Negatif) + flag `Sarkasme` |
| Campuran positif dan negatif | Ikuti nada yang **dominan**. Jika seimbang: **Netral** |
| Hanya emoji | Nilai dari emoji (🙏 doa = Positif, 😡 = Negatif). Jika ambigu: **Netral** |
| Tidak berhubungan dengan isu, spam, iklan | **Netral** + flag `Tidak relevan` |
| Bahasa selain Indonesia/Inggris, atau tak bisa dipahami | **Netral** + flag `Tidak jelas` |
| Bahasa Inggris | Dilabeli seperti biasa. Flag `Bahasa asing` boleh diisi |
| Umpatan terhadap sesama komentator, bukan isu | **Negatif** + catatan "serang komentator" |
| Menyebut tokoh tanpa penilaian ("Pak Hashim bilang begitu") | **Netral** |

## 4. Prosedur

1. Baca `text_original` (teks asli, termasuk emoji). Judul video (`video_title`) boleh dibaca untuk konteks.
2. Isi kolom `sentimen` dari dropdown. Kolom `flag` dan `catatan` opsional, tapi sangat membantu analisis error nanti.
3. **Kerjakan mandiri.** Annotator A dan B tidak boleh berdiskusi sebelum seluruh labeling selesai.
4. Jangan membuka label lexicon. File annotator sengaja tidak memuatnya agar tidak memengaruhi penilaian.
5. Jika ragu antara dua label, pilih yang paling sesuai aturan di bagian 3, lalu tulis keraguan di `catatan`.
6. Kerjakan bertahap (misal 100 baris per sesi). Kelelahan menurunkan konsistensi.

## 5. Adjudikasi

Komentar yang labelnya berbeda dikumpulkan di `data/annotasi/adjudikasi.xlsx`. Keputusan akhir diisi di kolom
`label_final` setelah A dan B berdiskusi (atau pihak ketiga memutuskan). Jika pedoman ini ternyata kurang jelas
pada suatu kasus, **perbarui bagian 3 dan naikkan nomor versi**, lalu catat di laporan.

## 6. Target kualitas

Cohen's kappa antar annotator minimal **0,6** (kesepakatan sedang-baik). Di bawah itu, periksa pedoman
sebelum melanjutkan: biasanya penyebabnya aturan yang ambigu, bukan annotator yang kurang teliti.
