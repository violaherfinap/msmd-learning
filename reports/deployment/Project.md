## **Metodologi**

Deployment disusun sebagai prototipe lokal yang menjalankan delapan checkpoint model untuk dua task (Gambar 3.13). Checkpoint hasil pelatihan dipastikan dapat dimuat ulang dan dipakai pada data uji. Prototipe terdiri atas empat layer: presentation berupa web, API FastAPI dengan 16 endpoint, inference dengan DemoStore, Task1Engine untuk ranking, dan Task2Engine untuk klasifikasi, serta storage untuk checkpoint. Seluruh proses berjalan di CPU, offline, tanpa cloud, dan tanpa database.

![][image1]

### Gambar 3.13 Arsitektur deployment

Data yang digunakan pada deployment diambil dari test set, yaitu lima piece dari lima komposer yang mencakup 8 halaman (Tabel 3.10). Checkpoint dan statistik normalisasi mengacu pada revisi dataset 0368689, sedangkan bundle demo dibangun dari raw dataset yang sama. Bundle dibangun lewat rangkaian skrip preprocessing: statistik data latih, tahap core, Task 1 dan Task 2, sampai cropping artefak.

#### Tabel 3.10 Isi bundle demo

| Komponen | Jumlah | Ukuran |
| ----- | :---: | :---: |
| Piece / halaman / sistem | 5 / 8 / 37 | 2,55 MB |
| Window audio Task 1 | 16 | 0,1 MB |
| Varian Task 2 | 64 (16 per kelas) | 0,5 MB |
| Crop notehead 200 × 160 | 2.256 | 68,8 MB |
| Klip audio query | 16 WAV, 2,1 detik | 1,4 MB |
| bundle total | 38 file (30 + 8 cache) | 72,1 MB |

#

## **Hasil**

Deployment berjalan dengan delapan checkpoint model. Seluruh endpoint mengeluarkan output semestinya. Katalog memuat 5 piece, 8 halaman, 16 window, dan 64 varian, dengan gambar terkirim sebagai PNG. Ranking Task 1 mengembalikan 5 kandidat beserta peringkat system yang benar, klasifikasi Task 2 menghasilkan 4 probabilitas berjumlah satu, dan batch 24 sel dari 5 piece dan 4 kelas benar seluruhnya (24/24). Klip audio query mengembalikan WAV 2,1 detik, sedangkan permintaan audio Task 2 dijawab 404 karena fitur itu tidak disediakan.

Latensi sistem diukur pada server hangat dengan 5–7 pengulangan (Tabel 4.4). Peringkat Task 1 selesai dalam puluhan milidetik, sedangkan klasifikasi satu varian memerlukan dua forward pass CNN dan batch 24 sel memerlukan sekitar 12,9 ms per sel. Permintaan pertama per checkpoint memakan waktu sekitar 10,1 detik karena cache embedding untuk 2.256 crop dan 16 window harus dibangun lebih dulu.

#### Tabel 4.4 Latensi deployment

| Operasi | Median (ms) | Rentang (ms) |
| ----- | :---: | :---: |
| Startup aplikasi | 7.622 | 7.364–7.682 |
| Permintaan data pertama | 121 | 116–163 |
| Task 1, cakupan halaman, C3 | 32,8 | 20,0–43,8 |
| Task 1, cakupan koleksi, C3 | 18,7 | 17,7–33,8 |
| Task 2, satu varian, C4 | 39,6 | 33,2–50,1 |
| Task 2, batch 24, C4 | 309,8 | 299,6–335,6 |
| Perbandingan 4 konfigurasi | 50,5 | 44,7–70,0 |
| Permintaan pertama tanpa cache | 10.119 | — |

Keluaran prototipe konsisten dengan laporan eksperimen karena memakai checkpoint dari revisi dataset 0368689 dan preprocessing yang sama. Namun akurasi 100% pada batch demo tidak dapat dibaca sebagai bukti generalisasi: label Task 2 sintetis dan batch hanya memuat 24 sel. Selisih C4 terhadap C1 pada Macro-F1 uji penuh hanya 0,001 poin, jadi keduanya praktis setara; C4 dipilih karena protokol pitch-holdout yang lebih ketat, bukan karena keunggulan akurasi.

Gambar 4.1 menampilkan tab Task 1 untuk window W-005 pada halaman pertama Beethoven O2. Panel kiri memuat pilihan piece, halaman, dan window, spektrogram query, konfigurasi C3 yang aktif, serta cakupan halaman. Panel tengah menampilkan partitur dengan kotak system terpilih, sedangkan panel kanan berisi lima kandidat beserta rentang birama dan skornya. System yang benar (s00, Bar 1–7) berada di peringkat pertama dengan skor 0,83 dan latensi 16 ms.

![][image2]

### Gambar 4.1 Tab Task 1 dengan konfigurasi C3 pada halaman Beethoven O2

Gambar 4.2 menampilkan tab Task 2 untuk window W-001. Panel tengah berisi referensi notehead p54 dan empat varian spektrogram: clean, wrong_pitch (selisih 12 semiton), delete (750 ms), dan insert (bergeser 450 ms). Panel kanan memprediksi clean dengan keyakinan 1,00 dan probabilitas kelas lain mendekati nol. Batch 24 sel di bagian bawah seluruhnya benar.

![][image3]

### Gambar 4.2 Tab Task 2 dengan konfigurasi C4 dan batch 24 sel

Gambar 4.3 menampilkan tab Perbandingan untuk query yang sama. Keempat konfigurasi menempatkan system benar di peringkat pertama, dengan skor antara 0,53 dan 0,83. C3 diberi label TERBAIK karena memiliki skor tertinggi (0,83), sedangkan C4 berada di peringkat pertama dengan skor terendah (0,53). Latensi tiap konfigurasi berkisar 11,5–13,8 ms.

![][image4]

### Gambar 4.3 Tab Perbandingan empat konfigurasi pada satu query

Gambar 4.4 menampilkan tab Tentang. Panel kiri menggambarkan alur inferensi dari window audio 92×42 dan sheet crop 100×80 melalui dua encoder CNN dan CCA 32-d menuju head Task 1 dan Task 2. Panel kanan memuat metrik uji penuh (Full MRR 51,9; Page R@1 74,1; Macro-F1 99,96 pada 470.608 sampel), checkpoint T1-C3, bobot 2,6 MB, commit 9633bd0, dan batasan lingkup.

![][image5]

### Gambar 4.4 Tab arsitektur, lingkungan, dan metrik uji penuh

## 

# **BAB V** **KESIMPULAN DAN SARAN**

1. ## **Kesimpulan**

2. ## **Saran**

##

[image1]: deploy_architecture.png

[image2]: ui_task1.png

[image3]: ui_task2.png

[image4]: ui_compare.png

[image5]: ui_about.png
