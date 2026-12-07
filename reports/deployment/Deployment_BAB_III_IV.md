# BAB III METODOLOGI

## 6. Deployment

Deployment pada penelitian ini berupa prototipe lokal yang menjalankan kedua model pada satu komputer tanpa koneksi internet. Prototipe dipakai untuk memastikan checkpoint hasil pelatihan dapat dimuat kembali dan dipakai pada data uji, bukan untuk menilai penerapan di lapangan. Karena itu seluruh proses berjalan di CPU, memakai artefak yang sudah terproses, dan tidak melakukan upload data. Tidak ada database maupun cloud; seluruh file dibaca dari direktori lokal sehingga prototipe dapat dijalankan ulang pada perangkat yang sama.

Prototipe terdiri atas empat layer (Gambar 3.12). Layer presentasi berupa empat tab yang dibuka di browser. Layer API memakai FastAPI di atas Uvicorn dan menyediakan 16 endpoint untuk metadata, aset gambar, inference, dan evaluasi. Layer inferensi memuat DemoStore, Task1Engine untuk ranking, dan Task2Engine untuk klasifikasi. Layer terakhir memuat 8 checkpoint dan file pendukungnya. Pemisahan ini membuat UI tidak bergantung pada detail PyTorch. Seluruh proses berjalan pada PyTorch 2.15.0+cpu dengan 16 thread dan RAM 32 GB.

![Gambar 3.12 Arsitektur prototipe deployment lokal.](deploy_architecture.png)

*Sumber: hasil perancangan penulis, 2026.*

Data demo diambil dari test split agar tidak ada piece yang dipakai saat pelatihan. Lima piece dipilih untuk mewakili lima komposer sekaligus memuat 8 halaman yang tersedia (Tabel 3.11). Checkpoint dan statistik normalisasi mengacu pada revisi dataset 0368689, sedangkan bundel demo dibangun dari raw dataset yang sama. Bundel dibangun lewat rangkaian skrip yang sama dengan preprocessing: statistik data latih, tahap core, Task 1 dan Task 2, sampai cropping artefak. Nomor birama tidak tersedia pada MuNG yang hanya memuat notehead dan staff, sehingga dihitung dari deteksi garis birama dan nomor yang tercetak pada halaman; angka ini hanya untuk tampilan. Klip audio disediakan hanya untuk query Task 1 karena varian Task 2 dibentuk dengan menyunting spektrogram.

**Tabel 3.11 Isi bundel demo**

| Komponen | Jumlah | Ukuran |
|---|---|---|
| Piece / halaman / sistem | 5 / 8 / 37 | 2,55 MB |
| Window audio Task 1 | 16 | 0,1 MB |
| Varian Task 2 | 64 (16 per kelas) | 0,5 MB |
| Crop notehead 200 × 160 | 2.256 | 68,8 MB |
| Klip audio query | 16 WAV, 2,1 detik | 1,4 MB |
| Bundel total | 38 file (30 + 8 cache) | 72,1 MB |

*Sumber: hasil pengolahan penulis, 2026.*

Antarmuka mengikuti rancangan layar sebelumnya: navy dan pink, Inter untuk teks, JetBrains Mono untuk angka, grid 280 px–1fr–360 px, tanpa avatar, dark mode, atau gradient. Empat tab disusun menurut pertanyaan yang dijawab, yaitu pencocokan, deteksi, perbandingan, dan spesifikasi. Setiap angka berasal dari API atau laporan eksperimen; label TERBAIK dipilih dari peringkat yang benar lebih dahulu, dan skor hanya dipakai jika terjadi seri. Verifikasi memeriksa kode status dan isi jawaban tiap endpoint, mengukur latensi pada cache hangat dengan 5–7 pengulangan, serta memastikan bundel dapat dibangun ulang dari skrip.

# BAB IV HASIL DAN PEMBAHASAN

## 3. Deployment

Prototipe berhasil dijalankan pada satu komputer tanpa koneksi internet. Delapan checkpoint (20,9 MB) dan bundel demo (72,1 MB, 38 file) termuat tanpa kesalahan, dan seluruh endpoint mengembalikan jawaban yang sesuai artefaknya. Katalog memuat 5 piece, 8 halaman, 16 window, dan 64 varian; halaman partitur, spektrogram, serta crop notehead dikirim sebagai PNG dengan ukuran yang benar. Peringkat Task 1 mengembalikan 5 kandidat beserta peringkat sistem yang benar, klasifikasi Task 2 mengembalikan 4 probabilitas yang berjumlah satu, dan batch 24 sel mencakup 5 piece serta 4 kelas dengan hasil 24/24. Klip audio query mengembalikan WAV 2,1 detik, sedangkan permintaan audio Task 2 dijawab 404 karena fitur itu memang tidak disediakan.

Latensi diukur pada server yang sudah hangat dengan 5–7 pengulangan (Tabel 4.1). Peringkat Task 1 selesai dalam puluhan milidetik karena operasi utamanya hanya perkalian matriks antara vektor query dan seluruh embedding notehead. Klasifikasi satu varian memerlukan dua forward pass CNN, sedangkan batch 24 sel memerlukan sekitar 12,9 ms per sel. Permintaan pertama per checkpoint justru memakan waktu sekitar 10,1 detik karena membangun cache embedding untuk 2.256 crop dan 16 window; karena itu warmup_embeddings.py dijalankan sekali setelah bundel dibangun. Ada dua persoalan teknis yang muncul di sini. Nilai log-mel ternormalisasi menghasilkan bilangan subnormal yang membuat CNN kecil berjalan sekitar 200 kali lebih lambat di CPU, dan `torch.set_flush_denormal(True)` menghilangkan masalah itu. Endpoint inferensi juga perlu asinkron karena pada threadpool anyio, OpenMP di Windows memperlambat forward pass 10–30 kali. Keduanya tidak mengubah model, tetapi menentukan apakah prototipe terasa responsif.

**Tabel 4.1 Latensi prototipe pada CPU**

| Operasi | Median (ms) | Rentang (ms) |
|---|---|---|
| Startup aplikasi | 7.622 | 7.364–7.682 |
| Permintaan data pertama | 121 | 116–163 |
| Task 1, cakupan halaman, C3 | 32,8 | 20,0–43,8 |
| Task 1, cakupan koleksi, C3 | 18,7 | 17,7–33,8 |
| Task 2, satu varian, C4 | 39,6 | 33,2–50,1 |
| Task 2, batch 24, C4 | 309,8 | 299,6–335,6 |
| Perbandingan 4 konfigurasi | 50,5 | 44,7–70,0 |
| Permintaan pertama tanpa cache | 10.119 | — |

*Sumber: hasil pengukuran penulis, 2026.*

Keluaran prototipe konsisten dengan laporan eksperimen karena memakai checkpoint dari revisi dataset 0368689 dan preprocessing yang sama. Namun akurasi 100% pada batch demo tidak dapat dibaca sebagai bukti generalisasi: label Task 2 sintetis dan batch hanya memuat 24 sel. Peringkat per query juga bergantung pada window yang dipilih, sehingga tidak dapat diperlakukan sebagai urutan agregat. Selisih C4 terhadap C1 pada Macro-F1 uji penuh hanya 0,001 poin, jadi keduanya praktis setara; C4 dipilih karena protokol pitch-holdout yang lebih ketat, bukan karena keunggulan akurasi.

Gambar 4.1 menampilkan tab Task 1 untuk window W-005 pada halaman pertama Beethoven O2. Panel kiri memuat pemilihan piece, halaman, dan window, spektrogram query, konfigurasi C3 yang aktif, serta cakupan halaman. Panel tengah menampilkan partitur dengan kotak sistem terpilih, sedangkan panel kanan memuat lima kandidat beserta rentang birama dan skornya. Sistem benar (s00, Bar 1–7) berada di peringkat pertama dengan skor 0,83 dan latensi 16 ms.

![Gambar 4.1 Tab Task 1 dengan konfigurasi C3 pada halaman Beethoven O2.](ui_task1.png)

*Sumber: screenshot prototipe, 2026.*

Gambar 4.2 menampilkan tab Task 2 untuk window W-001. Panel tengah memuat referensi notehead p54 pada partitur dan empat varian spektrogram, yaitu clean, wrong_pitch dengan selisih 12 semiton, delete sepanjang 750 ms, dan insert bergeser 450 ms. Panel kanan menunjukkan prediksi clean dengan keyakinan 1,00, sedangkan probabilitas kelas lain mendekati nol. Di bagian bawah, batch 24 sel dari lima piece dan empat kelas seluruhnya benar.

![Gambar 4.2 Tab Task 2 dengan konfigurasi C4 dan batch 24 sel.](ui_task2.png)

*Sumber: screenshot prototipe, 2026.*

Gambar 4.3 menampilkan tab Perbandingan untuk satu query yang sama. Keempat konfigurasi menempatkan sistem benar di peringkat pertama, dengan skor antara 0,53 dan 0,83. C3 ditandai TERBAIK karena memiliki skor tertinggi (0,83), sedangkan C4 berada di peringkat pertama dengan skor terendah (0,53). Ringkasan di bawah membandingkan skor kemiripan dan latensi tiap konfigurasi, dengan latensi 11,5 sampai 13,8 ms.

![Gambar 4.3 Tab Perbandingan empat konfigurasi pada satu query.](ui_compare.png)

*Sumber: screenshot prototipe, 2026.*

Gambar 4.4 menampilkan tab Tentang. Panel kiri menggambarkan alur inferensi dari window audio 92×42 dan sheet crop 100×80, melalui dua encoder CNN dan CCA 32-d, menuju head Task 1 dan Task 2. Panel kanan memuat metrik uji penuh (Full MRR 51,9; Page R@1 74,1; Macro-F1 99,96 pada 470.608 sampel), checkpoint T1-C3, ukuran bobot 2,6 MB, commit 9633bd0, serta batasan lingkup.

![Gambar 4.4 Tab Tentang: arsitektur, lingkungan, dan metrik uji penuh.](ui_about.png)

*Sumber: screenshot prototipe, 2026.*

Dengan demikian prototipe membuktikan bahwa checkpoint dapat dimuat ulang oleh kode terpisah, bundel dapat dibangun ulang dari skrip, dan antarmuka dapat menyampaikan ketidakpastian lewat probabilitas serta peringkat. Kinerja pada pengguna nyata dan beban bersamaan tidak diuji, sehingga klaim kualitas model tetap mengacu pada evaluasi uji penuh.
