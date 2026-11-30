# Alur Metodologi

Dokumen ini menjelaskan alur metodologi penelitian untuk bagian **Metodologi** laporan akhir. Diagram pendamping:

| Gambar | File | Isi |
|---|---|---|
| Gambar 1 | [`01_alur_end_to_end.drawio.xml`](01_alur_end_to_end.drawio.xml) | Alur dari data sampai perbandingan |
| Gambar 2 | [`02_task1_model_eval.drawio.xml`](02_task1_model_eval.drawio.xml) | Model dan evaluasi Task 1 |
| Gambar 3 | [`03_task2_model_eval.drawio.xml`](03_task2_model_eval.drawio.xml) | Model dan evaluasi Task 2 |

Diagram menggambarkan **protokol umum**, bukan skala data. Eksperimen pengembangan memakai subset pilot; pelatihan akhir direncanakan memakai dataset penuh di GPU. Perbedaan skala dijelaskan di Bagian 2. Angka hasil tidak dimasukkan ke dokumen ini karena hasil final akan diperbarui setelah pelatihan ulang.

Gambar 1 disusun dua kolom: data dan preprocessing di kiri, baseline sampai perbandingan di kanan. Gambar 2 dan Gambar 3 juga dua kolom: model di kiri, konfigurasi dan evaluasi di kanan. Susunan ini menjaga teks tetap terbaca saat dicetak. Gambar 1 menunjukkan handoff tingkat tahap; detail aliran Task 1 dan Task 2 ada di Gambar 2 dan Gambar 3.

Garis putus-putus pada diagram menunjukkan inisialisasi bobot dari baseline Task 1 ke baseline Task 2, atau komponen yang baru dijalankan pada pelatihan akhir. Kotak bergaris putus-putus bukan hasil pilot.

**Caption yang disarankan**

- **Gambar 1.** Alur metodologi penelitian: data dan preprocessing di kolom kiri; baseline, konfigurasi, evaluasi, dan perbandingan di kolom kanan.
- **Gambar 2.** Arsitektur dan protokol evaluasi Task 1: dual encoder, CCA, ranking hinge, serta tiga cabang evaluasi.
- **Gambar 3.** Arsitektur dan protokol evaluasi Task 2: fusion multimodal, empat kelas, matriks konfigurasi, dan evaluasi robustness.

---

## 1. Gambaran umum

Penelitian ini mencocokkan **gambar partitur** dengan **audio piano** menggunakan pendekatan pembelajaran representasi lintas modalitas. Dua task yang dikerjakan:

1. **Task 1 — score–audio alignment / system localization.** Input berupa window audio dan kandidat system pada halaman partitur. Output berupa peringkat system yang paling cocok dengan window audio tersebut.
2. **Task 2 — performance error detection.** Input berupa crop notehead sebagai referensi partitur dan window audio hasil permainan. Output berupa empat kelas: `correct`, `wrong_pitch`, `missing_note`, dan `extra_note`.

Pendekatan model mengikuti Dorfer et al. (2018), *Learning Audio–Sheet Music Correspondences for Cross-Modal Retrieval and Piece Identification* (TISMIR). Dataset yang dipakai adalah **MSMD augmented v1.1 (no-audio)**.

Alur besar penelitian:

```text
data dan split
  → preprocessing core (notehead, window audio, pasangan)
  → preprocessing Task 1 dan Task 2
  → baseline Task 1 (C1) dan baseline Task 2 (T2-C1)
  → konfigurasi Task 1 (C2–C4) dan Task 2 (T2-C2–T2-C4)
  → evaluasi Task 1 dan Task 2
  → perbandingan dan kesimpulan
```

Baseline berfungsi sebagai titik acuan yang mereproduksi konfigurasi Dorfer sebelum perubahan dilakukan. Konfigurasi berikutnya menguji satu perubahan pada satu waktu terhadap baseline tersebut.

---

## 2. Data dan skala pelatihan

### 2.1 Dataset

Dataset MSMD augmented v1.1 (no-audio) berisi 697 piece dan 9.015 performance. Setiap piece menyediakan gambar partitur, anotasi MuNG, dan fitur audio; folder audio mentah tidak disertakan pada varian no-audio.

Kriteria data yang dipakai:

- Piece memiliki anotasi MuNG.
- Performance memiliki fitur audio yang lengkap.
- Notehead memiliki note event yang dapat dipetakan.
- Tidak ada `work_group` yang muncul di dua split.

Dari 697 piece, 600 piece lengkap, 593 memiliki MuNG, dan 586 memiliki MuNG sekaligus performance lengkap. Angka 586 adalah **potensi** dataset penuh; jumlah final ditentukan saat persiapan pelatihan. Piece tanpa MuNG tidak dapat dipakai pada jalur note-level dan Task 1.

### 2.2 Pilot dan pelatihan akhir

Eksperimen saat ini dijalankan pada subset pilot untuk memvalidasi pipeline dan mengeksplorasi konfigurasi. Pelatihan akhir direncanakan memakai seluruh data yang lolos kriteria di laptop dengan GPU. Metodologi, arsitektur, loss, optimizer, dan protokol evaluasi tidak berubah; yang berubah adalah skala data, perangkat, dan beberapa parameter implementasi seperti batch size dan jumlah epoch.

| Aspek | Pengembangan (pilot) | Pelatihan akhir |
|---|---|---|
| Data | Subset pilot 25 piece / 100 performance | Seluruh piece yang lolos kriteria |
| Split | 17 train / 4 val / 3 test per `work_group` | Ditetapkan sebelum pelatihan, protokol sama |
| Perangkat | CPU | GPU |
| Tujuan | Validasi pipeline dan eksplorasi konfigurasi | Hasil final yang dilaporkan |
| Hasil | Preliminary | Final |

Batch size dan jumlah epoch pada pelatihan akhir dapat disesuaikan dengan memori GPU. Arsitektur, fungsi loss, optimizer, early stopping, dan metrik evaluasi dipertahankan agar hasil tetap sebanding. Angka pilot pada tabel ini hanya untuk transparansi tahap pengembangan; angka final diisi setelah pelatihan penuh.

### 2.3 Split

Split dilakukan pada level **piece/work group**, bukan pada level performance atau baris data. Semua performance dari `work_group` yang sama masuk ke split yang sama. Ini mencegah kebocoran karena satu karya dapat memiliki beberapa performance atau soundfont berbeda.

Normalisasi gambar dan audio hanya memakai statistik dari train. Val dan test tidak boleh memengaruhi statistik normalisasi.

---

## 3. Preprocessing core

Preprocessing core menghasilkan representasi note-level yang dipakai oleh kedua task.

### 3.1 Crop notehead

- Crop diambil di sekitar notehead dari anotasi MuNG.
- Ukuran crop adalah **160×200 piksel** (lebar × tinggi).
- Crop disimpan sebagai grayscale mentah `uint8`; garis staff tetap dipertahankan agar konteks nada tidak hilang.
- Crop tidak di-flip karena orientasi partitur bermakna.
- Normalisasi gambar dilakukan on-the-fly saat training: piksel dibagi 255, lalu dikurangi mean dan dibagi std dari train.

### 3.2 Window audio

- Audio direpresentasikan sebagai log-mel spectrogram dengan **92 bin frekuensi**.
- Window berukuran **42 frame**, setara sekitar 2,1 detik pada **20 frame per detik**.
- Window diambil di sekitar onset note, dengan padding bila window melewati batas performance.
- Alignment antara spectrogram dan MIDI memakai `T = min(spec_T, midi_T)` agar tidak ada frame yang dipaksakan melewati salah satu sumber. Sebagian performance memiliki selisih satu frame antara kedua sumber; pemotongan minimum menangani kasus tersebut secara konsisten.
- Audio disimpan `float16` setelah dinormalisasi per bin dan di-clip pada rentang `[-5, 5]`. Normalisasi memakai statistik train.

### 3.3 Pasangan dan performa

- Train memakai maksimal **2 performance per notehead**, dipilih agar tidak terlalu berat dan tetap mencakup variasi soundfont.
- Val dan test memakai semua performance yang tersedia pada subset.
- Pasangan retrieval terdiri dari satu positif (window dari piece yang sama) dan satu negatif dari piece/work group berbeda.
- Hard negative tambahan dapat dibuat terpisah untuk eksperimen yang lebih sulit; file pasangan asli tidak ditimpa.

### 3.4 Artefak

| Artefak | Isi |
|---|---|
| `score_crops_{split}.npy` | Crop notehead `[N, 200, 160, 1]`, `uint8` |
| `audio_windows_{split}.npy` | Window audio `[N, 42, 92]`, `float16` |
| `noteheads_{split}.parquet` | Metadata crop dan `crop_row` |
| `windows_{split}.parquet` | Metadata window dan `window_row` |
| `pairs_note_{split}.parquet` | Pasangan positif/negatif note-level |
| `norm_stats_note.json` | Statistik normalisasi gambar dan audio dari train |

File tensor besar tidak disimpan di Git; distribusinya melalui GitHub Release. Metadata, statistik, dan ringkasan tetap disimpan di repositori.

---

## 4. Preprocessing Task 1

Task 1 membutuhkan representasi halaman dan system.

### 4.1 Halaman dan system

- Halaman partitur di-resize menjadi **256×256 piksel** dan disimpan sebagai `uint8`.
- System diambil dari polygon MuNG pada halaman.
- Setiap system dipotong menjadi **128×512 piksel** dengan margin di sekeliling polygon.
- Notehead dipetakan ke system dengan **point-in-polygon**. Jika titik tidak berada di polygon mana pun, dipakai fallback **nearest y-center**. Pada pilot, seluruh notehead berhasil dipetakan.
- Anotasi bar tidak tersedia (`coords/bars_*.npy` kosong), sehingga Task 1 hanya sampai level **system**, bukan bar.

### 4.2 Pasangan system

Setiap query window memiliki satu system positif dan empat system negatif:

1. system lain pada halaman yang sama,
2. system pada halaman lain dari piece yang sama,
3. system dari piece lain,
4. kandidat filler bila jumlah negatif belum terpenuhi.

Komposisi ini membuat model belajar membedakan system dalam konteks halaman, piece, dan lintas piece.

### 4.3 Hubungan dengan baseline

Baseline Task 1 saat ini dilatih pada **crop notehead**, bukan langsung pada crop system. Pada evaluasi, skor system dihitung sebagai **nilai cosine maksimum** di antara notehead anggota system. Artefak `system_crops_*.npy` dan `pairs_system_*.parquet` tersedia untuk model system-level langsung, tetapi belum dipakai oleh baseline C1. Perbedaan ini perlu ditulis eksplisit agar tidak menimbulkan kesan bahwa model dilatih pada crop system.

---

## 5. Preprocessing Task 2

Task 2 memakai error sintetis karena dataset tidak menyediakan anotasi kesalahan permainan manusia.

### 5.1 Template pitch

- Template dibangun per pasangan `(soundfont, pitch)` dari window **train saja**.
- Template langsung dipakai jika memiliki minimal **20 frame**.
- Jika kurang, dipakai fallback berurutan: regresi ridge, nearest pitch, lalu template global.
- Validasi memastikan tidak ada source window yang terlewat dan tidak ada kebocoran split.

### 5.2 Empat varian error

Setiap window bersih menghasilkan empat varian:

| Kelas | Label | Cara membuat |
|---|---:|---|
| `clean` | 0 | Window asli tanpa perubahan |
| `wrong_pitch` | 1 | Note sumber ditekan, lalu template pitch target ditambahkan |
| `delete` | 2 | Region note sumber ditekan |
| `insert` | 3 | Attack note tambahan ditambahkan |

Pada model Task 2, label dipetakan ke nama kelas:

- `clean` → `correct`
- `wrong_pitch` → `wrong_pitch`
- `delete` → `missing_note`
- `insert` → `extra_note`

### 5.3 Artefak

| Artefak | Isi |
|---|---|
| `error_windows_{split}.npy` | Window error `[N, 42, 92]`, `float16` |
| `task2_windows_{split}.parquet` | Metadata varian, label, dan `error_row` |
| `templates_task2.npz` | Bank template per soundfont |
| `templates_task2.json` | Coverage template dan metode fallback |
| `task2_class_map.json` | Mapping label |

Keterbatasan metode ini: error bersifat sintetis, belum tentu identik dengan kesalahan musisi. Operasi `delete` juga bisa halus jika window berisi banyak note, sehingga model perlu memakai bukti spektral lokal, bukan hanya energi total.

---

## 6. Baseline Task 1 — C1

### 6.1 Input dan arsitektur

| Komponen | Nilai |
|---|---|
| Sheet input | Crop notehead di-resize ke `80×100` |
| Audio input | Log-mel `92×42` |
| Encoder | 4 blok; tiap blok 2×Conv3×3 + BN + ELU + MaxPool2 |
| Channel | `24 / 48 / 96 / 96` |
| Embedding | Conv1×1-32 + BN + Global Average Pooling |
| Dimensi embedding | 32 |
| Proyeksi | CCA 32-d + L2-normalize |
| Loss | Ranking hinge, margin 0.7 |

Kedua encoder memakai arsitektur yang sama, tetapi bobotnya terpisah. Sheet encoder dan audio encoder dilatih dari awal.

Diagram arsitektur dan cabang evaluasi Task 1 ada di **Gambar 2**.

### 6.2 CCA

CCA menyelaraskan dua ruang embedding dengan memaksimalkan korelasi lintas modalitas.

- Kovarians `S11`, `S12`, dan `S22` disimpan sebagai running average.
- Proyeksi `U` dan `V` dihitung dari statistik running, bukan dari satu batch.
- `alpha = 0.05`, `warmup_steps = 200`, `r1 = r2 = rT = 1e-3`.
- Selama warmup, proyeksi memakai identity.
- Gradien mengalir melalui fitur yang telah dipusatkan, tetapi tidak melalui proyeksi CCA.

Paper memakai `alpha = 1.0`. Pada batch 100, nilai tersebut membuat CCA menghafal batch dan tidak tergeneralisasi. Nilai `alpha = 0.05` tetap memakai mekanisme yang sama dari implementasi resmi, tetapi statistiknya bergerak lebih lambat.

### 6.3 Loss

Loss ranking hinge memakai negatif in-batch:

```text
L = 1 / (N(N-1)) · Σ_i Σ_{k≠i} max(0, α - s(x_i, y_i) + s(x_i, y_k))
```

dengan `s` adalah cosine similarity, `α = 0.7`, dan `N` adalah jumlah pasangan dalam batch. Pasangan diagonal adalah positif; pasangan lain menjadi negatif.

### 6.4 Training

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Learning rate | `2e-3` |
| Weight decay | `1e-4` |
| Batch size | 100 |
| Maksimum epoch | 8 |
| Early stopping | 3 epoch tanpa perbaikan validation MRR |
| Gradient clip | 5.0 |
| Seed | 42 |

Augmentasi:

- Gambar: scaling `0.95–1.05`, translasi kecil. Tidak ada flip.
- Audio: time shift dan tempo jitter kecil. Tidak ada pitch-shift atau time-stretch.

### 6.5 Peran baseline

C1 adalah baseline Task 1. Sebelum konfigurasi dibandingkan, C1 diuji dengan **Gate A**: metrik utamanya dibandingkan dengan baseline historis dalam toleransi yang ditetapkan. Jika lolos, C1 menjadi acuan untuk C2–C4. Gate A mencakup validation MRR, snippet retrieval A→S R@1, full system R@1, dan 5-candidate R@1.

---

## 7. Baseline Task 2 — T2-C1

### 7.1 Input dan kelas

- **Sheet input:** crop notehead sumber sebagai referensi partitur.
- **Audio input:** window audio error `42×92`.
- Empat kelas: `correct`, `wrong_pitch`, `missing_note`, `extra_note`.

### 7.2 Arsitektur

| Komponen | Nilai |
|---|---|
| Encoder | Sheet dan audio encoder dari Task 1 |
| Inisialisasi | Checkpoint T1-C1 |
| Embedding | 32-d per modalitas, L2-normalize |
| Fusion | `[x, y, x*y, |x-y|]` |
| Classifier | MLP `4×32 → 128 → 4`, ReLU, dropout 0.2 |
| Loss | Cross-entropy |

Berbeda dari Task 1, Task 2 tidak memakai CCA karena tugasnya klasifikasi, bukan pencocokan pasangan lintas modalitas.

Diagram arsitektur, matriks konfigurasi, dan cabang evaluasi Task 2 ada di **Gambar 3**.

### 7.3 Training

| Parameter | Nilai |
|---|---|
| Encoder learning rate | `3e-4` |
| Head learning rate | `1e-3` |
| Weight decay | `1e-5` |
| Batch size | 256 |
| Maksimum epoch | 8 |
| Early stopping | 3 epoch tanpa perbaikan validation macro-F1 |
| Gradient clip | 5.0 |
| Seed | 42 |

Kedua encoder dan classifier dilatih bersama. Pada setiap epoch, train memakai **satu varian acak per source window** agar model tidak melihat empat varian identik dalam satu epoch. Validasi dan test memakai semua varian.

T2-C1 adalah baseline Task 2. Baseline ini juga menjadi acuan untuk konfigurasi T2-C2–T2-C4.

---

## 8. Konfigurasi Task 1 — C2–C4

Semua konfigurasi memakai split, seed, arsitektur dasar, dan protokol evaluasi yang sama dengan C1. Setiap arm mengubah satu aspek.

| Arm | Perubahan | Hipotesis |
|---|---|---|
| **C1** | Baseline; CCA aktif | Acuan |
| **C2** | CCA dimatikan | Menguji apakah CCA memberi manfaat pada skala data dan batch ini |
| **C3** | Hard-negative mining satu arah, `k=10`, warmup 1 epoch | Memfokuskan training pada negatif yang sulit |
| **C4** | Dropout 0.2 setelah CCA + weight decay `1e-3` | Mengurangi overfitting dan menstabilkan embedding |

Detail C3:

- Negatif yang berasal dari notehead yang sama (window sibling dari performance berbeda) dikecualikan agar tidak dianggap negatif palsu.
- Selama epoch warmup, semua negatif valid dipakai.
- Setelah warmup, hanya `k = 10` negatif tersulit per query yang dipakai.

Detail C4:

- Dropout ditempatkan setelah proyeksi CCA.
- Weight decay dinaikkan dari `1e-4` menjadi `1e-3`.

Evaluasi C2–C4 memakai protokol yang sama dengan C1: snippet retrieval, system localization, dan identification.

---

## 9. Konfigurasi Task 2 — T2-C2–T2-C4

| Arm | Perubahan | Hipotesis |
|---|---|---|
| **T2-C1** | Baseline; full fusion; encoder di-fine-tune | Acuan |
| **T2-C2** | Kedua encoder dibekukan; hanya classifier head dilatih | Menguji kontribusi encoder dan mengurangi biaya training |
| **T2-C3** | Basic fusion `[x, y]` (64-d) | Menguji apakah interaksi perkalian dan selisih diperlukan |
| **T2-C4** | Pitch-holdout | Menguji generalisasi ke interval pitch yang tidak dilihat saat training |

Detail T2-C2:

- Kedua encoder berada dalam mode `eval()` selama training agar BatchNorm tidak berubah.
- Optimizer hanya memperbarui classifier head.

Detail T2-C4:

- Data dibagi berdasarkan interval pergeseran pitch `|Δpitch|`.
- Interval test tidak boleh muncul di training.
- Usulan awal: train `|Δ| ≤ 6`, val `7–8`, test `9–12`. Batas final ditetapkan sebelum pelatihan dan dilaporkan bersama hasil.
- Karena distribusi kelas pada interval test dapat tidak seimbang, per-class metrics dan confusion matrix wajib dilaporkan.

**Status eksekusi.** Pada tahap pilot, baru T2-C1 yang dijalankan. T2-C2–T2-C4 adalah bagian dari desain yang akan dijalankan pada pelatihan akhir. Selain matriks tersebut, terdapat eksperimen tambahan yang sudah dieksplorasi pada pilot dan dapat diulang pada data penuh:

| Eksperimen tambahan | Perubahan |
|---|---|
| Robust mild | Augmentasi audio ringan: Gaussian noise, time mask, frequency mask; score noise/cutout |
| Robust strong | Intensitas augmentasi lebih tinggi |
| Audio-only | Score crop dinolkan, sheet encoder dibekukan; audio encoder + head dilatih |
| Cross-soundfont | Satu soundfont di-holdout dari training dan dipakai sebagai test |

Eksperimen tambahan ini berada di luar matriks C1–C4 dan dilaporkan sebagai analisis robustness, bukan sebagai konfigurasi utama.

---

## 10. Protokol evaluasi

### 10.1 Task 1 — snippet retrieval

Dua arah retrieval:

- **Audio → sheet (A→S):** window audio sebagai query, crop notehead sebagai kandidat.
- **Sheet → audio (S→A):** crop notehead sebagai query, window audio sebagai kandidat.

Dua set kandidat:

- **Paired:** satu window per notehead, sehingga jumlah kandidat sama dengan jumlah notehead.
- **Extended:** seluruh window audio, termasuk beberapa performance per notehead.

Metrik:

- **R@1, R@5, R@10, R@25:** proporsi query yang match benar muncul di top-k.
- **MRR:** rata-rata reciprocal rank.
- **Median rank:** median posisi match benar.
- **Chance baseline:** `1 / jumlah kandidat`.

### 10.2 Task 1 — system localization

Skor system dihitung sebagai **cosine maksimum** antara window audio dan semua notehead anggota system.

Tiga kondisi evaluasi:

1. **Page-conditioned:** kandidat hanya system pada halaman query. Mengukur kemampuan memilih system yang benar di halaman yang sudah diketahui.
2. **5-candidate:** satu system positif dan empat negatif dari `pairs_system`. Mengukur ranking pada kandidat terbatas.
3. **Full collection:** seluruh system test sebagai kandidat. Mengukur retrieval system secara global.

Metrik: R@1, R@5, R@10, MRR, dan chance baseline.

### 10.3 Task 1 — identification

Voting top-25 hasil snippet retrieval digunakan untuk mengidentifikasi **piece** dan **page**:

- Setiap snippet memberikan suara ke piece/page asal kandidat.
- Piece/page dengan suara terbanyak menjadi prediksi.
- Metrik: R@1 untuk piece dan page.

### 10.4 Task 2 — clean test

- **Accuracy** dan **macro-F1** empat kelas.
- **Top-2 accuracy.**
- **Per-class precision, recall, F1.**
- **Confusion matrix.**

### 10.5 Task 2 — binary dan error type

- **Binary correct vs error:** positif = error (label selain `correct`). Dilaporkan accuracy, precision, dan recall.
- **Error-type accuracy:** akurasi tiga kelas error (`wrong_pitch`, `missing_note`, `extra_note`) dihitung hanya pada sampel yang benar-benar error dan diprediksi sebagai error.
- **Coverage:** proporsi sampel error yang berhasil dideteksi sebagai error. Accuracy error-type tanpa coverage bisa menyesatkan, sehingga keduanya dilaporkan bersama.

### 10.6 Task 2 — corruption grid

Evaluasi robustness memakai corruption test-time dengan seed deterministik per sampel, sehingga semua model diuji pada corruption yang identik.

| Kondisi | Corruption |
|---|---|
| `clean` | Tanpa corruption |
| `audio_noise_snr20` | Gaussian noise, SNR 20 dB |
| `audio_noise_snr10` | Gaussian noise, SNR 10 dB |
| `audio_noise_snr5` | Gaussian noise, SNR 5 dB |
| `time_mask10` | Time mask 10 frame |
| `frequency_mask10` | Frequency mask 10 bin |
| `combined_mild` | Noise SNR 10 dB + time mask 5 + frequency mask 5 |
| `score_noise_0.1` | Score noise sigma 0.1 |
| `score_cutout_16` | Score cutout 16 piksel |

Tujuan grid ini adalah memisahkan ketahanan terhadap gangguan audio dari ketahanan terhadap gangguan gambar partitur.

### 10.7 Task 2 — error analysis

Hasil prediksi dianalisis per:

- soundfont,
- besar pergeseran pitch,
- metode template (direct/ridge/nearest/global),
- durasi window.

Analisis ini menjelaskan jenis kesalahan yang masih tersisa dan apakah model bergantung pada satu modalitas.

---

## 11. Perbandingan dan kriteria keputusan

### 11.1 Gate A

Sebelum konfigurasi dibandingkan, baseline C1 diuji terhadap baseline historis dengan toleransi yang ditetapkan. Gate A mencakup:

| Metrik | Toleransi |
|---|---|
| Validation MRR | 0.20 pp |
| Snippet A→S R@1 | Tanpa ambang khusus |
| Full system R@1 | 1.00 pp |
| 5-candidate R@1 | 2.00 pp |

Jika C1 lolos, C1 dipakai sebagai acuan. Jika tidak lolos, penyebab perbedaan environment/numerik harus dijelaskan sebelum konfigurasi dibandingkan.

### 11.2 Delta dan konsistensi

Untuk Task 1:

- Delta setiap arm dihitung terhadap C1.
- Metrik utama: snippet A→S R@1/MRR, full system R@1/MRR, dan 5-candidate R@1.
- Konsistensi per-piece dihitung: berapa piece yang membaik, sama, atau memburuk.
- Ambang keputusan yang dipakai pada pilot adalah **+5 pp** pada metrik system. Arm yang tidak melewati ambang dianggap belum cukup kuat untuk menggantikan baseline.

Untuk Task 2:

- Delta macro-F1 dan accuracy terhadap T2-C1 pada kondisi clean dan setiap kondisi corruption.
- Trade-off clean vs robustness dilaporkan eksplisit.
- Per-class F1 dan confusion matrix dipakai untuk melihat kelas yang menanggung penurunan.

### 11.3 Keputusan akhir

Konfigurasi dipilih jika:

1. meningkatkan metrik utama secara konsisten, bukan hanya pada satu metrik;
2. tidak menurunkan metrik lain secara besar;
3. stabil di beberapa seed;
4. masuk akal secara metodologis, bukan hanya hasil satu kali training.

Hasil pilot bersifat eksploratif dan dipakai untuk memilih kandidat. Hasil final dilaporkan setelah pelatihan ulang pada dataset penuh.

---

## 12. Batasan dan rencana pelatihan akhir

- **Skala data.** Eksperimen pilot memakai subset; hasilnya belum mewakili performa pada dataset penuh. Pelatihan akhir direncanakan memakai seluruh data yang lolos kriteria.
- **Satu seed.** Variansi antar-seed belum diukur. Validasi multi-seed diperlukan sebelum mengklaim satu konfigurasi sebagai yang terbaik.
- **Error sintetis.** Task 2 memakai error buatan, bukan anotasi musisi. Performa pada permainan nyata belum diketahui.
- **Jumlah piece test.** Test pilot hanya mencakup 3 piece; hasil per-piece bisa noisy. Dataset penuh akan menambah jumlah piece test.
- **Task 1 level system.** Baseline memakai agregasi notehead ke system, bukan classifier system langsung. Crop system tersedia, tetapi belum dipakai.
- **Task 1 dan Task 2 terpisah.** Belum ada evaluasi end-to-end dari pencarian system/page → crop → klasifikasi error.
- **Modality reliance.** Pada pilot, corruption score crop hampir tidak mengubah performa Task 2; model tampak sangat bergantung pada audio. Perlu dianalisis lebih lanjut.
- **Cross-soundfont.** Model masih sensitif terhadap domain shift timbre; hasil cross-soundfont dipakai untuk mengukur batas generalisasi.

Pada pelatihan akhir, batch size dan jumlah epoch dapat berubah mengikuti GPU. Perubahan tersebut dicatat bersama konfigurasi final agar hasil tetap dapat direproduksi.

---

## Lampiran A — Ringkasan hyperparameter

| Komponen | Task 1 | Task 2 |
|---|---|---|
| Sheet input | `80×100` | `80×100` |
| Audio input | `92×42` | `92×42` |
| Encoder | 4 blok `24/48/96/96` | Inisialisasi dari T1-C1 |
| Embedding | 32-d | 32-d per modalitas |
| Proyeksi | CCA 32-d, `α=0.05`, warmup 200 | Tidak ada |
| Fusion | Cosine similarity | `[x, y, x*y, |x-y|]` → MLP 128 |
| Loss | Ranking hinge, margin 0.7 | Cross-entropy |
| Optimizer | Adam `2e-3`, wd `1e-4` | Adam encoder `3e-4`, head `1e-3`, wd `1e-5` |
| Batch size | 100 (pilot) | 256 (pilot) |
| Maksimum epoch | 8 | 8 |
| Early stopping | 3 | 3 |
| Gradient clip | 5.0 | 5.0 |
| Seed | 42 | 42 |

Nilai batch size dan epoch adalah nilai pilot. Pada pelatihan akhir, nilai tersebut dapat disesuaikan dengan GPU; parameter lain dipertahankan.

---

## Lampiran B — Peta artefak

| Lokasi | Isi |
|---|---|
| `data/processed/` | Tensor core, Task 1, dan Task 2; metadata; statistik normalisasi |
| `reports/experiments/` | Metrics, history, config, prediksi, dan figure per run |
| `checkpoints/` | Checkpoint `best.pt` per run |
| `reports/experiments/task1_comparison.*` | Perbandingan C1–C4 |
| `reports/experiments/task2_comparison.*` | Perbandingan T2-C1 dan eksperimen Task 2 |
| `reports/figures/` | Kurva training, confusion matrix, retrieval, error analysis |

File tensor besar tidak disimpan di Git. Artefak didistribusikan melalui GitHub Release; metadata dan laporan tetap ada di repositori.

---

## Lampiran C — Cara membuka diagram

File `.drawio.xml` dapat dibuka dengan:

1. Buka [app.diagrams.net](https://app.diagrams.net).
2. Pilih **File → Open From → Device**, lalu pilih file `.drawio.xml`.
3. Alternatif: buka dengan aplikasi **draw.io Desktop**.
4. Untuk laporan, ekspor melalui **File → Export as → PNG / PDF / SVG**.

Tidak ada dependensi tambahan; file sudah berisi seluruh node, edge, dan style. Halaman diagram menggunakan ukuran 1500×840 untuk Gambar 1 dan 1400×980 untuk Gambar 2–3; ukuran ini bisa diubah di **File → Page Setup** jika perlu.
