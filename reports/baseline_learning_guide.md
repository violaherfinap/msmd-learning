# Baseline Dorfer — Panduan Belajar Lengkap

Dokumen ini menjelaskan baseline MSMD dari nol sampai cukup dalam untuk kamu
pertahankan di sidang: kenapa desainnya begitu, bagaimana angkanya dibaca, di
mana letak jebakannya, dan apa yang sudah dicoba lalu gagal.

Tiga dokumen lain melengkapinya:

| Dokumen | Isi |
|---|---|
| `baseline_summary.md` | angka hasil dan waktu training |
| `baseline_methodology.md` | spesifikasi metode dan protokol evaluasi |
| `dorfer_explained.md` | penjelasan ramah untuk pembaca awam |
| **dokumen ini** | jalur belajar, detail teknis, dan interpretasi kritis |

---

## 0. Cara memakai dokumen ini

Kalau kamu punya waktu terbatas, baca dengan urutan ini:

| Sesi | Bagian | Target |
|---|---|---|
| 1 | 1–2 | paham masalah, data, dan bentuk tensor |
| 2 | 3–5 | paham encoder, loss, dan CCA |
| 3 | 6–8 | paham training dan evaluasi dua task |
| 4 | 9–13 | paham kegagalan, kode, dan batasan |

Setelah selesai, kamu harus bisa menjawab tiga pertanyaan ini tanpa membuka
dokumen:

1. Kenapa Task 1 memakai ranking loss dan bukan cross-entropy?
2. Kenapa CCA dengan `alpha = 1.0` gagal pada dataset ini?
3. Kenapa accuracy 99,54% di Task 2 bukan bukti modelnya bagus di dunia nyata?

---

## 1. Gambaran besar

### 1.1 Dua task, satu tulang punggung

```mermaid
flowchart LR
    subgraph DATA["MSMD subset"]
        S["Score crop<br/>gambar notehead"]
        A["Audio window<br/>spectrogram"]
    end

    subgraph T1["Task 1 — Alignment"]
        E1["Dual encoder + CCA"]
        R["Ranking loss"]
    end

    subgraph T2["Task 2 — Error detection"]
        E2["Encoder Task 1<br/>+ fusion classifier"]
        C["Cross-entropy<br/>4 kelas"]
    end

    S --> E1
    A --> E1
    E1 --> R

    S --> E2
    A --> E2
    E2 --> C

    E1 -. "init bobot" .-> E2

    classDef navy fill:#0B1F3A,stroke:#0B1F3A,color:#FFFFFF;
    classDef pink fill:#E85D9E,stroke:#0B1F3A,color:#111111;
    classDef white fill:#FFFFFF,stroke:#0B1F3A,color:#111111;
    class S,E1,E2 navy;
    class A,R pink;
    class C white;
```

**Task 1** menjawab: “potongan audio ini cocok dengan bagian partitur mana?”
Model belajar menempatkan partitur dan audio di ruang vektor yang sama.

**Task 2** menjawab: “diberikan referensi nada dan audio yang dimainkan, apakah
permainannya benar atau salah, dan salahnya jenis apa?”

Task 2 bukan task di paper Dorfer. Ia adalah adaptasi: encoder Task 1 dipakai
sebagai inisialisasi, lalu ditambah classifier.

### 1.2 Kenapa baseline harus Dorfer penuh

Baseline adalah titik nol pembanding. Kalau baseline-nya diperkecil, delta dari
model yang diusulkan tidak lagi mengukur kontribusi ide, tetapi bercampur dengan
perbedaan kapasitas. Karena itu:

- 4 blok CNN, bukan 3.
- 24/48/96/96 channel, bukan 16/32/64.
- CCA aktif di Task 1.
- Margin 0.7 dan batch 100 seperti paper.

Yang tetap berbeda dari paper hanya skala data dan durasi training. Itu
didokumentasikan terbuka, bukan disembunyikan.

### 1.3 Angka kunci dalam satu layar

| | Task 1 | Task 2 |
|---|---|---|
| Data train | 17 piece, 28.730 positive pairs | 28.730 source × 4 varian |
| Parameter | 662.000 | 679.028 |
| Metrik utama | val MRR 0.0100 | test macro-F1 0.9954 |
| Random | MRR 0.0032 | — |
| Waktu CPU | ±42 menit | ±81 menit |

---

## 2. Dataset dan preprocessing

### 2.1 Sumber

MSMD (Multimodal Sheet Music Dataset) versi augmented `msmd_aug_v1-1_no-audio`.
Tidak ada file audio mentah; audio sudah berupa fitur turunan. Yang dipakai:

- gambar halaman partitur,
- koordinat notehead dari MuNG,
- spektrogram log-filterbank 92 bin pada 20 fps.

### 2.2 Subset dan split

Total 25 piece diproses; 24 punya MuNG. Split dilakukan pada level `work_group`
agar varian karya yang sama tidak bocor antar split.

| Split | Piece | Halaman | System | Notehead | Window audio |
|---|---:|---:|---:|---:|---:|
| Train | 17 | 44 | 240 | 14.365 | 28.730 |
| Val | 4 | 8 | 38 | 2.430 | 9.720 |
| Test | 3 | 8 | 36 | 2.018 | 8.072 |

Test hanya 3 piece. Ini batas paling serius dari seluruh eksperimen.

### 2.3 Dari halaman ke pasangan

```mermaid
flowchart LR
    P["Halaman partitur"] --> N["Notehead + koordinat"]
    N --> C["Crop 200×160<br/>di sekitar kepala nada"]
    C --> R["Resize 100×80<br/>normalisasi mean/std"]

    W["Performance"] --> F["Spectrogram 92 bin<br/>20 fps"]
    F --> G["Window 42 frame<br/>di sekitar onset"]
    G --> T["Transpose 92×42"]

    R --> PR["Positive pair"]
    T --> PR

    classDef navy fill:#0B1F3A,stroke:#0B1F3A,color:#FFFFFF;
    classDef pink fill:#E85D9E,stroke:#0B1F3A,color:#111111;
    classDef white fill:#FFFFFF,stroke:#0B1F3A,color:#111111;
    class P,N,R,PR navy;
    class W,F,G,T pink;
    class C white;
```

**Crop gambar.** `200×160` piksel grayscale, diambil di sekitar satu notehead
dengan padding. Disimpan sebagai `uint8`, dinormalisasi
`(pixel / 255 - 0.8936) / 0.2651`, lalu diperkecil ke `100×80`. Normalisasi
memakai statistik train saja.

**Window audio.** Spektrogram disimpan `[frame, bin] = [42, 92]`, lalu
ditranspose menjadi `[bin, frame] = [92, 42]`. Nilainya sudah z-score per bin
saat preprocessing, jadi tidak dinormalisasi ulang. Pada 20 fps, 42 frame ≈ 2,1
detik.

**Kenapa 42 frame?** Mengikuti `SPEC_CONTEXT = 42` di kode resmi Dorfer. Window
ini cukup memuat onset dan sedikit konteks harmonik tanpa membuat model terlalu
mahal.

### 2.4 Bentuk tensor yang masuk model

| Input | Tensor | Dtype | Keterangan |
|---|---|---|---|
| Gambar | `[B, 1, 100, 80]` | float32 | H×W, 1 channel |
| Audio | `[B, 1, 92, 42]` | float32 | bin×frame, 1 channel |
| Label Task 2 | `[B]` | int64 | 0–3 |

Sering tertukar: data mentah gambar `[200, 160]`, input model `[100, 80]`.
Data mentah audio `[42, 92]`, input model `[92, 42]`.

### 2.5 Task 1: pasangan positif dan negatif

Satu notehead bisa muncul di lebih dari satu performance. Karena itu:

- train: 14.365 notehead → 28.730 positive pairs (rata-rata 2 window per notehead),
- validasi: dipilih **satu window per notehead** agar ranking punya satu target,
- test: 2.018 notehead, 8.072 window.

Negatif tidak disimpan sebagai file terpisah untuk training. Negatif diambil
**in-batch**: window milik sampel lain dalam batch yang sama dianggap negatif.

### 2.6 Task 2: error sintetis

Setiap window bersih dibuat menjadi empat varian:

| Label | Nama | Cara membuat |
|---:|---|---|
| 0 | `correct` | audio asli |
| 1 | `wrong_pitch` | nada diganti dengan template pitch lain |
| 2 | `missing_note` | region nada ditekan/dihapus |
| 3 | `extra_note` | ditambah serangan nada yang tidak ada di partitur |

Template pitch dibangun per soundfont dari window lain, dengan ridge regression
`lambda = 1e-3` untuk pitch yang tidak punya sampel langsung. Ada 42 fallback
dari total 186.088 window (0,02%), jadi hampir seluruh data sintetis memakai
template langsung.

Jumlah:

| Split | Source window | Window error | Per kelas |
|---|---:|---:|---:|
| Train | 28.730 | 114.920 | 28.730 |
| Val | 9.720 | 38.880 | 9.720 |
| Test | 8.072 | 32.288 | 8.072 |

Kelas seimbang sempurna. Ini penting untuk membaca macro-F1: di sini macro-F1
dan accuracy hampir identik karena distribusinya seragam.

**Peringatan:** empat varian dari source yang sama bukan sampel independen.
Effective sample size mendekati jumlah source window, bukan 32.288.

### 2.7 Pencegahan leakage

- Split group-level per `work_group`.
- Statistik normalisasi hanya dari train.
- Negatif sampling hanya dari piece lain di split yang sama.
- Task 2 memakai referensi crop dari notehead yang sama, tetapi audio dan label
  dibuat dari window train/val/test masing-masing.

---

## 3. Task 1: formulasi masalah

### 3.1 Retrieval, bukan klasifikasi

Task 1 tidak memilih dari daftar kelas tetap. Kandidatnya adalah semua notehead
atau semua window di split evaluasi. Jumlah kandidat berubah, dan yang penting
adalah **urutan**, bukan label diskret.

Karena itu metriknya:

- **R@k**: berapa persen query yang target benarnya ada di top-k.
- **MRR**: rata-rata `1 / rank` target benar.
- **Median rank**: rank tengah; lebih tahan outlier daripada mean.

MRR memberi sinyal halus: naik dari rank 500 ke 50 tetap dihargai, walaupun R@1
masih 0.

### 3.2 Cosine similarity

Kedua encoder menghasilkan vektor 32-d. Sebelum dibandingkan, vektor
di-L2-normalize:

$$
\hat{z} = \frac{z}{\lVert z \rVert_2}
$$

Skor pasangan:

$$
s(x, y) = \hat{z}_x^\top \hat{z}_y = \cos(\theta)
$$

Nilainya di `[-1, 1]`. Makin besar, makin mirip arahnya.

### 3.3 Ranking loss

Untuk batch berisi $N$ pasangan benar, skor matriks $S \in \mathbb{R}^{N \times N}$
dengan diagonal adalah pasangan benar. Loss yang dipakai:

$$
\mathcal{L} = \frac{1}{N(N-1)}
\sum_{i=1}^{N} \sum_{k \neq i}
\max\left(0,\; \alpha - S_{ii} + S_{ik}\right)
$$

dengan $\alpha = 0.7$.

**Contoh konkret.** Misal skor pasangan benar $S_{ii} = 0.9$ dan satu negatif
$S_{ik} = 0.3$:

$$
\max(0,\; 0.7 - 0.9 + 0.3) = \max(0,\; 0.1) = 0.1
$$

Model dianggap sudah benar untuk pasangan itu kalau selisih skor minimal 0.7.
Kalau negatif punya skor 0.95, loss menjadi `0.7 - 0.9 + 0.95 = 0.75`; model
didorong keras.

**Kenapa bukan cross-entropy?** Karena tidak ada daftar kelas. Yang ada adalah
perbandingan relatif antar kandidat dalam batch. Ranking loss langsung
mengoptimalkan urutan itu.

### 3.4 Detail implementasi yang mudah terlewat

`RankingLoss` di `scripts/baseline_dorfer.py`:

- menghitung `scores = z_sheet @ z_audio.T`,
- mengambil diagonal sebagai positif,
- memakai `relu(margin - diagonal + scores)`,
- membuang diagonal dengan mask,
- mengambil **mean**, bukan sum.

Perhatikan arahnya hanya **sheet → audio**. Paper menulis versi simetris, tetapi
implementasi ini cukup satu arah karena setiap batch sudah berisi pasangan yang
sama.

**False negative halus.** Di train, satu notehead punya dua window. Kalau kedua
window jatuh di batch yang sama, keduanya dianggap negatif satu sama lain,
padahal keduanya benar untuk notehead itu. Peluangnya kecil: sekitar 0,17
kejadian per batch 100. Dampaknya kecil, tetapi secara konsep ini label noise.
Solusi yang lebih rapi: mask pasangan dengan `notehead_id` sama.

---

## 4. Arsitektur encoder

### 4.1 Anatomi satu blok

```mermaid
flowchart LR
    X["Input<br/>H×W×C"] --> C1["Conv 3×3<br/>padding 1"]
    C1 --> A1["ELU"]
    A1 --> B1["BatchNorm"]
    B1 --> C2["Conv 3×3<br/>padding 1"]
    C2 --> A2["ELU"]
    A2 --> B2["BatchNorm"]
    B2 --> P["MaxPool 2×2"]
    P --> Y["Output<br/>H/2 × W/2"]

    classDef navy fill:#0B1F3A,stroke:#0B1F3A,color:#FFFFFF;
    classDef pink fill:#E85D9E,stroke:#0B1F3A,color:#111111;
    classDef white fill:#FFFFFF,stroke:#0B1F3A,color:#111111;
    class X,Y navy;
    class C1,C2,P pink;
    class A1,A2,B1,B2 white;
```

Urutannya **Conv → ELU → BN**, mengikuti kode resmi CPJKU. Paper menulis
BN–ELU di tabel, tetapi implementasi resmi memakai ELU lalu BN. Baseline
mengikuti implementasi.

Empat blok yang sama diulang untuk 24 → 48 → 96 → 96 channel, lalu:

```
Conv 1×1 → 32 channel → BatchNorm → Global Average Pooling → vektor 32-d
```

### 4.2 Aliran bentuk tensor

**Sheet encoder**

| Tahap | Output |
|---|---|
| Input | `[B, 1, 100, 80]` |
| Blok 1 (24) | `[B, 24, 50, 40]` |
| Blok 2 (48) | `[B, 48, 25, 20]` |
| Blok 3 (96) | `[B, 96, 12, 10]` |
| Blok 4 (96) | `[B, 96, 6, 5]` |
| Conv 1×1 | `[B, 32, 6, 5]` |
| GAP | `[B, 32]` |

**Audio encoder**

| Tahap | Output |
|---|---|
| Input | `[B, 1, 92, 42]` |
| Blok 1 | `[B, 24, 46, 21]` |
| Blok 2 | `[B, 48, 23, 10]` |
| Blok 3 | `[B, 96, 11, 5]` |
| Blok 4 | `[B, 96, 5, 2]` |
| Conv 1×1 | `[B, 32, 5, 2]` |
| GAP | `[B, 32]` |

Pembulatan MaxPool memakai `floor`, jadi angka ganjil seperti 23 menjadi 11.

### 4.3 Jumlah parameter

| Komponen | Parameter |
|---|---:|
| Blok 1 | 5.496 |
| Blok 2 | 31.296 |
| Blok 3 | 124.800 |
| Blok 4 | 166.272 |
| Conv 1×1 + BN | 3.136 |
| **Satu encoder** | **331.000** |
| **Dual encoder** | **662.000** |
| Classifier Task 2 | 17.028 |
| **Task 2 total** | **679.028** |

CCA tidak punya parameter trainable. `U`, `V`, mean, dan kovarians adalah buffer.

### 4.4 Kenapa GAP dan 32 dimensi

**GAP** merata-ratakan peta fitur spasial. Keuntungannya: tidak bergantung pada
ukuran input, tidak menambah parameter, dan mengurangi overfitting. Kerugiannya:
informasi posisi halus hilang. Untuk pencocokan notehead, ini kompromi yang
wajar.

**32 dimensi** adalah pilihan paper. Cukup kecil untuk CCA dan retrieval cepat,
cukup besar untuk menyimpan informasi pitch, harmoni, dan bentuk notasi. Kalau
terlalu besar, CCA dengan 100 sampel per batch makin tidak stabil.

---

## 5. CCA: bagian paling penting dan paling rawan

### 5.1 Intuisi

Dua encoder menghasilkan dua ruang vektor yang berbeda. Cosine bisa saja sudah
bekerja, tetapi arah sumbu-sumbunya belum tentu sejajar. CCA mencari proyeksi
linear `U` dan `V` sehingga:

$$
h_s \mapsto U^\top h_s, \qquad h_a \mapsto V^\top h_a
$$

membuat pasangan yang benar berkorelasi setinggi mungkin.

Analoginya: dua orang menjelaskan hal yang sama dalam dua bahasa berbeda. CCA
mencari kamus linear agar kalimat yang maknanya sama menunjuk ke arah yang sama.

### 5.2 Matematika

Diberikan fitur terpusat $h_1$ (sheet) dan $h_2$ (audio). Definisikan kovarians:

$$
S_{11} = \mathbb{E}[h_1 h_1^\top], \quad
S_{22} = \mathbb{E}[h_2 h_2^\top], \quad
S_{12} = \mathbb{E}[h_1 h_2^\top]
$$

Tujuannya memaksimalkan korelasi:

$$
\rho(U, V) =
\frac{U^\top S_{12} V}
{\sqrt{U^\top S_{11} U}\sqrt{V^\top S_{22} V}}
$$

Solusinya melalui matriks

$$
T = S_{11}^{-1/2} S_{12} S_{22}^{-1/2}
$$

lalu SVD $T = P \Sigma Q^\top$. Proyeksi yang dipakai:

$$
U = S_{11}^{-1/2} P, \qquad V = S_{22}^{-1/2} Q
$$

Regularisasi `r1`, `r2`, `rT` mencegah matriks singular:

- `r1`, `r2`: ditambahkan ke diagonal $S_{11}$ dan $S_{22}$,
- `rT`: ditambahkan ke matriks eigen.

### 5.3 Implementasi di repo

`CCALayer` di `scripts/baseline_dorfer.py`:

```text
update(h1, h2):
  1. hitung mean batch m1, m2
  2. running mean: mean <- (1-alpha) * mean + alpha * m
  3. center h1, h2 dengan mean baru
  4. hitung S11, S12, S22 dari batch
  5. running covariance: S <- (1-alpha) * S + alpha * S_batch
  6. tambah r1/r2 di diagonal
  7. eigen-decompose S11 dan S22
  8. T = S11^(-1/2) S12 S22^(-1/2)
  9. eigen-decompose T T^T dan T^T T
 10. U = S11^(-1/2) E, V = S22^(-1/2) F
 11. perbaiki tanda agar korelasi diagonal positif
```

Saat forward:

$$
z_1 = \mathrm{normalize}\left((h_1 - \mu_1) U\right), \qquad
z_2 = \mathrm{normalize}\left((h_2 - \mu_2) V\right)
$$

Gradien mengalir melalui $h_1$ dan $h_2$, **tidak** melalui `U`, `V`, atau mean.
Jadi CCA bukan layer yang belajar dengan backprop; ia adalah layer statistik
yang dipakai untuk memproyeksikan fitur.

### 5.4 Warmup 200 step

Selama 200 step pertama:

- `U = V = I`,
- mean masih nol,
- jadi output CCA sama dengan L2-normalize biasa.

Tujuannya memberi encoder kesempatan menghasilkan fitur yang tidak degenerate
sebelum kovarians diestimasi. Tanpa warmup, kovarians awal dihitung dari fitur
acak dan bisa mengunci proyeksi ke arah yang buruk.

### 5.5 Kenapa `alpha = 0.05`, bukan `1.0`

Di kode resmi, `alpha = 1.0` berarti kovarians **hanya** dari batch saat ini.
Itu masuk akal kalau:

- data sangat banyak,
- batch besar,
- training sangat panjang.

Pada dataset ini:

- hanya 17 train pieces,
- batch 100,
- 32 dimensi.

Dengan 100 sampel dan 32 dimensi, CCA bisa menemukan korelasi semu di dalam
batch. Loss turun karena model menghafal kombinasi batch, bukan karena
representasinya umum. Gejalanya khas:

| Gejala | Run `alpha = 1.0` |
|---|---|
| Train loss | turun sampai 0.03 |
| Train MRR | 0.007 (di level random) |
| Test MRR | 0.0046 (random 0.0040) |
| Refit CCA global di train | train MRR 0.0019 |

Refit CCA global tidak menolong. Artinya masalahnya bukan sekadar evaluasi,
tetapi representasi encoder yang memang tidak belajar.

Dengan running covariance `alpha = 0.05`:

- statistik berubah lambat,
- proyeksi tidak mengikuti noise batch,
- loss dan retrieval bergerak bersama.

Ini **penyesuaian stabilitas**, bukan reproduksi persis paper. Perbedaannya
ditulis di laporan, dan itu sikap yang benar.

### 5.6 Catatan implementasi regularisasi

Di kode, `S11` yang disimpan sudah mengandung `r1 * I`. Pada update berikutnya,
nilai itu ikut dirata-ratakan lalu ditambah `r1 * I` lagi. Pada steady state,
kontribusi regularisasi mendekati `r1 / alpha`, bukan `r1`. Dengan
`r1 = 1e-3` dan `alpha = 0.05`, efeknya sekitar `0.02`.

Ini tidak merusak apa pun — justru menambah stabilitas — tetapi kalau kamu
menulis metode di skripsi, jangan klaim regularisasinya persis `1e-3` tanpa
menjelaskan mekanisme running average ini. Cara paling bersih: simpan kovarians
**tanpa** regularisasi, lalu tambahkan regularisasi hanya saat menghitung
proyeksi.

### 5.7 Kesalahpahaman umum

| Salah | Benar |
|---|---|
| “CCA adalah layer neural yang dilatih.” | Proyeksinya dihitung dari statistik; tidak ada gradien ke `U/V`. |
| “CCA menambah parameter.” | Tidak. Hanya buffer. |
| “`alpha` adalah learning rate.” | Bukan. Itu bobot running average kovarians. |
| “CCA selalu memperbaiki retrieval.” | Tidak. Pada data kecil dan `alpha` salah, CCA bisa memperburuk. |
| “Warmup CCA sama dengan warmup learning rate.” | Berbeda. Warmup CCA menunda update statistik. |

---

## 6. Training Task 1

### 6.1 Konfigurasi

| Item | Nilai | Alasan |
|---|---|---|
| Optimizer | Adam | standar, stabil untuk CNN kecil |
| LR | `2e-3` | mengikuti paper |
| Weight decay | `1e-4` | regulasi ringan |
| Batch | 100 | paper |
| Epoch maksimum | 8 | budget CPU |
| Early stop | 3 | hentikan saat val MRR stagnan |
| Grad clip | 5.0 | stabilkan CCA |
| Scheduler | ReduceLROnPlateau, factor 0.5, patience 2 | turunkan LR saat stagnan |
| Margin | 0.7 | paper |
| Augmentasi gambar | scale 0.95–1.05, translate ±5 px | variasi posisi crop |
| Augmentasi audio | shift ±1 frame, tempo jitter ±10% | variasi onset |

Augmentasi gambar dilakukan pada resolusi asli `200×160`, lalu resize ke
`100×80`. Tujuannya agar pergeseran ±5 px setara dengan yang dimaksud paper,
bukan ±5 px pada gambar yang sudah diperkecil.

### 6.2 Loop training

```text
untuk setiap epoch:
    model.train()
    untuk setiap batch (gambar, audio):
        z_sheet, z_audio = model(gambar, audio)
        loss = ranking_loss(z_sheet, z_audio, margin=0.7)
        backward + clip grad + step

    model.eval()
    hitung MRR validasi dua arah
    scheduler.step(val_mrr)
    kalau val_mrr > best:
        simpan checkpoint
    kalau 3 epoch tanpa perbaikan:
        stop
```

### 6.3 Kenapa validasi memakai MRR dua arah

- **A→S**: diberikan audio, cari sheet. Ini arah yang paling masuk akal untuk
  aplikasi.
- **S→A**: diberikan sheet, cari audio. Ini arah sebaliknya; melatih konsistensi
  ruang embedding.

MRR akhir adalah rata-rata keduanya. Memilih checkpoint berdasarkan rata-rata
mencegah model hanya bagus di satu arah.

### 6.4 Kurva training

| Epoch | Train loss | Val MRR | Waktu |
|---:|---:|---:|---:|
| 1 | 0.2227 | 0.0067 | 426 s |
| 2 | 0.0846 | 0.0083 | 421 s |
| 3 | 0.0506 | **0.0100** | 417 s |
| 4 | 0.0393 | 0.0092 | 418 s |
| 5 | 0.0347 | 0.0070 | 437 s |
| 6 | 0.0316 | 0.0080 | 414 s |

Pola klasik overfitting: loss terus turun, val MRR mencapai puncak di epoch 3
lalu turun. Checkpoint yang disimpan adalah epoch 3.

Total training ±42 menit, ditambah evaluasi ±3 menit.

---

## 7. Evaluasi Task 1

### 7.1 Definisi metrik

Untuk satu query dengan target benar $r$ (1 = paling atas):

$$
\mathrm{MRR} = \frac{1}{Q}\sum_{q=1}^{Q}\frac{1}{r_q}
$$

$$
\mathrm{R@}k = \frac{1}{Q}\sum_{q=1}^{Q}\mathbf{1}[r_q \le k]
$$

`median_rank` adalah median $r_q$. Pada 2.018 kandidat, rank 610 artinya target
benar berada di posisi 610 dari 2.018 — jauh dari atas, tetapi masih jauh lebih
baik daripada acak murni.

### 7.2 Tiga protokol evaluasi

**1. Snippet retrieval**

- **Paired 2018**: satu window per notehead; 2.018 kandidat.
- **Extended**: semua 8.072 window; kandidat lebih banyak, tugas lebih sulit.
- Dua arah: audio→sheet dan sheet→audio.

**2. System localization**

System adalah satu baris staff. Skor system diambil dari cosine **maksimum**
terhadap notehead anggotanya.

| Protokol | Kandidat | Arti |
|---|---|---|
| Page-conditioned | 4–5 system di halaman yang sama | halaman sudah diketahui |
| Full collection | 36 system di test | tanpa info halaman |
| 5-candidate | 1 positif + 4 negatif | uji diskriminasi lokal |

**3. Identification**

Ambil top-25 snippet hasil retrieval, lalu voting ke piece atau page. Ini
mengukur apakah sinyal kasar cukup untuk mengenali karya.

### 7.3 Baseline acak

Jangan membaca persentase tanpa pembanding. Perkiraan chance:

| Task | Rumus | Chance |
|---|---|---:|
| Snippet R@1 (2.018 kandidat) | `1/2018` | 0.05% |
| Snippet MRR (2.018) | `H_n / n ≈ ln n / n` | ±0.41% |
| Page-conditioned R@1 (4–5 system) | `1/4.5` | ±22% |
| Full collection R@1 (36 system) | `1/36` | 2.8% |
| 5-candidate R@1 | `1/5` | 20% |
| Piece ID Rk@1 (3 piece) | `1/3` | 33.3% |

Random di metrics JSON dihitung dengan mempermutasi query, jadi angkanya
sedikit berbeda dari rumus karena sampling.

### 7.4 Hasil

**Snippet retrieval**

| Protokol | R@1 | R@5 | R@10 | R@25 | MRR | Median |
|---|---:|---:|---:|---:|---:|---:|
| Paired A→S | 0.10% | 0.35% | 0.99% | 3.42% | 0.0075 | 610.5 |
| Paired S→A | 0.30% | 1.14% | 1.78% | 3.91% | 0.0117 | 579.0 |
| Extended A→S | 0.17% | 0.77% | 1.57% | 4.53% | 0.0104 | 519.0 |
| Extended S→A | 0.35% | 0.99% | 2.13% | 3.37% | 0.0100 | 1161.0 |
| Random paired A→S | 0.05% | 0.20% | 0.35% | 0.99% | 0.0037 | 1026.0 |

**System localization**

| Protokol | R@1 | R@5 | MRR | Median | Rasio vs chance |
|---|---:|---:|---:|---:|---:|
| Page-conditioned | 25.95% | 93.48% | 0.5043 | 3.0 | ±1.2× |
| Full collection | 6.93% | 29.19% | 0.1950 | 11.0 | ±2.5× |
| 5-candidate | 27.33% | 100% | 0.5298 | 2.0 | ±1.4× |

**Identification**

| Protokol | Rk@1 | Rk@5 |
|---|---:|---:|
| Piece A→S | 41.2% | 100% |
| Piece S→A | 46.3% | 100% |
| Page A→S | 30.5% | 80.1% |
| Page S→A | 25.7% | 85.9% |

### 7.5 Cara membaca hasil dengan jujur

**Yang benar:**

- Model belajar sesuatu. Snippet MRR 2× random, full collection R@1 2,5× random,
  piece ID 1,24× random. Bukan nol.
- System localization full collection jauh di atas chance, jadi ada informasi
  posisi kasar.
- Identifikasi piece memakai voting, sehingga noise snippet sebagian saling
  menutupi.

**Yang tidak boleh diklaim:**

- “Page-conditioned R@1 26%” terdengar seperti seperempat, tetapi chance-nya
  sudah ±22% karena satu halaman hanya berisi 4–5 system. Ini **hampir setara
  chance**.
- “Page-conditioned R@5 93%” hampir tidak informatif: dengan 4–5 system, top-5
  memuat hampir semua kandidat.
- Snippet R@1 0,10% tetap sangat lemah. Exact note-level retrieval belum
  berhasil.
- Angka ini tidak sebanding dengan paper yang memakai ratusan train pieces dan
  training jauh lebih panjang.

**Penyebab paling mungkin:**

1. Hanya 17 train pieces. Model menghafal piece train, gagal generalisasi.
2. Crop `200×160` bisa memuat lebih dari satu system, sehingga pasangan
   notehead–crop tidak selalu bersih.
3. Window audio 2,1 detik bisa memuat beberapa nada; satu window tidak selalu
   setara satu notehead.
4. Positive pair berasal dari alignment otomatis, bukan anotasi manual.
5. CCA menambah kompleksitas yang sulit dilatih pada data kecil.

---

## 8. Task 2: performance error detection

### 8.1 Formulasi

Input:

- **referensi**: crop notehead yang seharusnya dimainkan,
- **audio**: window performance yang mungkin mengandung error.

Output: satu dari empat kelas.

| Label | Arti | Sumber sinyal |
|---:|---|---|
| 0 | `correct` | audio cocok dengan referensi |
| 1 | `wrong_pitch` | pitch berbeda |
| 2 | `missing_note` | nada tidak dimainkan |
| 3 | `extra_note` | ada nada tambahan |

### 8.2 Arsitektur

```mermaid
flowchart TB
    S["Score crop<br/>1×100×80"] --> SE["Sheet encoder<br/>331k parameter"]
    A["Audio window<br/>1×92×42"] --> AE["Audio encoder<br/>331k parameter"]

    SE --> X["x ∈ R^32<br/>L2"]
    AE --> Y["y ∈ R^32<br/>L2"]

    X --> F["Fusion<br/>[x, y, x⊙y, |x−y|]<br/>128-d"]
    Y --> F
    F --> H["Linear 128 → ReLU → Dropout 0.2"]
    H --> O["Linear 128 → 4 logit"]

    classDef navy fill:#0B1F3A,stroke:#0B1F3A,color:#FFFFFF;
    classDef pink fill:#E85D9E,stroke:#0B1F3A,color:#111111;
    classDef white fill:#FFFFFF,stroke:#0B1F3A,color:#111111;
    class S,SE navy;
    class A,AE pink;
    class X,Y,F,H,O white;
```

Fusion classifier:

$$
f = [x,\; y,\; x \odot y,\; |x - y|] \in \mathbb{R}^{128}
$$

Empat blok ini memberi classifier:

- `x`: isi referensi,
- `y`: isi audio,
- `x ⊙ y`: kemiripan per dimensi,
- `|x − y|`: perbedaan per dimensi.

Classifier hanya 17.028 parameter: `128×128 + 128` dan `128×4 + 4`.

### 8.3 Kenapa kedua encoder dilatih

Dulu sheet encoder dibekukan dengan alasan crop referensi sama untuk empat
varian. Itu hemat compute, tetapi bermasalah secara metodologis:

- Error memang ada di audio, tetapi keputusannya selalu **relatif terhadap
  referensi**.
- Kalau sheet encoder beku, model hanya beradaptasi di satu sisi.
- Advisor meminta tidak ada komponen frozen agar evaluasi lebih jujur.

Konsekuensi:

- Tidak ada cache embedding score. Sheet encoder berubah setiap step, jadi score
  crop harus di-forward ulang.
- Training naik dari ±9 menit (lite, frozen) menjadi ±81 menit.
- Risiko overfitting naik, sehingga early stop dan pemantauan gap penting.

### 8.4 Kenapa CCA tidak dipakai di Task 2

CCA membutuhkan **pasangan lintas modalitas dalam satu batch** untuk menghitung
kovarians `S12`. Di Task 2, satu sampel adalah (score, audio, label), dan label
bukan pasangan kontinu. CCA bisa dipaksakan, tetapi tidak punya tujuan yang jelas.

Yang dipakai adalah output trunk encoder 32-d, lalu fusion. Ini pilihan desain,
bukan kelalaian.

### 8.5 Training

| Item | Nilai |
|---|---|
| Loss | CrossEntropy |
| LR encoder | `3e-4` |
| LR head | `1e-3` |
| Weight decay | `1e-5` |
| Batch | 256 |
| Epoch maksimum | 8 |
| Early stop | 3 |
| Grad clip | 5.0 |
| Scheduler | ReduceLROnPlateau, factor 0.5, patience 2 |
| Sampel per epoch | 28.730 (satu varian acak per source) |

Satu varian acak per source per epoch membuat epoch tidak 4× lebih mahal, tetapi
tetap mencakup keempat kelas selama beberapa epoch. Validasi dan test memakai
**semua** varian.

### 8.6 Kurva training

| Epoch | Train loss | Val accuracy | Val macro-F1 | Waktu |
|---:|---:|---:|---:|---:|
| 1 | 0.6547 | 0.8665 | 0.8577 | 632 s |
| 2 | 0.1210 | 0.9535 | 0.9535 | 612 s |
| 3 | 0.0431 | 0.9280 | 0.9266 | 609 s |
| 4 | 0.0266 | 0.9693 | 0.9693 | 604 s |
| 5 | 0.0166 | 0.9591 | 0.9589 | 600 s |
| 6 | 0.0155 | 0.9598 | 0.9596 | 608 s |
| 7 | 0.0094 | 0.9751 | 0.9751 | 601 s |
| 8 | 0.0112 | **0.9755** | **0.9755** | 599 s |

Val macro-F1 masih naik sampai epoch 8, jadi early stop tidak terpicu. Ini
berbeda dari Task 1 yang cepat overfit. Penjelasan yang masuk akal: Task 2 punya
28.730 source window per epoch (114.920 baris tersedia) dan tugasnya lebih mudah,
sehingga kapasitas masih terpakai.

### 8.7 Metrik dan cara menghitungnya

**Accuracy**

$$
\mathrm{Acc} = \frac{\text{prediksi benar}}{\text{total sampel}}
$$

**Macro-F1**

Hitung precision, recall, F1 per kelas, lalu rata-ratakan tanpa mempertimbangkan
jumlah sampel. Karena kelas seimbang, hasilnya hampir sama dengan accuracy.

$$
F1_c = \frac{2 P_c R_c}{P_c + R_c}, \qquad
\mathrm{MacroF1} = \frac{1}{4}\sum_{c=1}^{4} F1_c
$$

**Binary correct-vs-error**

Kelas 0 = benar, kelas 1–3 = error. Metrik ini menjawab: “apakah model tahu ada
kesalahan?” tanpa peduli jenisnya.

**Error-type accuracy**

Dihitung hanya pada sampel yang **benar-benar error** dan **diprediksi error**.
Ini menjawab: “kalau model mendeteksi error, apakah jenisnya benar?”

**Coverage**

$$
\mathrm{Coverage} = \frac{\text{error yang terdeteksi}}{\text{total error}}
$$

Accuracy jenis error bisa 100% tetapi coverage 50%: model benar untuk error yang
ia deteksi, tetapi melewatkan separuh error. Karena itu dua angka ini harus
dibaca bersama.

### 8.8 Hasil test

Best checkpoint epoch 8, val macro-F1 `0.9755`.

| Metrik | Nilai |
|---|---:|
| 4-class accuracy | **0.9954** |
| 4-class macro-F1 | **0.9954** |
| Top-2 accuracy | 1.0000 |
| Binary error accuracy | 0.9954 |
| Binary precision | 0.9971 |
| Binary recall | 0.9968 |
| Binary F1 | 0.9970 |
| Error-type accuracy (detected) | 1.0000 |
| Coverage of true errors | 0.9968 |

**Confusion matrix**

| true \ pred | correct | wrong_pitch | missing_note | extra_note |
|---|---:|---:|---:|---:|
| correct | 8.003 | 0 | 0 | 69 |
| wrong_pitch | 0 | 8.072 | 0 | 0 |
| missing_note | 0 | 0 | 8.072 | 0 |
| extra_note | 78 | 0 | 0 | 7.994 |

Semua residual error adalah `correct` ↔ `extra_note`:

- 69 `correct` diprediksi `extra_note` (false positive),
- 78 `extra_note` diprediksi `correct` (false negative).

`wrong_pitch` dan `missing_note` sempurna. Ini masuk akal: keduanya mengubah
kontur pitch secara jelas, sedangkan `extra_note` hanya menambah transient pendek
yang bisa tertukar dengan noise atau ornamentasi.

**Error analysis**

| Soundfont | Accuracy |
|---|---:|
| ElectricPiano | 98.96% |
| YamahaGrandPiano | 99.47% |
| acoustic_piano_imis_1 | 100% |
| grand-piano-YDP | 99.75% |

ElectricPiano paling sulit. Kemungkinan karena karakter timbre-nya lebih jauh
dari template atau lebih mirip dengan serangan nada tambahan.

### 8.9 Kenapa 99,54% bukan bukti performa dunia nyata

Empat alasan:

1. **Error sintetis.** Model belajar membedakan empat proses sintetis, bukan
   kesalahan musisi manusia.
2. **Hanya 3 test pieces.** Walaupun ada 32.288 sampel, mereka berasal dari 8.072
   source window dan 3 karya. Generalisasi antar karya tidak teruji.
3. **Sampel tidak independen.** Empat varian dari source yang sama sangat
   berkorelasi.
4. **Task belum end-to-end.** Referensi partitur diberikan ground truth. Di
   aplikasi nyata, sistem harus mencari posisi partitur dulu, dan error Task 1
   akan merambat.

Cara menyebut yang benar: “pada protokol sintetis dan subset pilot, model
mencapai 99,54%; ini upper bound yang optimistis, bukan estimasi performa di
lapangan.”

---

## 9. Log eksperimen: apa yang gagal dan kenapa

### 9.1 CCA `alpha = 1.0`

**Gejala.** Train loss 0.03, tetapi train MRR 0.007 dan test MRR 0.0046
(random 0.0040). Model seperti tidak belajar.

**Diagnosis.**

- CCA menghitung proyeksi dari statistik satu batch.
- Dengan 100 sampel dan 32 dimensi, korelasi semu mudah ditemukan.
- Refit CCA global di train tidak menolong (train MRR 0.0019), jadi bukan bug
  evaluasi.
- Proyeksi berubah mengikuti batch, sehingga tidak ada representasi stabil yang
  bisa dipakai di data baru.

**Perbaikan.** Running covariance `S11/S12/S22` dengan `alpha = 0.05` dan warmup
200 step. Verifikasi 300 step: train subset MRR 0.0146, loss turun wajar.

**Pelajaran.** CCA bukan komponen “pasang dan jalan”. Ia sangat sensitif
terhadap jumlah sampel per batch dan skala data.

### 9.2 Global CCA refit

**Ide.** Fit CCA sekali dari seluruh embedding train, lalu pakai proyeksi itu
untuk evaluasi.

**Hasil.** Train MRR 0.0019, test 0.0040. Lebih buruk.

**Pelajaran.** Kalau encoder menghasilkan representasi yang tidak informatif,
proyeksi global tidak bisa menyelamatkan. Perbaiki hulu, bukan hilir.

### 9.3 Ablation Dorfer-lite

Profil 3 blok 16/32/64 tanpa CCA, Task 2 dengan sheet encoder beku.

| Metrik | Lite | Full |
|---|---:|---:|
| Task 1 val MRR | 0.0086 | 0.0100 |
| Task 1 snippet R@1 | 0.15% | 0.10% |
| Task 1 snippet MRR | 0.0087 | 0.0075 |
| Task 1 page R@1 | 27.5% | 26.0% |
| Task 1 5-candidate R@1 | 25.6% | 27.3% |
| Task 1 piece ID Rk@1 | 54.2% | 41.2% |
| Task 2 accuracy | 99.0% | 99.54% |

**Interpretasi.** Hasil campur dan selisihnya kecil. Kapasitas bukan faktor
pembatas pada 17 train pieces. Model penuh justru lebih cepat overfit. Karena
itu baseline resmi tetap memakai Dorfer penuh untuk kesetaraan arsitektur,
sedangkan lite disimpan sebagai ablation.

**Catatan.** Perbandingan ini tidak bersih: lite juga berbeda di freeze, CCA,
epoch, dan augmentasi. Jangan klaim “freeze lebih baik” dari tabel ini.

### 9.4 Yang belum dicoba

- Ablation modalitas Task 2: audio-only, score-only, both.
- Hard negative mining yang lebih agresif.
- Mask duplicate notehead di ranking loss.
- End-to-end Task 1 → Task 2.
- Evaluasi unseen soundfont.
- Dataset penuh, bukan pilot.

---

## 10. Peta kode

Semua di `scripts/baseline_dorfer.py`.

### 10.1 Konstanta dan utilitas

| Fungsi | Baris | Kegunaan |
|---|---:|---|
| `IMAGE_MEAN`, `IMAGE_STD` | 49 | statistik normalisasi gambar |
| `IMAGE_H`, `IMAGE_W` | 51 | resolusi crop mentah |
| `MODEL_H`, `MODEL_W` | 53 | input model 100×80 |
| `SPEC_BINS`, `SPEC_FRAMES` | 55 | 92 bin, 42 frame |
| `CLASS_NAMES` | 58 | empat kelas Task 2 |
| `set_seed` | 66 | reproduksibilitas |
| `resolve_device` | 77 | pilih CUDA/MPS/CPU |
| `configure_torch` | 88 | atur thread dan presisi matmul |
| `count_parameters` | 97 | hitung parameter |
| `load_checkpoint` | 132 | wrapper `torch.load` |
| `save_json` | 125 | simpan metrik |

### 10.2 Data

| Fungsi/class | Baris | Kegunaan |
|---|---:|---|
| `load_split_frames` | 145 | muat notehead, window, pair |
| `build_positive_pairs` | 154 | saring pasangan positif |
| `one_window_per_notehead` | 172 | satu window per notehead untuk val |
| `preprocess_image_array` | 186 | normalisasi + resize satu crop |
| `preprocess_image_batch` | 209 | versi batch |
| `preprocess_audio_array` | 231 | transpose + pastikan bentuk |
| `augment_image_batch` | 243 | scale dan translate |
| `augment_audio` | 268 | shift dan tempo jitter |
| `PositivePairDataset` | 316 | dataset Task 1 |
| `Task2Dataset` | 373 | dataset Task 2 |

### 10.3 Model

| Class | Baris | Kegunaan |
|---|---:|---|
| `ConvStack` | 469 | dua conv + ELU + BN + pool |
| `_EncoderBackbone` | 492 | empat blok + proyeksi + GAP |
| `SheetEncoder` | 518 | encoder gambar |
| `AudioEncoder` | 529 | encoder audio |
| `CCALayer` | 540 | running CCA |
| `DualEncoder` | 672 | dua encoder + CCA |
| `RankingLoss` | 699 | hinge ranking |
| `FusionClassifier` | 716 | fusion + MLP |
| `Task2Model` | 745 | encoder + classifier |

### 10.4 Evaluasi

| Fungsi | Baris | Kegunaan |
|---|---:|---|
| `embed_image_rows` | 779 | embedding batch gambar |
| `embed_audio_rows` | 805 | embedding batch audio |
| `project_cca` | 830 | proyeksi + L2 |
| `ranks_from_scores` | 846 | rank satu target |
| `ranks_from_multi_scores` | 856 | rank banyak target |
| `retrieval_metrics` | 872 | R@k, MRR, median |
| `hit_rate_at_k` | 884 | hit rate identifikasi |
| `classification_metrics` | 895 | accuracy, macro-F1, confusion |
| `binary_metrics` | 929 | correct vs error |
| `topk_accuracy` | 952 | top-2 accuracy |

### 10.5 Notebook

| File | Isi |
|---|---|
| `03_baseline_task1_dual_encoder.ipynb` | Task 1: audit data, training, retrieval, system, identification |
| `04_baseline_task2_multimodal_classifier.ipynb` | Task 2: load checkpoint, training, test, error analysis |

Cell penting notebook 03:

- cell 3: konfigurasi,
- cell 12: dataset,
- cell 14: model,
- cell 16–17: loss, optimizer, loop,
- cell 19: eksekusi training,
- cell 22: evaluasi snippet,
- cell 26–27: system localization,
- cell 34: simpan metrik.

Cell penting notebook 04:

- cell 3: konfigurasi,
- cell 11: load encoder Task 1,
- cell 13: split dan score bank (hanya jika freeze),
- cell 14: dataset,
- cell 16–17: training,
- cell 22: test,
- cell 28: simpan metrik.

---

## 11. Menjalankan ulang

### 11.1 Instalasi

```powershell
python -m venv .venv-baseline
.\.venv-baseline\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-baseline.txt
```

### 11.2 Smoke test

Di notebook, set:

```python
CONFIG["fast_dev"] = True
```

Task 1 akan memakai 2.000 train pairs, 500 val pairs, 2 epoch. Task 2 memakai
subsampling per kelas. Gunakan ini sebelum run panjang.

### 11.3 Run penuh

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace `
  --ExecutePreprocessor.kernel_name=msmd-lite `
  --ExecutePreprocessor.timeout=-1 `
  notebooks\03_baseline_task1_dual_encoder.ipynb
```

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace `
  --ExecutePreprocessor.kernel_name=msmd-lite `
  --ExecutePreprocessor.timeout=-1 `
  notebooks\04_baseline_task2_multimodal_classifier.ipynb
```

`msmd-lite` adalah nama kernel yang sudah terdaftar. Nama ini warisan dari run
lite; isinya tetap kernel Python biasa.

**Urutan wajib.** Notebook 04 memuat checkpoint dari notebook 03 dan memeriksa
kecocokan `channels`. Kalau 03 dijalankan dengan konfigurasi berbeda, 04 akan
error dengan pesan yang jelas. Jalankan 03 dulu sampai selesai.

### 11.4 Output

| Artefak | Isi |
|---|---|
| `checkpoints/baseline_task1_dual_encoder.pt` | model Task 1 |
| `checkpoints/baseline_task2_multimodal_classifier.pt` | model Task 2 |
| `checkpoints/baseline_task1_test_embeddings.npz` | embedding test |
| `reports/baseline_task1_metrics.json` | semua metrik Task 1 |
| `reports/baseline_task2_metrics.json` | semua metrik Task 2 |
| `reports/baseline_task1_history.csv` | kurva training Task 1 |
| `reports/baseline_task2_history.csv` | kurva training Task 2 |
| `reports/baseline_task2_error_analysis.csv` | breakdown error |
| `reports/figures/20_*`–`28_*` | grafik |

`checkpoints/`, `logs/`, `dist/`, dan `.venv-*` tidak di-commit.

---

## 12. FAQ dan kesalahpahaman

**Kenapa Task 1 tidak memakai accuracy?**
Karena kandidatnya ribuan dan berubah. Accuracy per query akan hampir nol dan
tidak informatif. R@k dan MRR mengukur urutan.

**Kenapa val MRR cuma 0.0100?**
Karena 2.430 kandidat dan hanya 17 train pieces. Random saja 0.0032. Model 3×
random, tetapi exact retrieval tetap sulit.

**Kenapa loss turun tapi retrieval tidak naik?**
Bisa karena CCA menghafal batch (kasus `alpha = 1.0`), bisa juga karena metrik
training dan evaluasi tidak identik. Di run final, loss dan MRR bergerak
bersama, jadi tidak ada gejala itu.

**Kenapa batch 100?**
Mengikuti paper. Batch lebih besar memberi lebih banyak negatif in-batch, tetapi
biaya CPU naik dan CCA bisa lebih stabil atau lebih buruk tergantung data.

**Kenapa 32 dimensi?**
Paper. Cukup untuk retrieval, cukup kecil untuk CCA pada batch 100.

**Kenapa Task 2 tidak memakai CCA?**
Tidak ada pasangan lintas modalitas kontinu dalam satu batch. CCA butuh `S12`
yang bermakna.

**Kenapa Task 2 melatih kedua encoder?**
Keputusan error selalu relatif terhadap referensi. Membekukan satu sisi membuat
adaptasi timpang dan evaluasi kurang jujur.

**Kenapa score embedding tidak di-cache di Task 2?**
Karena sheet encoder berubah setiap step. Cache hanya valid kalau encoder beku.

**Kenapa Task 2 disebut “adapted baseline”?**
Karena Task 2 bukan task di paper Dorfer. Yang diadaptasi adalah encoder dan ide
representasi bersama.

**Apakah 99,54% bisa dibandingkan dengan paper?**
Tidak. Paper tidak punya Task 2, dan Task 2 di sini memakai error sintetis serta
3 test pieces.

**Apakah hasil Task 1 bisa dibandingkan dengan paper?**
Secara arsitektur ya, secara angka tidak. Paper memakai ratusan train pieces dan
training jauh lebih panjang.

**Kenapa CCA disebut “tidak punya parameter”?**
Karena `U`, `V`, mean, dan kovarians adalah buffer, bukan parameter yang
dioptimasi. Tidak ada gradien ke sana.

**Kenapa augmentasi audio memakai tempo jitter?**
Agar model tidak bergantung pada kecepatan performance. Jitter ±10% cukup untuk
variasi tempo tanpa merusak alignment.

**Kenapa crop bisa memuat lebih dari satu system?**
Karena crop diambil dari bounding box notehead dengan padding. Di partitur padat,
padding bisa mencakup staff lain. Ini batasan preprocessing, bukan model.

**Apa yang paling layak diperbaiki dulu?**
Tambah piece train. Setelah itu: mask duplicate notehead, hard negatives, dan
ablation modalitas Task 2. Arsitektur bukan bottleneck utama.

---

## 13. Latihan mandiri

Jawab dulu, baru buka kunci.

1. Mengapa ranking loss butuh minimal dua sampel dalam batch?
2. Apa efek memperbesar margin dari 0.7 menjadi 1.5?
3. Mengapa CCA dihitung dari fitur yang di-detach?
4. Mengapa `alpha` kecil membuat CCA lebih stabil?
5. Mengapa page-conditioned R@1 26% tidak layak dibanggakan?
6. Mengapa macro-F1 dan accuracy hampir sama di Task 2?
7. Mengapa coverage harus dibaca bersama error-type accuracy?
8. Mengapa 32.288 sampel test bukan berarti 32.288 sampel independen?
9. Apa yang terjadi kalau notebook 04 dijalankan dengan checkpoint 03 yang
   channel-nya berbeda?
10. Kalau kamu punya 10× lebih banyak piece, komponen mana yang paling mungkin
    berubah hasilnya?

<details>
<summary>Kunci jawaban ringkas</summary>

1. Karena loss membandingkan diagonal dengan negatif di luar diagonal. Satu
   sampel tidak punya negatif.
2. Model dituntut memberi selisih skor lebih besar. Loss naik, training bisa
   lebih agresif, dan risiko underfitting/instability naik.
3. Karena proyeksi CCA adalah statistik, bukan parameter yang dioptimasi.
   Gradien hanya boleh mengalir ke encoder.
4. Running average tidak langsung mengikuti noise batch. Proyeksi berubah
   lambat dan tidak mengunci ke korelasi semu satu batch.
5. Karena satu halaman hanya berisi 4–5 system, chance R@1 sudah ±22%. Angka
   26% hanya sedikit di atas chance.
6. Karena keempat kelas seimbang sempurna. Macro dan micro/accuracy memberi
   hasil hampir identik.
7. Accuracy jenis error bisa tinggi karena model hanya menghitung error yang ia
   deteksi. Coverage menunjukkan berapa banyak error yang terlewat.
8. Karena empat varian berasal dari source window yang sama. Effective sample
   size mendekati 8.072, bukan 32.288.
9. Notebook 04 akan mengangkat `ValueError` karena `channels` tidak cocok.
10. Task 1, karena bottleneck-nya data. Task 2 mungkin juga naik, tetapi sudah
    mendekati plafon pada data sintetis.

</details>

---

## 14. Glosarium

| Istilah | Arti |
|---|---|
| **Anchor** | Sampel acuan dalam pasangan. |
| **Batch** | Sekumpulan sampel yang diproses bersama. |
| **BN** | Batch Normalization; menstabilkan distribusi aktivasi. |
| **CCA** | Canonical Correlation Analysis; menyelaraskan dua ruang fitur. |
| **Chance** | Performa acak sebagai pembanding. |
| **Coverage** | Proporsi error yang berhasil dideteksi. |
| **Crop** | Potongan gambar di sekitar notehead. |
| **ELU** | Activation function yang halus untuk nilai negatif. |
| **Embedding** | Vektor hasil encoder. |
| **Epoch** | Satu putaran penuh atas data train. |
| **False negative** | Error yang tidak terdeteksi. |
| **False positive** | Sampel benar yang dituduh error. |
| **GAP** | Global Average Pooling; rata-rata peta fitur. |
| **Hard negative** | Negatif yang mirip dengan positif, sehingga sulit. |
| **In-batch negative** | Negatif yang diambil dari sampel lain di batch. |
| **L2 normalize** | Membuat panjang vektor = 1. |
| **Margin** | Selisih skor minimal yang diminta loss. |
| **MRR** | Mean Reciprocal Rank; rata-rata `1/rank`. |
| **Notehead** | Kepala nada pada partitur. |
| **Positive pair** | Pasangan partitur–audio yang cocok. |
| **R@k** | Recall at k; target benar ada di top-k. |
| **Ranking loss** | Loss yang mengoptimalkan urutan relatif. |
| **Running covariance** | Rata-rata berjalan matriks kovarians. |
| **Spectrogram** | Representasi energi frekuensi terhadap waktu. |
| **System** | Satu baris staff pada partitur. |
| **Teacher forcing** | Memberi referensi ground truth saat evaluasi. |
| **Work group** | Kelompok karya yang sama; dipakai untuk split. |

---

## 15. Batasan dan langkah berikutnya

### 15.1 Batasan yang harus disebut

1. Hanya 17 train pieces dan 3 test pieces.
2. Task 2 memakai error sintetis, bukan anotasi manusia.
3. Task 2 belum end-to-end; referensi partitur diberikan.
4. Semua soundfont terlihat di train; belum ada uji unseen soundfont.
5. Crop dapat memuat lebih dari satu system.
6. Normalisasi gambar memakai mean/std dataset, bukan `/255` seperti paper.
7. CCA memakai `alpha = 0.05`, bukan `1.0`.
8. Perbandingan lite vs full tidak bersih karena beberapa faktor berubah
   bersamaan.

### 15.2 Prioritas perbaikan

| Prioritas | Langkah | Alasan |
|---:|---|---|
| 1 | Tambah train pieces | bottleneck utama Task 1 |
| 2 | Mask duplicate notehead di loss | hilangkan false negative |
| 3 | Hard negative mining | naikkan diskriminasi snippet |
| 4 | Ablation modalitas Task 2 | buktikan kontribusi tiap modalitas |
| 5 | End-to-end Task 1 → Task 2 | uji pipeline nyata |
| 6 | Evaluasi unseen soundfont | uji generalisasi timbre |

### 15.3 Kalimat siap pakai untuk presentasi

> Baseline mengikuti arsitektur Dorfer et al. (2018) secara penuh: empat blok
> CNN 24/48/96/96, CCA 32-d, ranking loss margin 0.7, dan batch 100. Pada subset
> pilot 17 train pieces, Task 1 mencapai val MRR 0.0100 dibanding random 0.0032,
> dengan lokalisasi system full-collection R@1 6,9% dibanding chance 2,8%.
> Task 2, yang merupakan adaptasi dengan classifier multimodal dan kedua encoder
> dilatih, mencapai macro-F1 0,9954 pada error sintetis dan 3 test pieces.
> Angka Task 2 adalah upper bound optimistis, bukan estimasi performa lapangan.
> Temuan teknis utama: CCA perlu running covariance karena `alpha = 1.0` gagal
> pada data pilot.

---

## 16. Ringkasan satu halaman

```text
Masalah
  Task 1: audio ↔ sheet retrieval
  Task 2: 4-class performance error detection

Data
  17/4/3 piece, split per work_group
  crop 200×160 → 100×80
  audio 42×92 → 92×42, 20 fps

Model
  4 blok Conv-ELU-BN-Pool, 24/48/96/96
  Conv1×1-32 + GAP
  CCA 32-d (Task 1), fusion MLP (Task 2)
  662k / 679k parameter

Training
  Task 1: ranking hinge 0.7, Adam 2e-3, batch 100, 8 epoch
  Task 2: CE, encoder 3e-4, head 1e-3, batch 256, 8 epoch
  CPU: 42 + 81 menit

Hasil
  Task 1: val MRR 0.0100 (random 0.0032)
          snippet MRR 0.0075–0.0117 (random 0.0037)
          full system R@1 6.9% (chance 2.8%)
  Task 2: accuracy 0.9954, macro-F1 0.9954
          residual error hanya correct ↔ extra_note

Kunci
  CCA alpha 1.0 gagal karena menghafal batch
  alpha 0.05 + warmup 200 step memperbaiki
  99.5% Task 2 adalah upper bound sintetis
  bottleneck Task 1 adalah jumlah piece
```
