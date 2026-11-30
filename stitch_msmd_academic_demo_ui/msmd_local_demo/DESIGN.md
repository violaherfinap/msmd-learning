---
name: MSMD Local Demo
colors:
  surface: '#f8f9ff'
  surface-dim: '#d2daeb'
  surface-bright: '#f8f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#eff4ff'
  surface-container: '#e5eeff'
  surface-container-high: '#e0e9f9'
  surface-container-highest: '#dae3f4'
  on-surface: '#131c28'
  on-surface-variant: '#44474d'
  inverse-surface: '#28313d'
  inverse-on-surface: '#eaf1ff'
  outline: '#75777e'
  outline-variant: '#c4c6ce'
  surface-tint: '#4d5f7d'
  primary: '#000615'
  on-primary: '#ffffff'
  primary-container: '#0b1f3a'
  on-primary-container: '#7587a7'
  inverse-primary: '#b5c7ea'
  secondary: '#aa2a6c'
  on-secondary: '#ffffff'
  secondary-container: '#fe6eb0'
  on-secondary-container: '#700042'
  tertiary: '#000904'
  on-tertiary: '#ffffff'
  tertiary-container: '#002516'
  on-tertiary-container: '#489571'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#d6e3ff'
  primary-fixed-dim: '#b5c7ea'
  on-primary-fixed: '#071c36'
  on-primary-fixed-variant: '#364764'
  secondary-fixed: '#ffd9e5'
  secondary-fixed-dim: '#ffb0ce'
  on-secondary-fixed: '#3e0022'
  on-secondary-fixed-variant: '#8a0953'
  tertiary-fixed: '#a4f3ca'
  tertiary-fixed-dim: '#88d6af'
  on-tertiary-fixed: '#002113'
  on-tertiary-fixed-variant: '#005236'
  background: '#f8f9ff'
  on-background: '#131c28'
  surface-variant: '#dae3f4'
typography:
  headline-lg:
    fontFamily: Inter
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
  headline-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '600'
    lineHeight: 24px
  headline-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '600'
    lineHeight: 20px
  body-md:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
  mono-metric:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '600'
    lineHeight: 18px
    letterSpacing: -0.01em
  mono-code:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '400'
    lineHeight: 16px
  label-caps:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '600'
    lineHeight: 14px
    letterSpacing: 0.04em
  label-data:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '500'
    lineHeight: 14px
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  gutter: 0.75rem
  margin: 1rem
  space-xs: 0.25rem
  space-sm: 0.375rem
  space-md: 0.75rem
  space-lg: 1rem
  space-xl: 1.5rem
---

## Brand & Style

Sistem desain ini dirancang khusus untuk demonstrasi riset komputasi dan pembelajaran mesin bertaraf akademik. Estetika yang diusung mengacu pada publikasi ilmiah kontemporer: jernih, tenang, akurat, dan padat informasi. Pendekatan visual berakar pada *Functional Academic Minimalist*—menghilangkan segala ornamen kosmetik, ilusi kedalaman berlebih, dan elemen pemasaran demi memprioritaskan pemahaman struktur data, distribusi metrik, serta transparansi status inferensi model.

### Karakter & Nada Suara
- **Objektif & Analitis:** Komposisi data disusun datar dan lugas tanpa distorsi grafis atau metafora dramatis.
- **Rigor Akademik:** Tipografi, garis pemisah halus, dan pembagian kisi matriks merefleksikan presisi dokumen laporan ilmiah IEEE/ACM.
- **Bahasa:** Bahasa Indonesia baku teknis dan formal tanpa partikel santai.

### Batasan Negatif Mutlak
- Dilarang menggunakan mode gelap (*dark mode*). Antarmuka terkunci pada spektrum cerah berkontras terkendali.
- Dilarang menyertakan avatar pengguna, ilustrasi dekoratif, atau elemen gamifikasi.
- Dilarang menggunakan efek pendaran gradien ungu neon (*purple AI glow*), efek kaca (*glassmorphism*), dan bayangan tebal.
- Dilarang memuat ikon emoji dan area dropzone pengunggahan audio (*no audio upload dropzones*). Evaluasi input dilakukan melalui struktur selektor dataset terdefinisi atau matriks parameter lokal.

## Colors

Palet warna diformulasikan untuk ketahanan membaca dalam sesi analisis panjang pada resolusi desktop acuan (1440x900). Seluruh warna fungsional memiliki peran hierarki tertutup tanpa pemakaian ambigu.

### Skema Utama
- **Primary Navy (`#0B1F3A`):** Warna struktural utama. Digunakan untuk bilah navigasi atas, bingkai penekanan hierarki tinggi, header tabel, dan teks judul primer.
- **Accent Pink (`#E85D9E`):** Warna aksen bedah analitis berintensitas tinggi. Digunakan secara amat selektif hanya untuk status seleksi aktif (*active row/tab*), sorotan peringkat pertama (*Rank-1 score*), penanda titik fokus probabilitas, dan garis penanda kursor metrik. Dilarang keras digunakan sebagai warna latar permukaan luas atau tombol aksi massal.
- **App Background (`#F7F8FA`):** Bidang kanvas datar neutral-cool yang menjaga pemisahan kontras terhadap kartu putih.
- **Card Surface (`#FFFFFF`):** Permukaan kontainer konten dan panel data analitik.
- **Border Frame (`#E3E7ED`):** Garis batas kaku 1px penentu batas modul, sel tabel, dan pembagi matriks.

### Warna Semantik & Tipografi
- **Primary Text (`#111418`):** Teks utama tingkat keterbacaan tinggi untuk label data, angka absolut, dan judul.
- **Secondary Text (`#5B6472`):** Teks sekunder untuk unit satuan, metadata eksperimen, subjudul tabel, dan deskripsi teknis.
- **Success Green (`#2E7D5B`):** Validasi konvergensi, status pengujian lolos ambang batas, dan *ground truth match*.
- **Danger Red (`#C0392B`):** Indikator eror sistem, anomali data, loss divergence, dan penolakan hipotesis.

## Typography

Tipografi memadukan rasionalitas netral dari **Inter** untuk teks struktural dengan ketelitian teknis monospaced dari **JetBrains Mono**. Hirarki dirancang padat (*compact vertical rhythm*) agar visualisasi data 1440x900 dapat menampung multi-panel metrik tanpa pengguliran (*scrolling*) vertikal yang tidak perlu.

### Aturan Penulisan
- **Identifikasi Teknis & Kode:** String pengenal sampel (seperti `T1-C1`, `sys-03`, `W-014`), parameter hiper, bobot tensor, nilai loss, nilai probabilitas (contoh: `p=0.9842`), serta log sistem wajib menggunakan `JetBrains Mono`.
- **Kapitalisasi Label:** Label kolom dan status klasifikasi memakai format *All Caps* dengan ukuran `11px` dan *letter-spacing* positif untuk keterbacaan instan.
- **Rata Kanan Numerik:** Semua nilai angka kontinu dan metrik performa di dalam tabel disusun rata kanan (*tabular lining figures*).

## Layout & Spacing

Tata letak ditujukan untuk viewport desktop terstandarisasi **1440x900**, mengadopsi pendekatan *Dense Modular Grid* yang membagi layar menjadi tiga kolom fungsional terintegrasi:

1. **Panel Kontrol Eksperimen (Kiri, 280px tetap):** Konfigurasi model, seleksi korpus data inferensi, dan inisiasi run.
2. **Panel Visualisasi & Inferensi Utama (Tengah, fleksibel ~760px):** Matriks representasi fitur, grafik distribusi spasial, dan perbandingan inferensi model MSMD.
3. **Panel Telemetri & Ranking (Kanan, 360px tetap):** Evaluasi loss real-time, tabel top-k rank, dan inspeksi log lokal.

### Ritme Jarak
- Batas luar layar (*margin*) dipatok ketat pada `16px` (`1rem`) untuk memaksimalkan area efektif komputasi.
- Celah antar-kontainer (*gutter*) berjarak `12px` (`0.75rem`).
- Jarak internal elemen (*padding*) menggunakan modul ringkas `4px` / `6px` / `12px` / `16px` untuk meminimalkan ruang kosong yang tidak bermakna analitis.

## Elevation & Depth

Sistem ini menolak ilusi kedalaman skeuomorfik, bayangan jatuh dramatis, serta teknik elevasi berlapis berlebih. Seluruh hierarki visual diekspresikan secara planar (*purely planar and structural*).

### Spesifikasi Kedalaman
- **Shadowless Architecture:** Elevasi nol (`box-shadow: none`). Tidak ada elemen terapung yang menghasilkan bayangan kabur.
- **Batas Struktur 1px:** Pemisahan antar kontainer, panel instrumen, dan modal diagnostik sepenuhnya dicapai melalui garis batas tegas `1px solid #E3E7ED`.
- **Pemetaan Latar (Surface Tiers):**
  - Tingkat 0 (Kanvas Aplikasi): `#F7F8FA`
  - Tingkat 1 (Panel Modul & Kartu): `#FFFFFF`
  - Tingkat 2 (Header Tabel, Kotak Kode, Sel Data Non-Aktif): `#F0F3F7`
  - Tingkat 3 (Elemen Terpilih/Aktif): `#FFFFFF` dengan batas kiri atau aksen indikator `2px solid #E85D9E`.
- **Overlay & Dialog:** Bila jendela inspeksi detil dibuka, latar ditutup dengan lapisan semi-redup datar `rgba(11, 31, 58, 0.4)` tanpa efek *blur* (*backdrop-filter: none*).

## Shapes

Bahasa bentuk mencerminkan presisi perangkat keras laboratorium modern: geometris terkontrol, sudut bersih, dan konsistensi radius.

### Aturan Sudut
- **Radius Standar Kartu & Panel:** Tepat `10px` dengan pemotong garis batas seragam `1px`.
- **Komponen Mikro (Tombol, Input, Badge Status):** `4px` hingga `6px` untuk mempertahankan kesan ketat dan fungsional.
- **Sudut Nol (0px):** Diterapkan pada header tabel berantai, grup tab tersegmentasi internal, dan visualisator bar chart probabilitas guna memastikan kontinuitas garis data.
- **Larangan Bentuk:** Dilarang menggunakan sudut sirkular penuh/kapsul (*pill shapes*) kecuali titik indikator status sistem (diameter 6px).

## Components

### Tombol (Buttons)
- **Primary Action (Eksekusi Inferensi / Run Model):** Latar belakang Navy `#0B1F3A`, teks putih `#FFFFFF` (Inter 13px Semi-bold), tinggi 32px, padding horizontal 12px, radius 6px. State hover: `#163258`. State active: `#071527`. Dilarang menggunakan warna aksen pink sebagai latar tombol primer.
- **Secondary Action (Reset / Ekspor Metrik):** Latar belakang `#FFFFFF`, garis batas 1px `#E3E7ED`, teks `#111418`. Hover: latar `#F0F3F7`.
- **Ghost/Tertiary:** Tanpa garis batas, teks `#5B6472`, hover: latar `#E3E7ED` dengan teks `#111418`.

### Kartu Analitik (Cards & Panels)
- Latar belakang `#FFFFFF`, radius `10px`, batas luar `1px solid #E3E7ED`.
- Header kartu memiliki tinggi tetap 36px dengan pemisah batas bawah `1px solid #E3E7ED`, diisi judul teks (Inter 13px Semi-bold `#0B1F3A`) dan tag metadata teknis di sisi kanan.
- Padding internal data: 12px horizontal dan vertikal.

### Tabel Data & Matriks Top-K
- Baris header: latar `#F0F3F7`, teks `#5B6472`, font Inter 11px kapital tebal.
- Baris data: tinggi 28px, batas bawah `1px solid #E3E7ED`, angka disusun dengan `JetBrains Mono 12px`.
- **Rank-1 Highlight:** Baris hasil inferensi dengan probabilitas tertinggi mendapatkan penanda garis aksen vertikal `3px solid #E85D9E` di tepi paling kiri, teks skor diberi sorotan `#E85D9E`, tanpa mewarnai seluruh latar baris dengan warna solid terang.
- Baris seleksi aktif pengguna: latar `#FDF2F7` dengan teks kode `#111418`.

### Input Fields & Selektor Parameter
- Tinggi 30px, latar `#FFFFFF`, batas `1px solid #E3E7ED`, radius 4px, teks `Inter 12px #111418`.
- Focus state: batas berubah tegas menjadi `1px solid #0B1F3A` (tanpa pendaran shadow/glow ring).
- Label input: diletakkan di atas kolom input dengan ukuran `11px`, teks `#5B6472`, bobot Semi-bold.

### Chips & Badges Status
- Tinggi 20px, radius 4px, padding 2px 6px.
- Tipe Monospace ID (`T1-C1`, `sys-03`): latar `#F0F3F7`, teks `#0B1F3A`, font `JetBrains Mono 11px`.
- Tipe Status Konvergensi:
  - Sukses: latar `#EDF7F2`, teks `#2E7D5B`, titik status hijau 6px.
  - Anomali/Gagal: latar `#FDF2F2`, teks `#C0392B`, titik status merah 6px.

### Checkbox & Radio
- Ukuran 14x14px, batas `1px solid #5B6472`.
- Kondisi terpilih: latar `#0B1F3A` dengan penanda putih simetris. Radius checkbox 2px; radio lingkaran murni.

### Visualisator Distribusi Probabilitas (Custom Component)
- Track dasar: tinggi 6px, latar `#E3E7ED`, radius 2px.
- Bar nilai standar: warna `#0B1F3A`.
- Bar nilai Rank-1 (tertinggi): warna aksen `#E85D9E`.