# Deploy — MSMD Local Demo

Prototipe lokal (CPU, offline) untuk dua task. Panduan deploy ke Azure Container
Apps tersedia di [`azure/README.md`](azure/README.md).

| Mode | Input | Output |
|---|---|---|
| Task 1 · Pencocokan | window audio | ranking kandidat *system* pada halaman partitur |
| Task 2 · Deteksi | varian window audio | prediksi 4 kelas + probabilitas |

Tidak ada cloud, tidak ada unggah audio, tidak ada database.

## Prasyarat dan requirements

Checkpoint model dan bundel demo **tidak ikut Git** (lihat bagian 2). Untuk mode
tanpa Docker, buat virtual environment dan pasang dependensi:

```powershell
python -m venv .venv-deploy
.\.venv-deploy\Scripts\python.exe -m pip install --upgrade pip
.\.venv-deploy\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv-deploy\Scripts\pip install -r requirements-deploy.txt
```

`requirements-deploy.txt` memuat torch, numpy, pandas, pyarrow, Pillow, PyYAML,
fastapi, dan uvicorn. Mode Docker tidak perlu install manual karena `Dockerfile`
memasang CPU torch dan requirements tersebut.

## 1. Menjalankan

```powershell
# tanpa Docker (memakai .venv-deploy, fallback ke .venv-baseline)
.\run_deploy.bat
# alternatif manual
.\.venv-deploy\Scripts\python.exe -m uvicorn deploy.app.main:app --host 127.0.0.1 --port 8000

# dengan Docker
docker compose up --build
```

Buka `http://localhost:8000`. Tab bisa dibuka langsung lewat hash:
`/#task1`, `/#task2`, `/#compare`, `/#about`.

## 2. Artefak yang dibutuhkan

| Artefak | Lokasi | Ukuran |
|---|---|---|
| Checkpoint 8 model | `training_outputs/checkpoints_full/*/best.pt` | ±21 MB |
| Bundel demo | `deploy/assets/demo/` | ±72 MB |
| Klip audio query | `deploy/assets/demo/audio/` | 1,4 MB (16 klip) |
| Halaman partitur | `deploy/assets/pages/` | ±2,6 MB |
| Registry | `deploy/assets/model_registry.json` | kecil |
| Font offline | `deploy/app/static/fonts/` | ±155 KB |

Checkpoint dan metrik yang dipakai berasal dari dataset terproses
`msmd-proc-full-v2` revisi `0368689`. Statistik normalisasi gambar dibaca dari
`config` checkpoint, bukan dari konstanta di kode.

> Checkpoint dan bundel demo diabaikan oleh `.gitignore`, jadi tidak ikut clone
> GitHub. Sediakan artefak tersebut dari Drive/arsip terpisah atau bangun ulang
> lewat bagian 3 sebelum menjalankan demo.

## 3. Membangun ulang bundel demo

```powershell
# 1. subset (24 train + 2 val + 5 test piece)
.venv-baseline\Scripts\python.exe scripts\make_demo_subset.py

# 2. statistik normalisasi dari train
.venv-baseline\Scripts\python.exe scripts\compute_norm_stats.py --config configs\preprocess_demo.yaml

# 3. preprocessing core -> task1 -> task2
.venv-baseline\Scripts\python.exe scripts\run_preprocessing.py --stage all --config configs\preprocess_demo.yaml

# 4. potong menjadi bundel kecil + render audio
.venv-baseline\Scripts\python.exe scripts\export_demo_assets.py

# 5. hitung nomor birama (barline detection + anchor nomor cetak)
.venv-baseline\Scripts\python.exe scripts\compute_system_bars.py --debug

# 6. hangatkan cache embedding (sekali per checkpoint)
.venv-baseline\Scripts\python.exe scripts\warmup_embeddings.py
```

Audio bisa dirender ulang tanpa mengekspor ulang bundel:

```powershell
.venv-baseline\Scripts\python.exe scripts\render_demo_audio.py
```

Font diunduh sekali lewat `scripts/fetch_fonts.py`.

## 4. Nomor birama

MuNG pada MSMD augmented v1.1 hanya memuat `notehead-full` dan `staff`, **tidak
ada node measure**. Karena itu `compute_system_bars.py`:

1. mendeteksi garis birama dari citra (kolom gelap yang menutupi seluruh sistem,
   lurus, tebal 1–9 px);
2. mengelompokkan staff menjadi satu sistem grand-staff (staff 76 px digabung
   berpasangan; sistem ≥92 px berdiri sendiri);
3. memakai nomor birama yang tercetak di partitur sebagai anchor untuk 8 halaman
   demo (lihat `ANCHORS` di skrip).

Hasil: `deploy/assets/demo/system_bars.json` (37 sistem) dengan `bar_start`,
`bar_end`, `method` = `printed_numbers+barline_detection`.

## 5. Audio demo

Dataset MSMD augmented v1.1 yang dipakai adalah versi **no-audio**: tidak ada
FLAC/WAV, hanya fitur. Karena itu audio demo **disintesis** dari piano-roll MIDI
(`midi.npy`, 128 × T pada 20 fps) dan **hanya tersedia untuk query Task 1**:

| Aspek | Nilai |
|---|---|
| Cakupan | 16 klip query Task 1 |
| Panjang klip | 42 frame = 2,1 detik (sama dengan window model) |
| Format | WAV mono 22.050 Hz, 16-bit |
| Sintesis | 3 harmonisa + envelope eksponensial (`deploy/audio.py`) |
| Ukuran | ±1,4 MB |

Task 2 sengaja tidak diberi audio: variannya dibentuk dengan mengedit
**spectrogram**, sehingga audio sintetis tidak akan merepresentasikan input model
secara setia.

Klip Task 1 adalah ilustrasi musikal, bukan rekaman asli.

Endpoint: `GET /api/audio/window/{id}.wav`.

## 6. Uji cepat tanpa UI

```powershell
.venv-baseline\Scripts\python.exe -m deploy.cli --list
.venv-baseline\Scripts\python.exe -m deploy.cli --window <window_id> --config C3 --scope page
.venv-baseline\Scripts\python.exe -m deploy.cli --error <error_id> --config C4
```

## 7. Endpoint

| Endpoint | Fungsi |
|---|---|
| `GET /api/health` | versi, daftar config, ukuran bobot, commit |
| `GET /api/footer` | dataset, commit, tanggal, latensi rata-rata |
| `GET /api/demo/catalog` | piece, halaman, window galeri, varian |
| `GET /api/page/{id}.png` | halaman partitur |
| `GET /api/window/{id}/spectrogram.png` | spektrogram window bersih |
| `GET /api/error/{id}/spectrogram.png` | spektrogram varian error |
| `GET /api/notehead/{id}.png` | crop notehead 160×200 |
| `GET /api/notehead/{id}/context.png` | potongan paranada di sekitar notehead |
| `POST /api/task1/rank` | ranking kandidat system |
| `POST /api/task2/classify` | klasifikasi satu varian |
| `GET /api/task2/batch` | evaluasi batch 24 window |
| `GET /api/compare` | empat konfigurasi pada satu query |
| `GET /api/metrics/task1` \| `task2` | metrik uji penuh dari laporan eksperimen |

## 8. Catatan performa

- Nilai log-mel ternormalisasi menghasilkan float subnormal yang membuat CNN
  kecil ~200× lebih lambat di CPU. `deploy/inference.py` memanggil
  `torch.set_flush_denormal(True)` saat impor.
- Endpoint inferensi dibuat `async` agar berjalan di thread event loop.
  Di threadpool anyio, OpenMP di Windows memperlambat forward 10–30×.
- Bundel demo memuat 2.256 crop notehead (±69 MB) dan dimuat penuh ke RAM;
  array besar (>96 MB) tetap memory-mapped.
- `scripts/warmup_embeddings.py` menyimpan cache embedding per checkpoint di
  `deploy/assets/demo/cache/`, sehingga request pertama tidak perlu ±10 detik.
  Nama cache memuat fingerprint isi checkpoint; setelah retraining, cache lama
  otomatis diabaikan dan tidak perlu dihapus manual.

## 9. Batasan

- Input berupa artefak terproses; tidak ada dekode audio mentah.
- Label Task 2 sintetis.
- Korpus demo 5 piece dari test split (8 halaman, 5 komposer).
- Bukan pengujian waktu nyata dan bukan uji pengguna.
