# Hasil v2 (full dataset) — Task 1 dan Task 2

Dokumen ini dihasilkan oleh `scripts/plot_v2_results.py` dari run full dataset
(586 piece, dataset revision `0368689`).

> Catatan: seluruh angka di dokumen ini berasal dari run **full dataset**
> (586 piece, dataset revision `0368689`) yang artefaknya ada di folder ini.

## Task 1 — alignment

| Config | Best epoch | Val MRR | Snippet R@1 | Page R@1 | Full R@1 | Full MRR | 5-cand R@1 | Full MRR 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 7 | 8,354 | 2,283 | 63,520 | 15,418 | 28,346 | 70,528 | 24,999–31,238 |
| C2 | 8 | 9,666 | 2,824 | 65,147 | 18,315 | 31,256 | 72,066 | 27,013–35,031 |
| C3 | 8 | 24,492 | 10,681 | 74,070 | 38,273 | 51,864 | 79,707 | 46,574–56,410 |
| C4 | 2 | 0,806 | 0,121 | 44,805 | 2,674 | 8,236 | 50,616 | 6,739–9,616 |

## Task 2 — error detection

| Config | Best epoch | Val macro-F1 | Full acc | Full macro-F1 | Top-2 | Pitch macro-F1 | ECE | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 7 | 99,973 | 99,962 | 99,962 | 100,000 | 99,962 | 1.51e-04 | 1,0000 |
| C2 | 7 | 45,290 | 45,832 | 44,882 | 73,898 | 42,031 | 6.96e-02 | 0,7327 |
| C3 | 6 | 99,961 | 99,950 | 99,950 | 100,000 | 99,949 | 9.58e-05 | 1,0000 |
| C4 | 7 | 99,967 | 99,963 | 99,963 | 99,999 | 99,963 | 1.48e-04 | 1,0000 |

## Confusion matrix — full test (n = 470.608)

**C1**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 117.521 | 0 | 0 | 131 |
| wrong_pitch | 0 | 117.651 | 0 | 1 |
| delete | 0 | 0 | 117.652 | 0 |
| insert | 45 | 0 | 0 | 117.607 |

**C2**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 54.044 | 15.852 | 23.812 | 23.944 |
| wrong_pitch | 7.526 | 68.774 | 25.499 | 15.853 |
| delete | 16.883 | 28.395 | 64.359 | 8.015 |
| insert | 47.801 | 20.110 | 21.227 | 28.514 |

**C3**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 117.556 | 0 | 8 | 88 |
| wrong_pitch | 0 | 117.652 | 0 | 0 |
| delete | 0 | 0 | 117.652 | 0 |
| insert | 134 | 3 | 2 | 117.513 |

**C4**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 117.557 | 0 | 0 | 95 |
| wrong_pitch | 0 | 117.652 | 0 | 0 |
| delete | 0 | 0 | 117.652 | 0 |
| insert | 72 | 2 | 3 | 117.575 |

## Confusion matrix — pitch-holdout (n = 391.764)

**C1**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 117.521 | 0 | 0 | 131 |
| wrong_pitch | 0 | 38.807 | 0 | 1 |
| delete | 0 | 0 | 117.652 | 0 |
| insert | 45 | 0 | 0 | 117.607 |

**C2**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 54.044 | 15.852 | 23.812 | 23.944 |
| wrong_pitch | 2.288 | 23.384 | 8.046 | 5.090 |
| delete | 16.883 | 28.395 | 64.359 | 8.015 |
| insert | 47.802 | 20.110 | 21.226 | 28.514 |

**C3**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 117.556 | 0 | 8 | 88 |
| wrong_pitch | 0 | 38.808 | 0 | 0 |
| delete | 0 | 0 | 117.652 | 0 |
| insert | 134 | 3 | 2 | 117.513 |

**C4**

| true \ pred | clean | wrong_pitch | delete | insert |
|---|---:|---:|---:|---:|
| clean | 117.557 | 0 | 0 | 95 |
| wrong_pitch | 0 | 38.808 | 0 | 0 |
| delete | 0 | 0 | 117.652 | 0 |
| insert | 72 | 2 | 3 | 117.575 |

## Catatan penting

- C3: `mining_warmup_epochs=1`, sehingga loss epoch 1 memakai semua negatif valid dan
  epoch 2+ memakai 10 hard negative tersulit. Lonjakan loss di epoch 2 **bukan divergence**;
  skala loss C3 tidak sebanding dengan C1/C2/C4.
- C4 berhenti di epoch 5 karena early stopping (best epoch 2).
- Full run memakai **batch size 128**, bukan 100 seperti pada config sample.
- Semua angka Task 2 berasal dari label sintetis; 99,9% adalah plafon benchmark, bukan
  klaim performa pada permainan manusia.
- C1/C3/C4 Task 2 praktis setara (selisih 0,001–0,012 poin persentase).

## Daftar figure

| File | Isi |
|---|---|
| `figures/v2_summary.png` | Ringkasan empat metrik utama |
| `figures/task1_val_mrr_grid.png` | MRR validasi 4 konfigurasi (skala sama) |
| `figures/task1_val_mrr_zoom.png` | Zoom C1/C2/C4 |
| `figures/task1_metrics_comparison.png` | Page/Full/5-cand/Snippet R@1 |
| `figures/task1_full_mrr_ci.png` | Full MRR dengan 95% bootstrap CI |
| `figures/task2_val_macro_f1_grid.png` | Macro-F1 validasi 4 konfigurasi |
| `figures/task2_metrics_comparison.png` | Macro-F1, ECE, AUC |
| `figures/task2_per_class_f1.png` | F1 per kelas (semua + zoom) |
| `figures/task2_confusion_full_grid.png` | Confusion matrix full test |
| `figures/task2_confusion_pitch_grid.png` | Confusion matrix pitch-holdout |
| `figures/task2_confusion_full_normalized_grid.png` | Confusion matrix full, row-normalized |
| `T1-C*/figures/training_curves.png` | Loss + MRR validasi per konfigurasi |
| `T2-C*/figures/training_curves.png` | Loss + Macro-F1 validasi per konfigurasi |
| `T2-C*/figures/confusion_full.png` | Confusion matrix full test per konfigurasi |
| `T2-C*/figures/confusion_pitch.png` | Confusion matrix pitch per konfigurasi |

## Regenerate

```powershell
python scripts\plot_v2_results.py --source "<path>\experiments_full"
```
