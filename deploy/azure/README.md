# Deploy Azure Container Apps — MSMD Demo

Panduan ini menjalankan demo MSMD sebagai **satu Container App** di Azure
Container Apps Consumption plan:

- FastAPI melayani UI statis dan API dari origin yang sama.
- Ingress publik HTTPS memakai FQDN dan sertifikat terkelola ACA.
- `minReplicas=0` agar biaya compute nol saat idle; `maxReplicas=1` untuk demo.
- Tidak ada database, VNet, private endpoint, atau workload profile Dedicated.
- Logging environment diarahkan ke `none` (tanpa workspace Log Analytics) untuk
  menekan biaya.

## 1. Prasyarat

- Azure CLI (`az`) dan Docker Desktop aktif.
- Sudah login: `az login`.
- Model final sudah ada di `training_outputs/checkpoints_full/*/best.pt` dan
  `deploy/assets/model_registry.json` menunjuk ke run yang ingin didemokan.
  Registry saat ini masih menunjuk ke run `-full`; sinkronkan dulu ke `-full-v3`
  bila memang ingin memakai model hasil training terbaru.
- Aset demo (`deploy/assets/demo`, `deploy/assets/pages`) sesuai dengan model.

## 2. Build dan push image

Rekomendasi hemat biaya: simpan image di registry publik (misalnya GHCR).
Dengan begitu tidak ada biaya Azure Container Registry. Dari root repo
(PowerShell):

```powershell
$commit = git rev-parse --short HEAD
$commitDate = git log -1 --format=%cs

docker build --platform linux/amd64 `
  --build-arg GIT_COMMIT=$commit `
  --build-arg GIT_COMMIT_DATE=$commitDate `
  -t ghcr.io/<owner>/msmd-demo:latest .

docker push ghcr.io/<owner>/msmd-demo:latest
```

Pastikan package GHCR tersebut **public** agar ACA bisa pull tanpa credential.
`docker login ghcr.io` diperlukan sebelum push.

Alternatif jika ingin memakai Azure Container Registry Basic (ada biaya harian
terpisah):

```powershell
az acr create -n <acr-name> -g rg-msmd-demo -l southeastasia --sku Basic
az acr build -r <acr-name> --platform linux/amd64 -t msmd-demo:latest -f Dockerfile .
```

Dengan opsi ACR, tambahkan parameter `registryServer=<acr-name>.azurecr.io`,
`registryUsername=<acr-name>`, dan `registryPassword=<password>` saat deploy.

## 3. Deploy resource group dan Container App

```powershell
$rg = "rg-msmd-demo"
$location = "southeastasia"

az group create -n $rg -l $location

az deployment group create `
  --resource-group $rg `
  --template-file deploy/azure/main.bicep `
  --parameters `
    image=ghcr.io/<owner>/msmd-demo:latest `
    appName=msmd-demo `
    environmentName=msmd-env `
    cpu=1.0 `
    memory=2.0Gi `
    minReplicas=0 `
    maxReplicas=1 `
    ompNumThreads=1 `
    buildCommit=$commit `
    buildDate=$commitDate `
  --query properties.outputs.url.value -o tsv
```

Ganti `location` sesuai region terdekat/termurah yang tersedia untuk akun Anda.
Untuk image private, tambahkan parameter registry pada perintah yang sama.

Biarkan `minReplicas=0` untuk penggunaan hemat. Saat presentasi langsung, Anda
bisa menaikkan sementara:

```powershell
az containerapp update -n msmd-demo -g $rg --min-replicas 1 --max-replicas 1
# setelah presentasi
az containerapp update -n msmd-demo -g $rg --min-replicas 0 --max-replicas 1
```

## 4. Verifikasi HTTPS dan endpoint

```powershell
$url = az containerapp show -n msmd-demo -g $rg `
  --query properties.configuration.ingress.fqdn -o tsv
$base = "https://$url"

Invoke-RestMethod "$base/api/health" | ConvertTo-Json -Depth 6
Invoke-RestMethod "$base/api/demo/catalog" | ConvertTo-Json -Depth 4
Invoke-RestMethod "$base/api/metrics" | ConvertTo-Json -Depth 4

# HTTP harus redirect ke HTTPS
curl.exe -I "http://$url/api/health"
```

Checklist manual di browser:

1. Buka `https://<fqdn>/` — UI tampil, tidak ada error CORS/mixed content.
2. Jalankan Task 1, Task 2, dan halaman Perbandingan.
3. Pastikan gambar partitur, spektrogram, dan audio termuat dari path `/api/...`.
4. Buka `/#about` — URL yang ditampilkan adalah origin HTTPS saat ini, bukan
   `localhost`.
5. Cek log container: `az containerapp logs show -n msmd-demo -g $rg --follow`.
6. Ukur cold start pertama setelah idle dan latency permintaan.

Jika `1.0 vCPU / 2.0Gi` terasa berlebihan setelah diukur, kandidat hemat adalah
`cpu=0.5`, `memory=1.0Gi`. Uji ulang endpoint berat (`/api/compare` dan
`/api/task2/batch`) dan pastikan tidak OOM sebelum menurunkan sizing.

## 5. Konfigurasi environment variable

| Variable | Nilai | Keterangan |
|---|---|---|
| `OMP_NUM_THREADS` | `1` | Batasi thread CPU agar tidak oversubscription; naikkan ke `2` bila memakai 2 vCPU |
| `MSMD_BUILD_COMMIT` | short git SHA | Dibaca `/api/health` dan footer |
| `MSMD_BUILD_DATE` | `YYYY-MM-DD` | Tanggal commit |
| `PYTHONDONTWRITEBYTECODE` | `1` | Sudah di-set Dockerfile |
| `PYTHONUNBUFFERED` | `1` | Sudah di-set Dockerfile |

Tidak ada secret yang dibutuhkan untuk demo saat ini. Jangan menaruh token di
image atau file `.env`.

## 6. Kontrol biaya

- Consumption plan punya free grant bulanan per subscription: 180.000
  vCPU-second, 360.000 GiB-second, dan 2 juta request HTTP.
- Dengan `1 vCPU / 2 GiB`, free grant setara sekitar 50 jam aktif per bulan;
  dengan `0.5 vCPU / 1 GiB` sekitar 100 jam aktif.
- `minReplicas=0` membuat compute berhenti saat idle. Request pertama setelah
  idle akan mengalami cold start.
- Jangan mengaktifkan VNet/private endpoint atau workload profile Dedicated
  untuk demo hemat biaya.
- Registry publik (GHCR/Docker Hub) menghindari biaya ACR. Jika memakai ACR
  Basic, hapus registry saat sudah tidak dipakai.
- Pasang budget alert di Azure Cost Management.
- Setelah demo selesai, hapus seluruh resource:

```powershell
az group delete -n rg-msmd-demo --yes --no-wait
```

## 7. Update image

Setelah build dan push image baru dengan tag yang sama atau tag baru:

```powershell
az containerapp update -n msmd-demo -g $rg `
  --image ghcr.io/<owner>/msmd-demo:latest `
  --revision-suffix "v$(Get-Date -Format 'yyyyMMddHHmm')"
```

`/api/health` akan menampilkan `build.commit` sesuai build arg image terbaru.
