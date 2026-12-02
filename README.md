# Klasifikasi Lesi Kulit Dermoskopi (HAM10000)

Repositori riset dan eksperimen mata kuliah Pengolahan Citra Digital — Magister Informatika ITS.
Fokus riset: klasifikasi lesi kulit pada dataset HAM10000 dengan pendekatan fitur citra klasik
dan CNN ringan (Derm-MobileNetV3), dengan evaluasi yang ketat terhadap kebocoran data
(*split* per `lesion_id` dan deduplikasi citra).

## Referensi utama

- Shetty, B., dkk. (2022). Skin lesion classification of dermoscopic images using machine learning
  and convolutional neural network. *Scientific Reports, 12*, 18134.
  https://doi.org/10.1038/s41598-022-22644-9
- Lilhore, U. K., dkk. (2024). A precise model for skin cancer diagnosis using hybrid U-Net and
  improved MobileNet-V3 with hyperparameters optimization. *Scientific Reports, 14*, 4299.
  https://doi.org/10.1038/s41598-024-54212-8

Ringkasan dan analisis kritis keduanya ada di `references/RINGKASAN-REFERENSI-UTAMA.md`.

## Persiapan

Membutuhkan Python 3.12 dan [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # dependensi inti (OpenCV, scikit-image, scikit-learn, ...)
uv sync --extra dl      # opsional: PyTorch + torchvision untuk eksperimen CNN
uv run pytest           # jalankan tes paket citra/
```

Dataset HAM10000 tidak disertakan. Unduh dari
[Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) dan letakkan di `data/mentah/`.
Uji eksternal (eksperimen 11) memakai ISIC 2018 Task 3 Test dari
[ISIC Challenge](https://challenge.isic-archive.com/data/#2018), diekstrak ke
`data/mentah/isic2018/` (checksum di `SHA256SUMS-test.txt`).

## Struktur

```
citra/                      paket bersama: I/O, metrik, fitur, segmentasi, split, deduplikasi, model Derm
tests/                      tes unit untuk paket citra/
experiments/<nn>-<nama>/    eksperimen bernomor: README (protokol & kesimpulan), config, skrip
notebooks/                  notebook rangkuman eksperimen 00–11 (langkah + hasil)
data/
  mentah/                   dataset asli (tidak di-commit)
  olahan/                   hasil praproses (tidak di-commit)
  split/                    berkas fold tetap (v0 per lesi, v1 dedup)
reports/
  fp-v1/                    laporan final project v1 (naskah, gambar, skrip pembangun .docx)
  figures/                  skrip dan gambar ilustrasi metode
  slides/                   deck hasil eksperimen
docs/
  research/                 validasi ide, rencana kerja, proposal, studi literatur
  assignment/               ketentuan tugas dari dosen
references/                 paper utama dan ringkasannya
reproductions/shetty-2022/  reproduksi mandiri Shetty dkk. (2022)
templates/                  templat eksperimen dan makalah
```

## Eksperimen

Ringkasan seluruh alur (langkah, perintah, dan hasil eksperimen 00–11 dalam satu tempat):
[`notebooks/eksperimen-00-11.ipynb`](notebooks/eksperimen-00-11.ipynb).

Setiap eksperimen berada di `experiments/<nn>-<nama>/` dan berisi `README.md`
(protokol dan kesimpulan), `config.yaml`, serta `run.py`.

```bash
uv run python experiments/03-derm-v2/run.py --config config-cepat.yaml
```

Setiap run menulis ke `hasil/<waktu>/` di folder eksperimennya: salinan `config.yaml`,
`metrics.json`, dan contoh keluaran.

| No. | Eksperimen | Pokok bahasan |
|---|---|---|
| 00 | `replikasi-shetty-L0` | Replikasi baseline Shetty dkk. |
| 01 | `derm-mobilenetv3` | Ablasi Derm-MobileNetV3, CV per lesi |
| 02 | `imbalance-a0` | Strategi ketidakseimbangan kelas |
| 03 | `derm-v2` | Derm-MobileNetV3 v2 (letak M3, lebar cincin), uji jalan pintas |
| 04 | `attention` | MobileNetV3-Large + CBAM / Coordinate Attention |
| 05 | `regularisasi` | Regularisasi cara latih pada A0 |
| 06 | `konfirmasi-regularisasi` | Uji konfirmasi regularisasi |
| 07 | `split-v1-dedup` | Split v1 dengan deduplikasi lintas `lesion_id` |
| 08 | `konfirmasi-split-v1` | Ulangan konfirmasi regularisasi pada split v1 |
| 09 | `analisis-ulang` | Analisis ulang tanpa latih: rasio uji-t, kalibrasi prior, TOST |
| 10 | `baseline-kuat` | CutMix vs *baseline* kuat (ES, LS, WD) dan ResNet-50 |
| 11 | `uji-eksternal-isic2018` | Uji eksternal sekali pada ISIC 2018 Task 3 Test |

## Prinsip reproduktibilitas

- Semua parameter berada di `config.yaml`; *seed* ditetapkan lewat `citra.seed_semua`.
- Versi split dicatat dan disimpan sebagai berkas di `data/split/`.
- Protokol eksperimen konfirmasi dibekukan (di-commit) sebelum dijalankan.
- Angka yang dilaporkan hanya berasal dari `metrics.json` hasil run, pada data uji yang terpisah.
- Data mentah tidak pernah ditimpa.

## Penulis

Robby Ulung Pambudi — Magister Informatika, Institut Teknologi Sepuluh Nopember.
