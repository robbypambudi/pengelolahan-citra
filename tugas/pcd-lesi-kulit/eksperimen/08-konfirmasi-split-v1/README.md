# Eksperimen 08: ulangan konfirmasi regularisasi pada split v1 (dedup) + loss validasi per epoch

Lanjutan eksperimen 06 (`../06-konfirmasi-regularisasi/`, run `hasil/20261115-150601`) dan eksperimen 07 (`../07-split-v1-dedup/`, split v1).

Kode:
- `run.py`: memakai ulang `buat_model` dan `latih` dari `../05-regularisasi/run.py`, alur dari `../03-derm-v2/run.py`, dan fungsi uji konfirmasi dari `../06-konfirmasi-regularisasi/run.py` (tanpa perubahan). Tambahan: H3 fokus, ringkasan loss validasi, dan perbandingan deskriptif v1 vs v0.
- Perubahan pada kode bersama (kompatibel ke belakang; eksperimen 03–06 tetap menghasilkan split dan pelatihan yang sama):
  - `../03-derm-v2/run.py`: kunci opsional `split.berkas` dan `split.kolom_grup` untuk membaca split yang dibekukan sebagai file. Tanpa kunci ini, perilaku lama (`buat_fold_grup` per `lesion_id`) dipakai.
  - `../05-regularisasi/run.py` `latih()`: setiap epoch kini juga mencatat `loss_val` dan `loss_val_la` di `riwayat`. Prediksi validasi itu sudah dihitung untuk `bacc_val`, jadi pelatihan tidak berubah.

## Latar belakang
Ada tiga hal yang belum tuntas dari eksperimen 05–07:
1. Di eksperimen 06, H1 dan H2 **tidak didukung** menurut aturan yang dibekukan. R-cutmix paling dekat (Δ +3,82 poin vs A0 argmax, p_holm 0,056).
2. Eksperimen 06 memakai split v0 yang masih membocorkan ±20 pasangan duplikat lintas `lesion_id` (eksperimen 07).
3. Usulan eksperimen 06 di deck eksperimen 05 meminta **loss validasi per epoch dicatat**. Itu belum dilakukan: `riwayat` eksperimen 05–06 hanya berisi loss latih dan BACC validasi.

Pemeriksaan sebelum run (25 Nov 2026): partisi split v1 seed 1 dan 2 **berbeda total** dari split v0 seed yang sama (*adjusted Rand index* v0 vs v1 = 0,0004 untuk seed 1 dan 0,0002 untuk seed 2). Penyebabnya, StratifiedGroupKFold mengacak ulang seluruh penempatan grup begitu daftar grup berubah. Akibatnya:
- Eksperimen 08 memberi **10 fold uji baru**, bukan pengulangan fold eksperimen 06. Ini ulangan konfirmasi kedua, setara kedudukannya dengan eksperimen 06 terhadap eksperimen 05.
- Efek dedup **tidak bisa** diukur berpasangan per fold. Perbandingan v1 vs v0 hanya deskriptif dan bercampur dengan variasi partisi.
- Seluruh citra tetap berasal dari HAM10000 yang sama. "Baru" berarti partisi baru, bukan data baru. Konfirmasi tetap bersifat **internal**.

## Hipotesis (dibekukan SEBELUM run penuh, 25 Nov 2026)
Sama persis dengan eksperimen 06, agar hasilnya bisa dibandingkan:
- **H1 (primer):** untuk X ∈ {R-mixup, R-sd, R-cutmix}, BACC uji X|argmax > A0|argmax.
- **H2 (sekunder):** untuk X yang sama, BACC uji X|argmax > A0|+bias_val.

Ditambah satu hipotesis yang lahir dari eksperimen 06 dan untuk pertama kalinya diuji pada data yang belum dilihat:
- **H3 (fokus):** BACC uji R-cutmix|argmax > A0|argmax. Ini satu uji tunggal sehingga tanpa koreksi Holm.

## Aturan keputusan
1. **Data uji:** `data/split/folds-v1-dedup.csv`, grup `grup_v1`, kolom `fold_r1` dan `fold_r2` (5 fold × 2 ulangan = 10 fold uji). Validasi dalam 10% grup, juga per `grup_v1`. Hasil eksperimen 05–06 **tidak digabung** ke uji.
2. **Varian dan hiperparameter** sama persis dengan eksperimen 05/06, tanpa tuning ulang (mixup α = 0,2; cutmix α = 1,0; *stochastic depth* p maks 0,2; 20 epoch; seed latih `42 + 1000·r + 10·f`).
3. **Uji statistik:** *corrected resampled t-test* (Nadeau & Bengio, 2003) atas selisih BACC per fold, n = 10, rasio uji/latih dari run. Dua sisi, sama dengan eksperimen 06.
4. **Koreksi Holm** per keluarga: H1 atas 3 perbandingan, H2 atas 3 perbandingan. H3 tidak dikoreksi.
5. Sebuah perbandingan **didukung** bila selisih rata-rata ≥ SESOI 2 poin BACC **dan** p (p_holm untuk H1/H2) < 0,05.
6. **H1 terkonfirmasi** bila minimal satu varian didukung. **H3** didukung atau tidak, terlepas dari H1.
7. **R-cutmix-sd** tetap eksploratif, dilaporkan tanpa klaim.
8. Semua varian, kedua keputusan, dan semua metrik dilaporkan, termasuk yang merugikan.

**Yang tidak boleh dilakukan setelah melihat hasil:** menggabungkan fold eksperimen 06 dan 08 untuk "menyelamatkan" p-value, mengganti SESOI, atau memilih ulang varian. Bila nanti dilakukan analisis gabungan, ia diberi label eksploratif.

## Daya uji (dari eksperimen 06, sebelum run)
SD selisih per fold di eksperimen 06 (10 fold, dihitung dari `selisih_per_fold` di `metrics.json` run 20261115-150601; rasio uji/latih 0,25):

| Perbandingan | Δ eks. 06 | SD selisih | t eks. 06 |
|---|---|---|---|
| H1 R-mixup − A0 (argmax) | +2,15 | 0,0158 | 2,30 |
| H1 R-sd − A0 (argmax) | +1,79 | 0,0176 | 1,72 |
| H1 R-cutmix − A0 (argmax) | +3,82 | 0,0225 | 2,86 |
| H2 R-mixup − A0 +bias_val | +1,24 | 0,0207 | 1,01 |
| H2 R-sd − A0 +bias_val | +0,89 | 0,0170 | 0,88 |
| H2 R-cutmix − A0 +bias_val | +2,91 | 0,0205 | 2,40 |

- Faktor Nadeau–Bengio √(1/10 + 0,25) = 0,59. Bila efek dan SD eksperimen 06 terulang persis, R-cutmix memberi t ≈ 2,9.
- Ambang t (df 9): 2,26 untuk H3 (α 0,05) dan ±2,93 untuk uji Holm terketat H1 (α 0,05/3). Perkiraan kasar daya: ±65% untuk H3 dan ±50% untuk R-cutmix di H1. Ini perkiraan optimistis karena efek eksperimen 06 kemungkinan sedikit melebih-lebihkan efek sebenarnya (*winner's curse*).
- R-mixup/R-sd di H1 dan seluruh H2 kemungkinan besar kembali "tidak didukung" walaupun efeknya nyata. Hasil "tidak didukung" **bukan** bukti tidak ada efek.

## Pencatatan loss validasi (deskriptif, tanpa uji)
Setiap epoch, pada validasi dalam (tanpa augmentasi, tanpa mixup/cutmix):
- `loss_val`: NLL dari softmax polos, yaitu probabilitas yang dipakai keputusan argmax;
- `loss_val_la`: NLL *logit-adjusted* (logit + τ·log prior), yaitu objektif yang dioptimasi saat latih.

Loss latih (`loss`) untuk mixup/cutmix adalah loss campuran, jadi **tidak sebanding** dengan loss validasi. Yang dilaporkan per varian: epoch dengan `loss_val` minimum (median 10 run), selisih `loss_val` epoch akhir − minimum (indikator *overfitting* kalibrasi), dan kurva rata-rata (`contoh/kurva_validasi.png`, `riwayat_per_epoch.csv`). Hasil ini **tidak** dipakai untuk memilih epoch atau model di eksperimen ini.

## Varian
| Kode | Regime | Peran |
|---|---|---|
| A0 | – | acuan |
| R-mixup | mixup α = 0,2 | H1, H2 |
| R-sd | *stochastic depth* p maks 0,2 | H1, H2 |
| R-cutmix | cutmix α = 1,0 | H1, H2, H3 |
| R-cutmix-sd | cutmix α = 1,0 + *stochastic depth* 0,2 | eksploratif |

## Keterbatasan yang diketahui sebelum run
- Label duplikat split v1 dibuat agen AI dan belum dicek pengguna (eksperimen 07). Recall detektor duplikat terbatas (45,7% pasangan lesi-sama masuk kandidat).
- Konfirmasi internal pada HAM10000; uji eksternal ISIC 2018 Test belum dilakukan.
- Perbandingan v1 vs v0 tidak berpasangan (partisi berbeda), jadi tidak bisa memisahkan efek dedup dari variasi partisi.

## Cara menjalankan
```bash
uv run python tugas/pcd-lesi-kulit/eksperimen/08-konfirmasi-split-v1/run.py --config config-cepat.yaml   # uji jalan
uv run python tugas/pcd-lesi-kulit/eksperimen/08-konfirmasi-split-v1/run.py                               # penuh, ±2 jam
```

## Hasil
[BELUM DIJALANKAN]

## Kesimpulan
[BELUM DIJALANKAN]
