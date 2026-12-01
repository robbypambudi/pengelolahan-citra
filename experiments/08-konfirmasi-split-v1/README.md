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
uv run python experiments/08-konfirmasi-split-v1/run.py --config config-cepat.yaml   # uji jalan
uv run python experiments/08-konfirmasi-split-v1/run.py                               # penuh, ±2 jam
```

## Hasil
Run `hasil/20261125-035501`:
- 5 varian × 10 fold, durasi 1,72 jam;
- commit 183f559 (protokol dibekukan), *working tree* bersih saat run ditutup;
- uji jalan `hasil/20261125-035330` hanya memastikan alur berjalan, dan angkanya **tidak** untuk laporan.

**BACC uji (rata-rata ± SD, 10 fold):**

| Varian | argmax | +bias_val | AUROC makro (argmax) | ECE (argmax) | Sens. mel (argmax / +bias_val) | Sens. mel @ spes. 80% (argmax) |
|---|---|---|---|---|---|---|
| A0 | 0,7331 ± 0,0193 | 0,7403 ± 0,0249 | 0,9592 | 0,1098 | 52,3% / 60,8% | 83,4% |
| R-mixup | 0,7543 ± 0,0239 | 0,7476 ± 0,0228 | 0,9406 | 0,0721 | 54,7% / 64,7% | 81,1% |
| R-sd | 0,7548 ± 0,0204 | 0,7386 ± 0,0295 | **0,9643** | 0,0781 | 55,2% / **69,7%** | 83,6% |
| **R-cutmix** | **0,7649 ± 0,0254** | 0,7439 ± 0,0244 | 0,9639 | **0,0265** | 57,5% / 68,5% | **84,8%** |
| R-cutmix-sd | 0,7624 ± 0,0181 | 0,7432 ± 0,0301 | 0,9599 | 0,0315 | 54,7% / 67,5% | 82,0% |

F1 makro (argmax) dari tertinggi ke terendah:

| Varian | F1 makro |
|---|---|
| A0 | **0,6938** |
| R-sd | 0,6845 |
| R-cutmix | 0,6603 |
| R-mixup | 0,6516 |
| R-cutmix-sd | 0,6299 |

**Uji konfirmasi** (*corrected resampled t-test*, rasio uji/latih 0,25; SESOI 2 poin):

| Perbandingan | Δ BACC (poin) | Δ ulangan 1 / 2 | Fold + | p | p_holm | Putusan |
|---|---|---|---|---|---|---|
| H1 R-mixup − A0 (argmax) | +2,11 | +2,08 / +2,14 | 9/10 | 0,124 | 0,184 | tidak didukung |
| H1 R-sd − A0 (argmax) | +2,17 | +1,84 / +2,50 | 9/10 | 0,092 | 0,184 | tidak didukung |
| **H1 R-cutmix − A0 (argmax)** | **+3,18** | +3,27 / +3,08 | 9/10 | 0,0045 | **0,0135** | **DIDUKUNG** |
| H2 R-mixup argmax − A0 +bias_val | +1,39 | +1,42 / +1,36 | 6/10 | 0,303 | 0,383 | tidak didukung |
| H2 R-sd argmax − A0 +bias_val | +1,45 | +1,18 / +1,72 | 7/10 | 0,192 | 0,383 | tidak didukung |
| **H2 R-cutmix argmax − A0 +bias_val** | **+2,46** | +2,61 / +2,30 | 10/10 | 0,0050 | **0,0151** | **DIDUKUNG** |
| **H3 R-cutmix − A0 (argmax)** | **+3,18** | +3,27 / +3,08 | 9/10 | **0,0045** | – | **DIDUKUNG** |
| eksploratif R-cutmix-sd − A0 (argmax) | +2,92 | +2,23 / +3,62 | 10/10 | 0,0075 | – | tanpa klaim |
| eksploratif R-cutmix-sd argmax − A0 +bias_val | +2,20 | +1,57 / +2,84 | 9/10 | 0,041 | – | tanpa klaim |

**Loss validasi per epoch** (validasi dalam, NLL softmax; lihat `contoh/kurva_validasi.png` dan `riwayat_per_epoch.csv`):

| Varian | Epoch loss_val minimum (median 10 run) | Epoch BACC val maks (median) | loss_val epoch 20 (kurva rata-rata) | Akhir − minimum per run (rata-rata) |
|---|---|---|---|---|
| A0 | 5 | 13 | 0,7250 | **0,1516** |
| R-mixup | 9 | 11 | 0,6730 | 0,0347 |
| R-sd | 13 | 14 | 0,5458 | 0,0242 |
| R-cutmix | 19 | 11 | **0,5189** | 0,0053 |
| R-cutmix-sd | 17 | 16 | 0,5706 | 0,0050 |

Pola yang sama muncul pada NLL *logit-adjusted* (`loss_val_la`). Untuk A0, nilainya turun ke minimum 0,5516 pada kurva rata-rata lalu naik menjadi 0,7342 di epoch 20. Untuk R-cutmix, minimumnya 0,4499 dan nilai akhirnya 0,4505.

**v1 vs v0** (deskriptif, partisi berbeda, rata-rata BACC eksperimen 08 dikurangi eksperimen 06):
- Argmax: semua varian bergeser −0,86 sampai +0,16 poin.
- +bias_val: pergeseran −1,76 sampai +0,56 poin. Selisih terbesar ada pada R-cutmix +bias_val (−1,76 poin).

Ringkasan bawaan alur eksperimen 03 kali ini memilih R-cutmix-sd sebagai varian dengan BACC validasi tertinggi (0,7694), sedangkan R-cutmix mendapat 0,7606. Ini berbeda dengan eksperimen 05/06 yang memilih R-cutmix. Aturan pemilihan ini tidak termasuk keputusan konfirmasi di atas.

## Kesimpulan
**Menurut aturan yang dibekukan, H1 terkonfirmasi melalui R-cutmix, dan H2 serta H3 juga didukung untuk R-cutmix.**
- **R-cutmix (argmax) vs A0 (argmax):** BACC naik +3,18 poin, positif di 9/10 fold, dengan p_holm 0,0135. Hasilnya konsisten di kedua ulangan (+3,27 / +3,08).
- **R-cutmix (argmax) vs A0 +bias_val:** BACC naik +2,46 poin, positif di **10/10 fold**, dengan p_holm 0,0151. Artinya, CutMix tanpa penyetelan bias mengalahkan *pipeline* A0 terbaik dari eksperimen 02–05.
- **R-mixup dan R-sd:** Δ sekitar +2 poin di H1, tepat di SESOI, tetapi tidak bermakna. Di H2, Δ hanya +1,4 poin. Keduanya tidak didukung. Sesuai analisis daya uji, ini **bukan** bukti bahwa efeknya tidak ada.

**Gambaran dari tiga partisi independen:**

| Eksperimen | Split | Δ R-cutmix − A0 (argmax) | Fold + |
|---|---|---|---|
| 05 | v0 seed 0 | +2,61 poin | 5/5 |
| 06 | v0 seed 1–2 | +3,82 poin | 9/10 |
| 08 | v1 seed 1–2 | +3,18 poin | 9/10 |

Arah dan besarnya efek stabil. Eksperimen 06 gagal tipis (p_holm 0,056) karena variansnya lebih besar, bukan karena efeknya lebih kecil. Namun klaim formal hanya bersandar pada eksperimen 08, sesuai aturan; fold eksperimen 06 dan 08 **tidak** digabung.

**Loss validasi menjelaskan mekanismenya** (deskriptif):
- **A0 overfit secara kalibrasi.** Loss validasinya minimum di sekitar epoch 5, lalu naik rata-rata 0,15 sampai epoch 20. Pada saat yang sama, BACC validasinya masih membaik sampai sekitar epoch 13 dan loss latihnya hampir nol (0,02). Model makin yakin pada prediksi yang salah.
- **R-cutmix dan R-cutmix-sd tidak menunjukkan gejala ini.** Loss validasinya terus turun hingga epoch 17–19, dan selisih nilai akhir terhadap minimum per run hanya sekitar 0,005.
- Pola ini sejalan dengan ECE: A0 0,1098, R-cutmix 0,0265.
- Pola ini juga menjelaskan mengapa +bias_val membantu A0 tetapi merugikan CutMix. Bias yang disetel di validasi mengoreksi probabilitas A0 yang miskalibrasi. Pada model yang sudah terkalibrasi, penyetelan itu malah menambah derau. Ini tafsiran, belum diuji.
- **Implikasi praktis:** perbaikan A0 lewat *early stopping* berbasis loss validasi masih mungkin, karena epoch-nya jauh lebih awal. Ini belum diuji dan, bila diuji, harus diberi label eksploratif atau menjadi hipotesis baru.

**Peringatan: BACC bukan satu-satunya sudut pandang.**
- F1 makro tertinggi tetap milik A0 argmax (0,6938 vs R-cutmix 0,6603). CutMix menaikkan recall kelas minor dengan mengorbankan presisi, sama seperti di eksperimen 05/06.
- Sensitivitas melanoma tertinggi diraih dengan keputusan +bias_val: R-sd 69,7% dan R-cutmix 68,5%. R-cutmix argmax hanya 57,5%. Bila tujuan klinisnya tidak melewatkan melanoma, ambang atau bias tetap diperlukan.
- Pada spesifisitas 80%, R-cutmix argmax memiliki sensitivitas melanoma tertinggi (84,8%; A0 83,4%). Jadi peringkat skornya baik; yang kurang hanya ambang argmax-nya.
- R-mixup kembali menurunkan AUROC makro (0,9406 vs 0,9592).

**Dedup (v1 vs v0):** rata-rata BACC argmax bergeser kurang dari 1 poin untuk semua varian. Tidak ada tanda bahwa kebocoran duplikat di split v0 menggelembungkan hasil eksperimen 01–06 secara berarti. Karena partisinya berbeda, ini perbandingan deskriptif, bukan pengukuran efek dedup yang terisolasi.

**Keterbatasan:**
- Ini masih konfirmasi **internal** pada HAM10000. Ketiga partisi memakai citra yang sama, sehingga tidak sepenuhnya independen.
- Label duplikat split v1 dibuat agen AI dan belum dicek pengguna.
- Hiperparameter CutMix (α = 1,0) tidak dituning.
- Uji dua sisi; SESOI 2 poin ditetapkan dari proposal.

**Usulan langkah berikutnya:**
1. Bekukan **A0 + CutMix (argmax)** sebagai konfigurasi final untuk BACC. A0 +bias_val atau R-cutmix +bias_val dipertahankan sebagai pembanding berorientasi sensitivitas melanoma.
2. Uji eksternal pada ISIC 2018 Test (1.512 citra) dengan bootstrap CI. Unduh datanya dan cek irisannya dengan HAM10000 dulu (Plan 1c).
3. Opsional dan eksploratif: A0 dengan *early stopping* berdasarkan loss validasi, untuk melihat apakah sebagian keuntungan CutMix "hanya" berasal dari kalibrasi.

## Analisis tambahan (setelah hasil utama dilihat; EKSPLORATIF)
Dijalankan 25 Nov 2026 dari prediksi tersimpan, tanpa melatih ulang:
- `../05-regularisasi/metrik_tambahan.py hasil/20261125-035501` → `metrik_tambahan.json` (presisi, MCC, Brier, log loss; selisih maks vs `metrics.json` 6,4×10⁻⁴ akibat pembulatan bias).
- `analisis_sekunder.py hasil/20261125-035501` → `analisis_sekunder.json` dan `contoh/matriks_konfusi.png`.

Uji t terkoreksi untuk CutMix|argmax, tanpa koreksi ganda:

| Metrik | vs A0 argmax | vs A0 +bias_val |
|---|---|---|
| F1 makro | −3,35 poin; 0/10 fold; p 0,002 | +2,52 poin; 7/10 fold; p 0,235 |
| MCC | −1,19 poin; p 0,211 | +3,91 poin; 10/10 fold; p 0,018 |
| Presisi makro | −6,01 poin; p < 0,001 | +0,71 poin; p 0,773 |

Artinya:
- Terhadap A0 argmax, kenaikan BACC CutMix dibayar dengan F1 dan presisi makro yang lebih rendah.
- Terhadap A0 +bias_val, CutMix tidak kalah di metrik mana pun yang diuji.
