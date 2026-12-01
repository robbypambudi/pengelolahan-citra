# Eksperimen 10: baseline kuat dan backbone kedua (split v1, 10 fold)

## Latar belakang
Eksperimen 08 mengonfirmasi bahwa CutMix menaikkan BACC argmax +3,18 poin dibanding A0. Tinjauan kritis atas hasil itu (2 Des 2026) menemukan dua celah:
1. **A0 mungkin kurang disetel.** A0 dilatih tetap 20 epoch tanpa pemilihan *checkpoint*, padahal loss validasinya minimum di sekitar epoch 5 lalu memburuk (eksperimen 08). Keunggulan CutMix bisa jadi hanya menunjukkan bahwa *baseline*-nya dibiarkan *overfit*.
2. **Temuan baru diuji pada satu *backbone*.** Belum diketahui apakah efek CutMix bertahan di arsitektur lain.

Eksperimen ini menguji kedua celah itu di bawah protokol yang sama dengan eksperimen 08. Uji eksternal ada di eksperimen 11.

## Varian
Semua pengaturan latih sama dengan eksperimen 08 (MobileNetV3-Large, *logit-adjusted loss* τ = 1, AdamW lr 3×10⁻⁴, 20 epoch, augmentasi sama), kecuali yang disebut.

| Kode | Perubahan terhadap A0 | Alasan |
|---|---|---|
| A0 | – | acuan; harus identik dengan eksperimen 08 (cek determinisme) |
| A0-ES | *early stopping*: bobot dipulihkan ke epoch dengan NLL *logit-adjusted* validasi dalam terendah | menutup celah 1 secara langsung |
| A0-LS | *label smoothing* 0,1 | regularisasi target tanpa augmentasi |
| A0-WD | *weight decay* 0,5 (bawaan 10⁻⁴) | regularisasi bobot. Nilai 0,05 ditolak saat uji jalan karena lr × wd terlalu kecil untuk berefek: penyusutan bobot total hanya sekitar 2% dan argmax identik dengan A0. Dengan 0,5, penyusutannya sekitar 17%. |
| R-cutmix | CutMix α = 1,0 | sama dengan eksperimen 08 (cek determinisme) |
| RN50-A0 | *backbone* ResNet-50 (ImageNet V2), polos | *backbone* kedua |
| RN50-cutmix | ResNet-50 + CutMix α = 1,0 | *backbone* kedua |

Kriteria *early stopping* memakai NLL *logit-adjusted*, yaitu objektif latih yang dievaluasi pada validasi dalam. Kriteria ini ditetapkan sebelum run. BACC validasi tidak dipakai sebagai kriteria karena berderau pada kelas kecil (validasi dalam hanya memuat sekitar 9 citra df).

## Hipotesis (dibekukan SEBELUM run penuh, 2 Des 2026)
- **H4 (utama; Holm atas 3):** BACC R-cutmix|argmax > X|argmax, untuk X ∈ {A0-ES, A0-LS, A0-WD}. Bila H4 didukung untuk ketiganya, keunggulan CutMix tidak dapat dijelaskan oleh A0 yang kurang disetel.
- **H5 (Holm atas 3):** BACC X|argmax > A0|argmax, untuk X ∈ {A0-ES, A0-LS, A0-WD}. Hipotesis ini mengukur apakah A0 memang kurang disetel.
- **H6 (satu uji):** BACC RN50-cutmix|argmax > RN50-A0|argmax.

**Aturan keputusan** (sama dengan eksperimen 06/08):
- Hipotesis **didukung** bila selisih rata-rata ≥ SESOI 2 poin BACC **dan** p_holm < 0,05.
- Uji yang dipakai adalah *corrected resampled t-test* atas 10 fold (seed ulangan 1 dan 2).
- **Perubahan dari eksperimen 08:** rasio uji/latih memakai versi konservatif n_uji / n_latih ≈ 0,278. Rasio lama n_uji / (n_latih + n_validasi) = 0,25 dilaporkan berdampingan. Pertimbangannya: model hanya dilatih pada n_latih; validasi dalam dipakai untuk memilih, bukan untuk belajar.
- Uji dua sisi. Hasil "tidak didukung" **bukan** bukti kesetaraan.

**Deskriptif (tanpa klaim, ditetapkan sebelum run):**
- Kalibrasi pada tiga jenis probabilitas:
  - ECE prior-seimbang (sama dengan eksperimen 05–08);
  - ECE setelah prior latih dikembalikan, q ∝ softmax(z)·π (lihat `citra/kalibrasi.py`);
  - ECE setelah *temperature scaling*, dengan T dipilih untuk meminimalkan NLL pada validasi dalam.
  - NLL juga dilaporkan untuk ketiganya.
- Sebaran epoch terpilih A0-ES.
- Determinisme: BACC per fold A0 dan R-cutmix dibandingkan dengan eksperimen 08 (harus selisih 0).
- Keputusan +bias_val tetap dihitung untuk semua varian, sebagai deskriptif.

## Daya uji (dari eksperimen 08, sebelum run)
- SD selisih per fold R-cutmix − A0 di eksperimen 08 = 1,43 poin.
- Dengan rasio 0,278 dan 10 fold, selisih tepat sebesar SESOI (2 poin) memberi t = 2,28 dan p = 0,049. Angka ini lolos uji tunggal, tetapi tidak lolos Holm atas 3 (ambang terkecil 0,0167).
- Efek sebesar eksperimen 08 (+3,18 poin) memberi t = 3,62 dan p = 0,0056, sehingga lolos Holm.
- Kesimpulan: H4 hanya bisa didukung bila keunggulan CutMix atas *baseline* kuat jauh di atas SESOI, kira-kira ≥ 2,6 poin pada SD yang sama.

## Keterbatasan yang diketahui sebelum run
- **Fold uji yang sama dengan eksperimen 08.** Partisi split v1 seed 1 dan 2 sudah dilihat di eksperimen 08. Eksperimen ini membandingkan varian **baru** pada fold yang sama, jadi bukan uji pada data yang belum pernah dilihat. Klaim generalisasi hanya dari eksperimen 11.
- **Hiperparameter *baseline* kuat tidak dituning.** Masing-masing hanya memakai satu nilai: ε = 0,1, wd = 0,5, dan satu kriteria ES.
- **Hiperparameter ResNet-50 tidak dituning ulang** (lr, epoch, dan augmentasi sama dengan MobileNetV3).

## Cara menjalankan
```bash
uv run python experiments/10-baseline-kuat/run.py --config config-cepat.yaml   # uji jalan
uv run python experiments/10-baseline-kuat/run.py                              # run penuh
uv run python experiments/10-baseline-kuat/run.py --analisis hasil/<waktu>     # analisis ulang
```

## Hasil
Run `hasil/20261202-015840`. Durasi 3,03 jam (RTX 3080 Ti, 70 run). Kode identik dengan commit `323779c`; berkas `perubahan_belum_commit.patch` hanya mendaftar berkas laporan yang belum dilacak.

**Determinisme.** BACC per fold A0 dan R-cutmix identik dengan eksperimen 08 di 20 baris (selisih maksimum 0,0). Artinya kedua varian di sini adalah run yang sama dengan eksperimen 08, sehingga perbandingan dengan varian baru sah.

### Ringkasan per varian (uji, rata-rata 10 fold)
| Varian | Keputusan | BACC val | BACC uji (SD) | F1 makro | AUROC makro | Sens. mel | ECE |
|---|---|---|---|---|---|---|---|
| A0 | argmax | 0,745 | 0,733 (0,019) | 0,694 | 0,959 | 0,523 | 0,110 |
| A0-ES | argmax | 0,719 | 0,702 (0,030) | 0,621 | 0,949 | 0,519 | 0,061 |
| A0-LS | argmax | 0,715 | 0,712 (0,018) | 0,528 | 0,920 | 0,457 | 0,232 |
| A0-WD | argmax | 0,747 | 0,738 (0,018) | 0,692 | 0,955 | 0,524 | 0,099 |
| R-cutmix | argmax | 0,761 | **0,765** (0,025) | 0,660 | 0,964 | 0,575 | 0,026 |
| RN50-A0 | argmax | 0,758 | 0,755 (0,018) | 0,723 | 0,960 | 0,558 | 0,102 |
| RN50-cutmix | argmax | 0,765 | **0,776** (0,027) | 0,719 | 0,925 | 0,586 | 0,157 |

Dengan keputusan +bias_val, BACC uji: A0 0,740; A0-ES 0,705; A0-LS 0,726; A0-WD 0,739; R-cutmix 0,744; RN50-A0 0,760; RN50-cutmix 0,765. Aturan pemilihan berbasis validasi (ditetapkan sebelum run) memilih R-cutmix di antara empat kandidat MobileNetV3 (BACC val 0,761).

### Uji hipotesis (rasio konservatif 0,278)
| Hipotesis | Perbandingan (argmax) | Δ BACC (poin) | Fold + | p | p_holm | Putusan |
|---|---|---|---|---|---|---|
| H4 | R-cutmix − A0-ES | +6,25 | 10/10 | 0,0058 | 0,0116 | **didukung** |
| H4 | R-cutmix − A0-LS | +5,25 | 10/10 | 0,0004 | 0,0012 | **didukung** |
| H4 | R-cutmix − A0-WD | +2,70 | 10/10 | 0,0631 | 0,0631 | tidak didukung |
| H5 | A0-ES − A0 | −3,07 | 0/10 | 0,0599 | 0,1198 | tidak didukung |
| H5 | A0-LS − A0 | −2,07 | 0/10 | 0,0189 | 0,0568 | tidak didukung |
| H5 | A0-WD − A0 | +0,48 | 5/10 | 0,655 | 0,655 | tidak didukung |
| H6 | RN50-cutmix − RN50-A0 | +2,05 | 7/10 | 0,126 | – | tidak didukung |

Dengan rasio lama 0,25, putusan tidak berubah (R-cutmix − A0-WD p = 0,055). Rincian per fold ada di `metrics.json` → `konfirmasi`.

### Kalibrasi (deskriptif, rata-rata 10 fold)
| Varian | T | ECE prior-seimbang | ECE prior-latih | ECE setelah TS | NLL prior-latih | NLL setelah TS |
|---|---|---|---|---|---|---|
| A0 | 2,49 | 0,110 | 0,112 | 0,022 | 0,758 | 0,473 |
| A0-ES | 1,47 | 0,061 | 0,068 | 0,027 | 0,565 | 0,514 |
| A0-LS | 0,91 | 0,232 | 0,046 | 0,036 | 0,550 | 0,546 |
| A0-WD | 2,14 | 0,099 | 0,108 | 0,026 | 0,703 | 0,481 |
| R-cutmix | 1,15 | 0,026 | 0,036 | 0,026 | 0,469 | 0,462 |
| RN50-A0 | 2,25 | 0,102 | 0,106 | 0,029 | 0,684 | 0,444 |
| RN50-cutmix | 1,10 | 0,157 | 0,038 | 0,032 | 0,467 | 0,462 |

Epoch terpilih A0-ES: 3–6 (median 5) dari 20.

## Kesimpulan
1. **Keunggulan CutMix tidak dijelaskan oleh *early stopping* atau *label smoothing*.** H4 didukung terhadap A0-ES (+6,25 poin) dan A0-LS (+5,25 poin).
2. **Terhadap A0-WD, H4 tidak didukung.** R-cutmix unggul di 10/10 fold (+2,70 poin), tetapi p = 0,063. Sesuai aturan, ini bukan bukti bahwa keduanya setara. Kesimpulan yang jujur: *weight decay* besar belum terbukti menyamai CutMix, dan CutMix juga belum terbukti lebih baik daripadanya.
3. **A0 tidak terbukti "kurang disetel" (H5 tidak didukung).** *Early stopping* dan *label smoothing* justru menurunkan BACC argmax di 10/10 fold. *Weight decay* 0,5 tidak mengubah BACC (+0,48 poin). Kritik "baseline terlalu lemah" tidak didukung data untuk ketiga perbaikan sederhana ini (masing-masing satu nilai hiperparameter, tidak dituning).
4. **Efek CutMix pada ResNet-50 tidak terkonfirmasi (H6).** Arahnya sama (+2,05 poin, 7/10 fold), tetapi lebih kecil dan berderau. Hiperparameter ResNet-50 tidak dituning ulang. Klaim harus dibatasi pada MobileNetV3-Large.
5. **Kalibrasi.**
   - *Temperature scaling* menurunkan ECE semua varian ke 0,022–0,036. Jadi keunggulan kalibrasi CutMix **hilang** bila TS pasca-latih diizinkan; A0+TS (0,022) bahkan sedikit lebih rendah daripada R-cutmix (0,026).
   - NLL setelah TS masih sedikit lebih rendah untuk R-cutmix (0,462 vs 0,473), tetapi selisih ini tidak diuji.
   - Klaim yang aman: CutMix menghasilkan probabilitas yang hampir terkalibrasi **tanpa** langkah pasca-latih (T ≈ 1,15), sedangkan A0 butuh T ≈ 2,5. Ini sejalan dengan Wang dkk. (2021).
   - A0-LS dan RN50-cutmix memiliki ECE prior-seimbang yang tinggi tetapi ECE prior-latih rendah. Pada kedua varian ini, ECE prior-seimbang terutama mencerminkan pergeseran prior, bukan miskalibrasi.
6. **Catatan deskriptif.** AUROC makro RN50-cutmix lebih rendah daripada RN50-A0 (0,925 vs 0,960), walaupun BACC-nya lebih tinggi. Sebabnya belum diperiksa.
