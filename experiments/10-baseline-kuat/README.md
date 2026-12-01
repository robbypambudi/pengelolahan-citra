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
[BELUM DIJALANKAN]

## Kesimpulan
[BELUM DIJALANKAN]
