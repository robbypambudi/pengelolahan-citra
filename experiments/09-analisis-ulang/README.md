# Eksperimen 09: analisis ulang tanpa melatih ulang (eksploratif)

## Tujuan
Menjawab empat kritik dari tinjauan internal (2 Des 2026) memakai keluaran eksperimen 01–08 yang sudah tersimpan. Tidak ada model yang dilatih.

**Status:** seluruh analisis di sini **eksploratif atau analisis sensitivitas**. Analisis ini ditambahkan setelah hasil eksperimen 01–08 dilihat, sehingga tidak dipakai untuk klaim konfirmasi baru.

| Bagian | Kritik | Pertanyaan |
|---|---|---|
| 1. Rasio | Uji-t terkoreksi memakai rasio uji/latih 0,25, padahal model dilatih pada n_latih saja | Apakah putusan eksperimen 06/08 berubah dengan rasio 0,278? |
| 2. Kalibrasi | Model *logit-adjusted* menghasilkan probabilitas prior-seimbang, sehingga ECE terhadap data uji yang timpang bisa mencampur pergeseran prior dengan miskalibrasi | Apakah keunggulan kalibrasi CutMix bertahan setelah prior latih dikembalikan? |
| 3. TOST | "Tidak mengungguli" tidak sama dengan "setara" | Varian modul mana yang terbukti setara dengan A0 (±2 poin)? |
| 4. Urutan bukti | Eksperimen 08 dijalankan setelah eksperimen 06 gagal tipis | Bagaimana urutan bukti CutMix secara jujur? |

## Metode
- **Rasio.**
  - Rasio lama: n_uji / (n_latih + n_validasi) = 0,250.
  - Rasio konservatif: n_uji / n_latih = 0,278. Angka ini dirata-rata dari `per_run` setiap eksperimen.
  - Selisih per fold diambil apa adanya dari `metrics.json`. Holm dihitung ulang per keluarga.
- **Kalibrasi eksperimen 08.**
  - Prior latih per (ulangan, fold) direkonstruksi persis dengan `sub_validasi` dan seed yang sama. Ukurannya dicek terhadap `n_latih` di `metrics.json`.
  - Probabilitas prior-latih: q ∝ p · π (`citra/kalibrasi.py`).
  - ECE 15 bin, sama dengan eksperimen 01.
- **TOST.**
  - Dua uji satu sisi dengan batas ±SESOI (2 poin), memakai *standard error* uji-t terkoreksi (rasio konservatif). CI 90% ekuivalen dengan TOST pada α = 0,05.
  - Keputusan yang dipakai sama dengan Tabel 2 naskah FP v1: eksperimen 01 argmax, eksperimen 03/04 +bias_val.
  - Putusan per varian:
    - **setara:** p_TOST < 0,05;
    - **lebih buruk/baik bermakna:** p dua sisi < 0,05, tanpa koreksi ganda;
    - **tak tentu:** selain dua kategori di atas.
- **Urutan bukti.** Tabel deskriptif; tidak ada p gabungan, karena ketiga partisi memakai citra yang sama.

## Hasil
Run `hasil/20261202-015954` (beberapa detik, CPU).

### 1. Rasio uji/latih tidak mengubah putusan
| Eksp. | Perbandingan | p_holm (0,250) | p_holm (0,278) | Putusan |
|---|---|---|---|---|
| 06 | H1 R-cutmix − A0 (argmax) | 0,0559 | 0,0668 | tidak didukung → tidak didukung |
| 06 | H2 R-cutmix − A0 +bias_val | 0,1199 | 0,1388 | tidak didukung → tidak didukung |
| 08 | H1 R-cutmix − A0 (argmax) | 0,0135 | 0,0168 | **didukung → didukung** |
| 08 | H2 R-cutmix − A0 +bias_val | 0,0151 | 0,0187 | **didukung → didukung** |

Keempat perbandingan R-mixup dan R-sd di kedua eksperimen tetap tidak didukung. Rincian lengkap ada di `metrics.json` → `rasio`.

**Tafsiran.** Rasio lama bisa dipertahankan, karena validasi dalam memang bagian dari porsi latih. Rasio konservatif menaikkan p sebesar 5–24%, tetapi tidak ada putusan yang berubah. Mulai eksperimen 10, rasio konservatif dipakai sebagai dasar keputusan.

### 2. Keunggulan kalibrasi CutMix bertahan setelah prior dikembalikan
Rekonstruksi prior cocok dengan `n_latih` di semua 50 run. ECE yang dihitung ulang sama dengan yang dilaporkan (selisih maksimum 7×10⁻⁸).

| Varian | ECE prior-seimbang (dilaporkan) | ECE prior-latih | NLL prior-seimbang | NLL prior-latih |
|---|---|---|---|---|
| A0 | 0,1098 | 0,1119 | 0,7497 | 0,7581 |
| R-mixup | 0,0721 | 0,0434 | 0,6767 | 0,4946 |
| R-sd | 0,0781 | 0,0850 | 0,5809 | 0,5535 |
| R-cutmix | 0,0265 | 0,0355 | 0,5416 | 0,4686 |
| R-cutmix-sd | 0,0315 | 0,0299 | 0,5895 | 0,4628 |

**Tafsiran.**
- Miskalibrasi A0 **bukan** artefak dari pemakaian probabilitas prior-seimbang. ECE-nya tetap sekitar 0,11 pada kedua jenis probabilitas, dan NLL-nya justru naik.
- Dengan prior latih, keempat varian regularisasi memiliki NLL jauh lebih rendah daripada A0 (0,46–0,55 vs 0,76).
- Klaim mekanisme di naskah (A0 terlalu percaya diri, CutMix tidak) bertahan.
- *Temperature scaling* belum bisa diuji di sini karena prediksi validasi dalam tidak disimpan di eksperimen 08. Uji itu dilakukan di eksperimen 10.

### 3. Hanya 3 dari 16 varian modul yang terbukti setara dengan A0
| Putusan | Jumlah varian |
|---|---|
| setara (TOST, ±2 poin) | 3: A3-b6-r16 (eksp. 03), CBAM-akhir, CBAM-blok (eksp. 04) |
| lebih buruk bermakna (tanpa koreksi ganda) | 1: A4 (eksp. 01; Δ −1,84, CI 90% [−2,82; −0,85]) |
| tak tentu | 12 |
| lebih baik bermakna | 0 |

Rincian per varian (Δ, CI 90%, p_TOST) ada di `metrics.json` → `tost_arsitektur`.

**Tafsiran.**
- Klaim "tidak ada modul yang mengungguli A0" tetap benar: tidak ada satu pun Δ positif yang bermakna, dan Δ terbaik −0,15 poin.
- Klaim itu **tidak boleh** dibaca sebagai "modul tidak berguna" atau "setara". Dengan 5 fold dan 1 seed, sebagian besar CI 90% masih memuat efek ±2 poin.
- Naskah harus memakai kalimat seperti "tidak ada bukti peningkatan; ekuivalensi hanya terbukti untuk 3 dari 16 varian".

### 4. Urutan bukti CutMix (deskriptif)
| Eksp. | Split | Peran | Δ R-cutmix − A0 (argmax) | Fold + | p | Putusan |
|---|---|---|---|---|---|---|
| 05 | v0 seed 0 | eksploratif (pembangkit hipotesis) | +2,61 | 5/5 | 0,032 | tanpa klaim |
| 06 | v0 seed 1–2 | konfirmasi 1 (dibekukan) | +3,82 | 9/10 | 0,019 (p_holm 0,056) | tidak didukung |
| 08 | v1 seed 1–2 | konfirmasi 2 (dibekukan **setelah 06 gagal**) | +3,18 | 9/10 | 0,0045 (p_holm 0,0135) | didukung |

**Tafsiran.**
- Eksperimen 08 dirancang setelah eksperimen 06 gagal tipis. Karena itu peluang total "setidaknya satu konfirmasi lolos" lebih besar dari 5%. Ini pola uji berurutan (*forking paths*) yang harus dinyatakan terbuka di naskah.
- Bila kedua konfirmasi dianggap satu keluarga dengan koreksi Bonferroni (α = 0,025 per eksperimen), p_holm eksperimen 08 (0,0135; dengan rasio konservatif 0,0168) tetap di bawah 0,025.
- Ketiga partisi memakai 10.015 citra yang sama, jadi tidak ada yang merupakan data baru. Bukti independen hanya datang dari uji eksternal (eksperimen 11).

## Kesimpulan
1. **Rasio uji-t:** tidak ada putusan yang berubah. Kritik ini kosmetik, tetapi rasio konservatif tetap dipakai ke depan.
2. **Kalibrasi:** keunggulan kalibrasi regularisasi bukan artefak probabilitas prior-seimbang. Klaim mekanisme bertahan. Pembanding *temperature scaling* ada di eksperimen 10.
3. **Modul arsitektur:** rumusan naskah harus dilunakkan menjadi "tidak ada bukti peningkatan". Ekuivalensi hanya terbukti untuk 3/16 varian.
4. **Urutan bukti:** naskah harus menyebut bahwa eksperimen 06 gagal dan eksperimen 08 dirancang sesudahnya. Klaim tetap bertahan di bawah koreksi Bonferroni atas dua konfirmasi, tetapi bukti yang benar-benar independen hanya dari eksperimen 11.
