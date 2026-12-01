# Eksperimen 11: uji eksternal sekali pada ISIC 2018 Task 3 Test

## Latar belakang
Semua konfirmasi sebelumnya (eksperimen 05, 06, 08, 10) memakai 10.015 citra HAM10000 yang sama, hanya dengan partisi berbeda. Setiap citra sudah pernah menjadi data uji, dan pilihan desain (CutMix, α, 20 epoch, H3) diambil setelah melihat hasilnya. Karena itu klaim generalisasi membutuhkan data yang **belum pernah dipakai sama sekali**.

ISIC 2018 Task 3 Test berisi 1.512 citra berlabel. Label resminya dirilis setelah tantangan ditutup, dan data ini tidak pernah dipakai di repositori ini. Uji jalan (`config-cepat.yaml`) memakai 300 citra HAM10000 sebagai uji semu, sehingga data uji asli tidak tersentuh sebelum run penuh. Data ini **dipakai sekali**: setelah run penuh, tidak ada varian, hiperparameter, atau aturan keputusan yang boleh diubah lalu diuji ulang di sini.

Sumber data: ISIC 2018 Challenge Task 3, https://challenge.isic-archive.com/data/#2018 (berkas `ISIC2018_Task3_Test_Input.zip` dan `ISIC2018_Task3_Test_GroundTruth.zip`). Checksum SHA-256 dicatat di `data/mentah/isic2018/SHA256SUMS-test.txt`. Karena `data/` tidak di-commit, nilainya disalin di sini:

```
461561de4d490b9f44bd6f2efd87046cd91ac7ee430ef8e97443c7c33b2912ce  ISIC2018_Task3_Test_GroundTruth.zip
aa90bd5308259bf5fdcc6048b09dd70416d527d1200e5148aef8ae94f8678b60  ISIC2018_Task3_Test_Input.zip
```

## Desain
1. **Cek tumpang tindih uji–latih** (sebelum melatih apa pun), memakai metode eksperimen 07:
   - kandidat dari 10 tetangga terdekat *embedding* MobileNetV3 ImageNet (invarian dihedral), digabung dengan pasangan pHash ≤ 12 dan NCC ≥ 0,90;
   - verifikasi SIFT + RANSAC pada citra 256 px dengan *mask* Otsu didilasi 24 px;
   - **inlier ≥ 25 = tumpang tindih**. Di eksperimen 07, 0 dari 5.000 pasangan acak lesi-beda mencapai angka ini. Inlier 12–24 dicatat sebagai *ragu*.
   - Lembar kontak semua pasangan ≥ 12 disimpan untuk dicek manual.
2. **Pelatihan final.** Setiap varian dilatih pada seluruh HAM10000 dikurangi validasi dalam 10%, yang dipisah per `grup_v1` (split v1, eksperimen 07). Ada 3 seed latih (1, 2, 3), dan setiap seed memakai pemisahan validasi dalam yang berbeda.
   - Pengaturan latih sama persis dengan eksperimen 08/10.
   - +bias_val dicari pada validasi dalam masing-masing seed.
3. **Evaluasi sekali** pada 1.512 citra uji, tanpa TTA dan tanpa *ensemble*. Ukuran citra mengikuti data latih: *resize* langsung ke 256 px lalu 224 px.

### Varian
A0, A0-ES, A0-LS, A0-WD, R-mixup, R-sd, R-cutmix, RN50-A0, dan RN50-cutmix. Definisinya sama dengan eksperimen 08/10 (lihat `config.yaml`). Total 9 varian × 3 seed = 27 model.

## Hipotesis (dibekukan SEBELUM run apa pun, 2 Des 2026)
Statistik untuk setiap varian dan keputusan adalah **rata-rata BACC atas 3 seed** pada data uji. Δ adalah selisih statistik itu antara dua varian.

- **X1 (utama, satu uji):** R-cutmix|argmax > A0|argmax.
- **X2 (satu uji):** R-cutmix|argmax > A0|bias_val.
- **X3 (Holm atas 3):** R-cutmix|argmax > X|argmax, untuk X ∈ {A0-ES, A0-LS, A0-WD}.
- **X4 (satu uji):** RN50-cutmix|argmax > RN50-A0|argmax.

**Uji.**
- *Bootstrap* berpasangan atas citra uji, **berstrata per kelas** (jumlah citra per kelas tetap, sesuai BACC), dengan B = 10.000 dan seed 2026.
- Pada setiap sampel ulang, Δ dihitung ulang dari prediksi ketiga seed. Variasi seed sudah tercakup dalam rata-rata, tetapi tidak diuji sebagai sumber acak tersendiri.
- p dua sisi = 2 · min(P(Δ* ≤ 0), P(Δ* ≥ 0)). CI 95% persentil.

**Aturan keputusan.** Hipotesis **didukung** bila Δ ≥ SESOI 2 poin BACC **dan** p (p_holm untuk X3) < 0,05. Hasil "tidak didukung" bukan bukti kesetaraan; CI 95% dilaporkan untuk menilai hal itu.

**Analisis utama** memakai **semua 1.512 citra**, sesuai set resmi sehingga bisa dibandingkan dengan papan peringkat. **Analisis sensitivitas** mengulang X1–X4 tanpa citra uji yang tumpang tindih (inlier ≥ 25). Analisis sensitivitas tidak mengubah putusan.

**Deskriptif (tanpa klaim):**
- BACC, F1 makro, AUROC makro, sensitivitas melanoma (argmax dan pada spesifisitas 80%), dan *recall* per kelas;
- ECE prior-seimbang, ECE prior-latih, dan ECE setelah *temperature scaling* (T dipilih pada validasi dalam);
- Δ per seed;
- semua varian lain dibandingkan dengan A0;
- posisi terhadap papan peringkat ISIC 2018. BACC teratas 0,885 (Codella dkk., 2019) dicapai dengan *ensemble*, resolusi tinggi, dan data tambahan, jadi perbandingannya **tidak setara**.

## Daya uji (sebelum run)
- Data uji: 1.512 citra. Kelas kecil (df, vasc, akiec) hanya berisi puluhan citra, sehingga *recall* per kelas berderau dan CI BACC diperkirakan lebar, sekitar ±2–3 poin.
- Δ pada X1 berpasangan (citra yang sama), sehingga CI-nya lebih sempit daripada CI masing-masing BACC.
- Efek sebesar eksperimen 08 (+3 poin) kemungkinan terdeteksi. Efek tepat 2 poin mungkin tidak.

## Keterbatasan yang diketahui sebelum run
- **Pergeseran domain sebagian.** Codella dkk. (2019) melaporkan bahwa data uji ISIC 2018 memuat citra dari sumber yang sama dengan HAM10000 maupun sumber eksternal. Rincian sumber per citra tidak tersedia di berkas label, jadi analisis per sumber tidak dilakukan.
- **Hanya 3 seed** dan tanpa uji eksplisit atas variasi seed.
- **Label duplikat split v1** (dasar validasi dalam) masih dari tinjauan agen AI; dampaknya ke data uji eksternal tidak ada.
- **Hiperparameter tidak dituning** untuk pelatihan pada data penuh (20 epoch, sama dengan uji silang).

## Cara menjalankan
```bash
uv run python experiments/11-uji-eksternal-isic2018/run.py --config config-cepat.yaml   # uji jalan: 300 citra HAM10000 sebagai uji semu
uv run python experiments/11-uji-eksternal-isic2018/run.py                              # run penuh (sekali)
```

## Hasil
Run `hasil/20261202-050056`. Durasi 1,42 jam (RTX 3080 Ti, 27 model). Kode yang dijalankan identik dengan commit `323779c`. Penanda `git_ada_perubahan_belum_commit_kode: true` di `metrics.json` muncul karena penanda itu baru diperiksa di akhir run, dan saat itu README eksperimen 10/11 sedang disunting. `citra/`, `run.py`, dan `config.yaml` tidak berubah.

Data uji berisi 1.512 citra: akiec 43, bcc 93, bkl 217, df 44, mel 171, nv 909, vasc 35. Data latih: 10.015 citra HAM10000, dikurangi 10% validasi dalam per seed.

### 1. Tumpang tindih uji–latih
| Kategori | Pasangan | Citra uji |
|---|---|---|
| Tumpang tindih (inlier ≥ 25) | 2 | 2 |
| Ragu (inlier 12–24) | 14 | 12 tambahan |

Dari 20.500 kandidat, hanya dua pasangan yang lolos ambang tumpang tindih. Pemeriksaan visual atas `contoh/tumpang_tindih.jpg` (oleh agen AI, **belum oleh ahli**) menunjukkan hal berikut:
- **ISIC_0035064 ↔ ISIC_0025373** (df/df) tampak lesi yang sama.
- **ISIC_0035852 ↔ ISIC_0024737** (vasc/nv) jelas lesi berbeda. Kecocokan SIFT di sini kemungkinan berasal dari rambut.
- Sebagian besar pasangan *ragu* juga tampak berbeda lesi.

Tumpang tindih nyata karena itu paling banyak beberapa citra (≤ 0,9% dari data uji). Aturan pra-registrasi tetap dipakai apa adanya: sensitivitas mengeluarkan 2 citra berinlier ≥ 25, sehingga n = 1.510.

### 2. Uji hipotesis (rata-rata BACC atas 3 seed; *bootstrap* berstrata B = 10.000)
| Hipotesis | Perbandingan | Δ BACC (poin) | CI 95% | Δ per seed | p | p_holm | Putusan |
|---|---|---|---|---|---|---|---|
| X1 | R-cutmix (argmax) − A0 (argmax) | +5,13 | [+2,42; +7,94] | +7,63 / +4,82 / +2,95 | 0,0004 | – | **didukung** |
| X2 | R-cutmix (argmax) − A0 (+bias_val) | +3,97 | [+1,59; +6,44] | +6,20 / +2,59 / +3,13 | 0,0008 | – | **didukung** |
| X3 | R-cutmix − A0-ES (argmax) | +5,48 | [+2,90; +8,05] | +5,95 / +6,78 / +3,70 | ≤ 0,0001 | 0,0003 | **didukung** |
| X3 | R-cutmix − A0-LS (argmax) | +7,58 | [+5,28; +9,90] | +10,01 / +6,49 / +6,24 | ≤ 0,0001 | 0,0003 | **didukung** |
| X3 | R-cutmix − A0-WD (argmax) | +4,29 | [+1,75; +6,84] | +6,05 / +4,70 / +2,12 | 0,0008 | 0,0008 | **didukung** |
| X4 | RN50-cutmix − RN50-A0 (argmax) | +1,71 | [−0,18; +3,59] | +0,46 / +1,57 / +3,10 | 0,073 | – | tidak didukung |

Nilai p "≤ 0,0001" adalah batas bawah resolusi *bootstrap* (1/B). Δ positif di **semua seed** untuk X1–X4.

**Sensitivitas (tanpa 2 citra tumpang tindih, n = 1.510):** tidak ada putusan yang berubah. X1 +5,10 [+2,33; +7,88]; X2 +4,04 [+1,64; +6,52]; X3 +5,41 / +7,44 / +4,22 (semua p_holm ≤ 0,0014); X4 +1,74 [−0,14; +3,62], p 0,071.

### 3. Ringkasan per varian (rata-rata 3 seed)
| Varian | Keputusan | BACC (SD seed) | F1 makro | AUROC makro | Sens. mel | Sens. mel @spes 80% | ECE | ECE prior-latih | ECE setelah TS | T |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | argmax | 0,724 (0,013) | 0,705 | 0,953 | 0,563 | 0,823 | 0,121 | 0,129 | 0,032 | 2,47 |
| A0 | +bias_val | 0,735 (0,018) | 0,680 | 0,949 | 0,635 | 0,811 | 0,147 | 0,133 | – | – |
| A0-ES | argmax | 0,720 (0,006) | 0,639 | 0,945 | 0,616 | 0,790 | 0,070 | 0,068 | 0,036 | 1,25 |
| A0-LS | argmax | 0,699 (0,016) | 0,555 | 0,918 | 0,497 | 0,840 | 0,223 | 0,043 | 0,041 | 0,91 |
| A0-WD | argmax | 0,732 (0,006) | 0,707 | 0,950 | 0,600 | 0,834 | 0,111 | 0,121 | 0,031 | 2,15 |
| R-mixup | argmax | 0,750 (0,011) | 0,682 | 0,937 | 0,602 | 0,817 | 0,075 | 0,056 | 0,038 | 1,10 |
| R-sd | argmax | 0,756 (0,008) | 0,718 | 0,960 | 0,637 | 0,823 | 0,081 | 0,091 | 0,030 | 1,78 |
| **R-cutmix** | **argmax** | **0,775** (0,015) | 0,695 | **0,964** | 0,663 | 0,858 | **0,028** | 0,045 | 0,028 | 1,16 |
| R-cutmix | +bias_val | 0,752 (0,035) | 0,661 | 0,961 | 0,715 | 0,840 | 0,054 | 0,026 | – | – |
| RN50-A0 | argmax | 0,742 (0,006) | 0,732 | 0,957 | 0,624 | 0,877 | 0,105 | 0,110 | 0,027 | 2,31 |
| RN50-cutmix | argmax | 0,759 (0,007) | 0,733 | 0,937 | 0,628 | 0,867 | 0,125 | 0,046 | 0,028 | 1,08 |

CI 95% *bootstrap* BACC A0|argmax: [0,689; 0,756]. Gambar: `contoh/bacc_uji.png`.

### 4. Deskriptif terhadap A0|argmax (tanpa koreksi ganda, tanpa klaim)
| Varian (argmax) | Δ BACC (poin) | CI 95% | p |
|---|---|---|---|
| A0-ES | −0,34 | [−2,27; +1,60] | 0,72 |
| A0-LS | −2,45 | [−4,55; −0,32] | 0,023 |
| A0-WD | +0,84 | [−1,07; +2,79] | 0,39 |
| R-mixup | +2,68 | [+0,73; +4,68] | 0,005 |
| R-sd | +3,25 | [+1,20; +5,34] | 0,001 |
| R-cutmix | +5,13 | [+2,42; +7,94] | 0,0004 |
| RN50-A0 | +1,81 | [−0,91; +4,61] | 0,19 |
| RN50-cutmix | +3,52 | [+0,83; +6,29] | 0,011 |
| A0 +bias_val | +1,16 | [−0,21; +2,58] | 0,099 |

## Kesimpulan
1. **Klaim utama tereplikasi pada data yang belum pernah dipakai.** CutMix (argmax) mengungguli A0 sebesar +5,13 poin BACC (CI 95% [+2,42; +7,94]). CutMix juga mengungguli A0 dengan penyetelan bias sebesar +3,97 poin [+1,59; +6,44]. Kedua hasil positif di ketiga seed. Efeknya bahkan lebih besar daripada uji silang internal (+3,18 dan +2,46 poin di eksperimen 08).
2. **Keunggulan CutMix bukan karena *baseline* lemah.** CutMix mengungguli ketiga *baseline* kuat, termasuk *weight decay* 0,5 (+4,29 poin [+1,75; +6,84]). Di eksperimen 10, perbandingan dengan *weight decay* tidak lolos (p = 0,063). Di sini lolos dengan Holm.
3. **Interaksi dengan penyetelan bias juga tereplikasi.** BACC R-cutmix turun dari 0,775 (argmax) ke 0,752 (+bias_val), dan variasinya antar-seed melebar (SD 0,015 → 0,035). Pada A0, penyetelan bias menaikkan BACC (+1,16 poin; deskriptif).
4. **Efek pada ResNet-50 tetap tidak terkonfirmasi** (+1,71 poin; CI memuat 0), walaupun positif di 3/3 seed. Klaim tetap dibatasi pada MobileNetV3-Large.
5. **Kalibrasi.** Pola eksperimen 10 tereplikasi:
   - ECE CutMix paling rendah tanpa koreksi pasca-latih (0,028; T ≈ 1,16);
   - setelah *temperature scaling*, semua varian berada di 0,027–0,041.
6. **Posisi terhadap papan peringkat.** BACC 0,775 dari satu MobileNetV3-Large tanpa TTA atau *ensemble* masih di bawah peringkat teratas ISIC 2018 (0,885; Codella dkk., 2019). Perbandingan ini tidak setara, karena peringkat teratas memakai *ensemble*, resolusi tinggi, dan data tambahan.
7. **Batas tafsir.**
   - Data uji ISIC 2018 sebagian berasal dari sumber yang sama dengan HAM10000. Ini uji eksternal terhadap **citra baru**, bukan terhadap **domain baru** sepenuhnya.
   - Data uji kini sudah dipakai sekali. Perubahan apa pun setelah ini tidak boleh diuji ulang di sini.
