# Eksperimen 11: uji eksternal sekali pada ISIC 2018 Task 3 Test

## Latar belakang
Semua konfirmasi sebelumnya (eksperimen 05, 06, 08, 10) memakai 10.015 citra HAM10000 yang sama, hanya dengan partisi berbeda. Setiap citra sudah pernah menjadi data uji, dan pilihan desain (CutMix, α, 20 epoch, H3) diambil setelah melihat hasilnya. Karena itu klaim generalisasi membutuhkan data yang **belum pernah dipakai sama sekali**.

ISIC 2018 Task 3 Test berisi 1.512 citra berlabel. Label resminya dirilis setelah tantangan ditutup, dan data ini tidak pernah dipakai di repositori ini. Uji jalan (`config-cepat.yaml`) memakai 300 citra HAM10000 sebagai uji semu, sehingga data uji asli tidak tersentuh sebelum run penuh. Data ini **dipakai sekali**: setelah run penuh, tidak ada varian, hiperparameter, atau aturan keputusan yang boleh diubah lalu diuji ulang di sini.

Sumber data: ISIC 2018 Challenge Task 3, https://challenge.isic-archive.com/data/#2018 (berkas `ISIC2018_Task3_Test_Input.zip` dan `ISIC2018_Task3_Test_GroundTruth.zip`). Checksum SHA-256 dicatat di `data/mentah/isic2018/SHA256SUMS-test.txt`.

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
[BELUM DIJALANKAN]

## Kesimpulan
[BELUM DIJALANKAN]
