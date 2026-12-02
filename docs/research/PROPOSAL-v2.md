# Proposal Penelitian v2 — arah baru setelah eksperimen 01–08

**Judul kerja (Inggris):** *Fix It in Training, Not After: Training Regularization versus Post-hoc Decision Tuning for Imbalanced Dermoscopic Skin Lesion Classification under Leakage-Free Evaluation*

**Judul kerja (Indonesia):** Perbaiki saat Melatih, Bukan Sesudahnya: Regularisasi Pelatihan versus Penyetelan Keputusan Pasca-Latih pada Klasifikasi Lesi Kulit Dermoskopi yang Timpang dengan Evaluasi Bebas Kebocoran

**Pengusul:** Robby Ulung Pambudi (NRP 6025252022) · Magister Informatika ITS
**Status:** draf v2 untuk didiskusikan · 25 November 2026 · menggantikan arah `docs/research/PROPOSAL.md` (v1, 21 Okt 2026; revisi v1.1, 8 Nov 2026). File v1 dipertahankan sebagai jejak keputusan.
**Target:** jurnal Q1 bidang pencitraan medis / *computer-aided diagnosis* (nama jurnal belum dipilih).

---

## 0. Apa yang berubah dari v1, dan mengapa
| | v1 | v2 |
|---|---|---|
| Kontribusi utama | Arsitektur usulan Derm-MobileNetV3 (M1, M3) + dekomposisi inflasi | **Cara melatih vs cara memutuskan**: regularisasi pelatihan menggantikan penyetelan keputusan pasca-latih |
| Dasar | Hipotesis sebelum ada data | Hasil 8 eksperimen, termasuk 1 konfirmasi yang lolos (eksperimen 08) |
| Arsitektur usulan | Kontribusi utama | Menjadi **hasil negatif** yang dilaporkan: 16 varian tidak mengalahkan baseline |
| Dekomposisi inflasi (RQ1 v1) | Kontribusi utama | Menjadi pendukung, atau dipisah menjadi paper kedua (**keputusan pengguna**, §9) |

Alasan perubahan: data tidak mendukung RQ5 v1 (H5a, H5c ditolak di eksperimen 01, 03, 04). Sebaliknya, eksperimen 05–08 menemukan pola yang konsisten dan sudah terkonfirmasi secara internal. Mengubah arah karena data adalah hal yang sah, **asalkan ditulis terbuka** di paper: hipotesis awal, hasil negatifnya, dan bagaimana hipotesis baru dikunci sebelum diuji.

## 1. Latar belakang
1. **Klaim akurasi tinggi tidak bisa dipercaya begitu saja.**
   - Shetty dkk. (2022) melaporkan 95,18%, tetapi itu akurasi latih; akurasi ujinya 86,43%.
   - Lilhore dkk. (2024) melaporkan 98,86%, dengan sejumlah inkonsistensi data dan metrik.
   - Juara ISIC 2018 pada data uji resmi mencapai BACC 0,885 (Codella dkk., 2019).
   - Kebocoran karena split per citra dan duplikat sudah dikenal (Cassidy dkk., 2022).
2. **Data dermoskopi sangat timpang.** Pada HAM10000 sekitar 67% citra adalah nevus (Tschandl dkk., 2018), sehingga model cenderung melewatkan kelas kecil, termasuk melanoma.
3. **Ada dua cara umum menangani ketimpangan:**
   - mengubah **cara melatih**: loss berbobot, *logit adjustment* (Menon dkk., 2021), augmentasi pencampur seperti Mixup (Zhang dkk., 2018) dan CutMix (Yun dkk., 2019);
   - mengubah **cara memutuskan** setelah latih: menggeser ambang atau bias per kelas dengan data validasi.

   Dalam praktik keduanya sering dipakai **bersamaan**, dengan anggapan efeknya saling menambah.
4. **Jaringan modern cenderung terlalu percaya diri** (*overconfident*; Guo dkk., 2017), dan pelatihan dengan mixup diketahui memperbaiki kalibrasi (Thulasidasan dkk., 2019).

   **Yang belum jelas** untuk klasifikasi lesi kulit yang timpang: apakah penyetelan keputusan pasca-latih masih berguna bila model sudah diregularisasi dengan baik, atau justru merugikan? Selain itu, apakah menambah modul arsitektur memberi keuntungan yang sebanding? `[PERLU PENELUSURAN: cek apakah interaksi regularisasi × penyetelan keputusan sudah dikaji di dermoskopi atau long-tail learning]`

## 2. Rumusan masalah
> Dengan evaluasi yang bebas kebocoran (split per lesi, duplikat digabung, metrik untuk data timpang), **mana yang paling memperbaiki kinerja klasifikasi lesi kulit: menambah modul arsitektur, menyetel keputusan setelah latih, atau meregularisasi pelatihan? Dan mengapa?**

## 3. Pertanyaan penelitian
- **RQ1, tiga tuas perbaikan.** Pada protokol, *backbone*, dan anggaran tuning yang sama, berapa efek tiap tuas terhadap BACC?
  - (a) modul arsitektur;
  - (b) penyetelan bias per kelas pasca-latih;
  - (c) regularisasi pelatihan (CutMix, Mixup, *stochastic depth*).
- **RQ2, mekanisme.** Apakah keuntungan regularisasi dijelaskan oleh berkurangnya *overconfidence*? Prediksi yang dapat diuji:
  - (i) manfaat penyetelan bias berbanding terbalik dengan kalibrasi model;
  - (ii) baseline yang dikalibrasi atau dihentikan lebih awal menyusul sebagian keuntungan CutMix.
- **RQ3, keumuman.** Apakah temuan bertahan:
  - pada data uji eksternal ISIC 2018 Test;
  - pada *backbone* lain.
- **RQ4, *trade-off* klinis.** Apa yang dikorbankan? Presisi kelas minor, F1, sensitivitas melanoma pada argmax vs titik operasi tertentu.
- **RQ5, kebersihan evaluasi (pendukung).** Seberapa besar dampak duplikat lintas `lesion_id` pada hasil?

## 4. Bukti yang sudah ada (internal, HAM10000)
Semua angka berasal dari `metrics.json` eksperimen terkait. "Terkonfirmasi" berarti lolos aturan yang dibekukan sebelum run, pada fold uji yang belum pernah dilihat.

| Temuan | Eksperimen | Angka kunci | Status |
|---|---|---|---|
| 16 varian modul arsitektur (M1, M3, *attention*, blok ala Lilhore) tidak mengalahkan A0 | 01, 03, 04 | tidak ada varian > A0; M3 terbaik −0,16 poin | hasil negatif, 1×5 fold |
| Model memanfaatkan informasi di luar lesi | 03 | A0 dengan lesi ditutup tetap BACC 0,485 (peluang 0,143) | didukung (H5d), dengan catatan |
| Penyetelan bias menolong baseline | 02 | +2,21 poin BACC pada S6, p_holm 0,022 | didukung, 1×5 fold |
| Regularisasi menaikkan BACC argmax, penyetelan bias justru menurunkannya | 05 | R-cutmix +2,61 poin vs A0 argmax, 5/5 fold | temuan pasca-lihat (eksploratif) |
| Konfirmasi pertama | 06 | R-cutmix +3,82 poin, 9/10 fold, p_holm 0,056 | **gagal tipis** |
| Duplikat lintas `lesion_id` | 07 | 27 pasangan; v0 membocorkan 19–24 pasangan | split v1 dibuat |
| Konfirmasi kedua (split v1) | 08 | R-cutmix argmax vs A0 argmax **+3,18 poin** (9/10 fold, p_holm 0,0135); vs A0 +bias_val **+2,46 poin** (10/10 fold, p_holm 0,0151) | **terkonfirmasi (internal)** |
| Mekanisme: *overconfidence* | 08 | loss validasi A0 minimum di epoch 5 lalu naik 0,15; CutMix minimum di epoch 19; ECE 0,110 vs 0,027 | deskriptif |
| *Trade-off* | 08 | F1 makro A0 0,694 > CutMix 0,660 > A0 +bias_val 0,635; presisi df 0,49 → 0,33 | deskriptif, belum diuji |
| Dampak dedup | 08 vs 06 | BACC argmax bergeser < 1 poin | deskriptif |

Catatan: MCC per varian untuk eksperimen 08 belum dihasilkan oleh skrip `[BELUM DIHITUNG SKRIP]`.

## 5. Hipotesis untuk tahap berikutnya (dibekukan sebelum masing-masing run)
- **H1 (eksternal, primer).** Pada ISIC 2018 Test (1.512 citra), BACC A0+CutMix|argmax > A0|argmax dan > A0|+bias_val. Uji: selisih BACC dengan bootstrap 95% CI per citra (dan per lesi bila memungkinkan), Holm atas 2 perbandingan, SESOI 2 poin.
- **H2 (mekanisme).** Pada A0, *temperature scaling* (Guo dkk., 2017) dan/atau *early stopping* berbasis loss validasi menutup sebagian selisih ke CutMix. Pada CutMix, efek tambahan keduanya ≈ 0, diuji dengan TOST ±SESOI.
  - Bila H2 didukung, cerita paper menjadi "keuntungan CutMix sebagian besar datang dari kalibrasi".
  - Bila tidak, CutMix memberi sesuatu di luar kalibrasi.
- **H3 (keumuman *backbone*).** Arah efek H1 internal sama pada ≥ 2 dari 3 *backbone* tambahan. Usulan kandidat: ResNet-50, EfficientNet-B0, ConvNeXt-Tiny; perlu diputuskan.
- **H4 (manfaat penyetelan vs kalibrasi).** Di seluruh varian dan *backbone*, kenaikan BACC dari penyetelan bias berkorelasi negatif dengan ECE argmax. Uji korelasi peringkat; analisis ini **eksploratif**.
- **H5 (*trade-off*).** Penurunan F1 makro CutMix vs A0|argmax kurang dari SESOI (TOST). Bila gagal, *trade-off* dilaporkan sebagai keterbatasan utama.

## 6. Desain
- **Data:**
  - Latih dan CV: HAM10000 dengan split v1 (`data/split/folds-v1-dedup.csv`, grup `grup_v1`).
  - Uji eksternal: ISIC 2018 Task 3 Test, dipakai **sekali** di akhir, setelah dicek irisannya dengan HAM10000.
  - Opsional tahap revisi: ISIC 2019 atau PH2 untuk lintas domain.
- **Pembagian peran fold (penting agar tidak "mengintip"):**
  - Split v1 seed 1–2 sudah dipakai konfirmasi eksperimen 08 dan **tidak** dipakai untuk memilih apa pun lagi.
  - Eksperimen mekanisme dan *backbone* memakai **split v1 seed 0**. Partisi ini belum pernah dipakai: ARI terhadap split v0 seed 0 (eksperimen 01–05) hanya 0,0002.
  - Tuning (α CutMix, suhu, epoch) hanya di validasi dalam.
- **Model:**
  - Utama: MobileNetV3-Large (A0) dengan *logit-adjusted loss* (τ = 1).
  - Varian: CutMix, Mixup, *stochastic depth*.
  - Pembanding pasca-latih: +bias_val, *temperature scaling*, *early stopping*.
  - Tambahan: *backbone* H3.
- **Metrik:**
  - Utama: BACC, sesuai metrik resmi ISIC 2018 Task 3.
  - Wajib dilaporkan: F1 makro, presisi makro, MCC, AUROC makro, ECE, Brier, sensitivitas melanoma (argmax dan @ spesifisitas 80%), matriks konfusi.
- **Statistik:**
  - Antar-fold: *corrected resampled t-test* (Nadeau & Bengio, 2003).
  - Uji eksternal: bootstrap CI.
  - Klaim "tidak berbeda": TOST.
  - Perbandingan ganda: koreksi Holm per keluarga.
  - Semua hipotesis dibekukan di README eksperimen dan di-*commit* sebelum run.
- **Reprodusibilitas:** seed, `uv.lock`, prediksi per citra, dan file split di-*commit*; kode dan split dirilis bersama paper.

## 7. Kontribusi yang diharapkan
1. Bukti terkonfirmasi (internal + eksternal) bahwa **regularisasi pelatihan menggantikan penyetelan keputusan pasca-latih** pada klasifikasi lesi kulit yang timpang, dan bahwa penggabungan keduanya justru merugikan.
2. Penjelasan **mekanisme** lewat kalibrasi dan kurva loss validasi: kapan penyetelan pasca-latih berguna dan kapan tidak.
3. **Hasil negatif yang terdokumentasi**: 16 modifikasi arsitektur tidak mengalahkan baseline di bawah protokol bersih.
4. Protokol evaluasi bebas kebocoran yang dapat dipakai ulang: split dedup, hipotesis dikunci sebelum run, konfirmasi pada fold baru. Ini dilengkapi analisis *trade-off* klinis yang jujur.

Klaim kebaruan ditulis dalam bentuk "berdasarkan penelusuran [tanggal, basis data, kata kunci], belum ditemukan …".

## 8. Risiko & mitigasi
| Risiko | Mitigasi |
|---|---|
| Kebaruan dianggap kurang, karena CutMix/Mixup sudah dikenal dan efek mixup pada kalibrasi sudah dilaporkan (Thulasidasan dkk., 2019) | Kontribusi diposisikan pada **interaksi** regularisasi × penyetelan keputusan pada data medis timpang + mekanisme + protokol, bukan pada CutMix itu sendiri. Penelusuran literatur menyeluruh dilakukan sebelum menulis. |
| Hasil eksternal tidak mereplikasi | Tetap dilaporkan. Paper bergeser menjadi studi generalisasi yang jujur. |
| Hanya satu *backbone* | H3 dengan 2–3 *backbone* tambahan. |
| *Trade-off* presisi dipersoalkan *reviewer* | Metrik lengkap, matriks konfusi, titik operasi klinis (sens. mel @ spes. 80%), dan H5. |
| Label duplikat dibuat agen AI | Dicek manual oleh pengusul sebelum paper; analisis sensitivitas dengan v0. |
| Pembanding penyetelan pasca-latih terlalu lemah (hanya bias_val) | Tambahkan *temperature scaling* (H2). |
| Komputasi | Eksperimen sejenis memakan ±1,7–1,9 jam per 5 varian × 10 fold di RTX 3080 Ti. Perkiraan total H2+H3: puluhan jam GPU `[perkirakan setelah daftar varian final]`. |

## 9. Keputusan yang perlu diambil pengusul
1. **Dekomposisi inflasi (RQ1 v1, re-implementasi Shetty/Lilhore L0–L5):**
   - (a) masuk paper ini sebagai bagian pendukung;
   - (b) dipisah menjadi paper kedua;
   - (c) cukup untuk tugas kuliah.

   Saran: (b). Ceritanya berbeda, dan replikasi L0 (eksperimen 00) sudah tersedia sebagai modal.
2. **Ablasi praproses (RQ2 v1: DullRazor, *color constancy*, CLAHE):** ikut ditunda atau dipisah. Eksperimen 01 sudah memberi petunjuk awal bahwa praproses tetap menurunkan BACC.
3. **Daftar *backbone*** untuk H3.
4. **Jurnal target**, untuk menentukan format dan batas panjang.
5. **Persetujuan dosen** atas perubahan arah dari "arsitektur usulan" ke "studi pelatihan vs penyetelan keputusan".

## 10. Urutan kerja
1. Cek manual label duplikat eksperimen 07.
2. Unduh ISIC 2018 Test, verifikasi, dan cek irisan dengan HAM10000 (Plan 1c).
3. Hitung MCC dan uji statistik F1/MCC eksperimen 08 dari prediksi yang tersimpan, tanpa melatih ulang.
4. Penelusuran literatur kebaruan → `docs/research/LITERATUR-V2.md`.
5. Eksperimen 09 (H2 mekanisme) di split v1 seed 0.
6. Eksperimen 10 (H3 *backbone*) di split v1 seed 0.
7. Bekukan konfigurasi final → uji eksternal sekali (H1).
8. Tulis naskah.

## Daftar pustaka
Sumber yang sudah ada di v1 diverifikasi di sana. Sumber baru diberi tanda `[verifikasi]` sampai dicek ulang di Plan 2.
- Cassidy, B., Kendrick, C., Brodzicki, A., Jaworek-Korjakowska, J., & Yap, M. H. (2022). Analysis of the ISIC image datasets: Usage, benchmarks and recommendations. *Medical Image Analysis, 75*, 102305. https://doi.org/10.1016/j.media.2021.102305
- Codella, N., dkk. (2019). Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1902.03368.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (PMLR 70, pp. 1321–1330). `[verifikasi]`
- Huang, G., Sun, Y., Liu, Z., Sedra, D., & Weinberger, K. Q. (2016). Deep networks with stochastic depth. In *European Conference on Computer Vision (ECCV 2016)* (pp. 646–661). Springer. `[verifikasi]`
- Lilhore, U. K., dkk. (2024). A precise model for skin cancer diagnosis using hybrid U-Net and improved MobileNet-V3 with hyperparameters optimization. *Scientific Reports, 14*, 4299. https://doi.org/10.1038/s41598-024-54212-8
- Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021). Long-tail learning via logit adjustment. In *International Conference on Learning Representations (ICLR 2021)*. `[verifikasi]`
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281. `[verifikasi DOI]`
- Shetty, B., dkk. (2022). Skin lesion classification of dermoscopic images using machine learning and convolutional neural network. *Scientific Reports, 12*, 18134. https://doi.org/10.1038/s41598-022-22644-9
- Thulasidasan, S., Chennupati, G., Bilmes, J., Bhattacharya, T., & Michalak, S. (2019). On mixup training: Improved calibration and predictive uncertainty for deep neural networks. In *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. `[verifikasi]`
- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data, 5*, 180161. https://doi.org/10.1038/sdata.2018.161
- Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., & Yoo, Y. (2019). CutMix: Regularization strategy to train strong classifiers with localizable features. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 6023–6032). `[verifikasi]`
- Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. In *International Conference on Learning Representations (ICLR 2018)*. `[verifikasi]`
