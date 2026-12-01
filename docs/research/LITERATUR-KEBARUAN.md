# Penelusuran kebaruan: regularisasi pelatihan vs penyetelan pasca-latih

Tanggal penelusuran: 2 Desember 2026. Status: draf kerja.

Tujuannya menyelesaikan tanda `[PERLU PENELUSURAN LANJUT]` di naskah FP v1 §1, yang berbunyi: "interaksi ini belum dikaji secara terkontrol untuk klasifikasi lesi kulit dengan protokol bebas kebocoran".

> **Batas penelusuran.** Penelusuran dilakukan lewat mesin pencari web (abstrak, halaman prosiding, poster), **bukan** pembacaan teks penuh. Angka dan klaim di bawah berasal dari abstrak atau ringkasan resmi. Sebelum dikutip di naskah, setiap paper perlu dibaca langsung, terutama Rao dkk. (2023) untuk hasil data kulitnya.

## Temuan

### 1. CutMix memperbaiki kalibrasi pada data medis, termasuk kulit: **sudah diketahui**
Rao, A., Lee, J.-Y., & Aalami, O. (2023). Studying the impact of augmentations on medical confidence calibration. *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW)*, CVAMD. https://doi.org/10.1109/ICCVW60793.2023.00260 (arXiv:2308.11902)
- Menguji CutMix, MixUp, dan CutOut pada CNN untuk data kulit, CT, sinar-X dada, dan MRI.
- Menurut abstraknya, CutMix memberi perbaikan kalibrasi terbesar, sedangkan CutOut sering memperburuk kalibrasi.
- **Dampak bagi naskah:** temuan "CutMix ECE jauh lebih rendah" **bukan kebaruan**. Temuan ini harus disajikan sebagai konfirmasi Rao dkk. (2023) pada protokol bebas kebocoran.

### 2. Mixup memperbaiki kalibrasi, dan komponen label lunaknya berperan besar: **sudah diketahui**
Thulasidasan, S., Chennupati, G., Bilmes, J., Bhattacharya, T., & Michalak, S. (2019). On mixup training: Improved calibration and predictive uncertainty for deep neural networks. *Advances in Neural Information Processing Systems, 32*. https://arxiv.org/abs/1905.11001
- Ini sudah dikutip di naskah sebagai [11].
- Abstraknya menyebut bahwa sekadar mencampur fitur tidak memberi manfaat kalibrasi yang sama; *label smoothing* yang tersirat dalam mixup berperan besar.
- **Dampak bagi naskah:** inilah alasan A0-LS (*label smoothing*) wajib menjadi pembanding (eksperimen 10).

### 3. Pelatihan yang menekan *overconfidence* mempersempit ruang perbaikan kalibrasi pasca-latih: **sudah diketahui (umum)**
Wang, D.-B., Feng, L., & Zhang, M.-L. (2021). Rethinking calibration of deep neural networks: Do not be afraid of overconfidence. *Advances in Neural Information Processing Systems, 34*. https://proceedings.nips.cc/paper_files/paper/2021/file/61f3a6dbc9120ea78ef75544826c814e-Paper.pdf
- Menurut abstraknya, *overconfidence* tidak merugikan kalibrasi akhir bila kalibrasi pasca-latih diizinkan. Penalti atas keluaran yang terlalu yakin justru mempersempit ruang perbaikan pada tahap pasca-latih.
- Penulis menyarankan pelatihan dan kalibrasi pasca-latih dipandang sebagai satu kerangka.
- **Dampak bagi naskah:** gagasan inti naskah, bahwa regularisasi saat latih dan penyetelan pasca-latih saling berinteraksi, **sudah dikemukakan secara umum**. Bedanya, Wang dkk. membahas *kalibrasi* (*temperature scaling*), sedangkan naskah membahas *keputusan* (bias per kelas untuk BACC) pada data timpang.

### 4. *Temperature scaling* pada dermoskopi: **sudah diteliti**, tanpa CutMix
McKenna, S. J., & Carse, J. (2024). Calibrating where it matters: Constrained temperature scaling. arXiv:2406.11456. https://arxiv.org/abs/2406.11456
- Menurut abstraknya, *temperature scaling* diterapkan pada CNN yang dilatih dengan dermoskopi ISIC 2019, dan galat kalibrasi turun.
- Tidak ada pembanding mixup atau CutMix menurut hasil penelusuran. Nama penulis dan tahun **perlu dicek ulang** di halaman arXiv sebelum dikutip.

## Kesimpulan untuk klaim kebaruan
| Klaim di naskah FP v1 | Status setelah penelusuran |
|---|---|
| CutMix memperbaiki kalibrasi pada lesi kulit | **Bukan baru** (Rao dkk., 2023). Sajikan sebagai konfirmasi. |
| Regularisasi saat latih berinteraksi dengan perbaikan pasca-latih | **Bukan baru secara umum** (Wang dkk., 2021, untuk kalibrasi). |
| Penyetelan **bias keputusan per kelas** (untuk BACC) menjadi tidak berguna, bahkan merugikan, setelah CutMix, pada data timpang dengan *logit-adjusted loss* dan evaluasi bebas kebocoran | Tidak ditemukan padanannya dalam penelusuran ini. **Kemungkinan kontribusi**, tetapi penelusurannya belum sistematis. |
| Perbandingan terkontrol 3 tuas (modul, pasca-latih, regularisasi) dengan hipotesis dibekukan dan uji eksternal | Nilainya terutama metodologis (replikasi yang ketat), bukan temuan baru. |

**Rumusan kontribusi yang aman:** "Kami mengonfirmasi, di bawah protokol bebas kebocoran dengan hipotesis yang dibekukan, bahwa CutMix memperbaiki BACC dan kalibrasi (sejalan dengan Rao dkk., 2023). Kami juga menunjukkan bahwa pada model *logit-adjusted*, penyetelan bias per kelas pasca-latih tidak lagi menambah BACC setelah CutMix. Ini perluasan argumen Wang dkk. (2021) dari kalibrasi ke keputusan pada data timpang."

## Langkah lanjutan
- Membaca teks penuh Rao dkk. (2023): dataset kulit yang dipakai, ukuran efeknya, dan apakah ada protokol per lesi.
- Penelusuran sistematis (Scopus/Google Scholar) dengan kata kunci "post-hoc threshold / bias adjustment" + "mixup / cutmix" + "class imbalance" untuk memastikan klaim interaksi keputusan belum diteliti.
- Memeriksa apakah ada studi "logit adjustment + mixup" pada data *long-tailed* umum (CIFAR-LT, ImageNet-LT) yang sudah menunjukkan pola serupa.
