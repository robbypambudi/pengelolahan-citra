# Perbaiki saat Melatih, Bukan Sesudahnya: Regularisasi Pelatihan versus Penyetelan Keputusan Pasca-Latih pada Klasifikasi Lesi Kulit Dermoskopi dengan Evaluasi Bebas Kebocoran

*Fix It in Training, Not After: Training Regularization versus Post-hoc Decision Tuning for Dermoscopic Skin Lesion Classification under Leakage-Free Evaluation*

**Robby Ulung Pambudi**
Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia
[email penulis]

**Kata kunci:** klasifikasi lesi kulit; HAM10000; ketidakseimbangan kelas; CutMix; kalibrasi; kebocoran data

---

## Abstrak
**Latar belakang.** Banyak studi klasifikasi lesi kulit pada HAM10000 melaporkan akurasi di atas 95%. Angka tersebut sering dihasilkan oleh protokol evaluasi yang bocor. Pada data yang sangat timpang, peningkatan kinerja biasanya dikejar dengan modul arsitektur tambahan atau dengan menyetel keputusan setelah pelatihan.

**Tujuan.** Penelitian ini membandingkan tiga tuas perbaikan di bawah protokol evaluasi yang bersih: (a) modul arsitektur, (b) penyetelan bias per kelas pasca-latih, dan (c) regularisasi pelatihan.

**Metode.** MobileNetV3-Large dilatih dengan *logit-adjusted loss* pada split StratifiedGroupKFold per lesi. Duplikat lintas `lesion_id` digabung lebih dulu (27 pasangan; 7.470 → 7.445 grup). Hipotesis dibekukan sebelum setiap run konfirmasi. Uji statistik memakai *corrected resampled t-test* dengan koreksi Holm dan ambang efek minimum (SESOI) 2 poin akurasi seimbang (BACC). Keunggulan yang ditemukan diuji ulang terhadap *baseline* yang disetel lebih baik dan *backbone* kedua (ResNet-50), lalu sekali pada data eksternal ISIC 2018 Test dengan *bootstrap* berstrata.

**Hasil.**
- Dari 16 varian modul arsitektur, tidak ada yang mengungguli *baseline*.
- Pada konfirmasi internal (10 fold), CutMix dengan keputusan argmax menaikkan BACC dari 0,733 menjadi 0,765 (+3,18 poin; p_holm = 0,013). CutMix juga mengungguli *baseline* yang disetel biasnya (+2,46 poin; p_holm = 0,015).
- Penyetelan bias justru menurunkan BACC model CutMix.
- Keunggulan CutMix bertahan terhadap *baseline* dengan *early stopping* (+6,25 poin) dan *label smoothing* (+5,25 poin).
- Pada uji eksternal sekali di ISIC 2018 Test (1.512 citra; 3 seed), CutMix mengungguli *baseline* +5,13 poin BACC (CI 95% [+2,42; +7,94]; 0,775 vs 0,724). CutMix juga mengungguli ketiga *baseline* kuat (+4,29 hingga +7,58 poin).
- CutMix terkalibrasi tanpa koreksi pasca-latih (ECE 0,028). *Temperature scaling* dapat menyamai kalibrasi itu pada *baseline*.
- Efeknya tidak terkonfirmasi pada ResNet-50 (+1,71 poin; CI memuat nol).
- Harga yang dibayar: F1 makro lebih rendah akibat turunnya presisi kelas minor.

**Kesimpulan.** Pada data dermoskopi yang timpang, memperbaiki cara melatih lebih efektif daripada menambah modul atau menambal keputusan sesudah latih. Temuan ini bertahan pada citra baru, tetapi baru terbukti untuk MobileNetV3-Large.

---

## 1. Pendahuluan
Kanker kulit, terutama melanoma, lebih mudah ditangani bila terdeteksi dini. Klasifikasi otomatis citra dermoskopi karena itu banyak diteliti, dan HAM10000 menjadi salah satu dataset acuannya: 10.015 citra, tujuh kelas diagnosis [1]. Sejumlah studi melaporkan akurasi sangat tinggi pada dataset ini. Shetty dkk. [2] melaporkan 95,18%, tetapi angka itu adalah akurasi latih; akurasi ujinya 86,43%. Lilhore dkk. [3] melaporkan 98,86%. Sebagai pembanding, model terbaik pada data uji resmi tantangan ISIC 2018 mencapai akurasi seimbang (*balanced accuracy*, BACC) 0,885 [4].

Selisih sebesar itu sebagian besar berasal dari **protokol evaluasi yang bocor**:
- data dibagi per citra, bukan per lesi;
- augmentasi dilakukan sebelum data dibagi;
- pengujian dilakukan pada distribusi yang diseimbangkan secara buatan.

Masalah ini sudah dikenal [5]. Replikasi kami atas pipeline Shetty dkk. memperlihatkan besarnya. Karena augmentasi *flip* dilakukan sebelum pembagian data, 78,6% citra uji pada pipeline *machine learning* dan 83,6% pada pipeline CNN memiliki kembaran di data latih. Akurasi latih CNN tereplikasi pada 95,42%.

Bila protokolnya sudah dibersihkan, masalah berikutnya adalah **ketidakseimbangan kelas**. Sekitar 67% citra HAM10000 adalah nevus [1], sehingga model cenderung melewatkan kelas kecil, termasuk melanoma. Ada tiga cara umum untuk memperbaikinya:
1. **Menambah modul arsitektur**, misalnya *attention*, *pooling* berpanduan lesi, atau modifikasi blok seperti pada [3].
2. **Menyetel keputusan setelah pelatihan.** Ambang atau bias per kelas digeser memakai data validasi.
3. **Memperbaiki cara melatih**, misalnya dengan *loss* yang memperhitungkan prior kelas [6] atau regularisasi seperti Mixup [7], CutMix [8], dan *stochastic depth* [9].

Ketiga cara ini sering digabung, dengan anggapan efeknya saling menambah. Padahal jaringan modern diketahui cenderung **terlalu percaya diri** (*overconfident*) [10]. Pelatihan dengan Mixup diketahui memperbaiki kalibrasi, terutama lewat komponen label lunaknya [11]. Pada citra medis, termasuk citra kulit, CutMix dilaporkan memberi perbaikan kalibrasi terbesar di antara augmentasi pencampuran [17]. Wang dkk. [18] menunjukkan bahwa pelatihan yang menekan *overconfidence* justru mempersempit ruang perbaikan **kalibrasi** pasca-latih, sehingga keduanya perlu dipandang sebagai satu kerangka.

Yang belum kami temukan dalam penelusuran adalah perluasan argumen tersebut ke **keputusan** pasca-latih, yaitu bias per kelas yang dicari untuk memaksimalkan BACC, pada data timpang yang dilatih dengan *logit-adjusted loss*, dengan evaluasi bebas kebocoran dan uji eksternal. Penelusuran kami belum sistematis, jadi klaim ini kami ajukan dengan hati-hati.

Artikel ini melaporkan dua belas eksperimen bertahap (00–11) dengan kontribusi sebagai berikut:
1. Perbandingan terkontrol tiga tuas perbaikan pada *backbone*, protokol, dan anggaran tuning yang sama. Tidak ada bukti peningkatan dari 16 varian modul arsitektur.
2. Konfirmasi dengan hipotesis yang dikunci sebelum run: regularisasi CutMix menggantikan, bukan melengkapi, penyetelan bias pasca-latih. Hasil ini sejalan dengan [17], [18] dan memperluasnya dari kalibrasi ke keputusan.
3. Uji tandingan terhadap *baseline* yang disetel lebih baik (*early stopping*, *label smoothing*, *weight decay*), terhadap *backbone* kedua, dan uji eksternal sekali pada ISIC 2018 Test.
4. Penjelasan mekanisme melalui kurva loss validasi per epoch dan kalibrasi.
5. Protokol split yang membersihkan duplikat lintas `lesion_id`, beserta pengukuran dampaknya.

## 2. Metode

### 2.1 Data dan protokol pembagian
Data yang dipakai adalah HAM10000 (ISIC 2018 Task 3 *Training*) beserta metadata `lesion_id` [1]: 10.015 citra, 7.470 lesi, dan tujuh kelas (akiec, bcc, bkl, df, mel, nv, vasc). Alur protokol ditunjukkan pada Gambar 1.

**Penggabungan duplikat.** Citra dari lesi yang sama kadang tercatat dengan `lesion_id` berbeda. Duplikat seperti ini dapat bocor ke fold latih dan fold uji sekaligus. Deteksinya dilakukan bertahap:
1. Kandidat pasangan dikumpulkan dari dua sumber:
   - 10 tetangga terdekat *embedding* MobileNetV3 ImageNet yang invarian terhadap rotasi dan cermin;
   - pasangan dengan *perceptual hash* (pHash) ≤ 12 dan korelasi silang ternormalisasi ≥ 0,90.
2. Setiap kandidat diverifikasi geometrinya dengan SIFT + RANSAC [12]. Titik kunci dibatasi di dalam *mask* lesi.
3. Kandidat dengan ≥ 12 *inlier* (127 pasangan) ditinjau secara visual.

Pasangan yang dinyatakan duplikat digabung ke satu grup dengan *union-find*, menghasilkan split **v1** (7.445 grup).

**Pembagian data.** Data dibagi dengan StratifiedGroupKFold 5 fold (berstrata kelas, berkelompok per grup lesi). Pembagian diulang dengan beberapa *seed* (ulangan). Dari setiap porsi latih, 10% grup dipisahkan sebagai **validasi dalam**. Validasi dalam dipakai untuk penyetelan bias dan pemantauan, sedangkan fold uji tidak pernah dipakai untuk memilih apa pun.

![Gambar 1](gambar/gambar1_alur_protokol.png)
**Gambar 1.** Alur protokol evaluasi.

### 2.2 Model dasar dan pelatihan
*Baseline* (A0) adalah MobileNetV3-Large [13] dengan bobot pralatih ImageNet; lapisan klasifikasinya diganti dengan 7 keluaran. Rincian pelatihan:
- **Input.** Citra di-*cache* pada 256 px, lalu diubah menjadi 224 px.
- **Augmentasi:** rotasi bebas, *flip*, skala 0,8–1, geser ±10%, serta kecerahan dan kontras ±10%.
- **Optimasi:** AdamW (laju belajar 3×10⁻⁴, *weight decay* 10⁻⁴) dengan *warmup* 1 epoch dan jadwal kosinus.
- **Durasi:** 20 epoch, *batch* 64, presisi campuran bfloat16, pada satu GPU RTX 3080 Ti.

Ketidakseimbangan kelas ditangani di dalam *loss* dengan *logit adjustment* [6]:

$$\mathcal{L} = -\log \frac{\exp(z_y + \tau \log \pi_y)}{\sum_k \exp(z_k + \tau \log \pi_k)}, \quad \tau = 1, \tag{1}$$

dengan $z$ logit model dan $\pi$ prior kelas dari data latih. Strategi ini terpilih paling baik menurut validasi dalam di antara tujuh strategi penanganan ketimpangan yang kami bandingkan, antara lain bobot kelas, *sampler* seimbang, dan *focal loss* (eksperimen 02).

*Seed* pelatihan ditetapkan per ulangan dan fold. Pipeline bersifat deterministik: A0 menghasilkan BACC identik di empat eksperimen berbeda.

### 2.3 Tiga tuas perbaikan
**(a) Modul arsitektur.** Ada 16 varian yang diuji, semuanya ditambahkan pada A0 dengan inisialisasi identitas atau gerbang nol:
- lapisan input terlatih untuk *color constancy* dan pelemahan rambut;
- *pooling* lesi–kulit sekitar berpanduan *mask* Otsu, dengan berbagai letak blok dan lebar cincin;
- modul *attention* CBAM dan *coordinate attention* di akhir dan di dalam blok;
- modifikasi blok ala Lilhore dkk. [3].

**(b) Penyetelan bias pasca-latih (+bias_val).** Setelah model dilatih, ditambahkan bias $b_k$ pada log-probabilitas setiap kelas:

$$\hat{y} = \arg\max_k \left(\log p_k + b_k\right). \tag{2}$$

Nilai $b$ dicari dengan *coordinate ascent* (grid −3…3, langkah 0,1, 3 putaran) untuk memaksimalkan BACC pada validasi dalam, lalu diterapkan tanpa perubahan ke fold uji. Keputusan tanpa bias disebut **argmax**.

**(c) Regularisasi pelatihan.** Tiga teknik diuji:
- **Mixup** [7] dengan α = 0,2;
- **CutMix** [8] dengan α = 1,0: sebuah kotak acak dari citra lain ditempel, dan target dicampur sebanding dengan luas kotak;
- ***Stochastic depth*** [9]: peluang *drop* setiap blok residual naik linear sampai 0,2.

Semua hiperparameter memakai nilai bawaan literatur dan **tidak dituning**.

**(d) *Baseline* yang disetel lebih baik** (eksperimen 10). Pembanding ini diperlukan untuk memastikan keunggulan regularisasi tidak sekadar mencerminkan A0 yang kurang disetel:
- **A0-ES:** *early stopping*; bobot dipulihkan ke epoch dengan NLL *logit-adjusted* validasi dalam terendah;
- **A0-LS:** *label smoothing* ε = 0,1 [19];
- **A0-WD:** *weight decay* 0,5. Nilai 0,05 ditolak saat uji jalan karena lr × wd terlalu kecil untuk berefek.

***Backbone* kedua:** ResNet-50 [20] dengan bobot ImageNet, tanpa dan dengan CutMix, memakai pengaturan latih yang sama.

### 2.4 Rancangan eksperimen bertahap
Eksperimen dijalankan berurutan (Tabel 1). Setiap eksperimen konfirmasi memakai **partisi fold baru**, dan hipotesis serta aturan keputusannya di-*commit* ke git sebelum run penuh. Partisi split v1 hampir tidak beririsan dengan v0 (*adjusted Rand index* antar-penempatan fold ≤ 0,0004).

Meski begitu, semua partisi internal memakai **10.015 citra yang sama**, dan setiap citra sudah pernah menjadi data uji di eksperimen sebelumnya. Partisi baru mengurangi pengaruh kebetulan satu pembagian data, tetapi bukan data yang belum pernah dilihat. Satu-satunya data yang belum pernah dipakai adalah ISIC 2018 Task 3 Test (eksperimen 11).

**Tabel 1.** Ringkasan eksperimen.

| Eksp. | Tujuan | Split | Fold uji | Peran |
|---|---|---|---|---|
| 01, 03, 04 | Tuas (a): 16 modul arsitektur | v0 seed 0 | 5 | uji hipotesis arsitektur |
| 02 | Strategi ketimpangan + tuas (b) | v0 seed 0 | 5 | menetapkan *loss* dan +bias_val |
| 05 | Tuas (c): regularisasi | v0 seed 0 | 5 | eksploratif (pembangkit hipotesis) |
| 06 | Konfirmasi 1 | v0 seed 1–2 | 10 | uji hipotesis yang dibekukan |
| 07 | Penggabungan duplikat | v0 → v1 | – | membersihkan split |
| 08 | Konfirmasi 2 + loss validasi per epoch | v1 seed 1–2 | 10 | uji hipotesis yang dibekukan |
| 09 | Analisis ulang (rasio uji-t, ECE prior, TOST) | – | – | eksploratif, tanpa melatih |
| 10 | *Baseline* kuat + ResNet-50 | v1 seed 1–2 | 10 | uji hipotesis yang dibekukan |
| 11 | Uji eksternal ISIC 2018 Test | HAM10000 penuh → uji 1.512 | 1 | uji hipotesis yang dibekukan, sekali |

Hipotesis eksperimen 06 dan 08 adalah sebagai berikut:
- **H1:** BACC X|argmax > A0|argmax, untuk X ∈ {Mixup, *stochastic depth*, CutMix}.
- **H2:** BACC X|argmax > A0|+bias_val, untuk X yang sama.
- **H3** (hanya eksperimen 08): CutMix|argmax > A0|argmax, sebagai uji tunggal.
- **H4** (eksperimen 10; Holm atas 3): CutMix|argmax > X|argmax, untuk X ∈ {A0-ES, A0-LS, A0-WD}.
- **H5** (eksperimen 10; Holm atas 3): X|argmax > A0|argmax, untuk X yang sama.
- **H6** (eksperimen 10): ResNet-50 + CutMix > ResNet-50 polos (argmax).
- **X1–X4** (eksperimen 11, data eksternal): X1 = H1 untuk CutMix, X2 = H2 untuk CutMix, X3 = H4, X4 = H6.

Kombinasi CutMix + *stochastic depth* dilaporkan sebagai eksploratif.

### 2.5 Metrik
**Metrik utama** adalah BACC, yaitu rata-rata *recall* per kelas dan metrik resmi ISIC 2018 Task 3 [4]:

$$\text{BACC} = \frac{1}{K}\sum_{k=1}^{K} \frac{TP_k}{TP_k + FN_k}. \tag{3}$$

**Metrik sekunder:** F1 makro, presisi makro, koefisien korelasi Matthews (MCC), AUROC makro, sensitivitas melanoma (pada argmax dan pada spesifisitas 80%), *log loss*, serta *expected calibration error* (ECE, 15 bin) [10]:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{akurasi}(B_m) - \text{keyakinan}(B_m) \right|. \tag{4}$$

Model *logit-adjusted* menghasilkan probabilitas softmax(z) yang memodelkan prior **seimbang**, bukan prior data uji yang timpang. ECE pada probabilitas ini bisa mencampur pergeseran prior dengan miskalibrasi. Karena itu kalibrasi juga dilaporkan pada probabilitas **prior-latih**, $q_k \propto \text{softmax}(z)_k \, \pi_k$, dan setelah ***temperature scaling*** [10] dengan suhu yang dipilih pada validasi dalam.

### 2.6 Analisis statistik
Selisih BACC per fold dianalisis dengan ***corrected resampled t-test*** [14]. Uji ini mengoreksi korelasi antar-fold yang berbagi data latih:

$$t = \frac{\bar{d}}{\sqrt{\left(\frac{1}{k} + \frac{n_{uji}}{n_{latih}}\right) s_d^2}}, \tag{5}$$

dengan $k = 10$ fold dan rasio uji/latih $n_{uji}/n_{latih}$. Eksperimen 05–08 memakai 0,25, karena validasi dalam dihitung sebagai bagian dari data latih. Mulai eksperimen 10 dipakai versi konservatif 0,278, karena model hanya belajar dari porsi latih tanpa validasi dalam. Analisis ulang (eksperimen 09) menunjukkan tidak ada putusan eksperimen 06/08 yang berubah dengan rasio konservatif.

Perbandingan ganda dikoreksi dengan metode Holm [15] per keluarga hipotesis. Sebuah hipotesis dinyatakan **didukung** bila dua syarat terpenuhi sekaligus:
- selisih rata-rata ≥ SESOI 2 poin BACC;
- p_holm < 0,05.

Uji untuk metrik sekunder ditambahkan setelah hasil utama dilihat, sehingga diperlakukan sebagai **eksploratif**.

**Uji ekuivalensi.** Untuk klaim "tidak lebih baik", dipakai TOST [21] dengan batas ±SESOI pada *standard error* yang sama. Sebuah varian dinyatakan **setara** bila CI 90% selisihnya berada di dalam ±2 poin.

**Uji eksternal** (eksperimen 11). Setiap varian dilatih pada seluruh HAM10000 dikurangi validasi dalam 10% per grup, dengan 3 seed, lalu dievaluasi **sekali** pada 1.512 citra ISIC 2018 Task 3 Test [4].
- Statistik setiap varian adalah rata-rata BACC atas 3 seed.
- Selisih antar-varian diuji dengan *bootstrap* berpasangan atas citra uji [22], berstrata per kelas, B = 10.000.
- Aturan keputusannya sama (Δ ≥ 2 poin dan p < 0,05).
- Sebelum pelatihan, citra uji dicek tumpang tindihnya dengan HAM10000 memakai metode penggabungan duplikat di atas (SIFT ≥ 25 *inlier*). Analisis sensitivitas mengulang uji tanpa citra yang tumpang tindih.

## 3. Hasil dan Pembahasan

### 3.1 Modul arsitektur tidak mengungguli *baseline*
**Tidak ada bukti** bahwa satu pun dari 16 varian modul mengungguli A0 (Tabel 2). Hasil ini **bukan** bukti kesetaraan. Uji ekuivalensi TOST (±2 poin, eksperimen 09) hanya menyatakan 3 varian setara dengan A0 (A3-b6-r16, CBAM-akhir, CBAM-blok). Satu varian lebih buruk secara bermakna tanpa koreksi ganda (blok ala Lilhore, −1,84 poin), dan 12 varian lainnya tak tentu karena CI 90%-nya masih memuat efek ±2 poin.
- Penambahan *pooling* lesi–kulit sekitar membuat cabang modul aktif (gerbang 0,2–0,46), tetapi tidak meningkatkan BACC.
- Praproses tetap (*color constancy* dan penghapusan rambut pada kekuatan penuh) bahkan menurunkan BACC sebesar 3,52 poin.

Uji jalan pintas memberi temuan penting: model yang lesinya ditutup (hanya melihat kulit sekitar) masih mencapai BACC 0,479, jauh di atas tingkat peluang (0,143). Ini sejalan dengan bias latar pada dataset lesi kulit [16].

Pada semua varian, loss latih turun hingga ±0,02 sementara BACC validasi memuncak di epoch 10–12. Kami menyimpulkan bahwa **hambatan utamanya adalah generalisasi, bukan kapasitas arsitektur.**

**Tabel 2.** Selisih BACC uji modul arsitektur terhadap A0 (split v0 seed 0, 5 fold; dalam poin).

| Eksp. | Kelompok modul | Varian | Δ terbaik | Δ terburuk | Fold positif (terbaik) |
|---|---|---|---|---|---|
| 01 | *color constancy*, rambut, *pooling* lesi, blok ala Lilhore | 7 | −0,25 | −3,52 | – |
| 03 | *pooling* lesi–kulit sekitar (letak/lebar) | 5 | −0,16 | −2,19 | 3/5 |
| 04 | CBAM, *coordinate attention* | 4 | −0,15 | −2,18 | 2/5 |

Keterangan Tabel 2: eksperimen 01 dilatih dengan bobot kelas penuh dan diukur pada keputusan argmax. Eksperimen 03–04 memakai *logit-adjusted loss* dan diukur pada keputusan +bias_val. Tidak ada selisih yang bermakna setelah koreksi Holm.

### 3.2 Penyetelan bias menolong *baseline*, tetapi merugikan model yang diregularisasi
Pada eksperimen 02, +bias_val menaikkan BACC A0 dari 0,7388 menjadi 0,7522 (+2,21 poin terhadap pembanding bobot penuh; positif di 5/5 fold; p_holm = 0,022). Konfigurasi ini menjadi *pipeline* terbaik sampai eksperimen 04.

Eksperimen 05 menemukan pola sebaliknya pada model yang diregularisasi:
- **Dengan keputusan argmax**, Mixup, *stochastic depth*, dan CutMix mengungguli A0 di 5/5 fold (+3,38; +2,85; +2,61 poin).
- **Setelah +bias_val**, BACC ketiganya justru turun (−1,94; −1,96; −0,21 poin).
- **Kalibrasi** berbeda jauh: ECE A0 0,108, sedangkan CutMix 0,019.

Temuan ini muncul setelah data dilihat. Karena itu temuan ini tidak diklaim di sini, melainkan diuji sebagai hipotesis yang dibekukan di eksperimen 06 dan 08.

### 3.3 Duplikat lintas `lesion_id`
**pHash saja tidak dapat membedakan duplikat.** Median jarak pHash antar-citra lesi yang sama adalah 22, sementara pada ambang ≤ 4 terdapat 2.081 pasangan lesi-beda dan hanya 113 pasangan lesi-sama.

**Verifikasi bertahap lebih andal:**
- Verifikasi SIFT memisahkan kontrol positif (1.915 dari 3.207 pasangan lesi-sama dengan ≥ 12 *inlier*) dari kontrol negatif (9 dari 5.000 pasangan acak).
- Dari 127 kandidat yang ditinjau, 27 dinyatakan duplikat, 3 ragu, dan 97 bukan. Semua pasangan duplikat berlabel diagnosis sama.

Pada split v0, 19–24 dari 27 pasangan duplikat terpisah ke fold berbeda (Tabel 3); pada split v1 tidak ada.

**Tabel 3.** Pasangan duplikat yang bocor antar-fold.

| Seed split | v0 | v1 |
|---|---|---|
| 0 | 20/27 | 0/27 |
| 1 | 24/27 | 0/27 |
| 2 | 19/27 | 0/27 |

### 3.4 Konfirmasi: CutMix menggantikan penyetelan bias
**Eksperimen 06** (split v0 seed 1–2) gagal tipis memenuhi aturan keputusan. CutMix unggul +3,82 poin atas A0 argmax (9/10 fold), tetapi p_holm = 0,056.

**Eksperimen 08** dirancang **setelah** eksperimen 06 gagal, dengan hipotesis yang sama ditambah H3. Eksperimen ini dijalankan pada partisi baru (split v1, bersih dari duplikat) dari citra yang sama, dan memberikan hasil pada Tabel 4 dan Tabel 5:
- CutMix|argmax mengungguli A0|argmax sebesar **+3,18 poin** (p_holm = 0,013; positif di 9/10 fold).
- CutMix|argmax juga mengungguli A0|+bias_val sebesar **+2,46 poin** (p_holm = 0,015; positif di **10/10** fold).
- **H1, H2, dan H3 didukung untuk CutMix.**
- Mixup dan *stochastic depth* memberi selisih ±2,1 poin di H1 yang tidak bermakna.

Gambar 2 menunjukkan bahwa keunggulan CutMix muncul di ketiga partisi (+2,61; +3,82; +3,18 poin). Fold eksperimen 06 dan 08 tidak digabung, sesuai aturan yang dibekukan.

Karena konfirmasi kedua dijalankan setelah konfirmasi pertama gagal, peluang total bahwa "setidaknya satu konfirmasi lolos" melebihi 5%. Bila kedua konfirmasi diperlakukan sebagai satu keluarga dengan Bonferroni (α = 0,025 per eksperimen), H1 dan H2 eksperimen 08 tetap lolos: p_holm 0,013 dan 0,015, atau 0,017 dan 0,019 dengan rasio konservatif. Ketiga partisi memakai citra yang sama, sehingga **tidak independen**. Bukti dari data baru hanya datang dari uji eksternal (Subbab 3.8).

**Tabel 4.** Kinerja uji eksperimen 08 (split v1, 10 fold; rata-rata ± SD untuk BACC). Metrik selain BACC dihitung pada keputusan argmax.

| Varian | BACC argmax | BACC +bias_val | F1 makro | MCC | AUROC makro | ECE | Sens. mel argmax / +bias_val (%) | Sens. mel @ spes. 80% (%) |
|---|---|---|---|---|---|---|---|---|
| A0 | 0,7331 ± 0,0193 | 0,7403 ± 0,0249 | **0,6938** | **0,6735** | 0,9592 | 0,1098 | 52,3 / 60,8 | 83,4 |
| Mixup | 0,7543 ± 0,0239 | 0,7476 ± 0,0228 | 0,6516 | 0,6503 | 0,9406 | 0,0721 | 54,7 / 64,7 | 81,1 |
| *Stochastic depth* | 0,7548 ± 0,0204 | 0,7386 ± 0,0295 | 0,6845 | 0,6723 | **0,9643** | 0,0781 | 55,2 / **69,7** | 83,6 |
| **CutMix** | **0,7649 ± 0,0254** | 0,7439 ± 0,0244 | 0,6603 | 0,6617 | 0,9639 | **0,0265** | **57,5** / 68,5 | **84,8** |
| CutMix + SD | 0,7624 ± 0,0181 | 0,7432 ± 0,0301 | 0,6299 | 0,6372 | 0,9599 | 0,0315 | 54,7 / 67,5 | 82,0 |

**Tabel 5.** Uji hipotesis eksperimen 08 (*corrected resampled t-test*; SESOI 2 poin).

| Perbandingan | Δ BACC (poin) | Fold + | p | p_holm | Putusan |
|---|---|---|---|---|---|
| H1 Mixup − A0 (argmax) | +2,11 | 9/10 | 0,124 | 0,184 | tidak didukung |
| H1 *Stoch. depth* − A0 (argmax) | +2,17 | 9/10 | 0,092 | 0,184 | tidak didukung |
| **H1 CutMix − A0 (argmax)** | **+3,18** | 9/10 | 0,004 | **0,013** | **didukung** |
| H2 Mixup argmax − A0 +bias_val | +1,39 | 6/10 | 0,303 | 0,383 | tidak didukung |
| H2 *Stoch. depth* argmax − A0 +bias_val | +1,45 | 7/10 | 0,192 | 0,383 | tidak didukung |
| **H2 CutMix argmax − A0 +bias_val** | **+2,46** | 10/10 | 0,005 | **0,015** | **didukung** |
| **H3 CutMix − A0 (argmax)** | **+3,18** | 9/10 | **0,004** | – | **didukung** |
| Eksploratif: CutMix+SD − A0 (argmax) | +2,92 | 10/10 | 0,008 | – | tanpa klaim |

![Gambar 2](gambar/gambar2_delta_per_fold.png)
**Gambar 2.** Selisih BACC uji per fold, CutMix − A0 (keduanya argmax), pada tiga partisi fold yang berbeda dari citra yang sama. Garis hitam adalah rata-rata; garis putus-putus adalah SESOI.

**Dampak penggabungan duplikat.** Dibanding eksperimen 06 (split v0), rata-rata BACC argmax semua varian di eksperimen 08 bergeser kurang dari 1 poin (−0,86 sampai +0,16 poin). Kebocoran duplikat di split v0 tidak tampak menggelembungkan hasil secara berarti. Namun perbandingan ini hanya deskriptif, karena partisi fold-nya berbeda.

### 3.5 Mekanisme: *baseline* menjadi terlalu percaya diri
Kurva loss validasi per epoch (Gambar 3) menunjukkan perbedaan perilaku yang jelas:
- **A0:** loss validasi mencapai minimum di sekitar epoch 5 (median 10 run), lalu naik rata-rata 0,15 hingga epoch 20. Pada saat yang sama, BACC validasinya masih membaik hingga sekitar epoch 13, dan loss latihnya mendekati nol. Model makin yakin, termasuk pada prediksi yang salah.
- **CutMix:** loss validasi terus turun hingga epoch 19, dan selisih nilai akhir terhadap minimum hanya ±0,005.
- **Ukuran kalibrasi** sejalan: ECE CutMix 0,0265 vs A0 0,1098, dan *log loss* 0,5416 vs 0,7497.
- **Bukan artefak prior.** Setelah prior latih dikembalikan ($q \propto p \cdot \pi$, eksperimen 09), ECE A0 tetap 0,1119 dan CutMix 0,0355; *log loss* A0 0,7581 vs CutMix 0,4686.

Temuan ini memberi penjelasan atas interaksi di Subbab 3.2. Penyetelan bias mengoreksi probabilitas A0 yang miskalibrasi, sehingga BACC naik. Pada model CutMix yang sudah terkalibrasi, bias yang dicari pada validasi dalam yang kecil (±10% grup; kelas terkecil hanya sekitar sepuluh citra) lebih banyak menambah derau daripada koreksi. Penafsiran ini konsisten dengan data, tetapi belum diuji secara langsung. Subbab 3.7 menunjukkan bahwa *temperature scaling* menyamakan ECE semua varian, sehingga keunggulan kalibrasi CutMix harus dibaca sebagai "terkalibrasi tanpa koreksi pasca-latih", bukan "lebih terkalibrasi daripada model yang dikoreksi".

![Gambar 3](gambar/gambar3_kurva_validasi.png)
**Gambar 3.** Rata-rata 10 run per varian pada validasi dalam eksperimen 08: (a) loss validasi (NLL softmax); (b) BACC validasi (argmax).

### 3.6 Harga yang dibayar: presisi kelas minor
Kenaikan BACC CutMix tidak gratis. Dibanding A0|argmax (analisis eksploratif, Tabel 6):
- F1 makro CutMix lebih rendah 3,35 poin (0/10 fold positif; p = 0,002);
- presisi makronya lebih rendah 6,01 poin;
- MCC tidak berbeda bermakna (−1,19 poin; p = 0,211).

Sebaliknya, terhadap A0|+bias_val, CutMix tidak kalah di metrik mana pun yang diuji, dan unggul pada MCC (+3,91 poin; 10/10 fold; p = 0,018).

**Tabel 6.** Uji eksploratif metrik sekunder untuk CutMix|argmax (selisih dalam poin; untuk ECE dan *log loss*, nilai negatif berarti lebih baik).

| Metrik | vs A0 argmax: Δ (fold +, p) | vs A0 +bias_val: Δ (fold +, p) |
|---|---|---|
| BACC | +3,18 (9/10; 0,004) | +2,46 (10/10; 0,005) |
| F1 makro | −3,35 (0/10; 0,002) | +2,52 (7/10; 0,235) |
| MCC | −1,19 (2/10; 0,211) | +3,91 (10/10; 0,018) |
| Presisi makro | −6,01 (0/10; < 0,001) | +0,71 (5/10; 0,773) |
| ECE | −8,34 (0/10; < 0,001) | −10,31 (0/10; < 0,001) |
| *Log loss* | −20,81 (0/10; < 0,001) | −41,35 (0/10; < 0,001) |

Matriks konfusi (Gambar 4) memperlihatkan sumber *trade-off* tersebut. CutMix membuat model lebih berani memilih kelas kecil:
- ***Recall*** **naik** pada akiec (67,7% → 74,2%), df (69,1% → 79,1%), vasc (88,0% → 93,0%), dan mel (52,3% → 57,5%).
- **Presisi turun**, misalnya pada df (0,49 → 0,33).
- ***Recall*** **nv turun** (91,7% → 87,7%). Karena nv adalah kelas mayoritas, penurunan ini menekan akurasi biasa dan F1.

Dari sisi klinis, kesalahan paling berbahaya (melanoma diprediksi sebagai nevus) turun dari 28,1% (A0 argmax) menjadi 19,0% (CutMix), tetapi masih di atas A0 +bias_val (16,4%). AUROC makro CutMix tidak turun (0,9639 vs 0,9592), dan sensitivitas melanoma pada spesifisitas 80%-nya tertinggi (84,8%). Artinya, CutMix **tidak memperburuk kemampuan model mengurutkan kasus**; yang bergeser adalah titik keputusannya. Untuk skrining, sensitivitas melanoma yang lebih tinggi masih memerlukan pemilihan ambang khusus.

![Gambar 4](gambar/gambar4_matriks_konfusi.png)
**Gambar 4.** Matriks konfusi (% per baris, dibulatkan), gabungan 10 fold uji eksperimen 08: A0 argmax, A0 +bias_val, dan CutMix argmax.

### 3.7 Uji tandingan: *baseline* kuat dan *backbone* kedua
Kritik yang wajar atas Subbab 3.4: A0 dilatih 20 epoch tanpa pemilihan *checkpoint*, padahal loss validasinya minimum di sekitar epoch 5. Keunggulan CutMix bisa jadi hanya menunjukkan bahwa *baseline*-nya dibiarkan *overfit*. Eksperimen 10 menguji kritik ini pada 10 fold yang sama dengan eksperimen 08. A0 dan CutMix di eksperimen 10 menghasilkan BACC per fold yang identik dengan eksperimen 08 (selisih maksimum 0), jadi run-nya dapat diulang persis.

**Tabel 7.** Uji tandingan eksperimen 10 (keputusan argmax, 10 fold, rasio konservatif 0,278).

| Hipotesis | Perbandingan | Δ BACC (poin) | Fold + | p | p_holm | Putusan |
|---|---|---|---|---|---|---|
| H4 | CutMix − A0-ES (*early stopping*) | +6,25 | 10/10 | 0,006 | 0,012 | **didukung** |
| H4 | CutMix − A0-LS (*label smoothing* 0,1) | +5,25 | 10/10 | < 0,001 | 0,001 | **didukung** |
| H4 | CutMix − A0-WD (*weight decay* 0,5) | +2,70 | 10/10 | 0,063 | 0,063 | tidak didukung |
| H5 | A0-ES − A0 | −3,07 | 0/10 | 0,060 | 0,120 | tidak didukung |
| H5 | A0-LS − A0 | −2,07 | 0/10 | 0,019 | 0,057 | tidak didukung |
| H5 | A0-WD − A0 | +0,48 | 5/10 | 0,655 | 0,655 | tidak didukung |
| H6 | ResNet-50 + CutMix − ResNet-50 | +2,05 | 7/10 | 0,126 | – | tidak didukung |

Ada empat temuan:
- **A0 tidak terbukti kurang disetel.** *Early stopping* dan *label smoothing* justru menurunkan BACC argmax di 10/10 fold (BACC 0,702 dan 0,712 vs 0,733). *Weight decay* 0,5 tidak mengubah BACC (0,738).
- **Keunggulan CutMix bertahan terhadap dua dari tiga *baseline* kuat.** Terhadap *weight decay*, CutMix unggul di 10/10 fold (+2,70 poin), tetapi p = 0,063. Hasil ini bukan bukti kesetaraan. Kita hanya dapat menyatakan bahwa *weight decay* besar belum terbukti menyamai CutMix.
- **Pada ResNet-50, arah efeknya sama, tetapi tidak terkonfirmasi.** BACC naik dari 0,755 ke 0,776 (+2,05 poin; 7/10 fold; p = 0,126). Hiperparameter ResNet-50 tidak dituning ulang. Klaim utama karena itu dibatasi pada MobileNetV3-Large.
- ***Temperature scaling* (TS) menghapus keunggulan kalibrasi CutMix.** Suhu T dicari pada validasi dalam. Setelah TS, ECE semua varian turun ke 0,022–0,036; A0 + TS (0,022) bahkan sedikit di bawah CutMix (0,026). Yang membedakan CutMix adalah kebutuhan akan langkah ini: T optimal A0 sekitar 2,49, sedangkan CutMix 1,15. Artinya probabilitas CutMix sudah hampir terkalibrasi tanpa koreksi pasca-latih.

Temuan keempat mempersempit klaim di Subbab 3.5. CutMix tidak menghasilkan kalibrasi yang lebih baik daripada A0 + TS. Keunggulannya ada pada BACC argmax yang lebih tinggi **tanpa** memerlukan data validasi untuk menyetel bias atau suhu.

### 3.8 Uji eksternal pada ISIC 2018 Test
Semua bukti di atas berasal dari 10.015 citra yang sama. Eksperimen 11 menguji hipotesis yang sudah dibekukan **sekali** pada 1.512 citra ISIC 2018 Task 3 Test, yang tidak pernah dipakai sebelumnya. Distribusi kelasnya: akiec 43, bcc 93, bkl 217, df 44, mel 171, nv 909, vasc 35.

**Tumpang tindih.** Hanya 2 citra uji yang lolos ambang tumpang tindih dengan HAM10000 (≥ 25 *inlier*), dan 12 lainnya berstatus ragu. Pemeriksaan visual menunjukkan satu dari dua pasangan itu jelas lesi berbeda; kecocokannya kemungkinan dipicu tekstur rambut. Analisis sensitivitas tanpa 2 citra tersebut tidak mengubah putusan apa pun (selisih Δ ≤ 0,14 poin).

**Tabel 8.** Uji eksternal eksperimen 11 (rata-rata BACC atas 3 seed; CI 95% *bootstrap* berstrata, B = 10.000).

| Hipotesis | Perbandingan (argmax kecuali disebut) | Δ BACC (poin) | CI 95% | Seed + | p (p_holm) | Putusan |
|---|---|---|---|---|---|---|
| X1 | CutMix − A0 | +5,13 | [+2,42; +7,94] | 3/3 | < 0,001 | **didukung** |
| X2 | CutMix − A0 +bias_val | +3,97 | [+1,59; +6,44] | 3/3 | < 0,001 | **didukung** |
| X3 | CutMix − A0-ES | +5,48 | [+2,90; +8,05] | 3/3 | < 0,001 (< 0,001) | **didukung** |
| X3 | CutMix − A0-LS | +7,58 | [+5,28; +9,90] | 3/3 | < 0,001 (< 0,001) | **didukung** |
| X3 | CutMix − A0-WD | +4,29 | [+1,75; +6,84] | 3/3 | < 0,001 (< 0,001) | **didukung** |
| X4 | ResNet-50 + CutMix − ResNet-50 | +1,71 | [−0,18; +3,59] | 3/3 | 0,073 | tidak didukung |

![Gambar 5](gambar/gambar5_uji_eksternal.png)
**Gambar 5.** Selisih BACC uji ISIC 2018 setiap varian terhadap A0 argmax (rata-rata 3 seed; CI 95% *bootstrap* berstrata). Garis putus-putus adalah SESOI. Perbandingan selain CutMix − A0 bersifat deskriptif.

Ada empat temuan:
- **Klaim utama tereplikasi pada citra baru, dengan efek lebih besar.** BACC CutMix 0,775 vs A0 0,724. Δ +5,13 poin, lebih besar daripada uji silang internal (+3,18 poin). Keunggulan atas A0 +bias_val juga bertahan (+3,97 poin).
- **Keunggulan atas *weight decay* kini terkonfirmasi.** Di eksperimen 10, perbandingan ini tidak lolos (+2,70 poin; p = 0,063). Pada data eksternal, Δ-nya +4,29 poin dengan CI di atas nol. Ketiga *baseline* kuat tidak ada yang lebih baik daripada A0 secara bermakna. *Label smoothing* bahkan lebih buruk (−2,45 poin; deskriptif).
- **Interaksi dengan penyetelan bias tereplikasi.** Penyetelan bias menaikkan BACC A0 (+1,16 poin; deskriptif). Pada CutMix, penyetelan bias justru menurunkan BACC (0,775 → 0,752) dan melebarkan variasi antar-seed (SD 0,015 → 0,035).
- **ResNet-50 tetap tidak terkonfirmasi.** Arahnya positif di 3/3 seed, tetapi CI-nya memuat nol.

Regularisasi lain (Mixup +2,68, *stochastic depth* +3,25 poin) juga berada di atas A0, tetapi di bawah CutMix. Kalibrasi mengikuti pola eksperimen 10: ECE CutMix paling rendah tanpa koreksi (0,028; T = 1,16), sedangkan setelah *temperature scaling* semua varian berada di 0,027–0,041.

BACC 0,775 ini masih jauh di bawah peringkat teratas ISIC 2018 (0,885 [4]), yang memakai *ensemble*, resolusi tinggi, dan data tambahan. Tujuan penelitian ini bukan memuncaki papan peringkat. Yang diuji adalah apakah keputusan desain yang diambil dari uji silang internal bertahan pada data baru.

### 3.9 Keterbatasan
1. **Hanya satu data eksternal, dan domainnya tidak sepenuhnya baru.** ISIC 2018 Test sebagian berasal dari sumber yang sama dengan HAM10000 [4]. Hasil eksperimen 11 membuktikan generalisasi ke **citra baru**, bukan ke rumah sakit, perangkat, atau populasi baru. Uji lintas domain (misalnya ISIC 2019 atau data klinik lokal) belum dilakukan.
2. **Klaim terbatas pada MobileNetV3-Large.** Pada ResNet-50, efek CutMix tidak terkonfirmasi, baik di uji silang (+2,05 poin; p = 0,126) maupun di uji eksternal (+1,71 poin; CI memuat nol). Hiperparameter ResNet-50 tidak dituning ulang. Hiperparameter regularisasi dan *baseline* kuat juga masing-masing hanya memakai satu nilai.
3. **Label duplikat dan tumpang tindih belum diverifikasi ahli.** Labelnya dibuat dengan bantuan agen AI dari lembar kontak citra dan perlu dicek manual. Detektornya hanya menjangkau 45,7% pasangan lesi-sama sebagai kandidat, sehingga duplikat foto-ulang dari sudut berbeda bisa terlewat.
4. **Mekanisme belum diuji kausal.** Penjelasan "CutMix mencegah *overconfidence*, sehingga penyetelan bias tidak lagi diperlukan" konsisten dengan kurva loss, ECE, dan suhu optimal. Kombinasi *temperature scaling* + penyetelan bias pada A0 belum dicoba.
5. **Jumlah seed kecil.** Uji eksternal memakai 3 seed, dan variasi antar-seed tidak diuji sebagai sumber acak tersendiri.
6. **Urutan bukti.** Konfirmasi internal kedua (eksperimen 08) dirancang setelah konfirmasi pertama gagal tipis (Subbab 3.4). Uji eksternal yang dibekukan sebelum run mengurangi, tetapi tidak menghapus, kekhawatiran ini.
7. **Uji metrik sekunder bersifat eksploratif** dan tidak dikoreksi untuk perbandingan ganda.

## 4. Kesimpulan
Di bawah protokol evaluasi yang bebas kebocoran (split per lesi, duplikat digabung, hipotesis dikunci sebelum run), tiga tuas perbaikan klasifikasi lesi kulit dermoskopi memberikan hasil berbeda:
- **Modul arsitektur:** dari 16 varian, tidak ada yang mengungguli MobileNetV3-Large polos; ekuivalensi hanya terbukti untuk 3 varian.
- **Penyetelan bias pasca-latih:** membantu *baseline* yang terlalu percaya diri, tetapi merugikan model yang diregularisasi. Pola ini muncul di uji silang dan di data eksternal.
- **Regularisasi CutMix:** paling efektif.
  - Di uji silang, BACC naik +3,18 poin dibanding *baseline* (p_holm = 0,013) dan +2,46 poin dibanding *baseline* yang disetel biasnya (p_holm = 0,015).
  - Pada 1.512 citra ISIC 2018 Test yang belum pernah dipakai, keunggulannya +5,13 poin (CI 95% [+2,42; +7,94]) dan +3,97 poin [+1,59; +6,44].
  - Keunggulan ini bertahan terhadap *baseline* dengan *early stopping*, *label smoothing*, dan *weight decay*.

Kurva loss validasi menunjukkan alasannya: tanpa regularisasi, model terlalu percaya diri sejak awal pelatihan. CutMix menghasilkan probabilitas yang hampir terkalibrasi tanpa koreksi pasca-latih. Namun *temperature scaling* dapat menyamai kalibrasinya, jadi keunggulan CutMix yang sesungguhnya ada pada **keputusan** (BACC), bukan pada kalibrasi semata.

Harga yang dibayar adalah presisi kelas minor yang lebih rendah. Karena itu pemilihan metrik dan titik operasi harus disesuaikan dengan tujuan klinis. Efek CutMix belum terkonfirmasi pada ResNet-50, sehingga rekomendasinya dibatasi pada MobileNetV3-Large.

Penelitian lanjutan mencakup:
1. uji lintas domain (ISIC 2019, data klinik lokal);
2. penyetelan hiperparameter untuk *backbone* lain;
3. kombinasi *temperature scaling* + penyetelan bias sebagai pembanding pasca-latih yang lebih kuat;
4. verifikasi manual label duplikat oleh ahli.

---

## Ucapan Terima Kasih
[Opsional, diisi penulis.]

## Deklarasi
**Kontribusi penulis.** Robby Ulung Pambudi: konseptualisasi, metodologi, perangkat lunak, eksperimen, analisis, dan penulisan.

**Pernyataan pendanaan.** Penelitian ini tidak menerima pendanaan khusus.

**Konflik kepentingan.** Penulis menyatakan tidak ada konflik kepentingan.

**Penggunaan alat bantu AI.** Penulisan kode eksperimen, analisis, dan draf naskah dibantu oleh asisten AI (Claude Code, Anthropic). Seluruh angka berasal dari keluaran skrip yang tersimpan di repositori, dan isi naskah telah ditinjau penulis. [Sesuaikan dengan kebijakan dosen.]

## Data and Software Availability Statements
- **Dataset:** HAM10000 [1], tersedia di Harvard Dataverse, https://doi.org/10.7910/DVN/DBW86T, dan sebagai ISIC 2018 Challenge Task 3 di https://challenge.isic-archive.com/data/#2018.
- **Kode dan split:** kode program, file split (`data/split/folds-v1-dedup.csv`), konfigurasi, dan README setiap eksperimen tersedia di https://github.com/robbypambudi/pengelolahan-citra. Eksperimen ada di `experiments/`, dan skrip gambar artikel di `reports/fp-v1/`.

## Daftar Pustaka
[1] P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, Art. no. 180161, 2018, doi: 10.1038/sdata.2018.161.

[2] B. Shetty *et al.*, "Skin lesion classification of dermoscopic images using machine learning and convolutional neural network," *Scientific Reports*, vol. 12, Art. no. 18134, 2022, doi: 10.1038/s41598-022-22644-9.

[3] U. K. Lilhore *et al.*, "A precise model for skin cancer diagnosis using hybrid U-Net and improved MobileNet-V3 with hyperparameters optimization," *Scientific Reports*, vol. 14, Art. no. 4299, 2024, doi: 10.1038/s41598-024-54212-8.

[4] N. Codella *et al.*, "Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC)," arXiv:1902.03368, 2019.

[5] B. Cassidy, C. Kendrick, A. Brodzicki, J. Jaworek-Korjakowska, and M. H. Yap, "Analysis of the ISIC image datasets: Usage, benchmarks and recommendations," *Medical Image Analysis*, vol. 75, Art. no. 102305, 2022, doi: 10.1016/j.media.2021.102305.

[6] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, "Long-tail learning via logit adjustment," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2021.

[7] H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz, "mixup: Beyond empirical risk minimization," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2018.

[8] S. Yun, D. Han, S. J. Oh, S. Chun, J. Choe, and Y. Yoo, "CutMix: Regularization strategy to train strong classifiers with localizable features," in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2019, pp. 6023–6032.

[9] G. Huang, Y. Sun, Z. Liu, D. Sedra, and K. Q. Weinberger, "Deep networks with stochastic depth," in *Proc. European Conf. Computer Vision (ECCV)*, 2016, pp. 646–661.

[10] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR 70, 2017, pp. 1321–1330.

[11] S. Thulasidasan, G. Chennupati, J. Bilmes, T. Bhattacharya, and S. Michalak, "On mixup training: Improved calibration and predictive uncertainty for deep neural networks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019.

[12] D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *International Journal of Computer Vision*, vol. 60, no. 2, pp. 91–110, 2004, doi: 10.1023/B:VISI.0000029664.99615.94.

[13] A. Howard *et al.*, "Searching for MobileNetV3," in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2019, pp. 1314–1324.

[14] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, 2003.

[15] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[16] A. Bissoto, M. Fornaciali, E. Valle, and S. Avila, "(De)constructing bias on skin lesion datasets," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2019, pp. 2766–2774, doi: 10.1109/CVPRW.2019.00335.

[17] A. Rao, J.-Y. Lee, and O. Aalami, "Studying the impact of augmentations on medical confidence calibration," in *Proc. IEEE/CVF Int. Conf. Computer Vision Workshops (ICCVW)*, 2023, doi: 10.1109/ICCVW60793.2023.00260. [PERIKSA halaman dan isi: dikutip dari abstrak]

[18] D.-B. Wang, L. Feng, and M.-L. Zhang, "Rethinking calibration of deep neural networks: Do not be afraid of overconfidence," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, 2021. [PERIKSA: dikutip dari abstrak]

[19] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 2818–2826.

[20] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.

[21] D. J. Schuirmann, "A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability," *Journal of Pharmacokinetics and Biopharmaceutics*, vol. 15, no. 6, pp. 657–680, 1987.

[22] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.
