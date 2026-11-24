# Eksperimen 07: split v1, penggabungan citra duplikat lintas `lesion_id`

Ini butir Plan 1 di `riset/PLAN.md`: "perceptual hash di dalam HAM10000 untuk menemukan duplikat dengan `lesion_id` berbeda". Tidak ada model yang dilatih di sini.

Kode:
- `citra/duplikat.py`, dengan tes di `tests/test_duplikat.py`
- `hitung_hash.py`, menghasilkan `data/olahan/hash-ham10000.npz`
- `run.py`
- `config.yaml`

Label manusia ada di `verifikasi_visual.csv`. Keluaran: `data/split/folds-v1-dedup.csv`.

## Masalah
Split v0 (eksperimen 01–06) mengelompokkan citra per `lesion_id`. Bila lesi yang sama tercatat dengan dua `lesion_id`, citranya bisa masuk fold latih dan fold uji sekaligus. Ini kebocoran kecil yang membuat skor uji tampak lebih baik.

## Metode
1. **pHash/dHash dihedral**, yaitu jarak Hamming minimum lintas 4 rotasi × cermin. Hasilnya: **tidak cukup sebagai detektor** (lihat Hasil). Langkah ini tetap dipakai sebagai salah satu sumber kandidat bersama NCC.
2. **Kandidat**, gabungan dua sumber:
   - 10 tetangga terdekat dari *embedding* MobileNetV3-Large ImageNet (rata-rata 8 transformasi dihedral, sehingga invarian terhadap putar/cermin);
   - pasangan dengan pHash ≤ 12 **dan** NCC abu-abu 48 px ≥ 0,90.
3. **Verifikasi geometri:**
   - inlier SIFT + RANSAC (transformasi *similarity*, uji rasio 0,75 dari Lowe, 2004);
   - titik kunci dibatasi pada mask Otsu yang didilasi 24 px, agar debu lensa dan tepi vignet tidak ikut cocok;
   - kontrol positif: semua 3.207 pasangan lesi-sama;
   - kontrol negatif: 5.000 pasangan acak lesi-beda.
4. **Tinjauan visual:** semua kandidat lesi-beda dengan inlier ≥ 12 (127 pasangan) diberi label *duplikat*, *ragu*, atau *bukan*.
   - Yang dihitung *duplikat* hanya pasangan yang jelas lesi fisiknya sama: pola, bentuk, dan struktur sama, meskipun zoom, warna, atau rotasinya berbeda.
   - Label *ragu* **tidak** digabung.
5. **Grup v1:** komponen terhubung (*union-find*) `lesion_id` yang dihubungkan oleh pasangan *duplikat*.
6. **Fold:** StratifiedGroupKFold 5 fold dengan grup v1, untuk seed 0, 1, dan 2. Skrip juga mengecek bahwa split v0 seed 0 yang dibuat ulang identik dengan `data/split/folds-v0-lesion.csv`.

> **Catatan kejujuran:** label tinjauan visual dibuat oleh agen AI (Claude) dari lembar kontak 150 px dan 256 px, **bukan** oleh dokter kulit. Label ini perlu dicek ulang oleh pengguna dengan membuka `hasil/<run>/duplikat_terverifikasi.jpg` dan `ragu.jpg`. Bila ada label yang diubah, cukup sunting `verifikasi_visual.csv` lalu jalankan ulang `run.py` (±2 menit).

## Hasil
Run `hasil/20261116-033029` (2,2 menit; commit 2170412 + berkas eksperimen ini yang belum di-commit).

**1. pHash saja tidak bisa membedakan duplikat** (pasangan citra, n = 10.015):

| pHash ≤ | Lesi sama | Lesi beda |
|---|---|---|
| 0 | 15 | 8 |
| 4 | 113 | 2.081 |
| 8 | 198 | 38.614 |
| 12 | 325 | 348.574 |

Median jarak pHash antar-citra lesi yang sama adalah 22, karena citra itu umumnya foto ulang dan bukan salinan. Sebaliknya, banyak citra dari lesi berbeda berjarak kecil karena polanya sama-sama "bercak gelap di tengah kulit".

**2. Verifikasi SIFT** (jumlah pasangan dengan inlier ≥ ambang):

| Kelompok | n | ≥ 12 | ≥ 20 | ≥ 25 |
|---|---|---|---|---|
| Lesi sama (kontrol positif) | 3.207 | 1.915 | 1.511 | 1.347 |
| Acak lesi beda (kontrol negatif) | 5.000 | 9 | 3 | 0 |
| Kandidat lesi beda | 97.949 | 127 | 39 | 20 |

Kontrol negatif menunjukkan inlier 12–24 masih bisa muncul secara kebetulan, terutama pada citra berambut lebat. Karena itu keputusan akhir diambil lewat tinjauan visual, bukan ambang saja.

**3. Tinjauan visual** atas 127 kandidat menghasilkan 27 *duplikat*, 3 *ragu*, dan 97 *bukan*.
- Ke-27 pasangan duplikat memiliki label `dx` yang sama, sehingga tidak ada konflik label.
- Akibatnya 28 citra berpindah grup, dan jumlah lesi turun dari 7.470 (v0) menjadi 7.445 (v1).

**4. Kebocoran di split v0** (pasangan duplikat yang terpisah ke fold berbeda):

| Seed split | v0 | v1 |
|---|---|---|
| 0 (eksperimen 01–05) | 20 dari 27 | 0 |
| 1 (eksperimen 06) | 24 dari 27 | 0 |
| 2 (eksperimen 06) | 19 dari 27 | 0 |

Selisih proporsi kelas per fold v1 terhadap proporsi global maksimal 0,0004.

## Kesimpulan
- Kebocoran duplikat di split v0 **ada tetapi kecil**: sekitar 20 pasangan, menyentuh ≤ 0,5% citra. Ini batas bawah, karena detektornya tidak sempurna (lihat keterbatasan).
- Dampaknya pada BACC eksperimen 01–06 diduga kecil, tetapi **belum diukur**. Cara mengukurnya: jalankan ulang A0 dan R-cutmix pada split v1.
- Mulai sekarang, eksperimen baru dan uji eksternal sebaiknya memakai `data/split/folds-v1-dedup.csv`, kolom grup `grup_v1`.

## Keterbatasan
- **Recall detektor terbatas.** Kandidat hanya mencakup 45,7% pasangan lesi-sama. Duplikat berupa foto ulang dari sudut atau zoom yang sangat berbeda bisa terlewat. Yang tertangkap terutama salinan dan versi warna atau zoom dari citra yang sama.
- Label visual dibuat oleh agen AI, bukan ahli, dan perlu dicek pengguna. Ada 3 pasangan *ragu* yang tidak digabung.
- *Embedding* memakai bobot ImageNet, bukan model yang dilatih untuk dermoskopi.
- Pengecekan HAM10000 vs ISIC 2018 Test belum dilakukan karena data uji eksternal belum diunduh.

## Cara menjalankan
```bash
uv run python tugas/pcd-lesi-kulit/eksperimen/07-split-v1-dedup/hitung_hash.py   # sekali, ±1 menit
uv run python tugas/pcd-lesi-kulit/eksperimen/07-split-v1-dedup/run.py           # ±2 menit (GPU)
```

## Rujukan
- Lowe, D. G. (2004). Distinctive image features from scale-invariant keypoints. *International Journal of Computer Vision, 60*(2), 91–110. https://doi.org/10.1023/B:VISI.0000029664.99615.94
- Zauner, C. (2010). *Implementation and benchmarking of perceptual image hash functions* [Tesis magister]. Upper Austria University of Applied Sciences.
