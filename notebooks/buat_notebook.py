"""Membangun notebooks/eksperimen-00-11.ipynb.

Pakai (dari root proyek):
  uv run python notebooks/buat_notebook.py notebooks/eksperimen-00-11.ipynb
  cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace eksperimen-00-11.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
sel = []


def md(t):
    sel.append(nbf.v4.new_markdown_cell(t.strip("\n")))


def py(t):
    sel.append(nbf.v4.new_code_cell(t.strip("\n")))


# ---------------------------------------------------------------- pembuka
md("""
# Klasifikasi Lesi Kulit Dermoskopi (HAM10000): Eksperimen 00–11

Notebook ini merangkum seluruh alur penelitian, dari replikasi *baseline* sampai uji eksternal ISIC 2018, dalam satu tempat. Setiap eksperimen berisi:

1. **Tujuan**: satu-dua kalimat.
2. **Langkah**: apa yang dilakukan.
3. **Perintah**: skrip yang menjalankan eksperimen.
4. **Hasil**: dibaca langsung dari `experiments/<nn>/hasil/<run>/metrics.json`. Tidak ada angka yang diketik manual.
5. **Kesimpulan**: ringkas.

**Cara pakai.**
- Secara bawaan, notebook ini **tidak melatih ulang** model. Ia hanya membaca hasil run yang tersimpan.
- Untuk menjalankan ulang dari nol, set `JALANKAN_LATIH = True`. Total waktunya ±20 jam GPU (RTX 3080 Ti).
- Detail protokol tiap eksperimen ada di `experiments/<nn>-<nama>/README.md`.

| Bagian | Isi |
|---|---|
| 0 | Persiapan lingkungan dan data |
| 1 | Eksperimen 00: replikasi Shetty dkk. (2022) dan kebocoran |
| 2 | Eksperimen 01: ablasi Derm-MobileNetV3 (split per lesi) |
| 3 | Eksperimen 02: strategi ketidakseimbangan kelas |
| 4 | Eksperimen 03: Derm v2 dan uji jalan pintas latar |
| 5 | Eksperimen 04: *attention* (CBAM, CA) |
| 6 | Eksperimen 05: regularisasi (eksploratif) |
| 7 | Eksperimen 06: konfirmasi 1 |
| 8 | Eksperimen 07: split v1 dengan penggabungan duplikat |
| 9 | Eksperimen 08: konfirmasi 2 dan mekanisme |
| 10 | Eksperimen 09: analisis ulang tanpa melatih |
| 11 | Eksperimen 10: *baseline* kuat dan ResNet-50 |
| 12 | Eksperimen 11: uji eksternal ISIC 2018 Test |
| 13 | Rangkuman semua hipotesis |
""")

md("## 0. Persiapan")
md("""
**Langkah.**
1. Pasang dependensi: `uv sync --extra dl` (PyTorch dan torchvision ikut terpasang).
2. Unduh HAM10000 (rilis ISIC 2018 Task 3 *Training*, beserta `LesionGroupings.csv`) dan ISIC 2018 Task 3 *Test* ke `data/mentah/isic2018/`.
3. Jalankan tes paket `citra/`.
""")
py('''
import json, subprocess, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "citra").is_dir())
sys.path.insert(0, str(ROOT))
EKS = ROOT / "experiments"

JALANKAN_LATIH = False   # True = latih ulang semua eksperimen (±20 jam GPU)

# run final setiap eksperimen (yang dirujuk README dan laporan)
RUN = {
    "00-ml": "00-replikasi-shetty-L0/hasil/20261021-120854",
    "00-cnn": "00-replikasi-shetty-L0/hasil/20261021-121228",
    "01": "01-derm-mobilenetv3/hasil/20261108-222958",
    "02": "02-imbalance-a0/hasil/20261109-010819",
    "03": "03-derm-v2/hasil/20261109-054525",
    "04": "04-attention/hasil/20261109-123813",
    "05": "05-regularisasi/hasil/20261109-164154",
    "06": "06-konfirmasi-regularisasi/hasil/20261115-150601",
    "07": "07-split-v1-dedup/hasil/20261116-033029",
    "08": "08-konfirmasi-split-v1/hasil/20261125-035501",
    "09": "09-analisis-ulang/hasil/20261202-015954",
    "10": "10-baseline-kuat/hasil/20261202-015840",
    "11": "11-uji-eksternal-isic2018/hasil/20261202-050056",
}


def folder(k):
    return EKS / RUN[k]


def muat(k, berkas="metrics.json"):
    return json.loads((folder(k) / berkas).read_text())


def jalankan(perintah):
    """Cetak perintah; eksekusi hanya bila JALANKAN_LATIH = True."""
    print("$", perintah)
    if JALANKAN_LATIH:
        subprocess.run(perintah, shell=True, cwd=ROOT, check=True)


def tampil(df, presisi=3):
    """Tabel dengan format angka Indonesia (koma desimal)."""
    return df.style.format(precision=presisi, decimal=",", thousands=".", na_rep="–")


def tabel_ringkasan(ring, metrik=("bacc", "f1_makro", "auroc_makro", "sens_mel", "ece")):
    return pd.DataFrame({v: {m: d[m]["rata"] for m in metrik if m in d} for v, d in ring.items()}).T


def tabel_uji(banding):
    """Tabel perbandingan: Δ BACC (poin), fold/seed positif, p, p_holm, putusan."""
    baris = {}
    for nama, d in banding.items():
        if not isinstance(d, dict) or not any(k in d for k in ("selisih_bacc_rata", "selisih")):
            continue
        delta = d.get("selisih_bacc_rata", d.get("selisih"))
        r = {"Δ BACC (poin)": 100 * delta}
        if "selisih_per_fold" in d:
            r["fold +"] = f"{sum(x > 0 for x in d['selisih_per_fold'])}/{len(d['selisih_per_fold'])}"
        if "selisih_per_seed" in d:
            r["seed +"] = f"{sum(x > 0 for x in d['selisih_per_seed'])}/{len(d['selisih_per_seed'])}"
        if "ci95" in d:
            r["CI 95%"] = f"[{100 * d['ci95'][0]:+.2f}; {100 * d['ci95'][1]:+.2f}]".replace(".", ",")
        r["p"] = d.get("p")
        r["p_holm"] = d.get("p_holm")
        if "didukung" in d:
            r["putusan"] = "didukung" if d["didukung"] else "tidak didukung"
        elif "lolos_sesoi" in d:
            r["lolos SESOI"] = "ya" if d["lolos_sesoi"] else "tidak"
        baris[nama] = r
    return pd.DataFrame(baris).T


def keluarga(konfirmasi):
    """Ambil keluarga hipotesis (dict berisi dict perbandingan) dari blok konfirmasi."""
    return {k: v for k, v in konfirmasi.items()
            if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values())}


print("ROOT :", ROOT)
print("Run final tersedia:", all((EKS / r / "metrics.json").exists() for r in RUN.values()))
''')
py('''
r = subprocess.run("uv run pytest -q", shell=True, cwd=ROOT, capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1])
''')

md("### 0.1 Data HAM10000")
md("""
**Langkah.** Muat label dan `lesion_id`, lihat distribusi kelas, lalu tampilkan contoh citra per kelas. Data sangat timpang: nv adalah kelas mayoritas.
""")
py('''
import citra.viz  # noqa: F401  (memaksa backend Agg)
from citra.data import KELAS, muat_ham10000

%matplotlib inline

ham = muat_ham10000()
print(f"{len(ham)} citra, {ham.lesion_id.nunique()} lesi")
dist = ham.dx.value_counts().reindex(KELAS).to_frame("jumlah")
dist["%"] = 100 * dist.jumlah / dist.jumlah.sum()
tampil(dist, 1)
''')
py('''
import cv2

fig, ax = plt.subplots(1, 7, figsize=(14, 2.4))
for a, k in zip(ax, KELAS):
    p = ham[ham.dx == k].iloc[0].path
    a.imshow(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
    a.set_title(k)
    a.axis("off")
plt.tight_layout()
plt.show()
''')
md("""
### 0.2 Cache citra dan split v0 (per lesi)
**Langkah.**
1. Ubah ukuran semua citra ke 256 px dan simpan sebagai cache, bersama *mask* Otsu (`data/olahan/ham10000-256`).
2. Bagi data dengan **StratifiedGroupKFold** per `lesion_id`, 5 fold, untuk seed ulangan 0, 1, dan 2. Seed 0 disimpan di `data/split/folds-v0-lesion.csv`.
3. Pastikan tidak ada lesi yang muncul di lebih dari satu fold.
""")
py('''
jalankan("uv run python experiments/01-derm-mobilenetv3/siapkan.py")

from citra.split import buat_fold_grup, cek_kebocoran

v0 = pd.read_csv(ROOT / "data/split/folds-v0-lesion.csv")
for r in range(3):   # berkas menyimpan seed 0; seed 1–2 dibuat ulang di dalam skrip eksperimen 06
    f = buat_fold_grup(v0, n_fold=5, seed=r)
    cocok = (f == v0.fold_r0).all() if r == 0 else "dibuat di run.py"
    print(f"seed {r}: identik dengan berkas = {cocok}, lesi bocor antar-fold = {cek_kebocoran(v0, f)}")
pd.crosstab(v0.dx, v0.fold_r0).reindex(KELAS)
''')

# ---------------------------------------------------------------- 00
md("""
## 1. Eksperimen 00: replikasi Shetty dkk. (2022) dan kebocoran

**Tujuan.** Mereplikasi angka Shetty dkk. (2022) dan mengukur seberapa besar angka itu dipengaruhi kebocoran data.

**Langkah.**
1. Ambil subset seimbang dari HAM10000, seperti di paper.
2. Bagian ML: ekstrak fitur global (histogram warna, Hu moments, Haralick), lalu latih 7 klasifier dalam dua kondisi: tanpa augmentasi, dan dengan *flip* **sebelum** split (seperti paper).
3. Bagian CNN: latih CNN kustom 150 epoch dengan 3 seed.
4. Hitung porsi citra uji yang kembaran *flip*-nya ada di data latih.
""")
py('''
jalankan("uv run python experiments/00-replikasi-shetty-L0/ml.py")
jalankan("uv run python experiments/00-replikasi-shetty-L0/cnn.py")

ml = muat("00-ml")["hasil"]
t = pd.DataFrame({
    "paper (Tabel 4)": {k: v["paper_tabel4"] for k, v in ml["flip"].items()},
    "tanpa aug: CV": {k: v["cv_latih_rata"] for k, v in ml["tanpa_aug"].items()},
    "flip: CV": {k: v["cv_latih_rata"] for k, v in ml["flip"].items()},
})
print(f"Citra uji yang punya kembaran di data latih: tanpa aug {100 * ml['tanpa_aug_kebocoran_uji']:.1f}% | "
      f"flip {100 * ml['flip_kebocoran_uji']:.1f}%")
tampil(t, 2)
''')
py('''
cnn = muat("00-cnn")
kembar = np.mean([s["uji_punya_kembaran_di_latih"] for s in cnn["per_seed"].values()])
print(f"Akurasi latih: paper {cnn['rekap']['paper']['latih']} | replikasi {cnn['rekap']['latih_rata_sd'][0]} ± {cnn['rekap']['latih_rata_sd'][1]}")
print(f"Akurasi uji  : paper {cnn['rekap']['paper']['uji']} | replikasi {cnn['rekap']['uji_rata_sd'][0]} ± {cnn['rekap']['uji_rata_sd'][1]}")
print(f"Citra uji CNN yang punya kembaran di data latih: {100 * kembar:.1f}%")
''')
md("""
**Kesimpulan.**
- Angka paper tereproduksi. Lonjakan akurasi dengan *flip* terutama berasal dari kebocoran: sebagian besar citra uji punya kembaran di data latih.
- Angka "95,18%" adalah akurasi **latih**.
- Semua eksperimen berikutnya memakai split **per lesi**, augmentasi hanya pada data latih, dan data uji dengan distribusi asli.
""")

# ---------------------------------------------------------------- 01
md("""
## 2. Eksperimen 01: ablasi Derm-MobileNetV3

**Tujuan.** Menguji apakah modul tambahan (pooling berpanduan lesi, cabang *mask*, dan sebagainya) mengungguli MobileNetV3-Large polos (A0) di bawah split per lesi.

**Langkah.**
1. *Backbone*: MobileNetV3-Large pralatih ImageNet, input 224 px, 20 epoch, AdamW.
2. Latih 8 varian (A0, A0+P, AL, A1, A3, A3-L, A3-C, A4) × 5 fold, split v0 seed 0.
3. Metrik utama: BACC. Uji statistik: *corrected resampled t-test* + Holm, SESOI 2 poin.
""")
py('''
jalankan("uv run python experiments/01-derm-mobilenetv3/run.py")
m = muat("01")
display(tampil(tabel_ringkasan(m["ringkasan"])))
tampil(tabel_uji(m["banding_vs_A0"]), 3)
''')
py('display(Image(filename=folder("01") / "contoh/A3_contoh.jpg", width=700))')
md("**Kesimpulan.** Tidak ada varian yang lebih baik daripada A0. Tuas (a), modul arsitektur, tidak memberi bukti peningkatan.")

# ---------------------------------------------------------------- 02
md("""
## 3. Eksperimen 02: strategi ketidakseimbangan kelas

**Tujuan.** Memilih cara menangani ketimpangan kelas untuk A0, dan mengukur tuas (b): penyetelan bias per kelas pasca-latih (**+bias_val**).

**Langkah.**
1. Coba 7 strategi: tanpa bobot, bobot kelas (penuh, akar, efektif), *sampler*, *focal*, dan ***logit-adjusted loss*** (τ = 1).
2. Untuk setiap strategi, evaluasi tiga keputusan: argmax, koreksi prior, dan +bias_val (bias per kelas dicari pada validasi dalam 10%).
3. Pemenang dipilih dari BACC **validasi** (aturan ditetapkan sebelum run).
""")
py('''
jalankan("uv run python experiments/02-imbalance-a0/run.py")
m = muat("02")
print("Pemenang menurut validasi:", m["pemenang_menurut_validasi"])
bacc = pd.DataFrame({k: {"BACC val": d["bacc_val"]["rata"], "BACC uji": d["bacc"]["rata"]} for k, d in m["ringkasan"].items()}).T
tampil(bacc)
''')
md("**Kesimpulan.** *Logit-adjusted loss* terpilih. Keputusan +bias_val dipakai sebagai pembanding pasca-latih di eksperimen berikutnya.")

# ---------------------------------------------------------------- 03
md("""
## 4. Eksperimen 03: Derm v2 dan uji jalan pintas latar

**Tujuan.**
- Menguji modul A3 versi baru (letak dan lebar cincin), 5 varian.
- Memeriksa apakah model memanfaatkan **latar** di luar lesi (jalan pintas).

**Langkah.**
1. Latih 5 varian A3 + A0 dengan *logit-adjusted loss*, split v0 seed 0, 5 fold.
2. Uji jalan pintas: latih A0 hanya pada area lesi (A0-lesi) dan hanya pada latar (A0-latar), memakai *mask* Otsu.
""")
py('''
jalankan("uv run python experiments/03-derm-v2/run.py")
m = muat("03")
print("A3 terpilih menurut validasi:", m["a3_terpilih_menurut_validasi"])
display(tampil(tabel_uji(m["banding_a3_vs_A0"])))
tampil(tabel_uji(m["banding_h5d"]))
''')
py('''
for f in ["A0-lesi_input.jpg", "A0-latar_input.jpg"]:
    display(Image(filename=folder("03") / "contoh" / f, width=600))
''')
md("""
**Kesimpulan.**
- Tidak ada A3 yang mengungguli A0.
- Model yang hanya melihat latar masih jauh di atas tebakan acak. Artinya latar memuat sinyal, tetapi lesi tetap jauh lebih informatif.
""")

# ---------------------------------------------------------------- 04
md("""
## 5. Eksperimen 04: *attention* (CBAM, *Coordinate Attention*)

**Tujuan.** Menguji modul *attention* populer sebagai tuas (a) tambahan.

**Langkah.** Latih CBAM dan CA, masing-masing di akhir *backbone* atau di setiap blok, dengan protokol yang sama dengan eksperimen 03.
""")
py('''
jalankan("uv run python experiments/04-attention/run.py")
m = muat("04")
tampil(tabel_uji(m["banding_a3_vs_A0"]))
''')
md("**Kesimpulan.** Tidak ada varian *attention* yang mengungguli A0.")

# ---------------------------------------------------------------- 05
md("""
## 6. Eksperimen 05: regularisasi pelatihan (eksploratif)

**Tujuan.** Menguji tuas (c), mengubah cara melatih: *label smoothing*, Mixup, CutMix, *stochastic depth*, 10 epoch, dan augmentasi latar.

**Langkah.**
1. Latih 6 kandidat + A0, split v0 seed 0, 5 fold.
2. Pilih kandidat terbaik menurut BACC validasi.
3. Eksperimen ini **eksploratif**: hasilnya dipakai untuk menyusun hipotesis eksperimen 06.
""")
py('''
jalankan("uv run python experiments/05-regularisasi/run.py")
m = muat("05")
print("Terpilih menurut validasi:", m["a3_terpilih_menurut_validasi"])
tampil(tabel_uji(m["banding_a3_vs_A0"]))
''')
md("""
**Kesimpulan.**
- Mixup, CutMix, dan *stochastic depth* menaikkan BACC argmax di 5/5 fold.
- Setelah +bias_val, keunggulannya hampir hilang. Muncul dugaan bahwa regularisasi **menggantikan** penyetelan bias.
""")

# ---------------------------------------------------------------- 06
md("""
## 7. Eksperimen 06: konfirmasi 1 (hipotesis dibekukan)

**Tujuan.** Menguji hipotesis dari eksperimen 05 pada partisi fold baru.

**Langkah.**
1. Bekukan hipotesis di README dan commit **sebelum** run:
   - H1: X|argmax > A0|argmax;
   - H2: X|argmax > A0|+bias_val;
   - X ∈ {Mixup, SD, CutMix}.
2. Gunakan split v0 seed 1 dan 2 (10 fold baru).
3. Hipotesis **didukung** bila Δ ≥ 2 poin **dan** p_holm < 0,05.
""")
py('''
jalankan("uv run python experiments/06-konfirmasi-regularisasi/run.py")
m = muat("06")
tampil(pd.concat({k: tabel_uji(v) for k, v in keluarga(m["konfirmasi"]).items()}), 4)
''')
md("**Kesimpulan.** Tidak ada hipotesis yang didukung. CutMix paling dekat: 9/10 fold positif, tetapi p_holm sedikit di atas 0,05.")

# ---------------------------------------------------------------- 07
md("""
## 8. Eksperimen 07: split v1 dengan penggabungan duplikat lintas `lesion_id`

**Tujuan.** Menemukan citra lesi yang sama tetapi tercatat dengan `lesion_id` berbeda, karena pasangan seperti ini bocor antar-fold.

**Langkah.**
1. Kandidat dicari dari pHash dan tetangga terdekat *embedding* MobileNetV3 (invarian *flip*/rotasi).
2. Kandidat diverifikasi dengan SIFT + RANSAC: inlier ≥ 25 = duplikat. Ambang ini dikalibrasi pada 5.000 pasangan acak lesi-beda.
3. Lembar kontak dicek visual.
4. Duplikat digabung menjadi `grup_v1`, lalu split dibuat ulang: `data/split/folds-v1-dedup.csv`.
""")
py('''
jalankan("uv run python experiments/07-split-v1-dedup/hitung_hash.py")
jalankan("uv run python experiments/07-split-v1-dedup/run.py")
m = muat("07")
inl = pd.DataFrame({k: m[k] for k in ["inlier_lesi_sama", "inlier_acak_lesi_beda", "inlier_kandidat_lesi_beda"]}).T
display(tampil(inl.drop(columns=["persentil_50_90_99"]), 0))
print("Verifikasi visual:", m["verifikasi"])
print(f"Lesi v0 {m['n_lesi_v0']} → v1 {m['n_lesi_v1']}")
print("Pasangan duplikat yang bocor antar-fold di v0:", {k: f"{v['pasangan_duplikat_beda_fold']}/{v['dari']}" for k, v in m["kebocoran_v0"].items()})
print("Pasangan duplikat yang bocor antar-fold di v1:", m["kebocoran_v1"])
''')
py('display(Image(filename=folder("07") / "duplikat_terverifikasi.jpg", width=900))')
md("""
**Kesimpulan.**
- Di v0, sebagian besar pasangan duplikat jatuh di fold berbeda (bocor). Di v1 kebocorannya 0.
- Label duplikat ini dibuat dengan bantuan AI dan **masih perlu dicek manual**.
""")

# ---------------------------------------------------------------- 08
md("""
## 9. Eksperimen 08: konfirmasi 2 pada split v1 dan mekanisme

**Tujuan.**
- Mengulang konfirmasi pada split bersih (v1) dengan partisi baru.
- Merekam kurva loss validasi per epoch untuk menjelaskan **mengapa** CutMix menang.

**Langkah.**
1. Pakai hipotesis H1 dan H2 yang sama, ditambah H3 (CutMix − A0, uji tunggal). Hipotesis dibekukan sebelum run.
2. Gunakan split v1 seed 1 dan 2 (10 fold).
3. Catat loss dan BACC validasi di setiap epoch.

**Catatan jujur.** Eksperimen ini dirancang **setelah** eksperimen 06 gagal tipis.
""")
py('''
jalankan("uv run python experiments/08-konfirmasi-split-v1/run.py")
m = muat("08")
display(tampil(tabel_ringkasan(m["ringkasan"], ("bacc", "f1_makro", "auroc_makro", "sens_mel", "sens_mel_spes80", "ece"))))
tampil(pd.concat({k: tabel_uji(v) for k, v in keluarga(m["konfirmasi"]).items()}), 4)
''')
md("### 9.1 Konsistensi efek CutMix pada tiga partisi")
py('''
m05, m06, m08 = muat("05"), muat("06"), muat("08")
k = "R-cutmix|argmax − A0|argmax"
data = {"05 (v0 seed 0)\\neksploratif": m05["banding_a3_vs_A0"]["R-cutmix − A0 | argmax"]["selisih_per_fold"],
        "06 (v0 seed 1–2)\\nkonfirmasi 1": m06["konfirmasi"]["H1_argmax_vs_A0_argmax"][k]["selisih_per_fold"],
        "08 (v1 seed 1–2)\\nkonfirmasi 2": m08["konfirmasi"]["H1_argmax_vs_A0_argmax"][k]["selisih_per_fold"]}
fig, ax = plt.subplots(figsize=(7, 3.5))
for i, (n, d) in enumerate(data.items()):
    d = 100 * np.array(d)
    ax.scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-.08, .08, len(d)), d, color="#eda100", zorder=3)
    ax.hlines(d.mean(), i - .25, i + .25, color="k", lw=2)
ax.axhline(0, color="grey"); ax.axhline(2, color="grey", ls="--")
ax.set_xticks(range(3), list(data)); ax.set_ylabel("Δ BACC per fold (poin)\\nCutMix − A0, argmax")
plt.tight_layout(); plt.show()
''')
md("### 9.2 Mekanisme: kurva validasi per epoch")
py('''
rw = pd.read_csv(folder("08") / "riwayat_per_epoch.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for v, g in rw.groupby("varian"):
    r = g.groupby("epoch")[["loss_val", "bacc_val"]].mean()
    ax[0].plot(r.index, r.loss_val, label=v); ax[1].plot(r.index, r.bacc_val, label=v)
ax[0].set(title="Loss validasi (NLL)", xlabel="epoch"); ax[1].set(title="BACC validasi", xlabel="epoch")
ax[1].legend(fontsize=8); plt.tight_layout(); plt.show()
print("Epoch loss validasi minimum A0 (median):", m["kurva_validasi"]["A0"]["epoch_loss_val_min_median"])
''')
md("### 9.3 Matriks konfusi (gabungan 10 fold)")
py('''
a = muat("08", "analisis_sekunder.json")
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a_, (n, cm) in zip(ax, a["matriks_konfusi_baris"].items()):
    cm = 100 * np.array(cm)
    a_.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for r in range(7):
        for c in range(7):
            a_.text(c, r, f"{cm[r, c]:.0f}", ha="center", va="center", fontsize=7, color="white" if cm[r, c] > 55 else "k")
    a_.set_xticks(range(7), KELAS, rotation=90); a_.set_yticks(range(7), KELAS); a_.set_title(n)
plt.tight_layout(); plt.show()
''')
md("""
**Kesimpulan.**
- **H1, H2, dan H3 didukung untuk CutMix.** CutMix mengungguli A0 argmax maupun A0 +bias_val.
- Loss validasi A0 mencapai minimum di awal pelatihan lalu naik: model menjadi terlalu percaya diri. Pola ini tidak terjadi pada CutMix, dan ECE CutMix jauh lebih rendah.
- Harga yang dibayar: presisi kelas minor turun, sehingga F1 makro lebih rendah.
""")

# ---------------------------------------------------------------- 09
md("""
## 10. Eksperimen 09: analisis ulang tanpa melatih

**Tujuan.** Menjawab kritik tinjauan dengan memakai keluaran eksperimen 01–08 yang sudah tersimpan.

**Langkah.**
1. Ulangi uji-t dengan rasio uji/latih konservatif (0,278 vs 0,25).
2. Hitung ECE setelah prior latih dikembalikan (q ∝ p·π).
3. Lakukan TOST (±2 poin) untuk 16 varian modul.
4. Susun urutan bukti CutMix (05 → 06 → 08).
""")
py('''
jalankan("uv run python experiments/09-analisis-ulang/run.py")
m = muat("09")
baris = []
for e in ("e06", "e08"):
    for kel, d in m["rasio"][e]["keluarga"].items():
        for nama, v in d.items():
            baris.append({"eksp": e, "perbandingan": nama, "p_holm 0,25": v["p_holm_lama"], "p_holm 0,278": v["p_holm_baru"],
                          "putusan lama": v["didukung_lama"], "putusan baru": v["didukung_baru"]})
display(tampil(pd.DataFrame(baris), 4))
display(tampil(pd.DataFrame(m["kalibrasi_e08"]["per_varian"]).T, 4))
print("TOST modul arsitektur:", pd.Series([v["putusan"] for v in m["tost_arsitektur"]["per_varian"].values()]).value_counts().to_dict())
tampil(pd.DataFrame(m["bukti_berurutan_cutmix"]["urutan"]), 4)
''')
md("""
**Kesimpulan.**
- Rasio konservatif tidak mengubah putusan apa pun.
- Keunggulan kalibrasi bukan artefak prior.
- Hanya 3 dari 16 modul yang terbukti **setara** dengan A0. Rumusan yang tepat: "tidak ada bukti peningkatan", bukan "setara".
""")

# ---------------------------------------------------------------- 10
md("""
## 11. Eksperimen 10: *baseline* kuat dan ResNet-50

**Tujuan.** Memastikan CutMix tidak hanya menang karena A0 kurang disetel, dan menguji *backbone* kedua.

**Langkah.**
1. Tambahkan varian: A0-ES (*early stopping* pada NLL validasi), A0-LS (*label smoothing* 0,1), A0-WD (*weight decay* 0,5), ResNet-50, dan ResNet-50 + CutMix.
2. Gunakan fold yang sama dengan eksperimen 08 dan cek determinisme A0/CutMix.
3. Bekukan hipotesis H4 (CutMix > *baseline* kuat), H5 (*baseline* kuat > A0), dan H6 (efek CutMix pada ResNet-50). Rasio uji-t konservatif.
4. Hitung kalibrasi: ECE prior-seimbang, ECE prior-latih, dan ECE setelah *temperature scaling* (T dari validasi dalam).
""")
py('''
jalankan("uv run python experiments/10-baseline-kuat/run.py")
m = muat("10")
print("Determinisme vs eksperimen 08:", m["determinisme_vs_eksperimen_08"])
display(tampil(tabel_ringkasan({k: v for k, v in m["ringkasan"].items() if k.endswith("argmax")})))
tampil(pd.concat({k: tabel_uji(v) for k, v in keluarga(m["konfirmasi"]).items()}), 4)
''')
py('''
kal = pd.DataFrame({v: {k: (x["rata"] if isinstance(x, dict) else None) for k, x in d.items() if isinstance(x, dict)}
                    for v, d in m["kalibrasi"].items()}).T
tampil(kal[["suhu", "ece_seimbang", "ece_prior", "ece_ts", "nll_prior", "nll_ts"]])
''')
md("""
**Kesimpulan.**
- CutMix mengungguli *early stopping* dan *label smoothing*. Terhadap *weight decay* hasilnya belum lolos (p = 0,063).
- Ketiga *baseline* kuat tidak lebih baik daripada A0. Kritik "*baseline* lemah" tidak didukung.
- Efek CutMix pada ResNet-50 tidak terkonfirmasi.
- *Temperature scaling* menyamakan ECE semua varian. Keunggulan CutMix ada pada **keputusan** (BACC), bukan kalibrasi semata.
""")

# ---------------------------------------------------------------- 11
md("""
## 12. Eksperimen 11: uji eksternal sekali pada ISIC 2018 Test

**Tujuan.** Menguji hipotesis yang sudah dibekukan pada data yang **belum pernah dipakai**: 1.512 citra ISIC 2018 Task 3 Test.

**Langkah.**
1. Cek tumpang tindih uji–latih (*embedding* + pHash → SIFT/RANSAC) sebelum melatih.
2. Latih 9 varian pada seluruh HAM10000 (dikurangi validasi dalam 10%) × 3 seed.
3. Evaluasi **sekali**. Uji: *bootstrap* berpasangan berstrata per kelas, B = 10.000.
4. Hipotesis: X1 = CutMix > A0; X2 = CutMix > A0 +bias_val; X3 = CutMix > *baseline* kuat (Holm); X4 = efek CutMix pada ResNet-50.
5. Analisis sensitivitas: ulangi uji tanpa citra uji yang tumpang tindih.
""")
py('''
jalankan("uv run python experiments/11-uji-eksternal-isic2018/run.py")
m = muat("11")
print("Distribusi kelas uji:", m["distribusi_kelas_uji"])
print("Tumpang tindih:", m["tumpang_tindih"])
display(Image(filename=folder("11") / "contoh/tumpang_tindih.jpg", width=650))
''')
py('''
print("Analisis utama (1.512 citra)")
display(tampil(pd.concat({k: tabel_uji(v) for k, v in m["konfirmasi"].items()}), 4))
print(f"Analisis sensitivitas (tanpa tumpang tindih, n = {m['n_uji_bersih']})")
tampil(pd.concat({k: tabel_uji(v) for k, v in m["sensitivitas_tanpa_tumpang_tindih"].items()}), 4)
''')
py('''
r = pd.DataFrame({k: {x: d[x]["rata"] for x in ["bacc", "f1_makro", "auroc_makro", "sens_mel", "ece", "ece_prior", "ece_ts", "suhu"] if x in d}
                  for k, d in m["ringkasan"].items()}).T
tampil(r)
''')
py('''
d = m["deskriptif_vs_A0"]
nama = [k.split(" − ")[0] for k in d]
nilai = np.array([[v["selisih"], *v["ci95"]] for v in d.values()]) * 100
urut = np.argsort(nilai[:, 0])
fig, ax = plt.subplots(figsize=(7, 4))
for i, j in enumerate(urut):
    w = "#eda100" if nama[j] == "R-cutmix|argmax" else "#2a78d6"
    ax.hlines(i, nilai[j, 1], nilai[j, 2], color=w, lw=2); ax.plot(nilai[j, 0], i, "o", color=w)
ax.axvline(0, color="grey"); ax.axvline(2, color="grey", ls="--")
ax.set_yticks(range(len(urut)), [nama[j] for j in urut]); ax.set_xlabel("Δ BACC uji ISIC 2018 vs A0|argmax (poin), CI 95%")
plt.tight_layout(); plt.show()
''')
md("""
**Kesimpulan.**
- **X1–X3 didukung.** Pada citra baru, CutMix mengungguli A0, A0 +bias_val, dan ketiga *baseline* kuat, dengan efek lebih besar daripada uji silang internal.
- Penyetelan bias kembali merugikan CutMix, seperti pada uji internal.
- **X4 (ResNet-50) tidak didukung**, jadi klaim dibatasi pada MobileNetV3-Large.
- Tumpang tindih uji–latih sangat kecil, dan analisis sensitivitas tidak mengubah putusan.
- Data uji ini sudah dipakai sekali dan **tidak boleh** dipakai untuk menyetel ulang.
""")

# ---------------------------------------------------------------- rangkuman
md("## 13. Rangkuman semua hipotesis konfirmasi")
py('''
semua = []
for e in ["06", "08", "10", "11"]:
    mm = muat(e)
    for kel, d in keluarga(mm["konfirmasi"]).items():
        if "eksploratif" in kel:
            continue
        t = tabel_uji(d)
        t.insert(0, "keluarga", kel)
        t.insert(0, "eksp", e)
        semua.append(t)
rek = pd.concat(semua)
kol = ["eksp", "keluarga", "Δ BACC (poin)", "p", "p_holm", "putusan"]
tampil(rek[kol].rename_axis("perbandingan").reset_index(), 4)
''')
md("""
**Benang merah.**

| Tuas | Hasil |
|---|---|
| (a) Modul arsitektur | Dari 16 varian, tidak ada bukti peningkatan (eksp. 01, 03, 04, 09). |
| (b) Penyetelan bias pasca-latih | Menolong A0, tetapi merugikan model yang diregularisasi (eksp. 05, 08, 11). |
| (c) Regularisasi CutMix | Didukung di konfirmasi internal (08) dan di uji eksternal (11), dan bertahan terhadap *baseline* kuat (10, 11). |

**Keterbatasan utama.**
- Klaim baru terbukti untuk MobileNetV3-Large.
- Hanya ada satu data eksternal, dan sebagian sumbernya sama dengan HAM10000.
- Label duplikat belum diverifikasi ahli.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = sel
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("tersimpan", OUT, len(sel), "sel")
