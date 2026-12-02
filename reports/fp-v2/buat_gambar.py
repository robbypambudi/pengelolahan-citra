"""Gambar untuk Laporan FP v2. Semua angka dibaca dari hasil run yang tersimpan (tidak ada angka manual).

Pakai (dari root proyek):
  uv run python reports/fp-v2/buat_gambar.py
Keluaran: reports/fp-v2/gambar/*.png
"""
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FOLDER = Path(__file__).resolve().parent
EKS = FOLDER.parents[1] / "experiments"
OUT = FOLDER / "gambar"
OUT.mkdir(exist_ok=True)
RUN05 = EKS / "05-regularisasi/hasil/20261109-164154"
RUN06 = EKS / "06-konfirmasi-regularisasi/hasil/20261115-150601"
RUN08 = EKS / "08-konfirmasi-split-v1/hasil/20261125-035501"
RUN11 = EKS / "11-uji-eksternal-isic2018/hasil/20261202-050056"

# palet kategorikal bawaan skill dataviz (slot 1–5, urutan tetap) + penanda berbeda per seri
WARNA = {"A0": "#2a78d6", "R-mixup": "#eb6834", "R-sd": "#1baf7a", "R-cutmix": "#eda100", "R-cutmix-sd": "#e87ba4"}
PENANDA = {"A0": "o", "R-mixup": "s", "R-sd": "^", "R-cutmix": "D", "R-cutmix-sd": "v"}
LABEL = {"A0": "A0 (baseline)", "R-mixup": "Mixup", "R-sd": "Stochastic depth", "R-cutmix": "CutMix",
         "R-cutmix-sd": "CutMix + SD"}
TEKS, TEKS2, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEKS2, "axes.labelcolor": TEKS, "xtick.color": TEKS2,
                     "ytick.color": TEKS2, "axes.spines.top": False, "axes.spines.right": False})


def gambar_alur():
    kotak = [
        "HAM10000\n10.015 citra, 7 kelas\n7.470 lesi",
        "Gabung duplikat\nlintas lesion_id (eksp. 07)\n7.445 grup",
        "StratifiedGroupKFold\n5 fold × 2 ulangan\nper grup lesi",
        "Latih MobileNetV3-Large\nlogit-adjusted loss\n± regularisasi",
        "Keputusan: argmax atau\n+bias_val (bias dari\nvalidasi dalam)",
        "Uji pada fold terpisah\nBACC, F1, MCC, ECE\nt-test terkoreksi + Holm",
    ]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    pos = [(0.15, 2.6), (2.85, 2.6), (5.55, 2.6), (0.15, 0.95), (2.85, 0.95), (5.55, 0.95)]
    for (x, y), t in zip(pos, kotak):
        ax.add_patch(FancyBboxPatch((x, y), 2.3, 1.3, boxstyle="round,pad=0.03,rounding_size=0.1",
                                    fc="#eef4fc", ec="#2a78d6", lw=1.2))
        ax.text(x + 1.15, y + 0.65, t, ha="center", va="center", fontsize=10, color=TEKS)
    for (x, y), (x2, y2) in zip(pos[:2] + pos[3:5], pos[1:3] + pos[4:6]):
        ax.annotate("", xy=(x2 - 0.03, y + 0.65), xytext=(x + 2.33, y + 0.65),
                    arrowprops=dict(arrowstyle="-|>", color=TEKS2, lw=1.3))
    ax.plot([6.7, 6.7, 1.3, 1.3], [2.6, 2.43, 2.43, 2.33], color=TEKS2, lw=1.3)
    ax.annotate("", xy=(1.3, 2.26), xytext=(1.3, 2.34), arrowprops=dict(arrowstyle="-|>", color=TEKS2, lw=1.3))
    ax.text(4.0, 0.55, "Validasi dalam = 10% grup dari data latih, untuk bias_val dan loss validasi per epoch;"
            "\nfold uji tidak pernah dipakai untuk memilih apa pun. Hipotesis dibekukan sebelum run penuh.",
            ha="center", va="top", fontsize=9, color=TEKS2)
    fig.tight_layout()
    fig.savefig(OUT / "gambar1_alur_protokol.png", dpi=200)
    plt.close(fig)


def gambar_kurva():
    df = pd.read_csv(RUN08 / "riwayat_per_epoch.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for v in WARNA:
        r = df[df.varian == v].groupby("epoch")[["loss_val", "bacc_val"]].mean()
        for a, kol in zip(ax, ("loss_val", "bacc_val")):
            a.plot(r.index, r[kol], color=WARNA[v], lw=2, marker=PENANDA[v], ms=5, label=LABEL[v])
    ax[0].set_title("(a) Loss validasi (NLL softmax)", loc="left", fontsize=11, color=TEKS)
    ax[1].set_title("(b) BACC validasi (argmax)", loc="left", fontsize=11, color=TEKS)
    ax[1].set_ylim(0.55, 0.80)
    for a in ax:
        a.set_xlabel("Epoch")
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_xticks(range(2, 21, 2))
    ax[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "gambar3_kurva_validasi.png", dpi=200)
    plt.close(fig)


def gambar_delta():
    m05 = json.loads((RUN05 / "metrics.json").read_text())
    m06 = json.loads((RUN06 / "metrics.json").read_text())
    m08 = json.loads((RUN08 / "metrics.json").read_text())
    k = "R-cutmix|argmax − A0|argmax"
    data = [("Eksp. 05\nsplit v0 seed 0\n(eksploratif)", m05["banding_a3_vs_A0"]["R-cutmix − A0 | argmax"]["selisih_per_fold"]),
            ("Eksp. 06\nsplit v0 seed 1–2\n(konfirmasi 1)", m06["konfirmasi"]["H1_argmax_vs_A0_argmax"][k]["selisih_per_fold"]),
            ("Eksp. 08\nsplit v1 seed 1–2\n(konfirmasi 2)", m08["konfirmasi"]["H1_argmax_vs_A0_argmax"][k]["selisih_per_fold"])]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = np.random.default_rng(0)
    for i, (nama, d) in enumerate(data):
        d = np.array(d) * 100
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(d)), d, s=40, color=WARNA["R-cutmix"], edgecolor="white",
                   lw=1, zorder=3)
        ax.hlines(d.mean(), i - 0.25, i + 0.25, color=TEKS, lw=2, zorder=4)
        ax.text(i + 0.3, d.mean(), f"rata-rata +{d.mean():.2f}".replace(".", ","), va="center", fontsize=9,
                color=TEKS)
    ax.axhline(0, color=TEKS2, lw=1)
    ax.axhline(2, color=TEKS2, lw=1, ls="--")
    ax.text(2.55, 2.1, "SESOI 2 poin", fontsize=8, color=TEKS2, ha="right", va="bottom")
    ax.set_xticks(range(3), [d[0] for d in data], fontsize=9)
    ax.set_xlim(-0.5, 2.7)
    ax.set_ylabel("Δ BACC uji per fold (poin)\nCutMix − A0, keduanya argmax")
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "gambar2_delta_per_fold.png", dpi=200)
    plt.close(fig)


def gambar_konfusi():
    """Matriks konfusi dari analisis_sekunder.json, digambar pada ukuran cetak (lebar ±16 cm)."""
    a = json.loads((RUN08 / "analisis_sekunder.json").read_text())
    kelas = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.45))
    for i, (a_, (nama, cm)) in enumerate(zip(ax, a["matriks_konfusi_baris"].items())):
        cm = np.array(cm) * 100
        a_.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for r in range(7):
            for c in range(7):
                a_.text(c, r, f"{cm[r, c]:.0f}", ha="center", va="center", fontsize=5.6,
                        color="white" if cm[r, c] > 55 else TEKS)
        a_.set_xticks(range(7), kelas, fontsize=5.5, rotation=90)
        a_.set_yticks(range(7), kelas if i == 0 else [""] * 7, fontsize=5.5)
        a_.tick_params(length=0, pad=1.5)
        a_.set_title(nama, fontsize=7, color=TEKS, pad=3)
        a_.set_xlabel("Prediksi", fontsize=6, labelpad=1.5)
        for s in a_.spines.values():
            s.set_visible(False)
    ax[0].set_ylabel("Label sebenarnya", fontsize=6, labelpad=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "gambar4_matriks_konfusi.png", dpi=300)
    plt.close(fig)


def gambar_eksternal():
    """Forest plot Δ BACC terhadap A0|argmax pada ISIC 2018 Test (rata-rata 3 seed, CI 95% bootstrap berstrata)."""
    m = json.loads((RUN11 / "metrics.json").read_text())["deskriptif_vs_A0"]
    nama = {"A0|bias_val": "A0 + bias_val", "A0-ES|argmax": "A0 + early stopping", "A0-LS|argmax": "A0 + label smoothing",
            "A0-WD|argmax": "A0 + weight decay 0,5", "R-mixup|argmax": "Mixup", "R-sd|argmax": "Stochastic depth",
            "R-cutmix|argmax": "CutMix", "RN50-A0|argmax": "ResNet-50", "RN50-cutmix|argmax": "ResNet-50 + CutMix"}
    baris = []
    for k, v in m.items():
        kiri = k.split(" − ")[0]
        baris.append((nama[kiri], 100 * v["selisih"], 100 * v["ci95"][0], 100 * v["ci95"][1], kiri == "R-cutmix|argmax"))
    baris.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7, 4.0))
    for i, (n, d, lo, hi, utama) in enumerate(baris):
        w = WARNA["R-cutmix"] if utama else WARNA["A0"]
        ax.hlines(i, lo, hi, color=w, lw=2, zorder=2)
        ax.scatter(d, i, s=55 if utama else 40, color=w, marker="D" if utama else "o", edgecolor="white", lw=1, zorder=3)
        ax.text(hi + 0.25, i, f"{d:+.2f}".replace(".", ","), va="center", fontsize=8.5, color=TEKS,
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)
    ax.axvline(0, color=TEKS2, lw=1)
    ax.axvline(2, color=TEKS2, lw=1, ls="--")
    ax.text(2.1, len(baris) - 0.4, "SESOI 2 poin", fontsize=8, color=TEKS2, va="top")
    ax.set_yticks(range(len(baris)), [r[0] for r in baris], fontsize=9)
    ax.set_xlabel("Δ BACC uji ISIC 2018 terhadap A0 argmax (poin), CI 95%")
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "gambar5_uji_eksternal.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    gambar_alur()
    gambar_kurva()
    gambar_delta()
    gambar_konfusi()
    gambar_eksternal()
    print("tersimpan di", OUT, sorted(p.name for p in OUT.iterdir()))
