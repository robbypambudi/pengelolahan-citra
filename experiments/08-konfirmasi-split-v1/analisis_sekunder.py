"""Analisis sekunder eksperimen 08 dari prediksi tersimpan (tanpa melatih ulang). EKSPLORATIF.

Uji ini ditambahkan SETELAH hasil utama dilihat, jadi hanya deskriptif/eksploratif:
  - corrected resampled t-test (Nadeau & Bengio, 2003) untuk F1 makro, MCC, presisi makro, ECE, log loss
    pada pasangan R-cutmix|argmax vs A0|argmax dan R-cutmix|argmax vs A0|bias_val (n = 10 fold);
  - matriks konfusi gabungan 10 fold (dinormalisasi per baris) untuk A0|argmax, A0|bias_val, R-cutmix|argmax;
  - presisi/recall/F1 per kelas dari prediksi gabungan.

Pakai (dari root proyek):
  uv run python experiments/08-konfirmasi-split-v1/analisis_sekunder.py hasil/<run>
Keluaran: <run>/analisis_sekunder.json, <run>/contoh/matriks_konfusi.png
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parents[1]
sys.path.insert(0, str(ROOT))
from citra.imbalance import terapkan_bias  # noqa: E402

_s = importlib.util.spec_from_file_location("mt", FOLDER.parent / "05-regularisasi" / "metrik_tambahan.py")
mt = importlib.util.module_from_spec(_s)
_s.loader.exec_module(mt)
KELAS, K = mt.KELAS, mt.K
NAMA = {("A0", "argmax"): "A0 (argmax)", ("A0", "bias_val"): "A0 + bias_val", ("R-cutmix", "argmax"): "CutMix (argmax)"}


def uji_t_terkoreksi(d, rasio):
    from scipy import stats
    d = np.asarray(d, float)
    k = len(d)
    t = d.mean() / np.sqrt((1 / k + rasio) * d.var(ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def muat(run, varian, kep):
    out = []
    for f in sorted((run / "per_run").glob(f"{varian}_r*_f*.json")):
        info = json.loads(f.read_text())
        df = pd.read_csv(f.with_name(f.stem + "_preds.csv"))
        y = df["dx"].map(KELAS.index).to_numpy()
        p = df[[f"p_{k}" for k in KELAS]].to_numpy(dtype=np.float64)
        p = p / p.sum(1, keepdims=True)
        if kep == "bias_val":
            p = terapkan_bias(p, np.asarray(info["bias_val"]))
        out.append(((info["ulangan"], info["fold"]), y, p, info["keputusan"][kep]["uji"]))
    return out


def main(run):
    run = (FOLDER / run).resolve() if not Path(run).is_absolute() else Path(run)
    m = json.loads((run / "metrics.json").read_text())
    rasio = m["rasio_uji_latih"]
    data = {k: muat(run, *k) for k in NAMA}
    per_fold = {}
    for k, lst in data.items():
        rows = {}
        for key, y, p, asli in lst:
            h = mt.metrik(y, p)
            rows[key] = {"f1_makro": h["f1_makro"], "mcc": h["mcc"], "presisi_makro": h["presisi_makro"],
                         "log_loss": h["log_loss"], "ece": asli["ece"], "bacc": h["recall_makro"]}
        per_fold[k] = pd.DataFrame(rows).T
    uji = {}
    for a, b in ((("R-cutmix", "argmax"), ("A0", "argmax")), (("R-cutmix", "argmax"), ("A0", "bias_val"))):
        nama = f"{NAMA[a]} − {NAMA[b]}"
        uji[nama] = {}
        for met in ("bacc", "f1_makro", "mcc", "presisi_makro", "ece", "log_loss"):
            d = (per_fold[a][met] - per_fold[b][met]).to_numpy()
            t, p = uji_t_terkoreksi(d, rasio)
            uji[nama][met] = {"selisih_rata": float(d.mean()), "n_fold_positif": int((d > 0).sum()),
                              "n_fold": int(len(d)), "t": t, "p": p}
    per_kelas, cms = {}, {}
    for k, lst in data.items():
        y = np.concatenate([x[1] for x in lst])
        yh = np.concatenate([x[2].argmax(1) for x in lst])
        pr, rc, f1, n = precision_recall_fscore_support(y, yh, labels=range(K), zero_division=0)
        per_kelas[NAMA[k]] = {c: {"presisi": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                                  "n_prediksi_gabungan": int(n[i])} for i, c in enumerate(KELAS)}
        cm = confusion_matrix(y, yh, labels=range(K))
        cms[NAMA[k]] = (cm / cm.sum(1, keepdims=True)).round(4).tolist()
    keluar = {"sumber_run": run.name,
              "catatan": "EKSPLORATIF: ditambahkan setelah hasil utama dilihat; tanpa koreksi ganda. "
                         "Matriks konfusi & per kelas = gabungan 10 fold (tiap citra muncul 2× karena 2 ulangan split), "
                         "dinormalisasi per baris (recall).",
              "uji_sekunder": uji, "per_kelas_gabungan": per_kelas, "matriks_konfusi_baris": cms}
    (run / "analisis_sekunder.json").write_text(json.dumps(keluar, indent=2, ensure_ascii=False))

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    for a, (nama, cm) in zip(ax, cms.items()):
        cm = np.array(cm) * 100
        a.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(K):
            for j in range(K):
                a.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                       color="white" if cm[i, j] > 55 else "black")
        a.set_xticks(range(K), KELAS, fontsize=9)
        a.set_yticks(range(K), KELAS, fontsize=9)
        a.set_title(nama, fontsize=11)
        a.set_xlabel("Prediksi")
    ax[0].set_ylabel("Label sebenarnya")
    fig.suptitle("Matriks konfusi (% per baris), gabungan 10 fold uji split v1", fontsize=11)
    fig.tight_layout()
    fig.savefig(run / "contoh" / "matriks_konfusi.png", dpi=150)
    plt.close(fig)

    for nama, u in uji.items():
        print(f"\n{nama}")
        for met, h in u.items():
            print(f"  {met:<14}{h['selisih_rata']:>+9.4f}  {h['n_fold_positif']}/{h['n_fold']}  p {h['p']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
