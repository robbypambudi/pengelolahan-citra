"""Eksperimen 10 — baseline kuat dan backbone kedua pada split v1 (10 fold).

Pertanyaan: apakah keunggulan CutMix (eksperimen 08) hanya karena A0 kurang disetel?
Pelatihan = eksperimen 05/08 (`latih` dari ../05-regularisasi/run.py, alur ../03-derm-v2/run.py).
Yang baru:
  - varian A0-ES (early stopping: pulihkan epoch dengan NLL logit-adjusted validasi minimum),
    A0-LS (label smoothing 0,1), A0-WD (weight decay 0,05), dan ResNet-50 (polos, + CutMix);
  - prior latih disimpan per run, prediksi validasi dalam disimpan (`*_preds_val.csv`);
  - uji konfirmasi H4–H6 dengan rasio uji/latih konservatif (n_uji / n_latih);
  - kalibrasi: ECE pada probabilitas prior-seimbang (seperti eksperimen 05–08), ECE setelah prior latih
    dikembalikan, dan ECE setelah temperature scaling (T dipilih pada validasi dalam);
  - cek determinisme: A0 dan R-cutmix harus identik dengan eksperimen 08.

Jalankan dari root proyek:
  uv run python experiments/10-baseline-kuat/run.py [--config config-cepat.yaml] [--lanjut hasil/<waktu>]
Analisis saja (run sudah selesai):
  uv run python experiments/10-baseline-kuat/run.py --analisis hasil/<waktu>
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FOLDER = Path(__file__).resolve().parent
ROOT = next(p for p in FOLDER.parents if (p / "pyproject.toml").exists())
_spec = importlib.util.spec_from_file_location("eks06", FOLDER.parent / "06-konfirmasi-regularisasi" / "run.py")
eks06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eks06)
eks05, eks03, eks01 = eks06.eks05, eks06.eks03, eks06.eks01

from citra.data import KELAS  # noqa: E402
from citra.derm import ResNet50Polos  # noqa: E402
from citra.kalibrasi import cari_suhu, nll, sesuaikan_prior, terapkan_suhu  # noqa: E402


def buat_model(v, cm):
    if v.get("backbone") == "resnet50":
        return ResNet50Polos(n_kelas=len(KELAS), pralatih=True)
    return eks05.buat_model(v, cm)


def latih(model, X, M, y, idx_lat, idx_val, cfg, strategi, seed, varian):
    model, riwayat, prior = eks05.latih(model, X, M, y, idx_lat, idx_val, cfg, strategi, seed, varian)
    riwayat[-1]["prior_latih"] = [float(p) for p in prior]
    return model, riwayat, prior


# ------------------------------------------------------------------ uji konfirmasi
def _keluarga(df, pasangan, rasio, rasio_lama, st, holm=True):
    h = eks06.uji(df, pasangan, rasio)
    lama = eks06.uji(df, pasangan, rasio_lama)
    kunci = list(h)
    ph = eks01.holm([h[k]["p"] for k in kunci]) if holm and len(kunci) > 1 else [h[k]["p"] for k in kunci]
    for k, p in zip(kunci, ph):
        h[k]["p_holm"] = float(p)
        h[k]["p_rasio_lama"] = lama[k]["p"]
        h[k]["didukung"] = bool(h[k]["selisih_bacc_rata"] >= st["sesoi_bacc"] and p < st["alpha"])
    return h


def konfirmasi(run, m, cfg):
    st, kf = cfg["statistik"], cfg["statistik"]["konfirmasi"]
    df = pd.read_csv(run / "ringkasan_per_fold.csv")
    rasio = float(np.mean([h["n_uji"] / h["n_latih"] for h in m["per_run"]]))
    lama = m["rasio_uji_latih"]
    a = "argmax"
    out = {"aturan": "didukung bila selisih rata-rata ≥ sesoi_bacc dan p_holm < alpha (rasio konservatif); "
                     "dibekukan di README sebelum run",
           "rasio_konservatif": rasio, "rasio_lama": lama,
           "H4_cutmix_vs_baseline_kuat": _keluarga(df, [(kf["H4"]["x"], a, b, a) for b in kf["H4"]["lawan"]],
                                                   rasio, lama, st),
           "H5_baseline_kuat_vs_A0": _keluarga(df, [(x, a, kf["H5"]["lawan"], a) for x in kf["H5"]["x"]],
                                               rasio, lama, st),
           "H6_resnet50_cutmix": _keluarga(df, [(kf["H6"]["x"], a, kf["H6"]["lawan"], a)], rasio, lama, st,
                                           holm=False)}
    return out


# ------------------------------------------------------------------ kalibrasi
def kalibrasi(run, m):
    baris = []
    for h in m["per_run"]:
        nama = f"{h['varian']}_r{h['ulangan']}_f{h['fold']}"
        pu = pd.read_csv(run / "per_run" / f"{nama}_preds.csv")
        pv = pd.read_csv(run / "per_run" / f"{nama}_preds_val.csv")
        kol = [f"p_{k}" for k in KELAS]
        peta = {k: i for i, k in enumerate(KELAS)}
        yu, yv = pu.dx.map(peta).to_numpy(), pv.dx.map(peta).to_numpy()
        prior = np.array(h["riwayat"][-1]["prior_latih"])
        u_bal, v_bal = pu[kol].to_numpy(), pv[kol].to_numpy()
        u_pri, v_pri = sesuaikan_prior(u_bal, prior), sesuaikan_prior(v_bal, prior)
        t = cari_suhu(v_pri, yv)
        u_ts = terapkan_suhu(u_pri, t)
        baris.append({"varian": h["varian"], "ulangan": h["ulangan"], "fold": h["fold"], "suhu": t,
                      "ece_seimbang": eks01.ece(yu, u_bal), "ece_prior": eks01.ece(yu, u_pri),
                      "ece_ts": eks01.ece(yu, u_ts), "nll_seimbang": nll(yu, u_bal), "nll_prior": nll(yu, u_pri),
                      "nll_ts": nll(yu, u_ts),
                      "epoch_terpilih": h["riwayat"][-1].get("epoch_terpilih")})
    df = pd.DataFrame(baris)
    df.to_csv(run / "kalibrasi_per_fold.csv", index=False)
    kol = ["suhu", "ece_seimbang", "ece_prior", "ece_ts", "nll_seimbang", "nll_prior", "nll_ts"]
    out = {v: {k: {"rata": float(g[k].mean()), "sd": float(g[k].std(ddof=1)) if len(g) > 1 else float("nan")}
               for k in kol} for v, g in df.groupby("varian", sort=False)}
    es = df.dropna(subset=["epoch_terpilih"])
    for v, g in es.groupby("varian"):
        out[v]["epoch_terpilih"] = g["epoch_terpilih"].astype(int).tolist()
    return out


def determinisme(run, cfg):
    p = cfg["statistik"].get("determinisme")
    if not p or not (ROOT / p / "ringkasan_per_fold.csv").exists():
        return {}
    kunci = ["varian", "keputusan", "ulangan", "fold"]
    a = pd.read_csv(run / "ringkasan_per_fold.csv").set_index(kunci)
    b = pd.read_csv(ROOT / p / "ringkasan_per_fold.csv").set_index(kunci)
    sama = a.index.intersection(b.index)
    out = {}
    for v in sorted({i[0] for i in sama}):
        idx = [i for i in sama if i[0] == v]
        d = (a.loc[idx, "bacc"] - b.loc[idx, "bacc"]).abs()
        out[v] = {"n_baris": int(len(idx)), "selisih_bacc_maks": float(d.max())}
    return out


def analisis(run):
    m = json.loads((run / "metrics.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    m["konfirmasi"] = konfirmasi(run, m, cfg)
    m["kalibrasi"] = kalibrasi(run, m)
    m["determinisme_vs_eksperimen_08"] = determinisme(run, cfg)
    (run / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))

    print(f"\nrasio konservatif {m['konfirmasi']['rasio_konservatif']:.3f} (lama {m['konfirmasi']['rasio_lama']:.3f})")
    for nama, kel in m["konfirmasi"].items():
        if not nama.startswith("H"):
            continue
        print(f"\n{nama}:")
        for k, h in kel.items():
            print(f"  {k:<40}{h['selisih_bacc_rata']:>+8.4f}  {h['n_fold_positif']}/{h['n_fold']} +  p {h['p']:.4f}"
                  f"  p_holm {h['p_holm']:.4f}  (rasio lama p {h['p_rasio_lama']:.4f})"
                  f"  {'DIDUKUNG' if h['didukung'] else 'tidak didukung'}")
    print("\nKalibrasi (rata-rata):  ECE seimbang | ECE prior | ECE TS | suhu")
    for v, s in m["kalibrasi"].items():
        print(f"  {v:<12}{s['ece_seimbang']['rata']:.4f} | {s['ece_prior']['rata']:.4f} | {s['ece_ts']['rata']:.4f}"
              f" | {s['suhu']['rata']:.2f}" + (f"  epoch ES {s['epoch_terpilih']}" if "epoch_terpilih" in s else ""))
    print("\nDeterminisme vs eksperimen 08:", m["determinisme_vs_eksperimen_08"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--analisis":
        analisis((FOLDER / sys.argv[2]).resolve())
    else:
        analisis(eks03.main(folder=FOLDER, pembuat=buat_model, pelatih=latih))
