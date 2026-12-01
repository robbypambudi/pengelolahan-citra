"""Eksperimen 09 — analisis ulang keluaran eksperimen 01–08 tanpa melatih ulang (EKSPLORATIF).

Empat bagian, masing-masing menjawab satu kritik pada tinjauan 2 Des 2026:
  1. rasio      : sensitivitas putusan eksperimen 06/08 terhadap rasio uji/latih pada corrected
                  resampled t-test (0,25 = n_uji/(n_latih+n_val) vs 0,278 = n_uji/n_latih).
  2. kalibrasi  : ECE eksperimen 08 pada probabilitas prior-seimbang (seperti dilaporkan) vs setelah prior
                  latih dikembalikan (q ∝ p·π). Prior dihitung ulang persis dari split v1 + sub_validasi.
  3. tost       : uji ekuivalensi (TOST, ±SESOI) untuk 16 varian modul arsitektur vs A0 (eksperimen 01/03/04).
  4. gabungan   : urutan dan hasil uji R-cutmix − A0 (argmax) di eksperimen 05 → 06 → 08 (deskriptif).

Jalankan dari root proyek:
  uv run python experiments/09-analisis-ulang/run.py
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

FOLDER = Path(__file__).resolve().parent
ROOT = next(p for p in FOLDER.parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))
from citra import folder_run, simpan_metrik  # noqa: E402
from citra.data import KELAS  # noqa: E402
from citra.kalibrasi import nll, sesuaikan_prior  # noqa: E402
from citra.split import sub_validasi  # noqa: E402


def t_terkoreksi(d, rasio):
    d = np.asarray(d, float)
    k = len(d)
    se = math.sqrt((1 / k + rasio) * d.var(ddof=1))
    t = d.mean() / se
    return t, 2 * stats.t.sf(abs(t), k - 1), se


def holm(p):
    p = np.asarray(p, float)
    urut = np.argsort(p)
    adj = np.empty_like(p)
    berjalan = 0.0
    for i, j in enumerate(urut):
        berjalan = max(berjalan, min(1.0, (len(p) - i) * p[j]))
        adj[j] = berjalan
    return adj


def ece(y, prob, n_bin=15):   # sama dengan eksperimen 01
    conf, benar = prob.max(1), prob.argmax(1) == y
    tepi = np.linspace(0, 1, n_bin + 1)
    return float(sum(((conf > a) & (conf <= b)).mean() * abs(benar[(conf > a) & (conf <= b)].mean()
                                                             - conf[(conf > a) & (conf <= b)].mean())
                     for a, b in zip(tepi[:-1], tepi[1:]) if ((conf > a) & (conf <= b)).any()))


def muat(p):
    return json.loads((ROOT / p / "metrics.json").read_text())


# ------------------------------------------------------------------ 1. rasio
def rasio(cfg):
    out = {}
    for e in ("e06", "e08"):
        m = muat(cfg["run"][e])
        r_kons = float(np.mean([h["n_uji"] / h["n_latih"] for h in m["per_run"]]))
        out[e] = {"rasio_lama": m["rasio_uji_latih"], "rasio_konservatif": r_kons, "keluarga": {}}
        for kel, isi in m["konfirmasi"].items():
            if not kel.startswith(("H1", "H2")):
                continue
            kunci = list(isi)
            p_baru = [t_terkoreksi(isi[k]["selisih_per_fold"], r_kons)[1] for k in kunci]
            for k, pb, ph in zip(kunci, p_baru, holm(p_baru)):
                h = isi[k]
                out[e]["keluarga"].setdefault(kel, {})[k] = {
                    "selisih": h["selisih_bacc_rata"], "p_lama": h["p"], "p_holm_lama": h["p_holm"],
                    "didukung_lama": h["didukung"], "p_baru": float(pb), "p_holm_baru": float(ph),
                    "didukung_baru": bool(h["selisih_bacc_rata"] >= cfg["sesoi_bacc"] and ph < cfg["alpha"])}
    return out


# ------------------------------------------------------------------ 2. kalibrasi eksperimen 08
def prior_latih_v1(cfg):
    """Prior kelas data latih per (ulangan, fold), direkonstruksi persis seperti alur eksperimen 03."""
    meta = pd.read_csv(ROOT / "data/olahan/ham10000-256/meta.csv")
    sv = cfg["split_v1"]
    tabel = pd.read_csv(ROOT / sv["berkas"]).set_index("image").loc[meta["image"]]
    meta = meta.assign(**{sv["kolom_grup"]: tabel[sv["kolom_grup"]].to_numpy()})
    y = meta["dx"].map({k: i for i, k in enumerate(KELAS)}).to_numpy()
    out = {}
    for r in (1, 2):
        fold = tabel[f"fold_r{r}"].to_numpy()
        for f in range(5):
            idx_lat, _ = sub_validasi(meta, np.flatnonzero(fold != f), sv["frac_validasi"], seed=r * 100 + f,
                                      kolom_grup=sv["kolom_grup"])
            out[(r, f)] = (np.bincount(y[idx_lat], minlength=len(KELAS)) / len(idx_lat), len(idx_lat))
    return out


def kalibrasi(cfg):
    run = ROOT / cfg["run"]["e08"]
    m = muat(cfg["run"]["e08"])
    prior = prior_latih_v1(cfg)
    kol = [f"p_{k}" for k in KELAS]
    peta = {k: i for i, k in enumerate(KELAS)}
    baris, cocok = [], True
    for h in m["per_run"]:
        pi, n_lat = prior[(h["ulangan"], h["fold"])]
        cocok &= n_lat == h["n_latih"]
        p = pd.read_csv(run / "per_run" / f"{h['varian']}_r{h['ulangan']}_f{h['fold']}_preds.csv")
        y, pb = p.dx.map(peta).to_numpy(), p[kol].to_numpy()
        pp = sesuaikan_prior(pb, pi)
        baris.append({"varian": h["varian"], "ulangan": h["ulangan"], "fold": h["fold"],
                      "ece_seimbang": ece(y, pb), "ece_prior": ece(y, pp),
                      "nll_seimbang": nll(y, pb), "nll_prior": nll(y, pp),
                      "ece_dilaporkan": h["keputusan"]["argmax"]["uji"]["ece"]})
    df = pd.DataFrame(baris)
    out = {"n_latih_cocok_dengan_metrics": bool(cocok),
           "selisih_maks_ece_hitung_ulang_vs_dilaporkan": float((df.ece_seimbang - df.ece_dilaporkan).abs().max()),
           "per_varian": {v: {k: float(g[k].mean()) for k in ("ece_seimbang", "ece_prior", "nll_seimbang", "nll_prior")}
                          for v, g in df.groupby("varian", sort=False)}}
    a = df[df.varian == "A0"].set_index(["ulangan", "fold"])
    for v in ("R-mixup", "R-sd", "R-cutmix", "R-cutmix-sd"):
        b = df[df.varian == v].set_index(["ulangan", "fold"])
        out["per_varian"][v]["selisih_vs_A0"] = {k: float((b[k] - a[k]).mean()) for k in
                                                 ("ece_seimbang", "ece_prior", "nll_seimbang", "nll_prior")}
        out["per_varian"][v]["fold_ece_prior_lebih_baik"] = int(((b.ece_prior - a.ece_prior) < 0).sum())
    return out, df


# ------------------------------------------------------------------ 3. TOST
def selisih_per_fold(cfg, e, varian, kep):
    m = muat(cfg["run"][e])
    if e == "e01":   # eksperimen 01 tidak punya ringkasan_per_fold.csv; selisih per fold ada di metrics.json
        return np.array(m["banding_vs_A0"][varian]["selisih_per_fold"]), m
    df = pd.read_csv(ROOT / cfg["run"][e] / "ringkasan_per_fold.csv")
    a = df[(df.varian == varian) & (df.keputusan == kep)].set_index(["ulangan", "fold"])["bacc"]
    b = df[(df.varian == "A0") & (df.keputusan == kep)].set_index(["ulangan", "fold"])["bacc"]
    return (a - b).dropna().to_numpy(), m


def tost(cfg):
    out, s = {}, cfg["sesoi_bacc"]
    for e, isi in cfg["tost"].items():
        for v in isi["varian"]:
            d, m = selisih_per_fold(cfg, e, v, isi["keputusan"])
            r = float(np.mean([h["n_uji"] / h["n_latih"] for h in m["per_run"]]))
            t, p, se = t_terkoreksi(d, r)
            k = len(d)
            p_bawah = stats.t.sf((d.mean() + s) / se, k - 1)       # H0: Δ ≤ −SESOI
            p_atas = stats.t.cdf((d.mean() - s) / se, k - 1)       # H0: Δ ≥ +SESOI
            ci90 = d.mean() + np.array([-1, 1]) * stats.t.ppf(0.95, k - 1) * se
            p_tost = float(max(p_bawah, p_atas))
            putusan = ("setara (TOST)" if p_tost < cfg["alpha"] else
                       "lebih buruk bermakna" if (p < cfg["alpha"] and d.mean() < 0) else
                       "lebih baik bermakna" if (p < cfg["alpha"] and d.mean() > 0) else "tak tentu")
            out[f"{e}:{v}"] = {"keputusan": isi["keputusan"], "n_fold": k, "selisih": float(d.mean()),
                               "ci90": ci90.tolist(), "p_beda": float(p), "p_tost": p_tost, "rasio": r,
                               "putusan": putusan}
    ringkas = pd.Series([x["putusan"] for x in out.values()]).value_counts().to_dict()
    return {"sesoi": s, "per_varian": out, "ringkasan": ringkas}


# ------------------------------------------------------------------ 4. bukti berurutan
def gabungan(cfg):
    baris = []
    m5 = muat(cfg["run"]["e05"])
    h = m5["banding_a3_vs_A0"]["R-cutmix − A0 | argmax"]
    baris.append({"eksperimen": "05", "split": "v0 seed 0", "peran": "eksploratif (pembangkit hipotesis)",
                  "selisih": h["selisih_bacc_rata"], "fold_positif": f"{h['n_fold_positif']}/5", "p": h["p"],
                  "p_holm": h.get("p_holm"), "putusan": "tanpa klaim"})
    for e, lbl, split in (("e06", "06", "v0 seed 1–2"), ("e08", "08", "v1 seed 1–2")):
        k = muat(cfg["run"][e])["konfirmasi"]["H1_argmax_vs_A0_argmax"]["R-cutmix|argmax − A0|argmax"]
        baris.append({"eksperimen": lbl, "split": split, "peran": "konfirmasi (hipotesis dibekukan)",
                      "selisih": k["selisih_bacc_rata"], "fold_positif": f"{k['n_fold_positif']}/{k['n_fold']}",
                      "p": k["p"], "p_holm": k["p_holm"],
                      "putusan": "didukung" if k["didukung"] else "tidak didukung"})
    return {"catatan": "Eksperimen 08 dirancang SETELAH eksperimen 06 gagal tipis (p_holm 0,056) dengan hipotesis "
                       "yang sama. Ketiga partisi memakai citra yang sama, jadi tidak independen; tabel ini "
                       "deskriptif dan tidak digabung menjadi satu nilai p.", "urutan": baris}


def main():
    cfg = yaml.safe_load((FOLDER / "config.yaml").read_text())
    run = folder_run(FOLDER, FOLDER / "config.yaml")
    hasil_kal, df_kal = kalibrasi(cfg)
    df_kal.to_csv(run / "kalibrasi_e08_per_fold.csv", index=False)
    m = {"nama": cfg["nama"], "rasio": rasio(cfg), "kalibrasi_e08": hasil_kal, "tost_arsitektur": tost(cfg),
         "bukti_berurutan_cutmix": gabungan(cfg)}
    simpan_metrik(run, m)

    print(f"Hasil: {run}\n\n1. Rasio uji/latih")
    for e, isi in m["rasio"].items():
        print(f"  {e}: lama {isi['rasio_lama']:.3f}, konservatif {isi['rasio_konservatif']:.3f}")
        for kel, h in isi["keluarga"].items():
            for k, x in h.items():
                print(f"    {kel[:2]} {k:<34} p_holm {x['p_holm_lama']:.4f} → {x['p_holm_baru']:.4f}"
                      f"  {x['didukung_lama']} → {x['didukung_baru']}")
    print("\n2. Kalibrasi eksperimen 08 (ECE seimbang → prior)")
    k = m["kalibrasi_e08"]
    print(f"  n_latih cocok: {k['n_latih_cocok_dengan_metrics']}; selisih ECE hitung ulang maks "
          f"{k['selisih_maks_ece_hitung_ulang_vs_dilaporkan']:.2e}")
    for v, s in k["per_varian"].items():
        print(f"  {v:<12} ECE {s['ece_seimbang']:.4f} → {s['ece_prior']:.4f}   NLL {s['nll_seimbang']:.4f} → {s['nll_prior']:.4f}")
    print("\n3. TOST arsitektur:", m["tost_arsitektur"]["ringkasan"])
    for v, x in m["tost_arsitektur"]["per_varian"].items():
        print(f"  {v:<22} Δ {100 * x['selisih']:+.2f}  CI90 [{100 * x['ci90'][0]:+.2f}, {100 * x['ci90'][1]:+.2f}]"
              f"  p_tost {x['p_tost']:.3f}  {x['putusan']}")
    print("\n4. Urutan bukti CutMix")
    for b in m["bukti_berurutan_cutmix"]["urutan"]:
        print(f"  {b['eksperimen']} {b['split']:<12} Δ {100 * b['selisih']:+.2f}  {b['fold_positif']}  "
              f"p {b['p']:.4f}  {b['putusan']}")


if __name__ == "__main__":
    main()
