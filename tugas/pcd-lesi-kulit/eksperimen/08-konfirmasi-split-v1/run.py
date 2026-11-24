"""Eksperimen 08 — ulangan konfirmasi eksperimen 06 pada split v1 (dedup lintas lesion_id, eksperimen 07).

Pelatihan, varian, dan hiperparameter = eksperimen 05/06 (buat_model + latih dari ../05-regularisasi/run.py,
alur dari ../03-derm-v2/run.py). Yang berbeda:
  - split dibaca dari data/split/folds-v1-dedup.csv (grup = grup_v1), seed ulangan 1 dan 2;
  - loss validasi per epoch (loss_val, loss_val_la) tercatat di `riwayat` setiap run.

Setelah semua run selesai, ditambahkan ke metrics.json:
  konfirmasi         : H1, H2, eksploratif — fungsi yang sama persis dengan eksperimen 06
  konfirmasi.H3_fokus: R-cutmix|argmax − A0|argmax, satu uji (tanpa Holm)
  kurva_validasi     : ringkasan deskriptif loss validasi per epoch per varian
  banding_v0         : rata-rata BACC eksperimen 08 (v1) vs eksperimen 06 (v0), deskriptif (partisi berbeda)
Gambar: kurva_validasi.png.

Jalankan dari root proyek:
  uv run python tugas/pcd-lesi-kulit/eksperimen/08-konfirmasi-split-v1/run.py [--config config-cepat.yaml] [--lanjut hasil/<waktu>]
"""

import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

FOLDER = Path(__file__).resolve().parent
ROOT = next(p for p in FOLDER.parents if (p / "pyproject.toml").exists())
_spec = importlib.util.spec_from_file_location("eks06", FOLDER.parent / "06-konfirmasi-regularisasi" / "run.py")
eks06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eks06)
eks05, eks03, eks01 = eks06.eks05, eks06.eks03, eks06.eks01


def h3_fokus(run, m, cfg):
    st = cfg["statistik"]
    x, acuan = st["konfirmasi"]["fokus"], st["pembanding"]
    df = pd.read_csv(run / "ringkasan_per_fold.csv")
    h = eks06.uji(df, [(x, "argmax", acuan, "argmax")], m["rasio_uji_latih"])
    for v in h.values():
        v["didukung"] = bool(v["selisih_bacc_rata"] >= st["sesoi_bacc"] and v["p"] < st["alpha"])
    return h


def kurva_validasi(run, m):
    """Ringkasan loss validasi per epoch (deskriptif): epoch minimum, kenaikan akhir − minimum."""
    baris = [{"varian": h["varian"], "ulangan": h["ulangan"], "fold": h["fold"], **e}
             for h in m["per_run"] for e in h["riwayat"]]
    df = pd.DataFrame(baris)
    if "loss_val" not in df:
        return {}, df
    out = {}
    for v, g in df.groupby("varian", sort=False):
        per_run = g.groupby(["ulangan", "fold"])
        ep_min = per_run.apply(lambda d: int(d.loc[d.loss_val.idxmin(), "epoch"]))
        naik = per_run.apply(lambda d: float(d.loss_val.iloc[-1] - d.loss_val.min()))
        ep_bacc = per_run.apply(lambda d: int(d.loc[d.bacc_val.idxmax(), "epoch"]))
        rata = g.groupby("epoch")[["loss", "loss_val", "loss_val_la", "bacc_val"]].mean()
        out[v] = {"epoch_loss_val_min_median": float(ep_min.median()),
                  "epoch_loss_val_min_per_run": ep_min.tolist(),
                  "epoch_bacc_val_max_median": float(ep_bacc.median()),
                  "loss_val_akhir_minus_min_rata": float(naik.mean()),
                  "loss_val_akhir_rata": float(rata.loss_val.iloc[-1]),
                  "loss_val_min_kurva_rata": float(rata.loss_val.min()),
                  "kurva_rata": rata.round(4).reset_index().to_dict(orient="list")}
    return out, df


def gambar_kurva(df, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for v, g in df.groupby("varian", sort=False):
        r = g.groupby("epoch")[["loss", "loss_val", "bacc_val"]].mean()
        for a, kol in zip(ax, ("loss", "loss_val", "bacc_val")):
            a.plot(r.index, r[kol], marker=".", label=v)
    for a, j in zip(ax, ("Loss latih (dengan mixup/cutmix bila ada)", "Loss validasi (NLL softmax)",
                         "BACC validasi (argmax)")):
        a.set_title(j, fontsize=10)
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("Eksperimen 08 — rata-rata 10 run per varian (split v1, seed ulangan 1 dan 2)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def banding_v0(m, cfg):
    p = cfg["statistik"].get("pembanding_v0")
    if not p or not (ROOT / p / "ringkasan_per_fold.csv").exists():
        return {}
    v0 = pd.read_csv(ROOT / p / "ringkasan_per_fold.csv")
    out = {}
    for k, s in m["ringkasan"].items():
        v, kep = k.split("|")
        g = v0[(v0.varian == v) & (v0.keputusan == kep)]["bacc"]
        if len(g):
            out[k] = {"bacc_v1": s["bacc"]["rata"], "bacc_v0": float(g.mean()),
                      "selisih_v1_minus_v0": float(s["bacc"]["rata"] - g.mean())}
    return out


def analisis(run):
    m = json.loads((run / "metrics.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    m["konfirmasi"]["H3_fokus"] = h3_fokus(run, m, cfg)
    m["konfirmasi"]["catatan"] = "split v1 dedup (eksperimen 07), seed ulangan 1 dan 2; dibekukan di README 25 Nov 2026"
    kv, df = kurva_validasi(run, m)
    m["kurva_validasi"] = kv
    m["banding_v0"] = banding_v0(m, cfg)
    (run / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
    if len(df) and "loss_val" in df:
        df.to_csv(run / "riwayat_per_epoch.csv", index=False)
        gambar_kurva(df, run / "contoh" / "kurva_validasi.png")
    print("\nH3 (fokus):")
    for k, h in m["konfirmasi"]["H3_fokus"].items():
        print(f"  {k:<36}{h['selisih_bacc_rata']:>+9.4f}  {h['n_fold_positif']}/{h['n_fold']} fold +  p {h['p']:.3f}"
              f"  {'DIDUKUNG' if h['didukung'] else 'tidak didukung'}")
    print("\nLoss validasi:")
    for v, s in kv.items():
        print(f"  {v:<12} epoch min (median) {s['epoch_loss_val_min_median']:>4.1f}  akhir−min {s['loss_val_akhir_minus_min_rata']:.4f}"
              f"  akhir {s['loss_val_akhir_rata']:.4f}")
    print("\nv1 − v0 (deskriptif):")
    for k, s in m["banding_v0"].items():
        print(f"  {k:<22}{s['bacc_v1']:.4f} − {s['bacc_v0']:.4f} = {s['selisih_v1_minus_v0']:+.4f}")


if __name__ == "__main__":
    run = eks03.main(folder=FOLDER, pembuat=eks05.buat_model, pelatih=eks05.latih)
    eks06.konfirmasi(run)
    analisis(run)
