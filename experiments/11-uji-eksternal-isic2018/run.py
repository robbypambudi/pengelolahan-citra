"""Eksperimen 11 — uji eksternal SEKALI pada ISIC 2018 Task 3 Test (protokol dibekukan di README.md).

Alur:
  1. cache citra uji 256 px + mask Otsu (fungsi yang sama dengan cache HAM10000, eksperimen 01);
  2. cek tumpang tindih uji–latih (metode eksperimen 07: embedding + pHash/NCC → SIFT/RANSAC);
  3. latih setiap varian pada seluruh HAM10000 (minus validasi dalam 10% per grup_v1), 3 seed;
  4. evaluasi sekali pada data uji; uji X1–X4 dengan bootstrap berpasangan berstrata per kelas.

Pelatihan memakai `buat_model` dan `latih` eksperimen 10 (= eksperimen 05/08 + ResNet-50 + prior latih).

Jalankan dari root proyek:
  uv run python experiments/11-uji-eksternal-isic2018/run.py [--config config-cepat.yaml] [--lanjut hasil/<waktu>]
"""

import argparse
import importlib.util
import json
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
import yaml  # noqa: E402

FOLDER = Path(__file__).resolve().parent
ROOT = next(p for p in FOLDER.parents if (p / "pyproject.toml").exists())
_spec = importlib.util.spec_from_file_location("eks10", FOLDER.parent / "10-baseline-kuat" / "run.py")
eks10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eks10)
eks01 = eks10.eks01

from citra import folder_run, seed_semua, simpan_metrik  # noqa: E402
from citra.data import KELAS  # noqa: E402
from citra.duplikat import PencocokSIFT, hash_dihedral, ncc_dihedral  # noqa: E402
from citra.imbalance import cari_bias_bacc, terapkan_bias  # noqa: E402
from citra.kalibrasi import bootstrap_berpasangan, cari_suhu, nll, sesuaikan_prior, terapkan_suhu  # noqa: E402
from citra.split import sub_validasi  # noqa: E402
from siapkan import PARAM_OTSU, _olah, muat_cache  # noqa: E402  (path eksperimen 01 ditambahkan eks02)

K = len(KELAS)
PETA = {k: i for i, k in enumerate(KELAS)}


# ------------------------------------------------------------------ 1. cache data uji
def cache_uji(cfg):
    d = cfg["data"]
    sumber = ROOT / d["uji_input"]
    nama = f"uji-{sumber.name}-{d['ukuran_cache']}" + (f"-n{d['maks_uji']}" if d["maks_uji"] else "")
    out = ROOT / "data" / "olahan" / nama
    if not (out / "info.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        lab = pd.read_csv(ROOT / d["uji_label"])
        lab["dx"] = lab[[k.upper() for k in KELAS]].to_numpy().argmax(1)
        lab["dx"] = [KELAS[i] for i in lab["dx"]]
        if d["maks_uji"]:
            lab = lab.sample(n=d["maks_uji"], random_state=cfg["seed"]).sort_values("image").reset_index(drop=True)
        t0 = time.time()
        n, s = len(lab), d["ukuran_cache"]
        X, M = np.zeros((n, s, s, 3), np.uint8), np.zeros((n, s, s), np.uint8)
        gagal, ukuran_asli = np.zeros(n, bool), []
        with Pool(16) as pool:
            for i, (img, mask, info) in enumerate(pool.imap(_olah, [(sumber / f"{x}.jpg", s) for x in lab.image],
                                                            chunksize=16)):
                X[i], M[i], gagal[i] = img, mask, info["gagal"]
        for x in lab.image:
            h, w = cv2.imread(str(sumber / f"{x}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_8).shape
            ukuran_asli.append(f"{w * 8}x{h * 8}")
        np.save(out / "citra.npy", X)
        np.save(out / "mask_otsu.npy", M)
        lab[["image", "dx"]].assign(otsu_gagal=gagal, ukuran_kira=ukuran_asli).to_csv(out / "meta.csv", index=False)
        (out / "info.json").write_text(json.dumps({"ukuran": s, "n": n, "param_otsu": PARAM_OTSU,
                                                   "otsu_gagal": int(gagal.sum()), "sumber": d["uji_input"],
                                                   "detik": round(time.time() - t0, 1)}, indent=2))
    meta = pd.read_csv(out / "meta.csv")
    return meta, np.load(out / "citra.npy", mmap_mode="r"), np.load(out / "mask_otsu.npy", mmap_mode="r")


# ------------------------------------------------------------------ 2. tumpang tindih uji–latih
def embedding(X):
    """Sama dengan eksperimen 07: MobileNetV3-Large ImageNet, rata-rata 8 transformasi dihedral, ternormalisasi."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V1").eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 256):
            x = torch.from_numpy(np.asarray(X[s:s + 256])).to(dev).permute(0, 3, 1, 2).float() / 255
            x = (torch.nn.functional.interpolate(x, 224, mode="area") - mean) / std
            acc = sum(m.avgpool(m.features(torch.rot90(f, k, (2, 3)))).flatten(1)
                      for f in (x, x.flip(3)) for k in range(4))
            out.append(torch.nn.functional.normalize(acc, dim=1))
    return torch.cat(out)


def hash_folder(folder, nama):
    return np.stack([hash_dihedral(cv2.imread(str(folder / f"{i}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_2))
                     for i in nama])


def jarak_silang(hu, hl, blok=256):
    """Jarak Hamming pHash minimum lintas transformasi, uji (n_u) × latih (n_l), simetris terhadap arah."""
    out = np.full((len(hu), len(hl)), 64, np.uint8)
    for i in range(0, len(hu), blok):
        a = np.bitwise_count(hu[i:i + blok, :, None] ^ hl[None, None, :, 0]).min(1)
        b = np.bitwise_count(hl[None, :, :] ^ hu[i:i + blok, None, 0:1]).min(2)
        out[i:i + blok] = np.minimum(a, b)
    return out


def lembar(Xu, Xl, pasangan, label, path, kolom=6):
    if not pasangan:
        return
    tiles = []
    for (a, b), t in zip(pasangan, label):
        im = np.hstack([cv2.resize(np.asarray(Xu[a]), (150, 150)), np.full((150, 4, 3), 255, np.uint8),
                        cv2.resize(np.asarray(Xl[b]), (150, 150))])
        im = np.vstack([im, np.full((22, 304, 3), 255, np.uint8)])
        cv2.putText(im, t, (2, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        tiles.append(np.pad(im, ((4, 4), (4, 4), (0, 0)), constant_values=200))
    while len(tiles) % kolom:
        tiles.append(np.full_like(tiles[0], 200))
    rows = [np.hstack(tiles[r:r + kolom]) for r in range(0, len(tiles), kolom)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def tumpang_tindih(run, cfg, mu, Xu, Mu, ml, Xl, Ml):
    tt, d = cfg["tumpang_tindih"], cfg["data"]
    path = run / "tumpang_tindih.csv"
    if path.exists():
        return pd.read_csv(path), json.loads((run / "tumpang_tindih.json").read_text())
    t0 = time.time()
    Eu, El = embedding(Xu), embedding(Xl)
    tetangga = (Eu @ El.T).topk(tt["k_tetangga"], dim=1).indices.cpu().numpy()
    kand = {(a, int(b)) for a in range(len(mu)) for b in tetangga[a]}
    n_emb = len(kand)
    z = np.load(ROOT / "data/olahan/hash-ham10000.npz", allow_pickle=True)
    posisi = {im: i for i, im in enumerate(z["image"])}
    hl = z["h"][[posisi[im] for im in ml.image]]
    hu = hash_folder(ROOT / d["uji_input"], mu.image)[:, 0, :]
    dp = jarak_silang(hu, hl[:, 0, :])
    i_p, j_p = np.nonzero(dp <= tt["phash_maks"])
    abu = np.concatenate([np.stack([cv2.cvtColor(np.asarray(x), cv2.COLOR_RGB2GRAY) for x in Xu]),
                          np.stack([cv2.cvtColor(np.asarray(x), cv2.COLOR_RGB2GRAY) for x in Xl])])
    ncc = ncc_dihedral(abu, np.stack([i_p, j_p + len(mu)], 1)) if len(i_p) else np.array([])
    kand |= {(int(a), int(b)) for a, b in zip(i_p[ncc >= tt["ncc_min"]], j_p[ncc >= tt["ncc_min"]])}
    pc = PencocokSIFT()
    ker = np.ones((2 * tt["dilasi_mask_px"] + 1,) * 2, np.uint8)
    for a in sorted({a for a, _ in kand}):
        pc.tambah(("u", a), np.asarray(Xu[a]), None if mu.otsu_gagal[a] else cv2.dilate(np.asarray(Mu[a]), ker) * 255)
    for b in sorted({b for _, b in kand}):
        pc.tambah(("l", b), np.asarray(Xl[b]), None if ml.otsu_gagal[b] else cv2.dilate(np.asarray(Ml[b]), ker) * 255)
    baris = [{"uji": mu.image[a], "latih": ml.image[b], "dx_uji": mu.dx[a], "dx_latih": ml.dx[b],
              "phash": int(dp[a, b]), "inlier": pc.inlier(("u", a), ("l", b)), "i": a, "j": b} for a, b in sorted(kand)]
    df = pd.DataFrame(baris).sort_values("inlier", ascending=False)
    df = df[df.inlier >= tt["inlier_ragu"]].reset_index(drop=True)
    df["kelas"] = np.where(df.inlier >= tt["inlier_kuat"], "tumpang_tindih", "ragu")
    df.to_csv(path, index=False)
    ringkas = {"n_kandidat": len(kand), "n_kandidat_embedding": n_emb,
               "n_pasangan_tumpang_tindih": int((df.kelas == "tumpang_tindih").sum()),
               "n_pasangan_ragu": int((df.kelas == "ragu").sum()),
               "n_citra_uji_tumpang_tindih": int(df[df.kelas == "tumpang_tindih"].uji.nunique()),
               "n_citra_uji_ragu_saja": int(len(set(df[df.kelas == "ragu"].uji) - set(df[df.kelas == "tumpang_tindih"].uji))),
               "label_sama_pada_tumpang_tindih": float((df[df.kelas == "tumpang_tindih"].dx_uji
                                                        == df[df.kelas == "tumpang_tindih"].dx_latih).mean())
               if (df.kelas == "tumpang_tindih").any() else None,
               "menit": round((time.time() - t0) / 60, 2)}
    (run / "tumpang_tindih.json").write_text(json.dumps(ringkas, indent=2))
    for kelas in ("tumpang_tindih", "ragu"):
        s = df[df.kelas == kelas].head(120)
        lembar(Xu, Xl, list(zip(s.i, s.j)), [f"{u[5:]}~{l[5:]} {x}/{y} i{n}" for u, l, x, y, n in
                                             zip(s.uji, s.latih, s.dx_uji, s.dx_latih, s.inlier)],
               run / "contoh" / f"{kelas}.jpg")
    return df, ringkas


# ------------------------------------------------------------------ 3. latih + prediksi
def latih_semua(run, cfg, ml, Xl, Ml, yl, Xu, Mu, yu):
    sv = cfg["split"]
    tabel = pd.read_csv(ROOT / sv["berkas"]).set_index("image").loc[ml.image]
    ml = ml.assign(**{sv["kolom_grup"]: tabel[sv["kolom_grup"]].to_numpy()})
    idx_semua, idx_u = np.arange(len(ml)), np.arange(len(yu))
    for s in cfg["seed_latih"]:
        idx_lat, idx_val = sub_validasi(ml, idx_semua, sv["frac_validasi"], seed=s, kolom_grup=sv["kolom_grup"])
        assert not set(ml[sv["kolom_grup"]].iloc[idx_lat]) & set(ml[sv["kolom_grup"]].iloc[idx_val])
        for v in cfg["varian"]:
            path = run / "per_run" / f"{v['kode']}_s{s}.json"
            if path.exists():
                print(f"[lewati] {path.name}")
                continue
            seed = cfg["seed"] + 1000 * s
            seed_semua(seed)
            t0 = time.time()
            model = eks10.buat_model(v, cfg["model"])
            model, riwayat, prior = eks10.latih(model, Xl, Ml, yl, idx_lat, idx_val, cfg, cfg["strategi"], seed, v)
            p_val = eks01.prediksi(model, Xl, Ml, idx_val, cfg)
            p_uji = eks01.prediksi(model, Xu, Mu, idx_u, cfg)
            bias, _ = cari_bias_bacc(p_val, yl[idx_val], K)
            hasil = {"varian": v["kode"], "seed_latih": s, "seed": seed, "n_latih": int(len(idx_lat)),
                     "n_validasi": int(len(idx_val)), "n_uji": int(len(idx_u)), "bias_val": bias.round(2).tolist(),
                     "prior_latih": [float(p) for p in prior], "riwayat": riwayat,
                     "menit": round((time.time() - t0) / 60, 2),
                     "uji": {"argmax": eks01.hitung_metrik(yu, p_uji),
                             "bias_val": eks01.hitung_metrik(yu, terapkan_bias(p_uji, bias))}}
            path.write_text(json.dumps(hasil, indent=2, ensure_ascii=False))
            kol = [f"p_{k}" for k in KELAS]
            pd.DataFrame(p_uji, columns=kol).to_csv(run / "per_run" / f"{v['kode']}_s{s}_preds.csv", index=False)
            pd.DataFrame(p_val, columns=kol).assign(idx=idx_val, y=yl[idx_val]).to_csv(
                run / "per_run" / f"{v['kode']}_s{s}_preds_val.csv", index=False)
            print(f"{v['kode']:12s} s{s}: uji BACC {hasil['uji']['argmax']['bacc']:.4f} | +bias_val "
                  f"{hasil['uji']['bias_val']['bacc']:.4f} | {hasil['menit']} mnt", flush=True)
            del model
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ 4. analisis
def bacc_cepat(y, pred):
    """BACC = rata-rata recall per kelas (kelas yang tidak muncul di y diabaikan, seperti sklearn)."""
    ada = np.bincount(y, minlength=K) > 0
    benar = np.bincount(y[pred == y], minlength=K)
    return float((benar[ada] / np.bincount(y, minlength=K)[ada]).mean())


def muat_prediksi(run, cfg):
    P = {}
    for v in cfg["varian"]:
        for s in cfg["seed_latih"]:
            h = json.loads((run / "per_run" / f"{v['kode']}_s{s}.json").read_text())
            pu = pd.read_csv(run / "per_run" / f"{v['kode']}_s{s}_preds.csv").to_numpy()
            pv = pd.read_csv(run / "per_run" / f"{v['kode']}_s{s}_preds_val.csv")
            P[(v["kode"], s)] = {"argmax": pu, "bias_val": terapkan_bias(pu, np.array(h["bias_val"])),
                                 "val": pv[[f"p_{k}" for k in KELAS]].to_numpy(), "y_val": pv.y.to_numpy(),
                                 "prior": np.array(h["prior_latih"]), "riwayat": h["riwayat"]}
    return P


def uji_hipotesis(y, P, pasangan, cfg, subset=None):
    st = cfg["statistik"]
    idx0 = np.arange(len(y)) if subset is None else np.flatnonzero(subset)
    yy, seeds = y[idx0], cfg["seed_latih"]
    pred = {(v, k, s): P[(v, s)][k][idx0].argmax(1) for v, k, _, _ in pasangan for s in seeds}
    pred |= {(v, k, s): P[(v, s)][k][idx0].argmax(1) for _, _, v, k in pasangan for s in seeds}

    def stat(idx):
        return np.array([np.mean([bacc_cepat(yy[idx], pred[(a, ka, s)][idx]) for s in seeds])
                         - np.mean([bacc_cepat(yy[idx], pred[(b, kb, s)][idx]) for s in seeds])
                         for a, ka, b, kb in pasangan])

    bs = bootstrap_berpasangan(yy, stat, n_boot=st["n_boot"], seed=st["seed_boot"], strata=st["strata"])
    out = {}
    for i, (a, ka, b, kb) in enumerate(pasangan):
        per_seed = [bacc_cepat(yy, pred[(a, ka, s)]) - bacc_cepat(yy, pred[(b, kb, s)]) for s in seeds]
        out[f"{a}|{ka} − {b}|{kb}"] = {"selisih": float(bs["nilai"][i]), "ci95": bs["ci95"][:, i].tolist(),
                                       "p": float(bs["p"][i]), "selisih_per_seed": per_seed}
    return out


def keluarga(hasil, st, holm=True):
    kunci = list(hasil)
    ph = eks01.holm([hasil[k]["p"] for k in kunci]) if holm and len(kunci) > 1 else [hasil[k]["p"] for k in kunci]
    for k, p in zip(kunci, ph):
        hasil[k]["p_holm"] = float(p)
        hasil[k]["didukung"] = bool(hasil[k]["selisih"] >= st["sesoi_bacc"] and p < st["alpha"])
    return hasil


def ringkasan_varian(y, P, cfg):
    out = {}
    for v in cfg["varian"]:
        for kep in ("argmax", "bias_val"):
            per = []
            for s in cfg["seed_latih"]:
                p = P[(v["kode"], s)]
                m = eks01.hitung_metrik(y, p[kep])
                pri = sesuaikan_prior(p[kep], p["prior"])
                m["ece_prior"] = eks01.ece(y, pri)
                m["nll_prior"] = nll(y, pri)
                if kep == "argmax":
                    t = cari_suhu(sesuaikan_prior(p["val"], p["prior"]), p["y_val"])
                    m["suhu"], m["ece_ts"] = t, eks01.ece(y, terapkan_suhu(pri, t))
                    m["nll_ts"] = nll(y, terapkan_suhu(pri, t))
                per.append(m)
            kunci = [k for k, x in per[0].items() if isinstance(x, (int, float))]
            out[f"{v['kode']}|{kep}"] = {k: {"rata": float(np.mean([m[k] for m in per])),
                                             "sd": float(np.std([m[k] for m in per], ddof=1)) if len(per) > 1 else None,
                                             "per_seed": [m[k] for m in per]} for k in kunci}
            out[f"{v['kode']}|{kep}"]["recall_per_kelas"] = {
                c: float(np.mean([m["recall_per_kelas"][c] for m in per])) for c in KELAS}
    return out


def gambar_bacc(ring, ci_a0, path):
    kode = [k.split("|")[0] for k in ring if k.endswith("|argmax")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for j, kep in enumerate(("argmax", "bias_val")):
        r = [ring[f"{v}|{kep}"]["bacc"]["rata"] for v in kode]
        sd = [ring[f"{v}|{kep}"]["bacc"]["sd"] or 0 for v in kode]
        ax.errorbar(np.arange(len(kode)) + (j - 0.5) * 0.25, r, yerr=sd, fmt="o", capsize=3, label=kep)
    ax.axhspan(*ci_a0, color="grey", alpha=0.15, label="CI 95% bootstrap A0|argmax")
    ax.set_xticks(range(len(kode)), kode, rotation=20)
    ax.set_ylabel("BACC uji ISIC 2018 (rata-rata 3 seed ± SD)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def analisis(run, cfg, mu, yu, tt_df):
    st = cfg["statistik"]
    P = muat_prediksi(run, cfg)
    ring = ringkasan_varian(yu, P, cfg)
    kf = st["konfirmasi"]
    konf = {"X1": keluarga(uji_hipotesis(yu, P, [tuple(x) for x in kf["X1"]], cfg), st, holm=False),
            "X2": keluarga(uji_hipotesis(yu, P, [tuple(x) for x in kf["X2"]], cfg), st, holm=False),
            "X3": keluarga(uji_hipotesis(yu, P, [tuple(x) for x in kf["X3"]], cfg), st, holm=True),
            "X4": keluarga(uji_hipotesis(yu, P, [tuple(x) for x in kf["X4"]], cfg), st, holm=False)}
    tumpang = set(tt_df[tt_df.kelas == "tumpang_tindih"].uji) if len(tt_df) else set()
    bersih = ~mu.image.isin(tumpang).to_numpy()
    sens = {}
    if (~bersih).any():
        for x, holm in (("X1", False), ("X2", False), ("X3", True), ("X4", False)):
            sens[x] = keluarga(uji_hipotesis(yu, P, [tuple(p) for p in kf[x]], cfg, subset=bersih), st, holm=holm)
    lain = [(v["kode"], "argmax", "A0", "argmax") for v in cfg["varian"] if v["kode"] not in ("A0",)]
    deskriptif = uji_hipotesis(yu, P, lain + [("A0", "bias_val", "A0", "argmax")], cfg)

    def stat_a0(idx):
        return np.array([np.mean([bacc_cepat(yu[idx], P[("A0", s)]["argmax"][idx].argmax(1))
                                  for s in cfg["seed_latih"]])])
    ci_a0 = bootstrap_berpasangan(yu, stat_a0, n_boot=2000, seed=st["seed_boot"], strata=st["strata"])["ci95"][:, 0]
    gambar_bacc(ring, ci_a0, run / "contoh" / "bacc_uji.png")
    return {"ringkasan": ring, "konfirmasi": konf, "sensitivitas_tanpa_tumpang_tindih": sens,
            "n_uji_bersih": int(bersih.sum()), "deskriptif_vs_A0": deskriptif,
            "bacc_A0_argmax_ci95": ci_a0.tolist(),
            "distribusi_kelas_uji": dict(zip(KELAS, np.bincount(yu, minlength=K).tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--lanjut", default=None)
    args = ap.parse_args()
    if args.lanjut:
        run = (FOLDER / args.lanjut).resolve()
        cfg = yaml.safe_load((run / "config.yaml").read_text())
    else:
        cfg = yaml.safe_load((FOLDER / args.config).read_text())
        run = folder_run(FOLDER, FOLDER / args.config)
    (run / "per_run").mkdir(exist_ok=True)
    seed_semua(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    t_mulai = time.time()

    ml, Xl, Ml = muat_cache(cfg["data"]["ukuran_cache"])
    if cfg["data"]["maks_citra"]:    # hanya uji jalan
        pilih = ml.sample(n=cfg["data"]["maks_citra"], random_state=cfg["seed"]).index.sort_values()
        ml, Xl, Ml = ml.loc[pilih].reset_index(drop=True), Xl[pilih.to_numpy()], Ml[pilih.to_numpy()]
    yl = ml["dx"].map(PETA).to_numpy().astype(np.int64, copy=True)
    mu, Xu, Mu = cache_uji(cfg)
    yu = mu["dx"].map(PETA).to_numpy().astype(np.int64, copy=True)
    print(f"Latih {len(ml)} citra; uji {len(mu)} citra: {dict(zip(KELAS, np.bincount(yu, minlength=K)))}")

    tt_df, tt = tumpang_tindih(run, cfg, mu, Xu, Mu, ml, Xl, Ml)
    print("Tumpang tindih:", tt)
    latih_semua(run, cfg, ml, Xl, Ml, yl, Xu, Mu, yu)
    hasil = analisis(run, cfg, mu, yu, tt_df)
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    kotor = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "citra", "experiments"],
                                         cwd=ROOT, text=True).strip())
    simpan_metrik(run, {"nama": cfg["nama"], "mode": cfg["mode"], "git_commit": commit,
                        "git_ada_perubahan_belum_commit_kode": kotor, "tumpang_tindih": tt, **hasil,
                        "durasi_jam": round((time.time() - t_mulai) / 3600, 3)})

    print(f"\nHasil disimpan di {run}\nA0|argmax BACC CI95 {np.round(hasil['bacc_A0_argmax_ci95'], 4)}")
    for k, s in hasil["ringkasan"].items():
        print(f"  {k:<22} BACC {s['bacc']['rata']:.4f} ± {s['bacc']['sd'] or 0:.4f}  ECE {s['ece']['rata']:.4f}"
              f"  sens mel {s['sens_mel']['rata']:.3f}")
    for nama, kel in hasil["konfirmasi"].items():
        for k, h in kel.items():
            print(f"{nama} {k:<36} Δ {100 * h['selisih']:+.2f} CI95 [{100 * h['ci95'][0]:+.2f}, {100 * h['ci95'][1]:+.2f}]"
                  f"  p {h['p']:.4f}  p_holm {h['p_holm']:.4f}  {'DIDUKUNG' if h['didukung'] else 'tidak didukung'}")


if __name__ == "__main__":
    main()
