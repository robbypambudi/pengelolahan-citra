"""Eksperimen 07 — split v1: gabungkan citra duplikat lintas `lesion_id`, lalu buat fold ulang.

Langkah (semua deterministik; hanya langkah 5 yang memakai label manusia):
 1. pHash/dHash dihedral (`hitung_hash.py` → data/olahan/hash-ham10000.npz) → statistik jarak
    pasangan lesi-sama vs lesi-beda (untuk menunjukkan pHash saja tidak cukup).
 2. Kandidat = (k = 10 tetangga terdekat embedding MobileNetV3-ImageNet rata-rata 8 transformasi
    dihedral) ∪ (pHash ≤ 12 dan NCC dihedral 48 px ≥ 0,90).
 3. Verifikasi geometri: inlier SIFT + RANSAC, titik kunci dibatasi mask Otsu didilasi 24 px.
    Kontrol: semua pasangan lesi-sama (positif) dan 5.000 pasangan acak lesi-beda (negatif).
 4. Kandidat lesi-beda dengan inlier ≥ AMBANG ditulis ke <run>/kandidat.csv + lembar tinjauan.
 5. Label manusia dari verifikasi_visual.csv (duplikat / ragu / bukan). Semua kandidat wajib
    berlabel; bila belum, skrip berhenti. Grup v1 = union-find atas pasangan "duplikat".
 6. Fold StratifiedGroupKFold (grup v1) untuk seed 0, 1, 2 → data/split/folds-v1-dedup.csv.
    Dilaporkan juga: berapa pasangan duplikat yang terpisah fold pada split v0 (eksperimen 01–06).

Pakai:  uv run python tugas/pcd-lesi-kulit/eksperimen/07-split-v1-dedup/run.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
import yaml

AKAR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(AKAR))
from citra.duplikat import PencocokSIFT, gabung_grup, jarak_min, ncc_dihedral  # noqa: E402
from citra.split import buat_fold_grup, cek_kebocoran  # noqa: E402
from citra.util import folder_run, simpan_metrik  # noqa: E402

FOLDER = Path(__file__).resolve().parent
CACHE = AKAR / "data/olahan/ham10000-256"
cfg = yaml.safe_load((FOLDER / "config.yaml").read_text())
AMBANG, SEED = cfg["ambang_inlier"], cfg["seed"]


def embedding(X):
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


def lembar(X, meta, pasangan, label, path, kolom=8):
    if not pasangan:
        return
    tiles = []
    for (a, b), t in zip(pasangan, label):
        im = np.hstack([cv2.resize(np.asarray(X[a]), (150, 150)), np.full((150, 4, 3), 255, np.uint8),
                        cv2.resize(np.asarray(X[b]), (150, 150))])
        im = np.vstack([im, np.full((22, 304, 3), 255, np.uint8)])
        cv2.putText(im, t, (2, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        tiles.append(np.pad(im, ((4, 4), (4, 4), (0, 0)), constant_values=200))
    while len(tiles) % kolom:
        tiles.append(np.full_like(tiles[0], 200))
    rows = [np.hstack(tiles[r:r + kolom]) for r in range(0, len(tiles), kolom)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def main():
    t0 = time.time()
    run = folder_run(FOLDER, FOLDER / "config.yaml")
    meta = pd.read_csv(CACHE / "meta.csv")
    X = np.load(CACHE / "citra.npy", mmap_mode="r")
    M = np.load(CACHE / "mask_otsu.npy", mmap_mode="r")
    les, n = meta.lesion_id.to_numpy(), len(meta)
    iu = np.triu_indices(n, 1)
    sama_lesi = les[iu[0]] == les[iu[1]]
    hasil = {"n_citra": n, "n_lesi_v0": int(meta.lesion_id.nunique()), "n_pasangan_lesi_sama": int(sama_lesi.sum())}

    # 1. pHash
    z = np.load(AKAR / "data/olahan/hash-ham10000.npz", allow_pickle=True)
    assert (z["image"] == meta.image.to_numpy()).all()
    dp = jarak_min(z["h"][:, 0, :], z["h"][:, 0, 0])
    p = dp[iu]
    hasil["phash"] = {str(t): {"lesi_sama": int(((p <= t) & sama_lesi).sum()), "lesi_beda": int(((p <= t) & ~sama_lesi).sum())}
                      for t in (0, 2, 4, 6, 8, 10, 12)}
    hasil["phash"]["median_lesi_sama"] = float(np.median(p[sama_lesi]))

    # 2. kandidat
    E = embedding(X)
    sim = E @ E.T
    sim.fill_diagonal_(-1)
    tetangga = sim.topk(cfg["k_tetangga"], dim=1).indices.cpu().numpy()
    kand = {(min(a, int(b)), max(a, int(b))) for a in range(n) for b in tetangga[a]}
    i_p, j_p = np.nonzero(np.triu(dp <= cfg["phash_maks"], 1))
    abu = np.stack([cv2.cvtColor(np.asarray(x), cv2.COLOR_RGB2GRAY) for x in X])
    ncc = ncc_dihedral(abu, np.stack([i_p, j_p], 1))
    kand |= {(int(a), int(b)) for a, b in zip(i_p[ncc >= cfg["ncc_min"]], j_p[ncc >= cfg["ncc_min"]])}
    pos = {(int(a), int(b)) for a, b in zip(iu[0][sama_lesi], iu[1][sama_lesi])}
    rng = np.random.default_rng(SEED)
    acak = set()
    while len(acak) < cfg["n_acak"]:
        a, b = sorted(int(v) for v in rng.integers(0, n, 2))
        if a != b and les[a] != les[b]:
            acak.add((a, b))
    hasil["kandidat"] = {"n": len(kand), "recall_pasangan_lesi_sama": len(kand & pos) / len(pos)}

    # 3. SIFT
    semua = sorted(kand | pos | acak)
    pc = PencocokSIFT()
    ker = np.ones((2 * cfg["dilasi_mask_px"] + 1,) * 2, np.uint8)
    for a in sorted({x for pq in semua for x in pq}):
        mk = None if meta.otsu_gagal[a] else cv2.dilate(np.asarray(M[a]).astype(np.uint8), ker) * 255
        pc.tambah(a, np.asarray(X[a]), mk)
    L = {pq: pc.inlier(*pq) for pq in semua}
    for nama, s in (("lesi_sama", pos), ("acak_lesi_beda", acak), ("kandidat_lesi_beda", kand - pos)):
        v = np.array([L[pq] for pq in s])
        hasil[f"inlier_{nama}"] = {"n": int(len(v)), "persentil_50_90_99": np.percentile(v, [50, 90, 99]).tolist(),
                                   **{f">={t}": int((v >= t).sum()) for t in (10, 12, 15, 20, 25, 30)}}

    # 4. daftar kandidat untuk ditinjau
    calon = sorted([pq for pq in kand - pos if L[pq] >= AMBANG], key=lambda pq: -L[pq])
    df = pd.DataFrame({"a": [meta.image[a] for a, _ in calon], "b": [meta.image[b] for _, b in calon],
                       "dx_a": [meta.dx[a] for a, _ in calon], "dx_b": [meta.dx[b] for _, b in calon],
                       "les_a": [les[a] for a, _ in calon], "les_b": [les[b] for _, b in calon],
                       "inlier": [L[pq] for pq in calon]})
    df.to_csv(run / "kandidat.csv", index=False)

    # 5. label manusia
    lab = pd.read_csv(FOLDER / "verifikasi_visual.csv")
    kunci = lambda d: set(zip(d.a, d.b))  # noqa: E731
    belum = kunci(df) - kunci(lab)
    if belum:
        print(f"{len(belum)} kandidat belum berlabel di verifikasi_visual.csv:", sorted(belum)[:20])
        sys.exit(1)
    lab = lab[lab.set_index(["a", "b"]).index.isin(list(kunci(df)))]
    idx = {k: i for i, k in enumerate(meta.image)}
    dup = lab[lab.label == "duplikat"]
    pas = [(idx[a], idx[b]) for a, b in zip(dup.a, dup.b)]
    grup = gabung_grup(les, pas)
    hasil["verifikasi"] = lab.label.value_counts().to_dict()
    hasil["n_lesi_v1"] = int(len(set(grup)))
    hasil["n_citra_berpindah_grup"] = int((grup != les).sum())
    hasil["dx_pasangan_duplikat_sama"] = int((dup.dx_a == dup.dx_b).sum())
    lembar(X, meta, pas, [f"{a}|{b}" for a, b in zip(dup.a, dup.b)], run / "duplikat_terverifikasi.jpg", kolom=6)
    ragu = lab[lab.label == "ragu"]
    lembar(X, meta, [(idx[a], idx[b]) for a, b in zip(ragu.a, ragu.b)], list(ragu.a + "|" + ragu.b), run / "ragu.jpg", kolom=3)

    # 6. fold v1 + kebocoran v0
    v0 = pd.read_csv(AKAR / "data/split/folds-v0-lesion.csv")
    assert (v0.image == meta.image).all()
    meta = meta.assign(grup_v1=grup)
    keluar = meta[["image", "lesion_id", "grup_v1", "dx"]].copy()
    hasil["kebocoran_v0"], hasil["kebocoran_v1"] = {}, {}
    for r in cfg["seed_ulangan"]:
        f0 = buat_fold_grup(meta, 5, seed=r)                                   # v0, sama dengan eksperimen 01–06
        if r == 0:
            assert (f0 == v0.fold_r0.to_numpy()).all(), "split v0 tidak cocok dengan data/split/folds-v0-lesion.csv"
        f1 = buat_fold_grup(meta, 5, seed=r, kolom_grup="grup_v1")
        assert cek_kebocoran(meta, f1, "grup_v1") == 0
        keluar[f"fold_r{r}"] = f1
        hasil["kebocoran_v0"][f"seed_{r}"] = {"pasangan_duplikat_beda_fold": int(sum(f0[a] != f0[b] for a, b in pas)),
                                             "dari": len(pas)}
        hasil["kebocoran_v1"][f"seed_{r}"] = int(sum(f1[a] != f1[b] for a, b in pas))
        prop = pd.crosstab(f1, meta.dx, normalize="index")
        hasil.setdefault("selisih_proporsi_kelas_maks_v1", {})[f"seed_{r}"] = float(
            (prop - meta.dx.value_counts(normalize=True)).abs().to_numpy().max())
    out = AKAR / "data/split/folds-v1-dedup.csv"
    keluar.to_csv(out, index=False)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=AKAR, text=True).strip()
    except Exception:
        commit = None
    hasil.update({"git_commit": commit, "berkas_split": str(out.relative_to(AKAR)),
                  "durasi_menit": round((time.time() - t0) / 60, 2)})
    simpan_metrik(run, hasil)
    print(json.dumps(hasil, indent=1, ensure_ascii=False))
    print(f"\nHasil disimpan di {run}")


if __name__ == "__main__":
    main()
