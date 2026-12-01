"""Eksperimen 05 — cara latih, bukan arsitektur: regularisasi pada A0 (MobileNetV3-Large polos).

Arsitektur tetap A0. Yang berubah per varian hanya regime pelatihan:
  label smoothing, mixup, cutmix, stochastic depth, epoch lebih pendek, tukar latar.
Alur lain (cache, split per lesi, S6-logit-adj, keputusan argmax/+bias_val, metrik, statistik)
memakai ulang ../03-derm-v2/run.py. Fungsi latih di bawah = eksperimen 02 (`latih`) + regime.
Tanpa regime, hasilnya identik dengan A0 eksperimen 02–04 (cek konsistensi).

Jalankan dari root proyek:
  uv run python experiments/05-regularisasi/run.py [--config config-cepat.yaml] [--lanjut hasil/<waktu>]
"""

import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from citra.imbalance import hitung_kelas
from citra.regularisasi import cutmix_batch, mixup_batch, pasang_stochastic_depth, tukar_latar

FOLDER = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("eks03", FOLDER.parent / "03-derm-v2" / "run.py")
eks03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eks03)
eks01, DEV, K = eks03.eks01, eks03.eks01.DEV, eks03.K


def buat_model(v, cm):
    model = eks03.buat_model(v, cm)
    sd = v.get("regime", {}).get("stochastic_depth")
    return pasang_stochastic_depth(model, sd) if sd else model


def latih(model, X, M, y, idx_lat, idx_val, cfg, strategi, seed, varian):
    rg = varian.get("regime", {})
    # regime boleh menimpa epoch/weight_decay (eksperimen 10); bawaan = cfg["latih"] apa adanya
    cl, ukuran = {**cfg["latih"], **{k: rg[k] for k in ("epoch", "weight_decay") if k in rg}}, cfg["data"]["ukuran_input"]
    if strategi.get("loss") != "logit_adjusted":
        raise ValueError("eksperimen 05 hanya untuk S6-logit-adj")
    gen = torch.Generator().manual_seed(seed)
    gen_rg = torch.Generator().manual_seed(seed + 7)     # generator terpisah: urutan batch & augmentasi tetap sama dengan A0
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.kelompok_parameter(cl["lr_dasar"], cl["lr_modul"], cl["weight_decay"]),
                            weight_decay=cl["weight_decay"])
    langkah_per_epoch = math.ceil(len(idx_lat) / cl["batch"])
    total, warmup = cl["epoch"] * langkah_per_epoch, cl["warmup_epoch"] * langkah_per_epoch
    jadwal = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    prior = hitung_kelas(y[idx_lat], K) / len(idx_lat)
    log_prior = torch.tensor(np.log(prior), dtype=torch.float32, device=DEV)
    tau, ls = strategi.get("tau", 1.0), rg.get("label_smoothing", 0.0)
    y_t = torch.from_numpy(y).to(DEV)

    def kerugian(logit, yb):
        return F.cross_entropy(logit + tau * log_prior, yb, label_smoothing=ls)

    riwayat = []
    checkpoint = rg.get("checkpoint")      # eksperimen 10: "min_loss_val_la" = early stopping (pulihkan epoch terbaik)
    terbaik = (math.inf, None, None)       # (loss_val_la, epoch, state_dict di CPU)
    for ep in range(cl["epoch"]):
        model.train()
        urut = idx_lat[torch.randperm(len(idx_lat), generator=gen).numpy()]
        t0, total_loss = time.time(), 0.0
        for i in range(0, len(urut), cl["batch"]):
            b = urut[i:i + cl["batch"]]
            x, m = eks01.augmentasi(*eks01.ke_tensor(X, M, b), cfg["augmentasi"], ukuran, gen)
            yb, perm, lam = y_t[b], None, 1.0
            if rg.get("tukar_latar"):
                x = tukar_latar(x, m, gen_rg, p=rg["tukar_latar"], dilasi_px=rg.get("dilasi_px", 16))
            if rg.get("mixup"):
                x, perm, lam = mixup_batch(x, gen_rg, rg["mixup"])
            elif rg.get("cutmix"):
                x, perm, lam = cutmix_batch(x, gen_rg, rg["cutmix"])
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=cl["amp"]):
                logit = model(x)
            logit = logit.float()
            loss = kerugian(logit, yb) if perm is None else lam * kerugian(logit, yb) + (1 - lam) * kerugian(logit, yb[perm])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            jadwal.step()
            total_loss += loss.item() * len(b)
        p_val = eks01.prediksi(model, X, M, idx_val, cfg)
        bacc_val = balanced_accuracy_score(y[idx_val], p_val.argmax(1))
        # loss validasi (tanpa mixup/cutmix): NLL softmax polos (= dasar keputusan argmax) dan
        # NLL logit-adjusted (= objektif latih). Hanya dicatat; tidak memengaruhi pelatihan.
        log_p = np.log(np.clip(p_val, 1e-12, None))
        la = log_p + tau * np.log(prior)
        la = la - np.logaddexp.reduce(la, axis=1, keepdims=True)
        baris_y = np.arange(len(idx_val)), y[idx_val]
        riwayat.append({"epoch": ep + 1, "loss": total_loss / len(urut), "bacc_val": float(bacc_val),
                        "loss_val": float(-log_p[baris_y].mean()), "loss_val_la": float(-la[baris_y].mean()),
                        "detik": round(time.time() - t0, 1)})
        if checkpoint == "min_loss_val_la" and riwayat[-1]["loss_val_la"] < terbaik[0]:
            terbaik = (riwayat[-1]["loss_val_la"], ep + 1,
                       {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
    if checkpoint == "min_loss_val_la":
        model.load_state_dict(terbaik[2])
        riwayat[-1].update(epoch_terpilih=terbaik[1], loss_val_la_terpilih=float(terbaik[0]))
    elif checkpoint is not None:
        raise ValueError(f"checkpoint tidak dikenal: {checkpoint}")
    return model, riwayat, prior


if __name__ == "__main__":
    eks03.main(folder=FOLDER, pembuat=buat_model, pelatih=latih)
