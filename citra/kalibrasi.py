"""Kalibrasi probabilitas dan uji bootstrap berpasangan (eksperimen 09–11).

Model dilatih dengan *logit-adjusted loss* (Menon dkk., 2021): logit mentah z memodelkan
posterior pada prior SEIMBANG, sehingga softmax(z) sengaja tidak terkalibrasi terhadap
distribusi kelas alami. Untuk menilai kalibrasi terhadap data uji yang timpang, prior latih
dikembalikan dulu: q_k ∝ softmax(z)_k · π_k  (fungsi `sesuaikan_prior`).

Temperature scaling (Guo dkk., 2017): satu skalar T > 0 dipilih untuk meminimalkan NLL pada
data validasi, lalu diterapkan ke data uji. Argmax tidak berubah, jadi BACC/akurasi tetap.
"""

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-12


def _softmax(logit):
    z = logit - logit.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sesuaikan_prior(prob, prior):
    """q ∝ prob · prior, dinormalisasi per baris (prob dan prior: probabilitas, bukan log)."""
    q = np.asarray(prob, float) * np.asarray(prior, float)[None, :]
    return q / q.sum(axis=1, keepdims=True)


def nll(y, prob):
    """Negative log-likelihood rata-rata (log loss) dengan label bilangan bulat y."""
    prob = np.asarray(prob, float)
    return float(-np.log(np.clip(prob[np.arange(len(y)), y], EPS, None)).mean())


def cari_suhu(prob_val, y_val, batas=(0.05, 20.0)):
    """Suhu T yang meminimalkan NLL softmax(log p / T) pada validasi (pencarian skalar terbatas)."""
    logp = np.log(np.clip(prob_val, EPS, None))
    hasil = minimize_scalar(lambda t: nll(y_val, _softmax(logp / t)), bounds=batas, method="bounded",
                            options={"xatol": 1e-4})
    return float(hasil.x)


def terapkan_suhu(prob, t):
    return _softmax(np.log(np.clip(prob, EPS, None)) / t)


def bootstrap_berpasangan(y, statistik, n_boot=10000, seed=0, strata=True):
    """Bootstrap berpasangan atas citra uji.

    statistik(idx) → array selisih (atau nilai) yang dihitung pada sampel idx; dipanggil sekali
    pada idx asli dan n_boot kali pada sampel ulang. strata=True: ambil ulang di dalam setiap kelas
    (jumlah per kelas tetap, sesuai BACC yang merata-ratakan recall per kelas).

    Mengembalikan dict: nilai (sampel asli), ci95 (persentil 2,5–97,5), p dua sisi
    (2 · min(P(Δ* ≤ 0), P(Δ* ≥ 0)), batas bawah 1/n_boot), dan sampel bootstrap.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    kelompok = [np.flatnonzero(y == k) for k in np.unique(y)] if strata else [np.arange(len(y))]
    asli = np.asarray(statistik(np.arange(len(y))), float)
    sampel = np.empty((n_boot, *asli.shape))
    for b in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in kelompok])
        sampel[b] = statistik(idx)
    p = 2 * np.minimum((sampel <= 0).mean(0), (sampel >= 0).mean(0))
    return {"nilai": asli, "ci95": np.percentile(sampel, [2.5, 97.5], axis=0),
            "p": np.clip(p, 1 / n_boot, 1.0), "sampel": sampel}
