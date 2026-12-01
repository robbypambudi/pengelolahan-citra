"""Tes citra/kalibrasi.py."""

import numpy as np

from citra.kalibrasi import (_softmax, bootstrap_berpasangan, cari_suhu, nll, sesuaikan_prior,
                             terapkan_suhu)


def test_sesuaikan_prior_seragam_tidak_berubah():
    p = _softmax(np.random.default_rng(0).normal(size=(5, 4)))
    np.testing.assert_allclose(sesuaikan_prior(p, np.full(4, 0.25)), p)


def test_sesuaikan_prior_menggeser_ke_kelas_mayor():
    p = np.array([[0.5, 0.5]])
    q = sesuaikan_prior(p, np.array([0.9, 0.1]))
    np.testing.assert_allclose(q, [[0.9, 0.1]])


def test_suhu_memulihkan_logit_yang_diperkeras():
    rng = np.random.default_rng(1)
    logit = rng.normal(size=(4000, 3)) * 1.5
    y = np.array([rng.choice(3, p=r) for r in _softmax(logit)])   # label diambil dari model yang terkalibrasi
    terlalu_yakin = _softmax(logit * 3.0)                          # setara suhu 1/3
    t = cari_suhu(terlalu_yakin, y)
    assert 2.5 < t < 3.5
    assert nll(y, terapkan_suhu(terlalu_yakin, t)) < nll(y, terlalu_yakin)
    np.testing.assert_array_equal(terapkan_suhu(terlalu_yakin, t).argmax(1), terlalu_yakin.argmax(1))


def test_bootstrap_selisih_nol_dan_positif():
    y = np.repeat([0, 1], 200)
    nol = bootstrap_berpasangan(y, lambda i: 0.0 * i.mean(), n_boot=200, seed=0)
    assert nol["p"] == 1.0
    a = np.r_[np.ones(200), np.zeros(200)]
    pos = bootstrap_berpasangan(y, lambda i: a[i].mean() + 0.1, n_boot=200, seed=0)
    assert pos["p"] == 1 / 200 and pos["ci95"][0] > 0
