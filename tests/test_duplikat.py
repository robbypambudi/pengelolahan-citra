import numpy as np

from citra.duplikat import dhash, gabung_grup, hash_dihedral, jarak_min, phash


def _citra(seed):
    rng = np.random.default_rng(seed)
    x = cv2_blur(rng.integers(0, 256, (96, 128)).astype(np.uint8))
    return x


def cv2_blur(x):
    import cv2
    return cv2.GaussianBlur(x, (0, 0), 4)


def _hamming(a, b):
    return int(np.bitwise_count(np.uint64(a) ^ np.uint64(b)))


def test_hash_stabil_terhadap_derau_dan_skala():
    import cv2
    x = _citra(0)
    y = cv2.resize(x, (256, 192)) + np.random.default_rng(1).normal(0, 2, (192, 256))
    y = np.clip(y, 0, 255).astype(np.uint8)
    assert _hamming(phash(x), phash(y)) <= 6
    assert _hamming(dhash(x), dhash(y)) <= 8


def test_citra_berbeda_berjarak_jauh():
    assert _hamming(phash(_citra(0)), phash(_citra(5))) > 16


def test_jarak_dihedral_menangkap_rotasi_dan_flip():
    x = _citra(0)
    h = np.stack([hash_dihedral(a) for a in (x, np.rot90(x), x[::-1], _citra(7))])  # (4, 2, 8)
    d = jarak_min(h[:, 0, :], h[:, 0, 0])
    assert (d == d.T).all() and (np.diag(d) == 0).all()
    assert d[0, 1] == 0 and d[0, 2] == 0
    assert d[0, 3] > 16


def test_gabung_grup_transitif():
    lbl = ["A", "A", "B", "C", "D"]
    g = gabung_grup(lbl, [(1, 2), (2, 3)])
    assert list(g) == ["A", "A", "A", "A", "D"]


def test_sift_mencocokkan_salinan_berputar_bukan_citra_lain():
    import cv2
    from citra.duplikat import PencocokSIFT
    rng = np.random.default_rng(0)
    x = cv2.GaussianBlur(rng.integers(0, 256, (256, 256, 3)).astype(np.uint8), (0, 0), 2)
    m = cv2.getRotationMatrix2D((128, 128), 20, 1.1)
    y = cv2.warpAffine(x, m, (256, 256), borderMode=cv2.BORDER_REFLECT)
    z = cv2.GaussianBlur(rng.integers(0, 256, (256, 256, 3)).astype(np.uint8), (0, 0), 2)
    p = PencocokSIFT()
    for k, c in enumerate((x, y, z)):
        p.tambah(k, c)
    assert p.inlier(0, 1) >= 30
    assert p.inlier(0, 2) < 10


def test_ncc_dihedral_cermin_bernilai_satu():
    from citra.duplikat import ncc_dihedral
    x = _citra(0)
    abu = np.stack([x, x[:, ::-1], _citra(9)])
    v = ncc_dihedral(abu, [(1, 0), (2, 0)])
    assert v[0] > 0.999 and v[1] < 0.9
