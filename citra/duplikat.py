"""Deteksi citra hampir-duplikat lintas `lesion_id` (Plan 1, split v1).

Alur yang dipakai (lihat eksperimen 07):
1. pHash/dHash dihedral. Hasilnya: TIDAK cukup diskriminatif untuk dermoskopi (banyak citra
   "bercak di tengah" berjarak kecil), sehingga hanya dipakai bersama NCC sebagai salah satu
   sumber kandidat.
2. Embedding CNN (rata-rata 8 transformasi dihedral) → k tetangga terdekat → kandidat.
3. Verifikasi geometri: jumlah inlier SIFT + RANSAC (similarity) dengan titik kunci dibatasi
   pada mask lesi yang didilasi, agar debu lensa dan vignet tidak ikut cocok.
4. Keputusan akhir: verifikasi visual manusia atas kandidat dengan inlier ≥ ambang.
5. Grup v1 = komponen terhubung (union-find) `lesion_id` yang dihubungkan pasangan duplikat.

Definisi pHash mengikuti Zauner (2010), "Implementation and benchmarking of perceptual image
hash functions" (tesis master, Upper Austria University of Applied Sciences). SIFT: Lowe (2004),
IJCV 60(2), 91–110, doi:10.1023/B:VISI.0000029664.99615.94 (uji rasio 0,75 dari makalah itu).
"""

import cv2
import numpy as np

_BOBOT = (1 << np.arange(64, dtype=np.uint64)).astype(np.uint64)


def _ke_bit(b):
    return np.uint64((b.ravel().astype(np.uint64) * _BOBOT).sum())


def phash(abu):
    """abu: array 2-D uint8/float. Kembalikan uint64."""
    x = cv2.resize(abu.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(x)[:8, :8].ravel()
    return _ke_bit(d > np.median(d[1:]))


def dhash(abu):
    x = cv2.resize(abu.astype(np.float32), (9, 8), interpolation=cv2.INTER_AREA)
    return _ke_bit(x[:, 1:] > x[:, :-1])


def dihedral(abu):
    """8 transformasi: rotasi 0/90/180/270 dan versi cerminnya."""
    out = []
    for f in (abu, abu[:, ::-1]):
        for k in range(4):
            out.append(np.rot90(f, k))
    return out


def hash_dihedral(abu):
    """Array (2, 8) uint64: baris 0 = pHash, baris 1 = dHash, kolom = transformasi (0 = asli)."""
    t = dihedral(abu)
    return np.array([[phash(a) for a in t], [dhash(a) for a in t]], dtype=np.uint64)


def jarak_min(h_t, h_0, blok=1024):
    """Matriks jarak Hamming minimum lintas transformasi.

    h_t: (n, 8) hash semua transformasi; h_0: (n,) hash asli. Kembalikan (n, n) uint8, simetris.
    """
    n = len(h_0)
    out = np.full((n, n), 64, dtype=np.uint8)
    for i in range(0, n, blok):
        a = h_t[i:i + blok]
        out[i:i + blok] = np.bitwise_count(a[:, :, None] ^ h_0[None, None, :]).min(1)
    return np.minimum(out, out.T)


def ncc_dihedral(abu, pasangan, n=48):
    """NCC maksimum lintas 8 transformasi untuk setiap pasangan (i, j). abu: (N, H, W) uint8."""
    g = np.stack([cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA) for a in abu]).astype(np.float32)

    def norm(a):
        a = a.reshape(len(a), -1)
        a = a - a.mean(1, keepdims=True)
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)

    t = np.stack([norm(np.rot90(f, k, axes=(1, 2)).copy()) for f in (g, g[:, :, ::-1]) for k in range(4)])
    i, j = np.asarray(pasangan).T
    out = np.empty(len(i), np.float32)
    for s in range(0, len(i), 200_000):
        out[s:s + 200_000] = np.einsum("tnd,nd->tn", t[:, i[s:s + 200_000]], t[0, j[s:s + 200_000]]).max(0)
    return out


class PencocokSIFT:
    """Hitung inlier SIFT + RANSAC antar-citra; deskriptor disimpan per indeks citra."""

    def __init__(self, n_fitur=400, rasio=0.75, ambang_px=4.0):
        self.sift = cv2.SIFT_create(nfeatures=n_fitur)
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.rasio, self.ambang_px, self.d = rasio, ambang_px, {}

    def tambah(self, k, rgb, mask=None):
        g = self.clahe.apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        kp, de = self.sift.detectAndCompute(g, mask)
        self.d[k] = (np.float32([p.pt for p in kp]).reshape(-1, 2), de)

    def inlier(self, a, b):
        (pa, da), (pb, db) = self.d[a], self.d[b]
        if da is None or db is None or len(da) < 8 or len(db) < 8:
            return 0
        m = self.bf.knnMatch(da, db, k=2)
        g = [x[0] for x in m if len(x) == 2 and x[0].distance < self.rasio * x[1].distance]
        if len(g) < 6:
            return 0
        _, msk = cv2.estimateAffinePartial2D(pa[[x.queryIdx for x in g]], pb[[x.trainIdx for x in g]],
                                             method=cv2.RANSAC, ransacReprojThreshold=self.ambang_px)
        return 0 if msk is None else int(msk.sum())


def gabung_grup(label, pasangan):
    """Union-find atas label (mis. lesion_id). pasangan: iterabel (i, j) indeks baris.

    Kembalikan array label grup baru (label terkecil secara leksikografis di komponennya).
    """
    label = np.asarray(label)
    unik, inv = np.unique(label, return_inverse=True)
    induk = np.arange(len(unik))

    def akar(a):
        while induk[a] != a:
            induk[a] = induk[induk[a]]
            a = induk[a]
        return a

    for i, j in pasangan:
        a, b = akar(inv[i]), akar(inv[j])
        if a != b:
            induk[max(a, b)] = min(a, b)
    return unik[[akar(k) for k in inv]]
