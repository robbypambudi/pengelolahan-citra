"""Langkah 1: pHash/dHash dihedral semua citra HAM10000 (citra mentah, abu-abu).

Keluaran: data/olahan/hash-ham10000.npz (image, h: (n, 2, 8) uint64).
Pakai:  uv run python tugas/pcd-lesi-kulit/eksperimen/07-split-v1-dedup/hitung_hash.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(AKAR))
from citra.duplikat import hash_dihedral  # noqa: E402

MENTAH = AKAR / "data/mentah/isic2018/ISIC2018_Task3_Training_Input"
KELUAR = AKAR / "data/olahan/hash-ham10000.npz"

meta = pd.read_csv(AKAR / "data/olahan/ham10000-256/meta.csv")
t0 = time.time()
h = np.stack([hash_dihedral(cv2.imread(str(MENTAH / f"{i}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_2)) for i in meta.image])
np.savez(KELUAR, image=meta.image.to_numpy(), h=h)
print(KELUAR, h.shape, f"{time.time() - t0:.1f} s")
