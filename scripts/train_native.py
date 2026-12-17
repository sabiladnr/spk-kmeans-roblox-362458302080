"""Melatih ulang model K-Means native dan menyimpan bundle tanpa objek sklearn.

Jalankan dari root proyek:
    python scripts/train_native.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kmeans_native import (  # noqa: E402
    calinski_native,
    davies_native,
    kmeans_native,
    silhouette_native,
    sse_native,
    standarisasi,
)

FITUR = ["Active", "Visits", "Favourites", "Rating", "Votes"]
FITUR_LOG = ["Active", "Visits", "Favourites", "Votes"]
K = 3
SEEDS = list(range(10))
NAMA_KLaster = {1: "Papan Bawah", 2: "Menengah", 3: "Papan Atas"}


def main() -> None:
    data = pd.read_csv(os.path.join(ROOT, "roblox_clean.csv"))
    X_asli = data[FITUR].to_numpy(dtype=float)
    X_log = X_asli.copy()
    for kolom in FITUR_LOG:
        X_log[:, FITUR.index(kolom)] = np.log10(X_log[:, FITUR.index(kolom)])
    X, mean, std = standarisasi(X_log)

    percobaan = []
    for seed in SEEDS:
        label, centroid, sse, iterasi = kmeans_native(X, K, seed=seed)
        percobaan.append((sse, seed, label, centroid, iterasi))

    sse_terbaik, seed_terbaik, label_terbaik, centroid_terbaik, iterasi = min(
        percobaan, key=lambda item: item[0]
    )

    # Urutkan klaster berdasarkan skor popularitas sentroid (Active, Visits,
    # Favourites, Votes) dari rendah ke tinggi, lalu petakan ke 1..K.
    skor = centroid_terbaik[:, [0, 1, 2, 4]].mean(axis=1)
    urutan = np.argsort(skor)
    peta = {int(lama): baru + 1 for baru, lama in enumerate(urutan)}
    label = np.array([peta[int(x)] for x in label_terbaik])
    centroid = np.array([centroid_terbaik[lama] for lama in urutan])

    skor_sil = silhouette_native(X, label - 1)
    metrik = {
        "Silhouette": float(skor_sil.mean()),
        "CHI": calinski_native(X, label - 1, centroid),
        "DBI": davies_native(X, label - 1, centroid),
        "SSE": sse_native(X, label - 1, centroid),
    }

    data["Klaster"] = label
    data["Nama_Klaster"] = [NAMA_KLaster[int(k)] for k in label]
    data.to_csv(os.path.join(ROOT, "roblox_clustered.csv"), index=False)

    print(f"Seed terbaik       : {seed_terbaik}")
    print(f"Iterasi            : {iterasi}")
    print(f"SSE                : {metrik['SSE']:.4f}")
    print(f"Silhouette         : {metrik['Silhouette']:.4f}")
    print(f"Calinski-Harabasz  : {metrik['CHI']:.4f}")
    print(f"Davies-Bouldin     : {metrik['DBI']:.4f}")
    print("Jumlah per klaster :", {int(k): int((label == k).sum()) for k in range(1, K + 1)})

    # Verifikasi opsional terhadap label lama, hanya untuk laporan.
    lama_path = os.path.join(ROOT, "roblox_clustered_lama.csv")
    if os.path.exists(lama_path):
        lama = pd.read_csv(lama_path)["Klaster"].to_numpy()
        try:
            from sklearn.metrics import adjusted_rand_score

            print(f"ARI vs label lama  : {adjusted_rand_score(lama, label):.4f}")
        except Exception as galat:  # pragma: no cover
            print(f"ARI tidak dihitung: {galat}")


if __name__ == "__main__":
    main()
