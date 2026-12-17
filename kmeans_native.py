"""Implementasi K-Means native tanpa scikit-learn dan tanpa kerangka web.

Modul ini berisi perhitungan inti yang dipakai untuk melatih ulang model:
- standarisasi z-score manual,
- pemilihan sentroid awal acak dari titik data,
- penetapan anggota berdasarkan jarak Euclidean,
- pembaruan sentroid sebagai rata-rata anggota,
- perhitungan SSE, silhouette, Calinski-Harabasz, dan Davies-Bouldin.

Jalankan sebagai CLI:
    python kmeans_native.py --active 483372 --visits 41346317182 \
        --favourites 13574097 --likes 8521670 --dislikes 676846
"""
from __future__ import annotations

import argparse
import os
from typing import Iterable

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "roblox_clustered.csv")


def standarisasi(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-score manual: (x - mean) / std, std populasi seperti StandardScaler."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std, mean, std


def terapkan_standarisasi(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=float) - mean) / std


def kmeans_native(
    X: np.ndarray,
    k: int,
    seed: int = 0,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """K-Means native dengan sentroid awal acak dari titik data.

    Mengembalikan label, sentroid, SSE, dan jumlah iterasi.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    centroid = X[rng.choice(len(X), size=k, replace=False)].copy()

    iterasi = 0
    for iterasi in range(1, max_iter + 1):
        jarak = ((X[:, None, :] - centroid[None, :, :]) ** 2).sum(axis=2)
        label = jarak.argmin(axis=1)

        centroid_baru = np.array(
            [
                X[label == i].mean(axis=0) if np.any(label == i) else centroid[i]
                for i in range(k)
            ]
        )
        if np.allclose(centroid_baru, centroid, atol=tol):
            centroid = centroid_baru
            break
        centroid = centroid_baru

    jarak = ((X[:, None, :] - centroid[None, :, :]) ** 2).sum(axis=2)
    label = jarak.argmin(axis=1)
    sse = float(jarak[np.arange(len(X)), label].sum())
    return label, centroid, sse, iterasi


def jarak_ke_sentroid(X: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    centroid = np.asarray(centroid, dtype=float)
    return np.sqrt(((X[:, None, :] - centroid[None, :, :]) ** 2).sum(axis=2))


def prediksi_native(X: np.ndarray, centroid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    jarak = jarak_ke_sentroid(X, centroid)
    return jarak.argmin(axis=1), jarak


def sse_native(X: np.ndarray, label: np.ndarray, centroid: np.ndarray) -> float:
    return float(sum(((X[label == i] - centroid[i]) ** 2).sum() for i in range(len(centroid))))


def silhouette_native(X: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Silhouette per objek, dihitung native tanpa sklearn."""
    jarak = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    skor = np.zeros(len(X))
    for i in range(len(X)):
        sama = np.where(label == label[i])[0]
        sama = sama[sama != i]
        a = jarak[i, sama].mean() if len(sama) else 0.0
        b = min(
            jarak[i, np.where(label == klaster)[0]].mean()
            for klaster in np.unique(label)
            if klaster != label[i]
        )
        skor[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return skor


def calinski_native(X: np.ndarray, label: np.ndarray, centroid: np.ndarray) -> float:
    n = len(X)
    k = len(centroid)
    rata_semua = X.mean(axis=0)
    ssb = sum((label == i).sum() * ((centroid[i] - rata_semua) ** 2).sum() for i in range(k))
    ssw = sse_native(X, label, centroid)
    return float((ssb / (k - 1)) / (ssw / (n - k)))


def davies_native(X: np.ndarray, label: np.ndarray, centroid: np.ndarray) -> float:
    k = len(centroid)
    sebaran = np.array(
        [np.linalg.norm(X[label == i] - centroid[i], axis=1).mean() for i in range(k)]
    )
    jarak_pusat = np.sqrt(((centroid[:, None, :] - centroid[None, :, :]) ** 2).sum(axis=2))
    rasio = []
    for i in range(k):
        nilai = [
            (sebaran[i] + sebaran[j]) / jarak_pusat[i, j]
            for j in range(k)
            if j != i
        ]
        rasio.append(max(nilai))
    return float(np.mean(rasio))


def bangun_bundle_dari_data(path: str = DATA_PATH) -> dict:
    """Membangun bundle sentroid langsung dari CSV hasil klasterisasi.

    Tidak ada berkas model biner. Sentroid dihitung
    sebagai rata-rata anggota klaster pada ruang fitur yang sudah di-log10
    dan distandardisasi.
    """
    data = pd.read_csv(path)
    fitur = ["Active", "Visits", "Favourites", "Rating", "Votes"]
    fitur_log = ["Active", "Visits", "Favourites", "Votes"]
    X = data[fitur].to_numpy(dtype=float).copy()
    for kolom in fitur_log:
        idx = fitur.index(kolom)
        X[:, idx] = np.log10(X[:, idx])
    Xz, mean, std = standarisasi(X)
    label = data["Klaster"].to_numpy(dtype=int)
    pusat = np.array([Xz[label == k].mean(axis=0) for k in range(1, int(label.max()) + 1)])
    nama = {
        int(k): str(data.loc[label == k, "Nama_Klaster"].iloc[0])
        for k in range(1, int(label.max()) + 1)
    }
    skor_sil = silhouette_native(Xz, label - 1)
    metrik = {
        "Silhouette": float(skor_sil.mean()),
        "CHI": calinski_native(Xz, label - 1, pusat),
        "DBI": davies_native(Xz, label - 1, pusat),
        "SSE": sse_native(Xz, label - 1, pusat),
    }
    return {
        "fitur": fitur,
        "fitur_log": fitur_log,
        "mean": mean,
        "std": std,
        "centroid": pusat,
        "nama_klaster": nama,
        "K": len(pusat),
        "metrik": metrik,
        "jumlah_data": int(len(data)),
        "implementasi": "native",
        "sumber": os.path.basename(path),
    }


def siapkan_baris(nilai: dict, bundle: dict) -> np.ndarray:
    rating = nilai["likes"] / (nilai["likes"] + nilai["dislikes"]) * 100
    votes = nilai["likes"] + nilai["dislikes"]
    baris = np.array(
        [[nilai["active"], nilai["visits"], nilai["favourites"], rating, votes]],
        dtype=float,
    )
    for kolom in bundle["fitur_log"]:
        idx = bundle["fitur"].index(kolom)
        baris[0, idx] = np.log10(baris[0, idx])
    return terapkan_standarisasi(baris, bundle["mean"], bundle["std"])


def prediksi_dari_input(nilai: dict, bundle: dict | None = None) -> dict:
    bundle = bundle or bangun_bundle_dari_data()
    X = siapkan_baris(nilai, bundle)
    klaster_idx, jarak = prediksi_native(X, bundle["centroid"])
    klaster = int(klaster_idx[0]) + 1
    return {
        "klaster": klaster,
        "nama_klaster": bundle["nama_klaster"][klaster],
        "rating": float(nilai["likes"] / (nilai["likes"] + nilai["dislikes"]) * 100),
        "votes": int(nilai["likes"] + nilai["dislikes"]),
        "jarak": [
            {
                "klaster": i + 1,
                "nama_klaster": bundle["nama_klaster"][i + 1],
                "jarak": float(jarak[0, i]),
            }
            for i in range(len(jarak[0]))
        ],
    }


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prediksi klaster K-Means native.")
    parser.add_argument("--active", type=float, required=True)
    parser.add_argument("--visits", type=float, required=True)
    parser.add_argument("--favourites", type=float, required=True)
    parser.add_argument("--likes", type=float, required=True)
    parser.add_argument("--dislikes", type=float, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)

    nilai = {
        "active": args.active,
        "visits": args.visits,
        "favourites": args.favourites,
        "likes": args.likes,
        "dislikes": args.dislikes,
    }
    hasil = prediksi_dari_input(nilai)
    print(f"Klaster      : {hasil['klaster']} ({hasil['nama_klaster']})")
    print(f"Rating       : {hasil['rating']:.2f}")
    print(f"Votes        : {hasil['votes']}")
    print("Jarak sentroid:")
    for item in hasil["jarak"]:
        print(f"  {item['klaster']} {item['nama_klaster']:<12} {item['jarak']:.4f}")


if __name__ == "__main__":
    main()
