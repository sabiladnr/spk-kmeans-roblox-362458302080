"""Membangun ulang SPK_KMeans_Roblox.ipynb untuk Google Colab.

Bagian A (data preparation) dan Bagian B (K-Means + evaluasi) dipertahankan dari
notebook yang sudah ada (sel 0-50). Bagian C dan D ditulis ulang:

- model disimpan sebagai JSON sederhana (tanpa joblib),
- notebook bisa dijalankan penuh di Google Colab dari atas ke bawah.

Jalankan: python scripts/build_notebook.py
"""
from __future__ import annotations

import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(BASE, "SPK_KMeans_Roblox.ipynb")
JUMLAH_SEL_AWAL = 51  # sel 0-50: judul, Bagian A, Bagian B


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


TAIL = [
    md("""# Bagian C: Menyimpan Model dan Dataset

Seluruh pengerjaan Python ada di notebook ini, jadi model tidak disimpan dengan joblib.
Parameter yang dibutuhkan aplikasi web ditulis ke **`model_roblox_kmeans.json`** dengan
format sederhana: rata-rata dan simpangan baku scaler, sentroid tiap klaster (urutan 1-3),
daftar fitur, nama klaster, dan metrik evaluasi.

File JSON itu yang dibaca oleh `app.py` (Streamlit) untuk deployment.
Dengan begitu model di aplikasi selalu sama dengan model hasil notebook.
"""),
    code('''centroid_final = np.array([centroid_native[urutan[i]] for i in range(K)])

model_json = {
    "k": int(K),
    "seed": int(SEED),
    "fitur": FITUR,
    "fitur_log": FITUR_LOG,
    "nama_klaster": {str(i): NAMA_KLASTER[i] for i in [1, 2, 3]},
    "jumlah_per_klaster": {str(i): int((label_akhir == i).sum()) for i in [1, 2, 3]},
    "jumlah_data": int(len(df_hasil)),
    "scaler": {
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
    },
    "centroid": [[float(v) for v in baris] for baris in centroid_final],
    "metrik": {
        "Silhouette": float(metrik["Silhouette"]),
        "Calinski-Harabasz": float(metrik["Calinski-Harabasz"]),
        "Davies-Bouldin": float(metrik["Davies-Bouldin"]),
        "SSE": float(metrik["SSE"]),
    },
}

with open("model_roblox_kmeans.json", "w", encoding="utf-8") as f:
    json.dump(model_json, f, ensure_ascii=False, indent=1)

df_clean.to_csv("roblox_clean.csv", index=False)
df_hasil.to_csv("roblox_clustered.csv", index=False)

print("model_roblox_kmeans.json :", os.path.getsize("model_roblox_kmeans.json"), "byte")
print("roblox_clean.csv         :", df_clean.shape)
print("roblox_clustered.csv     :", df_hasil.shape)
'''),
    md("""## C1. Pengujian Model

Model JSON dimuat ulang, lalu dipakai memprediksi klaster. Rumus prediksi sama dengan
aplikasi Streamlit: lima fitur (Active, Visits, Favourites, Rating, Votes),
empat fitur jumlah di-log10, semua fitur di-z-score dengan parameter data latih, lalu
diambil sentroid dengan jarak Euclidean terkecil. Hasil prediksi seluruh 980 data harus
sama dengan kolom `Klaster` pada `df_hasil`.
"""),
    code('''model_muat = json.load(open("model_roblox_kmeans.json", encoding="utf-8"))


def prediksi_json(nilai, model):
    """Prediksi klaster satu game memakai parameter JSON (tanpa joblib)."""
    fitur = model["fitur"]
    x = []
    for nama in fitur:
        v = float(nilai[nama])
        if nama in model["fitur_log"]:
            v = np.log10(v)
        x.append(v)
    x = np.array(x)
    z = (x - np.array(model["scaler"]["mean"])) / np.array(model["scaler"]["scale"])
    pusat = np.array(model["centroid"])
    jarak = np.sqrt(((z - pusat) ** 2).sum(axis=1))
    return int(np.argmin(jarak)) + 1, jarak


contoh = df_clean.iloc[0]
klaster, jarak = prediksi_json(contoh, model_muat)
print("Game    :", contoh["Name"])
print("Klaster :", klaster, "-", model_muat["nama_klaster"][str(klaster)])
print("Jarak   :", [round(float(j), 4) for j in jarak])

# Uji semua 980 data.
prediksi_semua = np.array([prediksi_json(baris, model_muat)[0] for _, baris in df_clean.iterrows()])
cocok = int((prediksi_semua == df_hasil["Klaster"].to_numpy()).sum())
print(f"Prediksi cocok: {cocok}/{len(df_clean)}")
assert cocok == len(df_clean), "Ada prediksi yang tidak cocok dengan hasil clustering."
print("Model JSON berhasil dimuat dan semua prediksi cocok.")
'''),
    md("""# Bagian D: Deployment Model

Model yang tersimpan di `model_roblox_kmeans.json` dipakai oleh aplikasi prediksi
**Streamlit** `app.py`. Aplikasi tidak melatih model ulang. Aplikasi membaca parameter
dari JSON (`scaler.mean`, `scaler.scale`, `centroid`, `nama_klaster`, dan `metrik`),
lalu memakai lima fitur: Active, Visits, Favourites, Rating, dan Votes.

Berkas yang dibutuhkan untuk deployment:

| Berkas | Fungsi |
| --- | --- |
| `app.py` | Aplikasi Streamlit: Beranda, Dataset, Hasil Clustering, Evaluasi Model, Prediksi |
| `model_roblox_kmeans.json` | Parameter model hasil notebook |
| `roblox_games.csv` | Data mentah untuk tampilan aplikasi |
| `requirements.txt` | Dependensi: pandas, numpy, matplotlib, streamlit |
| `.streamlit/config.toml` | Tema dan pengaturan server |

`roblox_clean.csv` dan `roblox_clustered.csv` adalah output notebook yang diunduh di
Google Colab, jadi tidak disimpan di repositori. `app.py` menyusun ulang kedua data itu
dari `roblox_games.csv` dan `model_roblox_kmeans.json` dengan langkah yang sama.

## D1. Menjalankan Streamlit di komputer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Isi tab **Prediksi** dengan lima fitur,
lalu tekan **Prediksi klaster**. Sistem melakukan log10 pada empat fitur jumlah,
z-score dengan parameter data latih, dan memilih sentroid terdekat.

## D2. Deploy ke Streamlit Community Cloud

1. Pastikan `app.py`, `requirements.txt`, `model_roblox_kmeans.json`, `roblox_games.csv`,
   dan `.streamlit/config.toml` sudah ada di repositori GitHub branch `main`.
2. Buka <https://share.streamlit.io>, lalu pilih **Create app**.
3. Pilih repository `sabiladnr/spk-kmeans-roblox-362458302080`, branch `main`, dan main file `app.py`.
4. Klik **Deploy**. Streamlit memasang dependensi dari `requirements.txt`.
5. Setelah selesai, aplikasi bisa dibuka di alamat `https://<nama-aplikasi>.streamlit.app`.

Deployment memakai Streamlit, bukan GitHub Pages. Folder `docs/` hanya berisi halaman pemberitahuan kecil agar workflow GitHub Pages tidak gagal; halaman itu tidak menjalankan aplikasi.
"""),
    code('''try:
    from google.colab import files

    for nama_file in [
        "model_roblox_kmeans.json",
        "roblox_clean.csv",
        "roblox_clustered.csv",
    ]:
        if os.path.exists(nama_file):
            files.download(nama_file)
except ImportError:
    print("Bukan Google Colab, file sudah tersimpan di folder project.")
'''),
]


def main() -> None:
    with open(NB, encoding="utf-8") as f:
        lama = json.load(f)

    cells = []
    for c in lama["cells"][:JUMLAH_SEL_AWAL]:
        baru = dict(c)
        baru["source"] = list(c["source"])
        if c["cell_type"] == "code":
            baru["outputs"] = []
            baru["execution_count"] = None
            teks = "".join(c["source"])
            teks = teks.replace("import joblib\n", "import json\n")
            teks = teks.replace("RANDOM_STATE = 42", "RANDOM_STATE = 5")
            baru["source"] = teks.splitlines(keepends=True)
        cells.append(baru)

    cells += TAIL

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(NB, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("Notebook ditulis:", NB, "| sel:", len(cells))


if __name__ == "__main__":
    main()
