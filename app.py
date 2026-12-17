"""Aplikasi Streamlit untuk segmentasi game Roblox dengan K-Means.

Menampilkan beranda, dataset, hasil clustering, evaluasi model, dan form prediksi.
Semua parameter model dibaca dari model_roblox_kmeans.json yang dihasilkan notebook
SPK_KMeans_Roblox.ipynb di Google Colab. Aplikasi ini tidak memakai joblib.
"""
from __future__ import annotations

import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(BASE, "model_roblox_kmeans.json")
DATA_ASLI = os.path.join(BASE, "roblox_games.csv")

WARNA = {1: "#f4a6c0", 2: "#a8d5ba", 3: "#d96b91"}
ARTI_KLASTER = {
    1: "Game dengan kunjungan dan favourit paling rendah. Rating bisa tinggi, tetapi "
    "jangkauan pemainnya kecil, jadi game di sini masih perlu dorongan promosi.",
    2: "Kelompok terbesar. Game populer dengan angka di sekitar rata-rata. Segmen ini "
    "paling potensial untuk dinaikkan ke papan atas.",
    3: "Game raksasa: pemain aktif, kunjungan, favourit, dan votes jauh di atas rata-rata, "
    "seperti Blox Fruits, Brookhaven, dan Adopt Me!.",
}

st.set_page_config(page_title="Segmentasi Game Roblox - K-Means", page_icon="🎮", layout="wide")

st.markdown(
    """
    <style>
      .judul { color:#a84268; }
      .kartu { background:#fffafc; border:1px solid #f0dfe6; border-left:5px solid #f4a6c0;
               border-radius:12px; padding:14px 18px; margin-bottom:10px; }
      .kartu.hijau { border-left-color:#a8d5ba; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_model():
    with open(MODEL, encoding="utf-8") as f:
        return json.load(f)


def nama_untuk_pencarian(teks: str) -> str:
    teks = re.sub(r"\[[^\]]*\]", "", teks)
    teks = "".join(ch for ch in teks if ord(ch) < 128)
    return re.sub(r"\s{2,}", " ", teks).strip()


@st.cache_data
def muat_data():
    """Data bersih dan hasil clustering disusun ulang dari data mentah + model JSON.

    CSV hasil notebook (roblox_clean.csv, roblox_clustered.csv) adalah output Colab,
    jadi tidak disimpan di repositori. Langkah pembersihan sama dengan notebook.
    """
    mentah = pd.read_csv(DATA_ASLI, dtype=str)
    df = mentah.copy()

    for kolom in ["Active", "Visits", "Favourites", "Likes", "Dislikes"]:
        df[kolom] = pd.to_numeric(df[kolom].str.replace(",", "", regex=False), errors="coerce")
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    df["Rank"] = pd.to_numeric(df["Rank"].str.replace("#", "", regex=False), errors="coerce")
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    df["Name"] = df["Name"].str.strip().str.replace(r"\s{2,}", " ", regex=True)
    df["Name_Bersih"] = df["Name"].apply(nama_untuk_pencarian)
    df.loc[df["Name_Bersih"] == "", "Name_Bersih"] = df["Name"]
    df["Votes"] = df["Likes"] + df["Dislikes"]

    kolom = [
        "Rank", "Name", "Name_Bersih", "Active", "Visits",
        "Favourites", "Likes", "Dislikes", "Rating", "Votes",
    ]
    bersih = df[kolom].copy()
    hasil = bersih.copy()

    z = zscore(bersih, model)
    pusat = np.array(model["centroid"])
    jarak = np.sqrt(((z[:, None, :] - pusat[None, :, :]) ** 2).sum(axis=2))
    hasil["Klaster"] = jarak.argmin(axis=1) + 1
    hasil["Nama_Klaster"] = [model["nama_klaster"][str(v)] for v in hasil["Klaster"]]
    return hasil, bersih, mentah


def zscore(baris: pd.DataFrame, model: dict) -> np.ndarray:
    """log10 pada fitur jumlah, lalu z-score memakai parameter data latih."""
    fitur = model["fitur"]
    data = baris[fitur].astype(float).to_numpy().copy()
    for kolom in model["fitur_log"]:
        data[:, fitur.index(kolom)] = np.log10(data[:, fitur.index(kolom)])
    mean = np.array(model["scaler"]["mean"])
    scale = np.array(model["scaler"]["scale"])
    return (data - mean) / scale


def prediksi(nilai: dict, model: dict) -> dict:
    """Prediksi satu game dari lima fitur: Active, Visits, Favourites, Rating, Votes."""
    baris = pd.DataFrame(
        [[
            nilai["active"],
            nilai["visits"],
            nilai["favourites"],
            nilai["rating"],
            nilai["votes"],
        ]],
        columns=model["fitur"],
    )
    z = zscore(baris, model)
    pusat = np.array(model["centroid"])
    jarak = np.sqrt(((z[0] - pusat) ** 2).sum(axis=1))
    return {
        "klaster": int(np.argmin(jarak)) + 1,
        "jarak": jarak,
    }


model = muat_model()
df_hasil, df_bersih, df_mentah = muat_data()
metrik = model["metrik"]
fitur = model["fitur"]
nama = {int(k): v for k, v in model["nama_klaster"].items()}
jumlah = {int(k): v for k, v in model["jumlah_per_klaster"].items()}

st.title("🎮 Segmentasi Game Populer Roblox dengan K-Means")
st.caption(
    "Tugas Sistem Pendukung Keputusan - D4 Teknologi Rekayasa Perangkat Lunak, "
    "Politeknik Negeri Banyuwangi"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Beranda", "Dataset", "Hasil Clustering", "Evaluasi Model", "Prediksi"]
)

with tab1:
    st.subheader("Tentang project")
    st.write(
        "Aplikasi ini mengelompokkan 1000 game teratas Roblox ke tiga segmen berdasarkan "
        "popularitas dan kualitas. Data berasal dari dataset Kaggle *Roblox Games Dataset* "
        "(biggiefats, 27 Oktober 2024). Metode yang dipakai adalah K-Means dengan jarak "
        "Euclidean."
    )

    kiri, tengah, kanan, kanan2 = st.columns(4)
    kiri.metric("Data mentah", f"{len(df_mentah):,}".replace(",", "."))
    tengah.metric("Data bersih", f"{len(df_hasil):,}".replace(",", "."))
    kanan.metric("Jumlah klaster (K)", model["k"])
    kanan2.metric("Fitur", len(fitur))

    st.markdown(
        f"""<div class="kartu"><strong>Tujuan pengelompokan.</strong> Memetakan pasar game
        Roblox, menentukan game yang layak dipromosikan, dan membaca kualitas lewat rating.</div>
        <div class="kartu hijau"><strong>Metode.</strong> K-Means, K={model['k']},
        seed {model['seed']}, jarak Euclidean. Preprocessing: log10 pada Active, Visits,
        Favourites, dan Votes, lalu z-score. Evaluasi: Silhouette, Calinski-Harabasz,
        Davies-Bouldin, dan SSE.</div>""",
        unsafe_allow_html=True,
    )

    st.subheader("Jumlah game per klaster")
    ringkas = pd.DataFrame(
        {
            "Klaster": [1, 2, 3],
            "Nama Klaster": [nama[i] for i in [1, 2, 3]],
            "Jumlah Game": [jumlah[i] for i in [1, 2, 3]],
        }
    )
    ringkas["Persentase"] = (ringkas["Jumlah Game"] / len(df_hasil) * 100).round(2)
    st.dataframe(ringkas, hide_index=True, width="stretch")

    st.subheader("Alur pengerjaan")
    st.markdown(
        "1. **Data preparation** - 1000 baris mentah, 20 duplikat dibuang, sisa 980 baris.\n"
        "2. **Preprocessing** - log10 dan z-score pada lima fitur.\n"
        "3. **K-Means** - K=3, seed 5, sentroid diperbarui sampai konvergen.\n"
        "4. **Evaluasi** - Silhouette, Calinski-Harabasz, Davies-Bouldin, dan SSE.\n"
        "5. **Deployment** - aplikasi Streamlit ini untuk prediksi game baru."
    )

with tab2:
    st.subheader("Fitur yang digunakan")
    ket = {
        "Active": "Jumlah pemain aktif",
        "Visits": "Total kunjungan",
        "Favourites": "Jumlah pemain yang menyimpan game",
        "Rating": "Persentase Likes dari total Votes",
        "Votes": "Likes + Dislikes",
    }
    st.dataframe(
        pd.DataFrame(
            {
                "Fitur": fitur,
                "Keterangan": [ket[f] for f in fitur],
                "Perlakuan": ["log10, z-score" if f in model["fitur_log"] else "z-score" for f in fitur],
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Data mentah (1000 baris)")
    st.dataframe(df_mentah.head(30), hide_index=True, width="stretch")

    st.subheader("Data bersih (980 baris)")
    st.dataframe(df_bersih.head(30), hide_index=True, width="stretch")

    st.subheader("Statistik deskriptif data bersih")
    st.dataframe(df_bersih[fitur].describe().T.round(2), width="stretch")

with tab3:
    st.subheader("Hasil pengelompokan setiap game")
    kolom = ["Rank", "Name", "Active", "Visits", "Favourites", "Rating", "Votes", "Klaster", "Nama_Klaster"]
    pilihan = st.multiselect(
        "Filter nama klaster", [nama[i] for i in [1, 2, 3]], default=[nama[i] for i in [1, 2, 3]]
    )
    tampil = df_hasil[df_hasil["Nama_Klaster"].isin(pilihan)][kolom]
    st.caption(f"{len(tampil)} game ditampilkan.")
    st.dataframe(tampil, hide_index=True, width="stretch")

    st.subheader("Interpretasi klaster")
    for i in [1, 2, 3]:
        st.markdown(
            f"<div class='kartu'><strong>{i}. {nama[i]}</strong> - {jumlah[i]} game. "
            f"{ARTI_KLASTER[i]}</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Sebaran klaster pada dua komponen utama (PCA)")
    X = zscore(df_hasil[fitur], model)
    pusat = np.array(model["centroid"])

    # PCA dihitung manual dengan numpy supaya tidak menambah dependensi.
    tengah = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - tengah, full_matrices=False)
    koordinat = (X - tengah) @ vt[:2].T
    pusat_2d = (pusat - tengah) @ vt[:2].T

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i in [1, 2, 3]:
        titik = koordinat[df_hasil["Klaster"].to_numpy() == i]
        ax.scatter(
            titik[:, 0], titik[:, 1], s=16, alpha=0.65,
            color=WARNA[i], label=f"{i}. {nama[i]}",
        )
    ax.scatter(pusat_2d[:, 0], pusat_2d[:, 1], marker="X", s=220, c="#3b3038", label="Sentroid")
    ax.set_xlabel("Komponen 1")
    ax.set_ylabel("Komponen 2")
    ax.set_title("Sebaran game Roblox pada dua komponen utama")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Rata-rata fitur tiap klaster")
    st.dataframe(df_hasil.groupby("Nama_Klaster")[fitur].mean().round(2), width="stretch")

    st.subheader("Sebaran Rating tiap klaster")
    fig2, ax2 = plt.subplots(figsize=(7, 3.4))
    ax2.boxplot([df_hasil.loc[df_hasil["Klaster"] == i, "Rating"] for i in [1, 2, 3]])
    ax2.set_xticklabels([nama[i] for i in [1, 2, 3]])
    ax2.set_ylabel("Rating")
    st.pyplot(fig2)

with tab4:
    st.subheader("Metrik evaluasi clustering (K = 3)")
    st.dataframe(
        pd.DataFrame(
            {
                "Metrik": ["Silhouette Coefficient", "Calinski-Harabasz Index", "Davies-Bouldin Index", "SSE (Inertia)"],
                "Nilai": [
                    f"{metrik['Silhouette']:.4f}",
                    f"{metrik['Calinski-Harabasz']:.2f}",
                    f"{metrik['Davies-Bouldin']:.4f}",
                    f"{metrik['SSE']:.2f}",
                ],
                "Arah terbaik": ["Mendekati 1", "Besar", "Kecil", "Kecil"],
                "Arti": [
                    "Kerapatan anggota klaster dan jaraknya ke klaster lain",
                    "Sebaran antar klaster dibanding sebaran di dalam klaster",
                    "Kemiripan tiap klaster dengan klaster terdekatnya",
                    "Total kuadrat jarak anggota ke sentroidnya",
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.info(
        "Silhouette 0,274 berarti klaster belum terpisah tajam, terutama di batas Papan Bawah "
        "dan Menengah. Davies-Bouldin 1,194 menunjukkan tumpang tindih yang wajar karena "
        "popularitas game berderet. Calinski-Harabasz 485,80 menunjukkan jarak antar pusat "
        "klaster jauh lebih besar daripada sebaran di dalam klaster. Nilai ini sama dengan "
        "sheet evaluasi pada workbook Excel."
    )

with tab5:
    st.subheader("Prediksi klaster game baru")
    st.write(
        "Masukkan lima fitur game Roblox, lalu tekan tombol prediksi. Sistem memakai rumus "
        "yang sama dengan notebook: log10 pada Active, Visits, Favourites, dan Votes, lalu "
        "z-score dengan mean dan std data latih, kemudian memilih sentroid terdekat."
    )

    kiri, kanan = st.columns(2)
    with kiri:
        active = st.number_input("Active (pemain aktif)", min_value=1.0, value=483372.0, step=1000.0)
        visits = st.number_input("Visits (total kunjungan)", min_value=1.0, value=41346317182.0, step=1000000.0)
        favourites = st.number_input("Favourites", min_value=1.0, value=13574097.0, step=10000.0)
    with kanan:
        rating = st.number_input("Rating (0-100)", min_value=0.0, max_value=100.0, value=92.64, step=0.01, format="%.2f")
        votes = st.number_input("Votes (Likes + Dislikes)", min_value=1.0, value=9198516.0, step=1000.0)

    if st.button("Prediksi klaster", type="primary"):
        if rating <= 0:
            st.warning("Rating harus lebih dari 0 supaya bisa dihitung.")
        else:
            hasil = prediksi(
                {
                    "active": active,
                    "visits": visits,
                    "favourites": favourites,
                    "rating": rating,
                    "votes": votes,
                },
                model,
            )
            st.success(f"Klaster {hasil['klaster']} - {nama[hasil['klaster']]}")
            st.write(ARTI_KLASTER[hasil["klaster"]])
            a, b, c = st.columns(3)
            a.metric("Rating", f"{rating:.2f}")
            b.metric("Votes", f"{int(votes):,}".replace(",", "."))
            c.metric("Jumlah game di klaster", jumlah[hasil["klaster"]])

            st.write("**Jarak ke setiap sentroid** (makin kecil makin dekat)")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Klaster": [f"{i}. {nama[i]}" for i in [1, 2, 3]],
                        "Jarak": [f"{float(v):.4f}" for v in hasil["jarak"]],
                    }
                ),
                hide_index=True,
                width="stretch",
            )

st.divider()
st.caption(
    f"Model: K-Means K={model['k']}, seed {model['seed']}, {model['jumlah_data']} data latih. "
    "Parameter dibaca dari model_roblox_kmeans.json hasil notebook Google Colab. "
    "Sumber: Roblox Games Dataset (Kaggle, 2024)."
)
