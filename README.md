# Segmentasi Game Populer Roblox dengan Algoritma K-Means

Tugas akhir Sistem Pendukung Keputusan (D4 Teknologi Rekayasa Perangkat Lunak,
Politeknik Negeri Banyuwangi).

Project ini mengelompokkan 980 game teratas Roblox ke tiga segmen pasar memakai
**K-Means Clustering**. Evaluasi memakai **Silhouette Coefficient, Calinski-Harabasz Index,
Davies-Bouldin Index, dan SSE**. Hasil dihitung dua kali: dengan rumus Excel di workbook
dan dengan Python di Google Colab. Kedua hasil cocok sampai 1e-10.

Dataset: **Roblox Games Dataset** dari Kaggle (biggiefats, data per 27 Oktober 2024),
berisi 1000 game teratas Roblox.

**Tautan:**

- Repository: <https://github.com/sabiladnr/spk-kmeans-roblox-362458302080>
- Aplikasi Streamlit: deploy dari repositori ini dengan main file `app.py` (lihat bagian Deploy aplikasi Streamlit)
- Buka notebook di Google Colab:
  <https://colab.research.google.com/github/sabiladnr/spk-kmeans-roblox-362458302080/blob/main/SPK_KMeans_Roblox.ipynb>

## File utama

| File | Keterangan |
| --- | --- |
| `Praktikum_KMeans_Roblox.xlsx` | Workbook 12 sheet: data preparation, preprocessing, penentuan K, iterasi, hasil clustering, evaluasi, profil klaster, centroid, contoh perhitungan |
| `roblox_games.csv` | Dataset mentah, 1000 baris |
| `SPK_KMeans_Roblox.ipynb` | Notebook Google Colab: preparation, K-Means, evaluasi, visualisasi, penyimpanan model JSON, pengujian model |

File `roblox_clean.csv` (980 baris) dan `roblox_clustered.csv` adalah **output** notebook.
Keduanya ditulis dan diunduh di Google Colab, lalu tidak disimpan di Git (ada di `.gitignore`).
`app.py` menyusun ulang data bersih dan hasil clustering dari `roblox_games.csv` +
`model_roblox_kmeans.json` dengan langkah yang sama seperti notebook.

## File pendukung deployment

| File | Keterangan |
| --- | --- |
| `app.py` | Aplikasi Streamlit untuk deployment: Beranda, Dataset, Hasil Clustering, Evaluasi Model, Prediksi |
| `model_roblox_kmeans.json` | Parameter model dari notebook: mean, scale, sentroid, nama klaster, metrik |
| `roblox_games.csv` | Data mentah untuk tampilan aplikasi; data bersih dan hasil clustering disusun saat aplikasi dimuat |
| `requirements.txt` | Dependensi Python untuk `app.py` |

Aplikasi tidak memakai joblib. Model disimpan sebagai JSON sederhana yang dihasilkan
langsung oleh notebook Google Colab, jadi model di web selalu sama dengan hasil notebook.

## Metode

1. **Data preparation** - 1000 baris mentah, 20 duplikat identik dibuang, sisa 980 baris.
   Dibuat kolom `Votes` (Likes + Dislikes) dan `Name_Bersih`.
2. **Preprocessing** - log10 pada Active, Visits, Favourites, dan Votes, lalu z-score.
   Rating tidak di-log karena sudah berskala 0-100.
3. **K-Means** - K=3, seed 5, jarak Euclidean, sentroid = rata-rata anggota, berhenti
   bila pergeseran sentroid < 0,0001. Konvergen pada iterasi ke-10.
4. **Evaluasi** - Silhouette, Calinski-Harabasz, Davies-Bouldin, dan SSE.

## Hasil

| Metrik | Nilai | Arah terbaik |
| --- | --- | --- |
| Silhouette Coefficient | 0,2739 | mendekati 1 |
| Calinski-Harabasz Index | 485,7976 | besar |
| Davies-Bouldin Index | 1,1936 | kecil |
| SSE (Inertia) | 2456,7955 | kecil |
| Jumlah iterasi | 10 | - |

| Klaster | Nama | Jumlah game | Persentase |
| --- | --- | --- | --- |
| 1 | Papan Bawah | 308 | 31,4% |
| 2 | Menengah | 511 | 52,1% |
| 3 | Papan Atas | 161 | 16,4% |

Interpretasi:

- **Papan Atas** - game raksasa dengan pemain aktif, kunjungan, favourit, dan votes jauh
  di atas rata-rata. Contoh: Blox Fruits, Brookhaven, Adopt Me!.
- **Menengah** - game populer dengan angka di sekitar rata-rata. Kelompok terbesar.
- **Papan Bawah** - game dengan kunjungan dan favourit rendah, tetapi rating bisa tinggi.
  Silhouette-nya paling rendah (0,1746), jadi batas dengan klaster Menengah paling kabur.

## Cara menjalankan di Google Colab

1. Buka tautan Colab di atas, atau buka <https://colab.research.google.com> lalu pilih
   **GitHub** dan masukkan `sabiladnr/spk-kmeans-roblox-362458302080`.
2. Tekan **Runtime -> Run all**. Seluruh kode berjalan di Colab, tanpa Jupyter lokal.
3. Bila `roblox_games.csv` belum ada, sel pertama meminta unggah file itu.
4. Notebook selesai dalam beberapa menit dan menulis `model_roblox_kmeans.json`,
   `roblox_clean.csv`, dan `roblox_clustered.csv`. Di Colab file itu diunduh otomatis.
   `roblox_clean.csv` dan `roblox_clustered.csv` hanya output Colab dan tidak perlu
   dimasukkan ke Git; `model_roblox_kmeans.json` yang perlu diperbarui di repositori.

Seluruh proses Python ada di notebook: preprocessing, K-Means, evaluasi, visualisasi,
penyimpanan model, dan pengujian model.

## Deploy aplikasi Streamlit

Deployment memakai Streamlit, bukan GitHub Pages.

Jalankan di komputer:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di <http://localhost:8501>. Isi tab **Prediksi** dengan lima fitur:
Active, Visits, Favourites, Rating, dan Votes. Sistem melakukan log10 pada empat fitur
jumlah, z-score, lalu memilih sentroid terdekat.

Deploy ke Streamlit Community Cloud:

1. Pastikan `app.py`, `requirements.txt`, `model_roblox_kmeans.json`, `roblox_games.csv`,
   dan `.streamlit/config.toml` sudah ada di branch `main`.
2. Buka <https://share.streamlit.io> lalu pilih **Create app**.
3. Pilih repository `sabiladnr/spk-kmeans-roblox-362458302080`, branch `main`, dan main file `app.py`.
4. Klik **Deploy**. Streamlit memasang dependensi dari `requirements.txt`.

Prediksi memakai parameter yang sama dengan notebook; data contoh Blox Fruits
menghasilkan Klaster 3 (Papan Atas) dengan jarak 8,3886 / 6,7780 / 4,2544.

GitHub Pages tidak dipakai untuk deployment. Folder `docs/` hanya berisi halaman
pemberitahuan kecil agar workflow Pages bawaan GitHub tidak gagal setelah folder lama
dihapus. Halaman itu tidak menjalankan aplikasi.

## Konsistensi Excel dan Python

| Pemeriksaan | Hasil |
| --- | --- |
| Jumlah data bersih | 980 di Excel, notebook, dan CSV |
| Jumlah anggota klaster | 308 / 511 / 161 di ketiga tempat |
| SSE | 2456,7954793720 di Excel dan Python |
| Selisih metrik | di bawah 1e-10 |
| Prediksi model | semua 980 baris sama dengan kolom `Klaster` |

Angka pada Excel memakai rumus aktif (`LOG10`, `(x-mean)/std`, `SQRT`, `SUM`, `AVERAGEIF`,
`COUNTIF`, `MIN`), bukan angka ketik. Nilai cache dihitung ulang dengan Excel COM memakai
`scripts/recalc_workbook.ps1`, lalu diperiksa dengan `scripts/check_workbook.ps1`
(hasil terakhir: 0 sel error).

Silhouette pada Excel diambil dari program Python karena butuh matriks jarak 980 x 980.
Contoh perhitungan rumusnya ada di sheet 11.
