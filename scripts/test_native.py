"""Uji prediksi K-Means native tanpa Flask."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from kmeans_native import bangun_bundle_dari_data, prediksi_dari_input  # noqa: E402

gagal = []


def cek(nama, kondisi, keterangan=""):
    status = "OK  " if kondisi else "GAGAL"
    print(f"[{status}] {nama} {keterangan}")
    if not kondisi:
        gagal.append(nama)


bundle = bangun_bundle_dari_data(os.path.join(ROOT, "roblox_clustered.csv"))
cek("bundle K", bundle["K"] == 3, f"K={bundle['K']}")
cek("jumlah data", bundle["jumlah_data"] == 980, f"n={bundle['jumlah_data']}")
cek("sentroid", bundle["centroid"].shape == (3, 5), f"shape={bundle['centroid'].shape}")

data_valid = {
    "active": 483372,
    "visits": 41346317182,
    "favourites": 13574097,
    "likes": 8521670,
    "dislikes": 676846,
}
hasil = prediksi_dari_input(data_valid, bundle)
cek("prediksi Blox Fruits", hasil["klaster"] == 3 and hasil["nama_klaster"] == "Papan Atas", str(hasil["klaster"]))
cek("tiga jarak", len(hasil["jarak"]) == 3, f"{len(hasil['jarak'])} jarak")
cek("rating wajar", 0 < hasil["rating"] <= 100, f"{hasil['rating']:.2f}")

print()
if gagal:
    print("ADA UJI YANG GAGAL:", ", ".join(gagal))
    raise SystemExit(1)
print("SEMUA UJI NATIVE LULUS")
