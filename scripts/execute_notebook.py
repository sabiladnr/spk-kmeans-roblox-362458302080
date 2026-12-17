"""Menjalankan notebook sampai selesai lalu menyimpan outputnya."""
import os
import nbformat
from nbclient import NotebookClient

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE)
path = "SPK_KMeans_Roblox.ipynb"
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=1200, kernel_name="python3", allow_errors=False)
client.execute()
nbformat.write(nb, path)
print("NOTEBOOK_OK", len(nb.cells))
