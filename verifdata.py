from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
import os

# Sesuaikan dengan path folder hasil ekstrakmu
base_path = str(ROOT / 'dataset' / 'kmipn' / 'cctv' / 'Train') 
categories = ['NormalVideos', 'Shoplifting']

for cat in categories:
    path = os.path.join(base_path, cat)
    if os.path.exists(path):
        num_files = len(os.listdir(path))
        print(f"Kategori {cat}: {num_files} gambar ditemukan.")
    else:
        print(f"Peringatan: Folder {cat} tidak ditemukan!")