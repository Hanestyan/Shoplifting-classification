import os

# Sesuaikan dengan path folder hasil ekstrakmu
base_path = r'C:\Users\Hanestyan\Documents\computer vision\dataset\kmipn\cctv\Train' 
categories = ['NormalVideos', 'Shoplifting']

for cat in categories:
    path = os.path.join(base_path, cat)
    if os.path.exists(path):
        num_files = len(os.listdir(path))
        print(f"Kategori {cat}: {num_files} gambar ditemukan.")
    else:
        print(f"Peringatan: Folder {cat} tidak ditemukan!")