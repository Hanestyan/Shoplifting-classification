# Shoplifting Classification

Klasifikasi gambar CCTV untuk membedakan aktivitas **normal** dan
**shoplifting**, menggunakan MobileNetV2 (transfer learning) dengan
TensorFlow/Keras dan OpenCV.

## Struktur folder

```text
Shoplifting-classification/
  training.py                  training model, output ke models/
  testAI.py                    prediksi 1 gambar dengan model hasil training
  verifdata.py                 cek jumlah gambar per kategori di dataset
  cekgambar.py                 tampilkan 1 gambar contoh dari dataset
  tescuda.py                   cek GPU yang terbaca TensorFlow (Windows)
  assets/samples/              gambar contoh untuk testAI.py
  dataset/                     dataset lokal, tidak ikut Git
  models/                      model hasil training, tidak ikut Git
  requirements.txt
```

Folder `dataset/` dan `models/` dicantumkan di `.gitignore`, jadi hanya kode
dan gambar contoh kecil yang masuk Git. Path di semua script dihitung relatif
terhadap root repo ini, sehingga bisa dijalankan dari editor mana pun tanpa
mengedit path absolut.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` adalah hasil freeze environment yang dipakai saat project
dibuat, jadi isinya besar. Script ini ditulis untuk Windows dan memakai
TensorFlow GPU, termasuk pemanggilan `os.add_dll_directory` ke folder CUDA
11.2 di `training.py` dan `tescuda.py`. Sesuaikan path CUDA tersebut dengan
instalasi di komputermu.

## Dataset & model

Dataset : https://www.kaggle.com/datasets/webadvisor/real-time-anomaly-detection-in-cctv-surveillance

Untuk model tidak diupload disini dikarenakan size nya cukup berat, namun dibawah ini adalah struktur dan model yang digunakan

```text
dataset/kmipn/cctv/
  Train/NormalVideos/   gambar normal untuk training
  Train/Shoplifting/    gambar shoplifting untuk training
  Test/NormalVideos/    gambar normal yang dipakai training.py
  Test/Shoplifting/     gambar shoplifting yang dipakai training.py
models/
  sentravision pre build.h5    dibuat otomatis oleh training.py
```

Kelas yang dipakai adalah `NormalVideos` dan `Shoplifting`. Gambar dibaca
dengan OpenCV, diubah ukurannya menjadi 128x128, dinormalisasi ke rentang
0.0-1.0, lalu dibagi menjadi data training dan validasi (80:20).

## Cara pakai

```powershell
# 1. Cek isi dataset
python verifdata.py

# 2. Lihat 1 gambar contoh dari dataset Train
python cekgambar.py

# 3. Training (model terbaik tersimpan otomatis ke models/)
python training.py

# 4. Prediksi gambar contoh di assets/samples/shoplift.jpg
python testAI.py

# 5. Cek apakah GPU terdeteksi TensorFlow
python tescuda.py
```

`testAI.py` mencetak skor mentah dan label hasil prediksi: `SHOPLIFTING`
jika skor > 0.5, selain itu `NORMAL`. Script akan gagal di langkah 4 jika
file `models/sentravision pre build.h5` belum ada, misalnya karena training
belum pernah dijalankan atau model ditempatkan di folder lain.

## Catatan

- Arsitektur model: MobileNetV2 (bobot ImageNet, layer dasar dibekukan),
  GlobalAveragePooling, Dense 128, Dense 64, Dense 1 dengan sigmoid.
- Training memakai augmentasi gambar (rotasi, geseran, perubahan kecerahan,
  flip horizontal, zoom), EarlyStopping berdasarkan `val_loss`, dan
  penyimpanan otomatis model dengan `val_accuracy` terbaik.
- Project ini adalah eksperimen belajar. Hasil prediksi bergantung pada
  kualitas dan keseimbangan dataset yang dipakai saat training.
