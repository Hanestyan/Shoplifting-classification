from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
import tensorflow as tf
import cv2
import numpy as np

# 1. Load model yang tadi sudah jadi
model = tf.keras.models.load_model(str(ROOT / 'models' / 'sentravision pre build.h5'))

def guess(image_path):
    # 2. Preprocessing (Samakan dengan pas training)
    img = cv2.imread(image_path)
    img_rs = cv2.resize(img, (128, 128))
    img_rs = img_rs / 255.0
    img_rs = np.expand_dims(img_rs, axis=0) # Tambah dimensi batch

    # 3. Prediksi
    hasil = model.predict(img_rs)
    print(f"Raw score: {hasil[0][0]}")
    if hasil[0][0] > 0.5:
        print(f"Hasil: SHOPLIFTING ({hasil[0][0]*100:.2f}%)")
    else:
        print(f"Hasil: NORMAL ({(1-hasil[0][0])*100:.2f}%)")

guess(str(ROOT / 'assets' / 'samples' / 'Normal_Videos_924_x264_106910.png'))