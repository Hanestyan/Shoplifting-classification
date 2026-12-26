from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
import os
# --- OPTIONAL: CUDA DLL SETUP (Sesuai environment Windows) ---
os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin")
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# --- 1. SETTING PATH & PARAMETER ---
# Sesuaikan path ini ke folder gabungan dataset kamu (lama + baru)
BASE_PATH = str(ROOT / 'dataset' / 'kmipn' / 'cctv' / 'Test') 
CATEGORIES = ['NormalVideos', 'Shoplifting'] 
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 50  # Pasang agak besar, nanti akan dipotong otomatis jika sudah optimal

# --- 2. LOAD & PREPROCESS DATASET ---
data = []
labels = []

print("Membaca dan memproses dataset...")
for category in CATEGORIES:
    path = os.path.join(BASE_PATH, category)
    label = CATEGORIES.index(category)
    
    if not os.path.exists(path):
        print(f"Folder {path} tidak ditemukan")
        continue

    count = 0
    for img_name in os.listdir(path):
        if count >= 20000:  # Batasi jumlah gambar per kategori untuk efisiensi
            break
        try:
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0  # Normalisasi piksel 1x di sini [0.0 - 1.0]
                data.append(img)
                labels.append(label)
                count += 1
        except Exception:
            pass
    print(f"   -> Terload {count} gambar untuk kategori '{category}'")

X = np.array(data)
y = np.array(labels)

# Split Dataset (80% Train, 20% Validation)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTotal Data Train: {len(X_train)} | Total Data Validation: {len(X_val)}")

# --- 3. DATA AUGMENTATION ---
# Catatan: rescale DIBUANG dari sini karena gambar sudah dibagi 255.0 di atas
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.7, 1.3], # Variasi pencahayaan CCTV
    horizontal_flip=True,
    zoom_range=0.2
)

# --- 4. MEMBANGUN ARSITEKTUR MODEL ---
print("\nMembangun arsitektur MobileNetV2...")
base_model = tf.keras.applications.MobileNetV2(
    weights='imagenet', 
    include_top=False, 
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Bekukan layer dasar ImageNet agar training awal lebih cepat
base_model.trainable = False 

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5), # Menjaga model dari overfitting
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid') # Output 0 (Normal) atau 1 (Shoplifting)
])

# Compile Model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- 5. SETUP CALLBACKS CERDAS ---
callbacks = [
    # A. ModelCheckpoint: Menyimpan HANYA model dengan akurasi validasi tertinggi
    ModelCheckpoint(
        filepath=str(ROOT / 'models' / 'sentravision pre build.h5'),
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1
    ),
    # B. EarlyStopping: Menghentikan training jika val_loss stagnan selama 7 epoch
    EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True, # Otomatis mengembalikan bobot versi terbaik
        verbose=1
    ),
    # C. ReduceLROnPlateau: Menurunkan kecepatan belajar jika loss validasi mandek 3 epoch
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# --- 6. MULAI TRAINING ---
print("\nMulai training model...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=callbacks
)

print("Model tersimpan otomatis sebagai:", str(ROOT / 'models' / 'sentravision pre build.h5'))