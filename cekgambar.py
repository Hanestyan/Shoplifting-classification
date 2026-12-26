from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
import matplotlib.pyplot as plt
import cv2
import os
import random

base_path = str(ROOT / 'dataset' / 'kmipn' / 'cctv' / 'Train')
# categories = ['NormalVideos', 'Shoplifting']

def intip_gambar(category):
    folder = os.path.join(base_path, category)
    random_img = random.choice(os.listdir(folder))
    img_path = os.path.join(folder, random_img)
    
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # OpenCV pake BGR, Matplotlib pake RGB
    
    plt.imshow(img)
    plt.title(f"Sampel {category}: {random_img}")
    plt.axis('off')
    plt.show()

# Panggil fungsinya
intip_gambar('Shoplifting')