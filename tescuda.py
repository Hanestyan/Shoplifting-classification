# import os
# # Paksa Python untuk membaca folder CUDA
# os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin")
# import tensorflow as tf
# print("Jumlah GPU yang terbaca:", len(tf.config.list_physical_devices('GPU')))

import os
os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin")
import tensorflow as tf

print("GPU available:", tf.config.list_physical_devices("GPU"))
print("GPU device:", tf.config.list_logical_devices("GPU"))