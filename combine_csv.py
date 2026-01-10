import pandas as pd
import glob
import os
import numpy as np

folder = "/Users/kursadk/PycharmProjects/AI_Project/datasets/"  # CSV'lerin olduğu klasör
target_size_bytes = 1_000_000_000  # ~1 GB
label_col = "Label"  # saldırı türü sütun adı
output = "combined_1GB.csv"

# 1) Klasördeki tüm csv dosyaları
files = glob.glob(os.path.join(folder, "*.csv"))
print("Bulunan dosyalar:", len(files))

# 2) Toplam dosya boyutunu hesapla
total_size = sum(os.path.getsize(f) for f in files)
fraction = min(1.0, target_size_bytes / total_size)

print(f"Toplam dosya boyutu: {total_size / 1e9:.2f} GB")
print(f"Her dosyadan alınacak oran ~ {fraction * 100:.1f}%")

# 3) Chunk bazlı örnekle ve yaz
first = True
rng = np.random.default_rng(42)

for path in files:
    print(f"İşleniyor: {os.path.basename(path)}")

    for chunk in pd.read_csv(path, chunksize=200_000):
        # oran kadar satır örnekle (stratified yapmak istersek aşağıda alternatif var)
        sampled = (
            chunk.groupby(label_col, group_keys=False)
            .apply(lambda g: g.sample(frac=fraction, random_state=42))
        )

        # çıktıya ekle
        sampled.to_csv(output, mode="a", header=first, index=False)
        first = False

print("Bitti →", output)
# 1) Veri setini oku