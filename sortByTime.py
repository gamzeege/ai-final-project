import pandas as pd

df = pd.read_csv(
    "combined_1GB.csv",
    on_bad_lines="skip",     # bozuk satırı atlar
    engine="python",         # daha toleranslı parser
)

unique_types = df['Label'].unique()
print(unique_types)
print("Number of attack types:", len(unique_types))

# 2) Timestamp sütununu datetime formatına çevir
# Eğer 'Timestamp' farklı bir isimdeyse uygun adı kullanın
df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')

# 3) NaT (datetime dönüşemeyen) varsa kaldırmak isterseniz
df = df.dropna(subset=['Timestamp'])

# 4) Timestamp’e göre sıralama
df_sorted = df.sort_values(by='Timestamp')

# 5) Sıralanmış veriyi yeni bir CSV'ye yaz
df_sorted.to_csv("sorted.csv", index=False)

print("Sıralama ve CSV kaydetme tamamlandı!")
