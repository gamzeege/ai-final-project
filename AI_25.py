import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.ensemble import GradientBoostingClassifier
import pandas as pd
import numpy as np
import time
import os
import joblib

# Gerekli Kütüphaneler: Bu kodun çalışması için önceki adımlardan gelen
# sklearn, xgboost, tensorflow/keras ve pandas import'larının yapılmış olması gerekir.
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential  # MLP için
from tensorflow.keras.layers import Dense, Dropout  # MLP için
from tensorflow.keras.callbacks import EarlyStopping  # MLP için
from sklearn.linear_model import LogisticRegression  # LR için
from sklearn.tree import DecisionTreeClassifier  # DT için
from sklearn.ensemble import RandomForestClassifier  # RF için
import warnings
warnings.filterwarnings("ignore")


def evaluate_model_full(model, X_test, y_test, model_name, le_classes):

    # 1. Tahmin ve Çıkarım Süresi (10.000 örnek kuralı için tüm test setini kullanalım)
    start_predict = time.time()
    y_pred_raw = model.predict(X_test)
    end_predict = time.time()

    # Keras/MLP tahminlerini (olasılıkları) tam sayı etiketine dönüştürme
    if isinstance(y_pred_raw, (list, tuple, np.ndarray)) and y_pred_raw.ndim > 1:
        y_pred = np.argmax(y_pred_raw, axis=1)
    else:
        y_pred = y_pred_raw

    num_samples = X_test.shape[0]
    inf_time_ms_per_sample = (end_predict - start_predict) / num_samples * 1000

    # 2. Performans Metrikleri
    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    macro_precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
    macro_recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
    per_class_f1_values = f1_score(y_test, y_pred, average=None, zero_division=0)

    # 3. Model Boyutu (KB)
    model_size_kb = 0
    try:
        if isinstance(model, Sequential):  # Keras/MLP
            filename = f'temp_mlp_{model_name.replace(" ", "_")}.h5'
            model.save(filename)
            model_size_kb = os.path.getsize(filename) / 1024
            os.remove(filename)
        else:  # Scikit-learn / XGBoost
            filename = f'temp_{model_name.replace(" ", "_")}.joblib'
            joblib.dump(model, filename)
            model_size_kb = os.path.getsize(filename) / 1024
            os.remove(filename)
    except Exception as e:
        print(f"[{model_name}] Boyut hesaplama hatası: {e}")
        model_size_kb = np.nan

    # Not: Training Time (Eğitim Süresi) ölçümü model fit edilirken yapılmalıdır.
    # Burada 0.0 tutuyoruz, ancak gerçek projede burası dinamik doldurulmalıdır.
    training_time_sec = 0.0  # Yer tutucu

    perf_results = {
        'Model': model_name,
        'Accuracy': accuracy,
        'Macro-F1': macro_f1,
        'Macro-Precision': macro_precision,
        'Macro-Recall': macro_recall,
        **{f'F1_{cls}': f1 for cls, f1 in zip(le_classes, per_class_f1_values)}
    }

    complexity_results = {
        'Model': model_name,
        'Model Size (KB)': model_size_kb,
        'Training Time (sec)': training_time_sec,
        'Prediction Time (ms/sample)': inf_time_ms_per_sample
    }

    return perf_results, complexity_results, y_pred

path= '/Users/kursadk/PycharmProjects/AI_Project/dataset'

print("📁 Files in dataset directory:")
for file in os.listdir(path):
    print(f"   📄 {file}")

# Load the main CSV file (assuming there's one main file)
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
if csv_files:
    main_file = csv_files[0]  # Take the first CSV file
    df = pd.read_csv(f'{path}/{main_file}')
    print(f"\n Loaded: {main_file}")
else:
    print("❌ No CSV files found in directory!")

#drop the useless columns
useless_cols = ['Flow_ID', 'Src_IP', 'Src_Port', 'Dst_IP', 'Dst_Port', 'Timestamp']
df = df.drop(columns=[col for col in useless_cols if col in df.columns])

#now 80 columns
#print(len(df.columns))

# Rename the label column as attack_category
df = df.rename(columns={'Label': 'attack_category'})
#print the number of instances in each class
#Anomaly    585710
#Normal      40073
#print(df['attack_category'].value_counts())

le = LabelEncoder()
df['attack_category_encoded'] = le.fit_transform(df['attack_category'])
le_classes = le.classes_
#now 81 columns.

# all the columns that have null values.
# none of the columns are null.
#print(df.isnull().sum().sort_values(ascending=False).head())

#if a cell is infinitiy or negative infinity then replace it with nan.
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# fill the null values with the median.
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)

# One-hot encoding of protocol
# Protocol_6 and Protocol_17 added to the columns.
if 'Protocol' in df.columns:
    df = pd.get_dummies(df, columns=['Protocol'], drop_first=True)


X = df.drop(columns=['attack_category', 'attack_category_encoded', 'Cat', 'Sub_Cat'])
y = df['attack_category_encoded']

# Train and Validation total 85%, Test 15%
X_trainAndval, X_test, y_trainAndval, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
# Train 70%, validation 15%
# 0.15 / 0.85 ≈ 0.176
X_train, X_val, y_train, y_val = train_test_split(
    X_trainAndval, y_trainAndval, test_size=(0.15/0.85), random_state=42, stratify=y_trainAndval
)
# Scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


#------------------Logistic Regression----------------------------------
lr_model = LogisticRegression(solver='lbfgs', multi_class='auto', max_iter=1000, random_state=42, class_weight='balanced')
lr_model.fit(X_train_scaled, y_train)

#------------------Decision Tree-----------------------------------------
dt_model = DecisionTreeClassifier(max_depth=20, random_state=42, class_weight='balanced')
dt_model.fit(X_train_scaled, y_train)

#-------------------Random Forest----------------------------------------
rf_model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1, class_weight='balanced')
rf_model.fit(X_train_scaled, y_train)
#-------------------- Gradient Boosting ---------------------------------

gb_model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=3,        # ağaçların derinliği (GB özel parametre)
    random_state=42
)

gb_model.fit(X_train_scaled, y_train)
#-------------------Small MLP-----------------------------------------------
num_classes = len(le.classes_)

mlp_model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(num_classes, activation='softmax') # Multi-class için Softmax
])

mlp_model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy', # Etiketler tam sayı olduğu için
                  metrics=['accuracy'])

# Early Stopping ile eğitme
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
mlp_model.fit(X_train_scaled, y_train,
              validation_data=(X_val_scaled, y_val),
              epochs=50, batch_size=128, callbacks=[es], verbose=0)

# -------------------- HER MODEL İÇİN DEĞERLENDİRME ÇAĞRISI --------------------

# Bu kısım, tüm model değişkenlerinizin (lr_model, dt_model, vb.) eğitilmiş olduğunu varsayar.

# 1. Logistic Regression
perf_lr, comp_lr, pred_lr = evaluate_model_full(lr_model, X_test_scaled, y_test, "Logistic Regression", le_classes)

# 2. Decision Tree
perf_dt, comp_dt, pred_dt = evaluate_model_full(dt_model, X_test_scaled, y_test, "Decision Tree", le_classes)

# 3. Random Forest
perf_rf, comp_rf, pred_rf = evaluate_model_full(rf_model, X_test_scaled, y_test, "Random Forest (RF)", le_classes)

# 4. Gradient Boosting
perf_gb, comp_gb, pred_gb = evaluate_model_full(gb_model, X_test_scaled, y_test, "Gradient Boosting", le_classes)

# 5. Simple MLP
perf_mlp, comp_mlp, pred_mlp = evaluate_model_full(mlp_model, X_test_scaled, y_test, "Simple MLP", le_classes)

# -------------------- SONUÇLARI BİRLEŞTİRME VE RAPORLAMA --------------------

performance_results = [perf_lr, perf_dt, perf_rf, perf_gb, perf_mlp]
complexity_results = [comp_lr, comp_dt, comp_rf, comp_gb, comp_mlp]
confusion_matrices = {
    "Logistic Regression": confusion_matrix(y_test, pred_lr),
    "Decision Tree": confusion_matrix(y_test, pred_dt),
    "Random Forest (RF)": confusion_matrix(y_test, pred_rf),
    "XGBoost": confusion_matrix(y_test, pred_gb),
    "Simple MLP": confusion_matrix(y_test, pred_mlp)
}

# Tablo 2: Ana Performans Karşılaştırması
df_performance = pd.DataFrame(performance_results)
cols_to_display = ['Model', 'Accuracy', 'Macro-F1', 'Macro-Precision', 'Macro-Recall'] + \
                  [col for col in df_performance.columns if 'F1_' in col]
df_performance = df_performance[cols_to_display]

print("\n## 📊 Tablo 2: Ana Performans Karşılaştırması")
print("---")
#
print(df_performance.set_index('Model').to_markdown(floatfmt=".4f"))

# Tablo 3: Karmaşıklık Karşılaştırması
df_complexity = pd.DataFrame(complexity_results)

print("\n## ⏱️ Tablo 3: Karmaşıklık Karşılaştırması")
print("---")
print(df_complexity.set_index('Model').to_markdown(floatfmt=".3f"))

# En İyi Model İçin Karışıklık Matrisi (Macro-F1'e Göre)
best_model_name = df_performance.loc[df_performance['Macro-F1'].idxmax(), 'Model']
cm_best = confusion_matrices[best_model_name]
cm_df = pd.DataFrame(cm_best, index=le_classes, columns=le_classes)

print(f"\n## 🎯 Şekil 1: En İyi Model Karışıklık Matrisi ({best_model_name})")
print("---")
print("Satırlar: Gerçek Sınıflar, Sütunlar: Tahmin Edilen Sınıflar")
#
print(cm_df.to_markdown())