import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

#path to file
path= '/Users/kursadk/PycharmProjects/AI_Project/dataset'
#lists the files in directory (optional)
print("📁 Files in dataset directory:")
for file in os.listdir(path):
    print(f"   📄 {file}")
#reads the first csv file in the directory
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
if csv_files:
    main_file = csv_files[0]
    df = pd.read_csv(f'{path}/{main_file}')
    print(f"\n Loaded: {main_file}")
else:
    raise FileNotFoundError("❌ No CSV files found in directory!")
#drops  the useless columns
#timestamp is 100 percent correlated with the class, that's why we drop it.
useless_cols = ['Flow_ID', 'Src_IP', 'Src_Port', 'Dst_IP', 'Dst_Port', 'Timestamp']
df = df.drop(columns=[col for col in useless_cols if col in df.columns])

df = df.rename(columns={'Label': 'attack_category'})

le = LabelEncoder()
df['attack_category_encoded'] = le.fit_transform(df['attack_category'])

df.replace([np.inf, -np.inf], np.nan, inplace=True)

numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
for col in numeric_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)

if 'Protocol' in df.columns:
    df = pd.get_dummies(df, columns=['Protocol'], drop_first=True)

X = df.drop(columns=['attack_category', 'attack_category_encoded', 'Cat', 'Sub_Cat'], errors='ignore')
y = df['attack_category_encoded']

print("Final X shape:", X.shape)


fractions = np.linspace(0.1, 1.0, 10)

models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    #"Decision Tree": DecisionTreeClassifier(random_state=42),
    #"Random Forest": RandomForestClassifier(n_estimators=150, random_state=42)
    #"Gradient Boosting": GradientBoostingClassifier(),
    #"MLP": MLPClassifier(hidden_layer_sizes=(64,), max_iter=300)
}

results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []}
           for name in models.keys()}

for frac in fractions:
    n = int(len(X) * frac)
    X_part = X.iloc[:n]
    y_part = y.iloc[:n]

    X_trainAndval, X_test, y_trainAndval, y_test = train_test_split(
        X_part, y_part, test_size=0.15, random_state=42, stratify=y_part
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainAndval, y_trainAndval,
        test_size=(0.15/0.85),
        random_state=42,
        stratify=y_trainAndval
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"\n➡️ Veri oranı: %{int(frac*100)}  (kayıt: {n})")

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="weighted", zero_division=0)
        rec = recall_score(y_test, preds, average="weighted")
        f1 = f1_score(y_test, preds, average="weighted")

        results[name]["accuracy"].append(acc)
        results[name]["precision"].append(prec)
        results[name]["recall"].append(rec)
        results[name]["f1"].append(f1)

        print(f"   ✅ {name:18} acc={acc:.3f} f1={f1:.3f}")

#graphs
def plot_metric(metric):
    plt.figure(figsize=(8,5))
    for name in models.keys():
        plt.plot(fractions, results[name][metric], marker="o", label=name)
    plt.xlabel("Kullanılan veri oranı")
    plt.ylabel(metric.capitalize())
    plt.title(f"Performans (artan veri) — {metric}")
    plt.grid(True)
    plt.legend()
    plt.show()

for m in ["accuracy", "precision", "recall", "f1"]:
    plot_metric(m)
