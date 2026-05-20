import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

# 1. DOWNLOAD DATASET (KAGGLE)

DATASET = "canozensoy/industrial-iot-dataset-synthetic"
FILE_NAME = "factory_sensor_simulator_2040.csv"

if not os.path.exists(FILE_NAME):
    print("Downloading dataset from Kaggle...")
    os.system(f"kaggle datasets download -d {DATASET} -p . --unzip")

# 2. LOAD DATASET
df = pd.read_csv(FILE_NAME)

print("Dataset shape:", df.shape)
print(df.head())

# 3. SELECT FEATURES
drop_cols = []

for col in df.columns:
    if df[col].dtype == "object":
        drop_cols.append(col)

df_model = df.drop(columns=drop_cols)

TARGET = "Failure_Within_7_Days"
if TARGET not in df_model.columns:
    raise ValueError(f"{TARGET} not found in dataset")

y = df_model[TARGET]
X = df_model.drop(columns=[TARGET])

X = X.fillna(X.mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 6. ISOLATION FOREST MODEL
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,  # expected anomaly ratio
    random_state=42
)

model.fit(X_train)

# Predictions:
# -1 = anomaly, 1 = normal
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Convert to binary:
y_pred_test = np.where(y_pred_test == -1, 1, 0)

# 7. EVALUATION
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_test))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_test))

# 8. DETECT ANOMALIES IN FULL DATA
df["anomaly_score"] = model.decision_function(X_scaled)
df["is_anomaly"] = model.predict(X_scaled)
df["is_anomaly"] = df["is_anomaly"].map({1: 0, -1: 1})

# Show anomalies
print("\nTop detected anomalies:")
print(df[df["is_anomaly"] == 1].head(10))

# Save results
df.to_csv("iot_anomaly_results.csv", index=False)
print("\nSaved: iot_anomaly_results.csv")
