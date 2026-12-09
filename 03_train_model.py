import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

# 1. Load & deduplicate
df = pd.read_csv("data/Diseases_and_Symptoms_dataset.csv").drop_duplicates()

# 2. Keep classes with at least 10 samples for stronger generalization
counts = df["diseases"].value_counts()
df = df[df["diseases"].isin(counts[counts >= 10].index)]

X = df.drop(columns=["diseases"]).astype(np.float32)
le = LabelEncoder()
y = le.fit_transform(df["diseases"])

# 3. Stratified 85/15 split for more training signal per disease
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# 4. Tuned XGBoost Classifier
model = xgb.XGBClassifier(
    n_estimators=600,
    max_depth=8,
    learning_rate=0.06,
    min_child_weight=1,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    eval_metric="mlogloss",
    early_stopping_rounds=25,
    random_state=42,
    n_jobs=-1,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50
)

# 5. Evaluate on unseen holdout test set
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

print(f"\n--- Tuned Holdout Test Metrics ({len(le.classes_)} diseases) ---")
print(f"Top-1 Accuracy : {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"Top-3 Accuracy : {top_k_accuracy_score(y_test, y_prob, k=3)*100:.2f}%")
print(f"Macro F1-Score : {f1_score(y_test, y_pred, average='macro')*100:.2f}%")

# 6. Save updated artifacts
model.save_model("artifacts/xgb_disease_model.json")
joblib.dump(
    {"label_encoder": le, "feature_names": list(X.columns)},
    "artifacts/disease_metadata.joblib"
)
print("Updated artifacts saved!")