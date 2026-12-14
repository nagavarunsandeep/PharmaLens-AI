import os
import joblib
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

os.makedirs("artifacts", exist_ok=True)


def train_disease_model():
    df = pd.read_csv("extracted_data/Diseases_and_Symptoms_dataset.csv")
    df.columns = [c.strip() for c in df.columns]

    # Filter diseases with >= 100 samples for high-confidence clinical classes
    counts = df["diseases"].value_counts()
    valid_diseases = counts[counts >= 100].index
    df = df[df["diseases"].isin(valid_diseases)].copy()

    X = df.drop(columns=["diseases"]).astype("float32")
    le = LabelEncoder()
    y = le.fit_transform(df["diseases"])

    print(f"Training on {len(df)} samples, {X.shape[1]} symptoms, {len(le.classes_)} diseases...")

    # Clean 70% train / 15% validation (early stopping) / 15% holdout test split (prevents test leakage)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.1765, random_state=42, stratify=y_train_full
    )

    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=len(le.classes_),
        tree_method="hist",
        eval_metric="mlogloss",
        early_stopping_rounds=15,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=25)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Disease Holdout Test Accuracy: {acc * 100:.2f}%")

    model.save_model("artifacts/xgb_disease_model.json")
    joblib.dump({"label_encoder": le, "feature_names": list(X.columns)}, "artifacts/disease_metadata.joblib")
    print("Model & metadata saved to artifacts/!")


if __name__ == "__main__":
    train_disease_model()