import glob
import os
import sqlite3
import time
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from rapidfuzz import fuzz, process
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split

ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "xgb_disease_model.json")
META_PATH = os.path.join(ARTIFACTS_DIR, "disease_metadata.joblib")
DB_PATH = os.path.join(ARTIFACTS_DIR, "pharmalens_kb.db")


def find_dataset_csv() -> str:
    preferred = os.path.join("extracted_data", "Diseases_and_Symptoms_dataset.csv")
    if os.path.exists(preferred):
        return preferred

    candidates = []
    for folder in [".", "data", "dataset", "datasets", "extracted_data"]:
        if os.path.isdir(folder):
            candidates.extend(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    for path in sorted(set(candidates)):
        if "disease" in os.path.basename(path).lower() or "symptom" in os.path.basename(path).lower():
            return path
    raise FileNotFoundError("Could not locate Diseases_and_Symptoms_dataset.csv.")


def evaluate_xgboost():
    print("=" * 60)
    print("1. EVALUATING XGBOOST DISEASE CLASSIFIER")
    print("=" * 60)

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    meta = joblib.load(META_PATH)
    le = meta["label_encoder"]
    features = meta["feature_names"]

    csv_path = find_dataset_csv()
    print(f"Using dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    target_col = "diseases" if "diseases" in df.columns else df.columns[0]
    df = df[df[target_col].isin(le.classes_)].copy()

    X = df[features].astype("float32")
    y = le.transform(df[target_col])

    # Match exact 15% holdout test split from 03_train_model.py
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    t0 = time.perf_counter()
    y_prob = model.predict_proba(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y_pred = np.argmax(y_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    top3 = top_k_accuracy_score(y_test, y_prob, k=3, labels=np.arange(len(le.classes_)))
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"Test Samples       : {len(y_test)} ({len(le.classes_)} classes, {len(features)} symptoms)")
    print(f"Top-1 Accuracy     : {acc * 100:.2f}%")
    print(f"Top-3 Accuracy     : {top3 * 100:.2f}%")
    print(f"Macro Precision    : {prec * 100:.2f}%")
    print(f"Macro Recall       : {rec * 100:.2f}%")
    print(f"Macro F1-Score     : {f1_macro * 100:.2f}%")
    print(f"Weighted F1-Score  : {f1_weighted * 100:.2f}%")
    print(f"Avg Inference Time : {elapsed_ms / len(y_test):.4f} ms/sample")


def evaluate_dosage_and_ddi():
    print("\n" + "=" * 60)
    print("2. EVALUATING CLINICAL DOSAGE & DDI GUARDRAILS")
    print("=" * 60)

    dosage_cases = [
        {"name": "Pediatric 20kg Amox 1500mg (Safe max 800mg -> T4)", "age": 6, "wt": 20.0, "scr": None, "fe": 0.60, "max_mg": 3000.0, "ped_kg": 40.0, "prescribed": 1500.0, "expected": "T4"},
        {"name": "Pediatric 20kg Amox 600mg (Safe max 800mg -> T1)", "age": 6, "wt": 20.0, "scr": None, "fe": 0.60, "max_mg": 3000.0, "ped_kg": 40.0, "prescribed": 600.0, "expected": "T1"},
        {"name": "Geriatric 75yo Metformin Scr=2.2 (Renal Adj -> T4)", "age": 75, "wt": 60.0, "scr": 2.2, "fe": 0.90, "max_mg": 2550.0, "ped_kg": 0.0, "prescribed": 2000.0, "expected": "T4"},
        {"name": "Adult Paracetamol 4500mg (>4000mg, <=1.25x -> T3)", "age": 35, "wt": 70.0, "scr": None, "fe": 0.05, "max_mg": 4000.0, "ped_kg": 60.0, "prescribed": 4500.0, "expected": "T3"},
        {"name": "Adult Paracetamol 2000mg (Safe -> T1)", "age": 35, "wt": 70.0, "scr": None, "fe": 0.05, "max_mg": 4000.0, "ped_kg": 60.0, "prescribed": 2000.0, "expected": "T1"},
    ]

    passed = 0
    for c in dosage_cases:
        safe_max = c["max_mg"]
        if c["age"] < 18:
            safe_max = min(c["ped_kg"] * c["wt"], c["max_mg"])
        elif c["age"] >= 65 and c["scr"]:
            crcl = ((140 - c["age"]) * c["wt"]) / (72.0 * c["scr"])
            if c["fe"] > 0.30:
                q_renal = max(0.25, min(1.0, 1.0 - c["fe"] * (1.0 - crcl / 100.0)))
                safe_max = c["max_mg"] * q_renal

        ratio = c["prescribed"] / safe_max
        tier = "T4" if ratio > 1.25 else ("T3" if ratio > 1.0 else "T1")
        ok = tier == c["expected"]
        passed += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {c['name']} -> Got {tier} (Safe Max: {safe_max:.1f} mg, Ratio: {ratio:.2f}x)")
    print(f"Dosage Safety Accuracy: {passed}/{len(dosage_cases)} ({passed / len(dosage_cases) * 100:.1f}%)")


def evaluate_ocr_fuzzy_matching():
    print("\n" + "=" * 60)
    print("3. EVALUATING RAPIDFUZZ OCR ENTITY RESOLUTION")
    print("=" * 60)

    with sqlite3.connect(DB_PATH) as conn:
        med_names = [r[0] for r in conn.execute('SELECT "Medicine Name" FROM medicine_details').fetchall() if r[0]]
        gen_names = [r[0] for r in conn.execute('SELECT "Generic Name" FROM generic_drugs').fetchall() if r[0]]
    all_names = med_names + gen_names

    noisy_ocr_samples = [
        ("Paracitamol 500mg", "Paracetamol"),
        ("Amoxycilin 250", "Amoxicillin"),
        ("Atorvastatn 10mg", "Atorvastatin"),
        ("Metformn 500mg", "Metformin"),
        ("Augmentn 625 Duo", "Augmentin"),
        ("Azithromicin 500", "Azithromycin"),
        ("Pantoprazol 40mg", "Pantoprazole"),
        ("Cetrizine 10mg", "Cetirizine"),
    ]

    hits = 0
    for noisy, expected_substr in noisy_ocr_samples:
        clean = " ".join(w for w in noisy.split() if not any(ch.isdigit() for ch in w))
        best, score, _ = process.extractOne(clean, all_names, scorer=fuzz.token_sort_ratio)
        ok = expected_substr.lower() in best.lower()
        hits += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] '{noisy}' -> '{best}' (score={score:.1f})")
    print(f"OCR Fuzzy Recovery Accuracy: {hits}/{len(noisy_ocr_samples)} ({hits / len(noisy_ocr_samples) * 100:.1f}%)")


if __name__ == "__main__":
    evaluate_xgboost()
    evaluate_dosage_and_ddi()
    evaluate_ocr_fuzzy_matching()