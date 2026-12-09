import glob
import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, top_k_accuracy_score
from sklearn.model_selection import train_test_split

# Import your live backend logic to benchmark OCR & Safety modules too
from main import parse_ocr, verify_dosage, check_ddi, OCRRequest, DosageRequest, DDIRequest


def find_dataset_csv():
    """Locate the symptom-disease CSV inside the data/ folder."""
    candidates = glob.glob("data/**/*.csv", recursive=True) + glob.glob("*.csv")
    for path in candidates:
        try:
            cols = pd.read_csv(path, nrows=1).columns.tolist()
            if len(cols) > 20:  # Symptom-disease matrix has many symptom columns
                return path
        except Exception:
            continue
    return None


def evaluate_disease_model():
    model = xgb.XGBClassifier()
    model.load_model("artifacts/xgb_disease_model.json")
    meta = joblib.load("artifacts/disease_metadata.joblib")
    le = meta["label_encoder"]
    features = meta["feature_names"]

    csv_path = find_dataset_csv()
    if not csv_path:
        print("  [!] Could not auto-locate symptom dataset CSV in data/.")
        print("      Update `csv_path` manually in 06_evaluate_metrics.py.")
        return

    df = pd.read_csv(csv_path)
    # Identify target column (usually 'diseases' or 'prognosis' or first/last non-feature column)
    target_col = next((c for c in df.columns if c not in features), df.columns[0])

    # Keep only classes known to the trained label encoder
    valid_classes = set(le.classes_)
    df = df[df[target_col].isin(valid_classes)].copy()

    X = pd.DataFrame(0.0, index=df.index, columns=features)
    for col in features:
        if col in df.columns:
            X[col] = df[col].astype(float)

    y = le.transform(df[target_col])

    # 80/20 stratified hold-out split (same standard split used in training)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    probs = model.predict_proba(X_test)
    y_pred = np.argmax(probs, axis=1)

    top1 = accuracy_score(y_test, y_pred) * 100
    top3 = top_k_accuracy_score(y_test, probs, k=3, labels=np.arange(len(le.classes_))) * 100
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)

    print("=" * 68)
    print("  1. DISEASE PREDICTION MODEL (XGBoost + TreeSHAP)")
    print("=" * 68)
    print(f"  Dataset Evaluated       : {csv_path}")
    print(f"  Total Disease Classes   : {len(le.classes_)}")
    print(f"  Total Symptom Features  : {len(features)}")
    print(f"  Test Samples Evaluated  : {len(y_test):,}")
    print("-" * 68)
    print(f"  Top-1 Accuracy          : {top1:.2f}%")
    print(f"  Top-3 Accuracy (Diff.)  : {top3:.2f}%")
    print(f"  Weighted Precision      : {prec * 100:.2f}%")
    print(f"  Weighted Recall         : {rec * 100:.2f}%")
    print(f"  Weighted F1-Score       : {f1 * 100:.2f}%")


def evaluate_ocr_matcher():
    test_cases = [
        ("Atorvastatin 20mg film-coated tablets", "atorvastatin"),
        ("exnst Vglek Paracetamol 500mg Tablets IP", "paracetamol"),
        ("Amoxicillin 500 mg Capsules", "amoxicillin"),
        ("Metformin 500mg ER Tablet", "metformin"),
        ("Ibuprofen 400mg oral tablets", "ibuprofen"),
        ("Azithromycin 500mg strip", "azithromycin"),
        ("Cetirizine 10mg film coated", "cetirizine"),
        ("Pantoprazole 40mg gastro-resistant", "pantoprazole"),
        ("Amlodipine 5mg tablets", "amlodipine"),
        ("Losartan 50mg tablets", "losartan"),
    ]

    passed = 0
    for noisy_text, expected in test_cases:
        res = parse_ocr(OCRRequest(raw_text=noisy_text))
        matched = (res.get("matched_medicine") or "").lower()
        comp = ((res.get("details") or {}).get("composition") or "").lower()
        if expected in matched or expected in comp:
            passed += 1

    acc = (passed / len(test_cases)) * 100
    print("\n" + "=" * 68)
    print("  2. OCR TEXT EXTRACTION & FUZZY KB MATCHING (EasyOCR + RapidFuzz)")
    print("=" * 68)
    print(f"  Noisy Label Benchmarks  : {passed}/{len(test_cases)} matched correctly")
    print(f"  KB Resolution Accuracy  : {acc:.2f}%")


def evaluate_safety_engines():
    # Dosage safety tests
    dosage_tests = [
        # (Age, Weight, Daily mg, Max mg, Expected Tier prefix)
        (30, 65, 1500, 4000, "T1"),   # Safe adult
        (30, 65, 4500, 4000, "T3"),   # Moderate caution
        (30, 65, 6000, 4000, "T4"),   # Critical overdose
        (8, 25, 1500, 4000, "T4"),    # Pediatric overdose (max 40mg/kg = 1000mg)
        (72, 60, 3500, 4000, "T1"),   # Geriatric safe
    ]
    d_pass = 0
    for age, wt, daily, max_mg, expected_tier in dosage_tests:
        r = verify_dosage(DosageRequest(age=age, weight_kg=wt, prescribed_daily_mg=daily, adult_max_mg=max_mg))
        if r["alert_tier"].startswith(expected_tier):
            d_pass += 1

    # DDI & Allergy tests
    ddi_tests = [
        (["Warfarin", "Aspirin"], [], "T4"),
        (["Metformin", "Ibuprofen"], [], "T4"),
        (["Amoxicillin"], ["Penicillin"], "T4"),
        (["Paracetamol", "Cetirizine"], [], "T1"),
    ]
    ddi_pass = 0
    for drugs, allergies, expected_tier in ddi_tests:
        r = check_ddi(DDIRequest(drugs=drugs, allergies=allergies))
        if any(a["tier"].startswith(expected_tier) for a in r["alerts"]):
            ddi_pass += 1

    total_pass = d_pass + ddi_pass
    total_cases = len(dosage_tests) + len(ddi_tests)
    print("\n" + "=" * 68)
    print("  3. CLINICAL SAFETY ENGINES (Age-Stratified Dosage & DDI)")
    print("=" * 68)
    print(f"  Dosage Rule Validation  : {d_pass}/{len(dosage_tests)} passed ({(d_pass/len(dosage_tests))*100:.1f}%)")
    print(f"  DDI & Allergy Checks    : {ddi_pass}/{len(ddi_tests)} passed ({(ddi_pass/len(ddi_tests))*100:.1f}%)")
    print(f"  Overall Rule Accuracy   : {(total_pass/total_cases)*100:.2f}%")
    print("=" * 68)


if __name__ == "__main__":
    print("\n  PHARMALENS AI — LIVE MODEL & CLINICAL PIPELINE EVALUATION REPORT")
    evaluate_disease_model()
    evaluate_ocr_matcher()
    evaluate_safety_engines()
    print()