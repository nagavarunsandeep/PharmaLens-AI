import sqlite3, joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from rapidfuzz import process, fuzz

model = xgb.XGBClassifier()
model.load_model("artifacts/xgb_disease_model.json")
meta = joblib.load("artifacts/disease_metadata.joblib")
le, features = meta["label_encoder"], meta["feature_names"]
explainer = shap.TreeExplainer(model)

sample_symptoms = ["sharp chest pain", "shortness of breath", "palpitations"]
x_vec = pd.DataFrame([[1.0 if f in sample_symptoms else 0.0 for f in features]], columns=features)

probs = model.predict_proba(x_vec)[0]
top3_idx = np.argsort(probs)[::-1][:3]
top_class = top3_idx[0]

print("Top-3 Predicted Conditions:")
for idx in top3_idx:
    print(f"  - {le.inverse_transform([idx])[0]}: {probs[idx]*100:.1f}%")

shap_vals = explainer.shap_values(x_vec)
if isinstance(shap_vals, list):
    class_shap = shap_vals[top_class][0]
elif shap_vals.ndim == 3:
    class_shap = shap_vals[0, :, top_class]
else:
    class_shap = shap_vals[0]

top_feat_idx = np.argsort(np.abs(class_shap))[::-1][:5]
print("\nSHAP Explanation (Top Driving Symptoms):")
for i in top_feat_idx:
    print(f"  - {features[i]}: {class_shap[i]:+.4f}")

conn = sqlite3.connect("artifacts/pharmalens_kb.db")
all_meds = [row[0] for row in conn.execute('SELECT "Medicine Name" FROM medicine_details').fetchall()]
noisy_ocr = "Augmentin 625 Duo Tablt"
best_match, score, _ = process.extractOne(noisy_ocr, all_meds, scorer=fuzz.WRatio)

print(f"\nOCR Input: '{noisy_ocr}' -> Matched: '{best_match}' (Score: {score:.1f}%)")
if score >= 82.0:
    row = conn.execute(
        'SELECT "Medicine Name", "Composition", "Uses", "Side_effects" FROM medicine_details WHERE "Medicine Name" = ?',
        (best_match,)
    ).fetchone()
    print("DB Record:", row)
else:
    print("Confidence < 82%: Prompt user for manual confirmation in Flutter.")
conn.close()
