import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb


def _build_tree_explainer(xgb_model):
    try:
        return shap.TreeExplainer(xgb_model)
    except ValueError:
        raw_json = xgb_model.save_raw("json")
        cfg = json.loads(raw_json.decode("utf-8") if isinstance(raw_json, (bytes, bytearray)) else str(raw_json))
        params = cfg.get("learner", {}).get("learner_model_param", {})
        bs = params.get("base_score")
        if isinstance(bs, str) and bs.strip().startswith("["):
            cleaned = bs.strip().strip("[]").replace(",", " ")
            vals = [float(x) for x in cleaned.split() if x]
            if vals:
                params["base_score"] = str(float(np.mean(vals)))
                patched_model = xgb.XGBClassifier()
                patched_model.load_model(bytearray(json.dumps(cfg), "utf-8"))
                return shap.TreeExplainer(patched_model)
        raise


def run_test_inference():
    model = xgb.XGBClassifier()
    model.load_model("artifacts/xgb_disease_model.json")
    meta = joblib.load("artifacts/disease_metadata.joblib")
    le, features = meta["label_encoder"], meta["feature_names"]
    explainer = _build_tree_explainer(model)

    # Simulate user symptoms
    user_symptoms = ["sharp chest pain", "shortness of breath", "palpitations", "sweating"]
    x_vec = pd.DataFrame([[1.0 if f in user_symptoms else 0.0 for f in features]], columns=features)

    probs = model.predict_proba(x_vec)[0]
    top3_idx = np.argsort(probs)[::-1][:3]
    print("Top 3 Predicted Diseases:")
    for idx in top3_idx:
        print(f"  - {le.inverse_transform([idx])[0]}: {probs[idx] * 100:.1f}%")

    # TreeSHAP explanation for Top 1 disease
    top_class = int(top3_idx[0])
    shap_vals = explainer.shap_values(x_vec)
    if isinstance(shap_vals, list):
        class_shap = shap_vals[top_class][0]
    elif shap_vals.ndim == 3:
        class_shap = shap_vals[0, :, top_class]
    else:
        class_shap = shap_vals[0]

    top_feat_idx = np.argsort(np.abs(class_shap))[::-1][:5]
    print("\nTreeSHAP Explanation (Symptom Drivers):")
    for i in top_feat_idx:
        print(f"  - {features[int(i)]}: {class_shap[int(i)]:+.4f}")

    # Query SQLite KB for top drugs
    top_disease = le.inverse_transform([top_class])[0]
    with sqlite3.connect("artifacts/pharmalens_kb.db") as conn:
        drugs = conn.execute(
            "SELECT drugName, round(avg_rating, 2), reviews FROM condition_top_drugs "
            "WHERE lower(condition) LIKE ? ORDER BY score DESC LIMIT 5",
            (f"%{top_disease.lower()}%",),
        ).fetchall()
    print(f"\nKB Top Drugs for '{top_disease}':", drugs)


if __name__ == "__main__":
    run_test_inference()