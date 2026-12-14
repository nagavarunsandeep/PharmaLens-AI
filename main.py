import io
import json
import os
import re
import sqlite3
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from rapidfuzz import process, fuzz
import easyocr

app = FastAPI(title="PharmaLens API", version="2.3")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_tree_explainer(xgb_model):
    try:
        return shap.TreeExplainer(xgb_model)
    except ValueError:
        # Newer XGBoost serializes multi-class base_score as a stringified list/array
        # which older SHAP versions try to pass directly to float().
        try:
            raw_json = xgb_model.save_raw("json")
            if isinstance(raw_json, (bytes, bytearray)):
                cfg = json.loads(raw_json.decode("utf-8"))
            else:
                cfg = json.loads(str(raw_json))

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
        except Exception:
            pass
        return None


# 1. Load Disease Classifier & TreeSHAP
model = xgb.XGBClassifier()
model.load_model("artifacts/xgb_disease_model.json")
meta = joblib.load("artifacts/disease_metadata.joblib")
le, FEATURES = meta["label_encoder"], meta["feature_names"]
explainer = _build_tree_explainer(model)

# 2. Load EasyOCR Detector/Reader
ocr_reader = easyocr.Reader(["en"], gpu=False)

# 3. Load Fine-Tuned TrOCR if available
TROCR_DIR = "artifacts/trocr_prescription"
trocr_processor = None
trocr_model = None
if os.path.isdir(TROCR_DIR):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    trocr_processor = TrOCRProcessor.from_pretrained(TROCR_DIR)
    trocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_DIR)

# 4. Load SQLite Knowledge Base
DB_PATH = "artifacts/pharmalens_kb.db"
with sqlite3.connect(DB_PATH) as conn:
    MED_ROWS = conn.execute(
        'SELECT "Medicine Name", "Composition", "Uses", "Side_effects", "Manufacturer" FROM medicine_details'
    ).fetchall()
    GEN_ROWS = conn.execute(
        'SELECT "Generic Name", "Drug Class", "Indications", "Side Effects", "Contraindications" FROM generic_drugs'
    ).fetchall()
    SE_DRUGS = [r[0] for r in conn.execute('SELECT "drug_name" FROM drugs_side_effects').fetchall()]

ALL_MED_NAMES = [r[0] for r in MED_ROWS if r[0]]
ALL_GEN_NAMES = [r[0] for r in GEN_ROWS if r[0]]

# Map lowercase generic names -> row index for fast exact/synonym lookup
GEN_LOOKUP = {str(r[0]).strip().lower(): i for i, r in enumerate(GEN_ROWS) if r[0]}

# International drug name synonyms
SYNONYMS = {
    "paracetamol": "acetaminophen",
    "acetaminophen": "paracetamol",
    "amoxycillin": "amoxicillin",
    "salbutamol": "albuterol",
    "adrenaline": "epinephrine",
    "lignocaine": "lidocaine",
    "frusemide": "furosemide",
}

DRUG_MAX_MG = {
    "atorvastatin": 80.0, "rosuvastatin": 40.0, "paracetamol": 4000.0,
    "acetaminophen": 4000.0, "amoxicillin": 3000.0, "amoxycillin": 3000.0,
    "metformin": 2550.0, "ibuprofen": 3200.0, "azithromycin": 500.0,
    "cetirizine": 10.0, "pantoprazole": 80.0, "omeprazole": 40.0,
    "amlodipine": 10.0, "losartan": 100.0, "aspirin": 4000.0,
}

MAJOR_DDIS = [
    ({"warfarin", "aspirin"}, "T4 (Red - Major)", "Severe GI and intracranial bleeding risk."),
    ({"metformin", "ibuprofen"}, "T4 (Red - Major)", "Increased risk of lactic acidosis and acute kidney injury."),
    ({"amoxicillin", "penicillin"}, "T4 (Red - Cross-Reactivity)", "Beta-lactam allergy cross-reactivity / duplicate class."),
    ({"atorvastatin", "clarithromycin"}, "T4 (Red - Major)", "Increased risk of rhabdomyolysis (muscle toxicity)."),
    ({"sildenafil", "nitroglycerin"}, "T4 (Red - Contraindicated)", "Life-threatening drop in blood pressure."),
]

STOP_WORDS = {
    "tablets", "tablet", "capsules", "capsule", "coated", "film", "oral",
    "strip", "pack", "flamingo", "batch", "date", "mfg", "exp", "mrp",
    "store", "cool", "place", "keep", "reach", "children", "india", "pharma",
}


class OCRRequest(BaseModel):
    raw_text: str


class SymptomRequest(BaseModel):
    symptoms: list[str]


class DosageRequest(BaseModel):
    age: int
    weight_kg: float
    sex: str = "male"
    serum_creatinine: float | None = None
    prescribed_daily_mg: float
    adult_max_mg: float = 4000.0
    pediatric_mg_per_kg: float = 40.0
    renal_fraction_fe: float = 0.0


class DDIRequest(BaseModel):
    drugs: list[str]
    allergies: list[str] = []


@app.get("/")
def serve_ui():
    return FileResponse("index.html")


@app.get("/api/v1/symptoms")
def get_symptoms():
    return {"symptoms": sorted(FEATURES)}


def find_composition_match(token_lower: str, detected_mg: float | None):
    """Find a medicine_details row whose Composition contains the drug token."""
    best_row = None
    for row in MED_ROWS:
        comp = (row[1] or "").lower()
        if token_lower in comp:
            if detected_mg and f"{int(detected_mg)}mg" in comp.replace(" ", ""):
                return row
            if best_row is None:
                best_row = row
    return best_row


@app.post("/api/v1/ocr/image")
async def ocr_image(file: UploadFile = File(...)):
    img_bytes = await file.read()
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    np_img = np.array(pil_img)

    results = ocr_reader.readtext(np_img)
    lines = []

    for bbox, easy_text, conf in results:
        text_out = easy_text.strip()
        if trocr_model is not None and conf < 0.85:
            xs = [int(p[0]) for p in bbox]
            ys = [int(p[1]) for p in bbox]
            crop = pil_img.crop((max(0, min(xs)), max(0, min(ys)), max(xs), max(ys)))
            if crop.width > 10 and crop.height > 10:
                pv = trocr_processor(crop, return_tensors="pt").pixel_values
                gen_ids = trocr_model.generate(pv, max_new_tokens=32)
                trocr_text = trocr_processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
                if len(trocr_text) >= 3:
                    text_out = trocr_text
        if text_out:
            lines.append(text_out)

    combined_text = " ".join(lines)
    parsed = parse_ocr(OCRRequest(raw_text=combined_text))
    parsed["ocr_lines"] = lines
    parsed["engine"] = "EasyOCR + Fine-Tuned TrOCR" if trocr_model else "EasyOCR (Server)"
    return parsed


@app.post("/api/v1/ocr/parse")
def parse_ocr(req: OCRRequest):
    raw = req.raw_text.strip()
    words = re.findall(r"[A-Za-z]{4,}", raw)
    clean_words = [w for w in words if w.lower() not in STOP_WORDS]

    if not clean_words:
        return {
            "input": raw,
            "matched_medicine": "Unreadable Text — Please Retake Photo or Type Name",
            "confidence": 0.0,
            "needs_manual_confirmation": True,
            "detected_strength_mg": None,
            "adult_max_mg": 4000.0,
            "details": None,
        }

    # Detect strength (e.g., "500 mg", "20mg", "650mg")
    strength_match = re.search(r"(\d+(?:\.\d+)?)\s*(mg|mcg|g)\b", raw, re.IGNORECASE)
    detected_mg = None
    if strength_match:
        val, unit = float(strength_match.group(1)), strength_match.group(2).lower()
        detected_mg = val * 1000.0 if unit == "g" else (val / 1000.0 if unit == "mcg" else val)

    best_score = 0.0
    matched_name = ""
    details = None
    salt_key = ""

    # 1. Scan EVERY token individually against generic_drugs (including synonyms) & medicine_details Composition
    for w in clean_words:
        wl = w.lower()
        search_terms = [wl]
        if wl in SYNONYMS:
            search_terms.append(SYNONYMS[wl])

        for term in search_terms:
            # Exact match in generic_drugs
            if term in GEN_LOOKUP:
                row = GEN_ROWS[GEN_LOOKUP[term]]
                display_base = w.title() if wl != term else row[0]
                matched_name = f"{display_base} ({int(detected_mg)}mg)" if detected_mg else display_base
                best_score = 100.0
                details = {
                    "name": matched_name,
                    "composition": f"{display_base} / {row[0]} ({row[1]})",
                    "uses": row[2],
                    "side_effects": row[3],
                    "manufacturer": f"Generic Reference | Contraindications: {row[4]}",
                }
                salt_key = f"{wl} {row[0].lower()}"
                break

            # Direct match in medicine_details Composition (e.g. Paracetamol)
            comp_row = find_composition_match(term, detected_mg)
            if comp_row and len(term) >= 5:
                matched_name = f"{w.title()} ({int(detected_mg)}mg)" if detected_mg else comp_row[0]
                best_score = 96.0
                details = {
                    "name": matched_name,
                    "composition": comp_row[1],
                    "uses": comp_row[2],
                    "side_effects": comp_row[3],
                    "manufacturer": comp_row[4],
                }
                salt_key = f"{wl} {(comp_row[1] or '').lower()}"
                if detected_mg is None and comp_row[1]:
                    m2 = re.search(r"(\d+(?:\.\d+)?)\s*mg", comp_row[1], re.IGNORECASE)
                    if m2:
                        detected_mg = float(m2.group(1))
                break

            # Fuzzy match individual token against generic_drugs
            g_match, g_score, g_idx = process.extractOne(term, ALL_GEN_NAMES, scorer=fuzz.ratio)
            if g_score > best_score and g_score >= 82.0:
                row = GEN_ROWS[g_idx]
                best_score = g_score
                matched_name = f"{row[0]} ({int(detected_mg)}mg)" if detected_mg else row[0]
                details = {
                    "name": matched_name,
                    "composition": f"{row[0]} ({row[1]})",
                    "uses": row[2],
                    "side_effects": row[3],
                    "manufacturer": f"Generic Reference | Contraindications: {row[4]}",
                }
                salt_key = row[0].lower()

        if best_score >= 96.0:
            break

    # 2. If no strong generic/composition match yet, check brand names (Medicine Name) per token & full query
    if best_score < 85.0:
        clean_query = " ".join(clean_words)
        candidates = [clean_query] + [w for w in clean_words if len(w) >= 5]
        for cand in candidates:
            m_match, m_score, m_idx = process.extractOne(cand, ALL_MED_NAMES, scorer=fuzz.token_sort_ratio)
            if m_score > best_score:
                row = MED_ROWS[m_idx]
                best_score = m_score
                matched_name = row[0]
                details = {
                    "name": row[0], "composition": row[1], "uses": row[2],
                    "side_effects": row[3], "manufacturer": row[4],
                }
                salt_key = (row[1] or row[0]).lower()
                if detected_mg is None and row[1]:
                    m2 = re.search(r"(\d+(?:\.\d+)?)\s*mg", row[1], re.IGNORECASE)
                    if m2:
                        detected_mg = float(m2.group(1))

    adult_max = 4000.0
    for k, v in DRUG_MAX_MG.items():
        if k in salt_key or k in matched_name.lower():
            adult_max = v
            break

    return {
        "input": raw,
        "matched_medicine": matched_name if best_score >= 65.0 else "Low Confidence — Please Confirm Name",
        "confidence": round(best_score, 1),
        "needs_manual_confirmation": best_score < 82.0,
        "detected_strength_mg": detected_mg,
        "adult_max_mg": adult_max,
        "details": details if best_score >= 65.0 else None,
    }


@app.post("/api/v1/predict/disease")
def predict_disease(req: SymptomRequest):
    symptom_set = {s.strip().lower() for s in req.symptoms}
    x_vec = pd.DataFrame([[1.0 if f.lower() in symptom_set else 0.0 for f in FEATURES]], columns=FEATURES)
    probs = model.predict_proba(x_vec)[0]
    top3_idx = np.argsort(probs)[::-1][:3]
    top_class = int(top3_idx[0])

    predictions = [
        {"disease": str(le.inverse_transform([int(i)])[0]), "probability": round(float(probs[i]) * 100, 1)}
        for i in top3_idx
    ]

    explanation = []
    if explainer is not None:
        try:
            shap_vals = explainer.shap_values(x_vec)
            if isinstance(shap_vals, list):
                class_shap = shap_vals[top_class][0]
            elif shap_vals.ndim == 3:
                class_shap = shap_vals[0, :, top_class]
            else:
                class_shap = shap_vals[0]

            top_feat_idx = np.argsort(np.abs(class_shap))[::-1][:6]
            explanation = [
                {"symptom": FEATURES[int(i)], "shap_value": round(float(class_shap[int(i)]), 4)}
                for i in top_feat_idx
            ]
        except Exception:
            explanation = []

    top_disease = predictions[0]["disease"]
    with sqlite3.connect(DB_PATH) as conn:
        drugs = conn.execute(
            'SELECT drugName, round(avg_rating, 2), reviews FROM condition_top_drugs '
            'WHERE lower(condition) LIKE ? ORDER BY score DESC LIMIT 5',
            (f"%{top_disease.lower()}%",)
        ).fetchall()

    return {
        "top_predictions": predictions,
        "shap_explanation": explanation,
        "recommended_drugs": [{"drug": d[0], "avg_rating": d[1], "reviews": d[2]} for d in drugs]
    }


@app.post("/api/v1/safety/dosage")
def verify_dosage(req: DosageRequest):
    safe_max = req.adult_max_mg
    crcl = None

    if req.age < 18:
        safe_max = min(req.pediatric_mg_per_kg * req.weight_kg, req.adult_max_mg)
    elif req.age >= 65 and req.serum_creatinine:
        kappa = 0.85 if req.sex.lower() == "female" else 1.0
        crcl = ((140 - req.age) * req.weight_kg * kappa) / (72.0 * req.serum_creatinine)
        if req.renal_fraction_fe > 0.3:
            q_renal = max(0.25, min(1.0, 1.0 - req.renal_fraction_fe * (1.0 - crcl / 100.0)))
            safe_max = req.adult_max_mg * q_renal

    ratio = req.prescribed_daily_mg / safe_max if safe_max > 0 else 0.0
    if ratio > 1.25:
        tier = "T4 (Red - Critical Overdose)"
        side_effects = "High risk of acute organ toxicity (hepatotoxicity, nephrotoxicity, or severe GI distress). Consult a physician immediately."
    elif ratio > 1.0:
        tier = "T3 (Amber - Moderate Caution)"
        side_effects = "Exceeds recommended daily ceiling. Monitor for adverse reactions and verify with your pharmacist."
    else:
        tier = "T1 (Green - Verified Safe)"
        side_effects = "Within calculated age-stratified daily safety bounds."

    return {
        "safe_daily_max_mg": round(safe_max, 1),
        "prescribed_daily_mg": req.prescribed_daily_mg,
        "overdose_ratio": round(ratio, 2),
        "crcl_ml_min": round(crcl, 1) if crcl else None,
        "alert_tier": tier,
        "toxicity_guidance": side_effects
    }


@app.post("/api/v1/safety/ddi")
def check_ddi(req: DDIRequest):
    drugs_lower = {d.strip().lower() for d in req.drugs if d.strip()}
    allergies_lower = {a.strip().lower() for a in req.allergies if a.strip()}
    alerts = []

    for pair, tier, msg in MAJOR_DDIS:
        if all(any(p in d for d in drugs_lower) for p in pair):
            alerts.append({"tier": tier, "type": "Drug-Drug Interaction", "detail": f"{' + '.join(pair).title()}: {msg}"})

    for d in drugs_lower:
        for a in allergies_lower:
            if a in d or (a == "penicillin" and "amox" in d):
                alerts.append({"tier": "T4 (Red - Allergy)", "type": "Cross-Reactivity", "detail": f"'{d.title()}' conflicts with recorded allergy '{a.title()}'."})

    profiles = []
    with sqlite3.connect(DB_PATH) as conn:
        for d in req.drugs:
            if not d.strip():
                continue
            m, sc, _ = process.extractOne(d, SE_DRUGS, scorer=fuzz.token_sort_ratio)
            if sc >= 75.0:
                row = conn.execute(
                    'SELECT drug_name, rx_otc, pregnancy_category, alcohol, side_effects '
                    'FROM drugs_side_effects WHERE drug_name = ?',
                    (m,)
                ).fetchone()
                if row:
                    profiles.append({
                        "drug": row[0], "rx_otc": row[1], "pregnancy": row[2],
                        "alcohol_warning": row[3], "side_effects": (row[4] or "")[:240]
                    })

    if not alerts:
        alerts.append({"tier": "T1 (Green - Verified)", "type": "No Major Conflict", "detail": "No major DDI or allergy cross-reactivity detected among entered drugs."})

    return {"alerts": alerts, "drug_safety_profiles": profiles}

@app.get("/logo.png", include_in_schema=False)
async def get_logo():
    return FileResponse("logo.png", media_type="image/png")

@app.get("/favicon.ico", include_in_schema=False)
async def get_favicon():
    return FileResponse("favicon.ico", media_type="image/x-icon")
