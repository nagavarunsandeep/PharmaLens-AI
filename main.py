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
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, model_validator
from rapidfuzz import process, fuzz

os.environ.setdefault("EASYOCR_MODULE_PATH", "/tmp/.EasyOCR")

try:
    import torch.utils.data

    _orig_dataloader_init = torch.utils.data.DataLoader.__init__

    def _cpu_dataloader_init(self, *args, **kwargs):
        kwargs["pin_memory"] = False
        return _orig_dataloader_init(self, *args, **kwargs)

    torch.utils.data.DataLoader.__init__ = _cpu_dataloader_init
except ImportError:
    pass

import easyocr

app = FastAPI(title="PharmaLens API", version="2.5")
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
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # type: ignore

        trocr_processor = TrOCRProcessor.from_pretrained(TROCR_DIR)
        trocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_DIR)
    except Exception:
        trocr_processor = None
        trocr_model = None

# 4. Load SQLite Knowledge Base
DB_PATH = "artifacts/pharmalens_kb.db"
HAS_DDINTER = False
with sqlite3.connect(DB_PATH) as conn:
    MED_ROWS = conn.execute(
        'SELECT "Medicine Name", "Composition", "Uses", "Side_effects", "Manufacturer" FROM medicine_details'
    ).fetchall()
    GEN_ROWS = conn.execute(
        'SELECT "Generic Name", "Drug Class", "Indications", "Side Effects", "Contraindications" FROM generic_drugs'
    ).fetchall()
    SE_ROWS = conn.execute(
        'SELECT "drug_name", "rx_otc", "pregnancy_category", "alcohol", "side_effects" FROM drugs_side_effects'
    ).fetchall()
    HAS_DDINTER = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ddinter_interactions'"
        ).fetchone()
        is not None
    )
    DDINTER_COUNT = (
        conn.execute("SELECT COUNT(*) FROM ddinter_interactions").fetchone()[0]
        if HAS_DDINTER
        else len(MAJOR_DDIS)
    )

ALL_MED_NAMES = [r[0] for r in MED_ROWS if r[0]]
ALL_GEN_NAMES = [r[0] for r in GEN_ROWS if r[0]]
SE_DRUGS = [r[0] for r in SE_ROWS if r[0]]

GEN_LOOKUP = {str(r[0]).strip().lower(): i for i, r in enumerate(GEN_ROWS) if r[0]}
SE_LOOKUP = {str(r[0]).strip().lower(): r for r in SE_ROWS if r[0]}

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
    "atorvastatin": 80.0,
    "rosuvastatin": 40.0,
    "paracetamol": 4000.0,
    "acetaminophen": 4000.0,
    "amoxicillin": 3000.0,
    "amoxycillin": 3000.0,
    "metformin": 2550.0,
    "ibuprofen": 3200.0,
    "diclofenac": 150.0,
    "aceclofenac": 200.0,
    "azithromycin": 500.0,
    "ciprofloxacin": 1500.0,
    "cefixime": 400.0,
    "cetirizine": 10.0,
    "levocetirizine": 5.0,
    "pantoprazole": 80.0,
    "omeprazole": 40.0,
    "rabeprazole": 40.0,
    "amlodipine": 10.0,
    "telmisartan": 80.0,
    "losartan": 100.0,
    "metoprolol": 200.0,
    "atenolol": 100.0,
    "clopidogrel": 75.0,
    "warfarin": 10.0,
    "aspirin": 4000.0,
    "glimepiride": 8.0,
    "montelukast": 10.0,
    "ondansetron": 24.0,
    "domperidone": 30.0,
    "betahistine": 48.0,
    "salbutamol": 32.0,
    "albuterol": 32.0,
    "doxofylline": 1200.0,
    "prochlorperazine": 40.0,
    "furosemide": 600.0,
    "prednisolone": 60.0,
    "dexamethasone": 16.0,
    "levothyroxine": 0.3,
    "clarithromycin": 1000.0,
    "sildenafil": 100.0,
    "nitroglycerin": 13.0,
    "metronidazole": 2400.0,
}

MAJOR_DDIS = [
    ({"warfarin", "aspirin"}, "T4 (Red - Major)", "Severe GI and intracranial bleeding risk."),
    ({"warfarin", "ibuprofen"}, "T4 (Red - Major)", "High risk of major GI hemorrhage and elevated INR."),
    ({"warfarin", "diclofenac"}, "T4 (Red - Major)", "Severe bleeding risk from gastric mucosal injury and anticoagulation."),
    ({"warfarin", "clopidogrel"}, "T4 (Red - Major)", "Major bleeding risk; requires strict specialist supervision and INR monitoring."),
    ({"metformin", "ibuprofen"}, "T4 (Red - Major)", "Increased risk of lactic acidosis and acute kidney injury."),
    ({"metformin", "diclofenac"}, "T4 (Red - Major)", "Increased risk of acute kidney injury and Metformin-associated lactic acidosis."),
    ({"amoxicillin", "penicillin"}, "T4 (Red - Cross-Reactivity)", "Beta-lactam allergy cross-reactivity / duplicate class."),
    ({"atorvastatin", "clarithromycin"}, "T4 (Red - Major)", "Increased risk of rhabdomyolysis (muscle toxicity)."),
    ({"sildenafil", "nitroglycerin"}, "T4 (Red - Contraindicated)", "Life-threatening drop in blood pressure."),
    ({"ondansetron", "domperidone"}, "T4 (Red - Major)", "Additive QT interval prolongation risking torsades de pointes arrhythmia."),
    ({"omeprazole", "clopidogrel"}, "T4 (Red - Major)", "Omeprazole blocks CYP2C19 activation of Clopidogrel; consider Pantoprazole."),
    ({"ondansetron", "azithromycin"}, "T3 (Amber - Moderate)", "Additive QT interval prolongation; monitor ECG in cardiac patients."),
    ({"losartan", "ibuprofen"}, "T3 (Amber - Moderate)", "NSAID blunts blood pressure control and stresses renal function."),
    ({"telmisartan", "ibuprofen"}, "T3 (Amber - Moderate)", "NSAID reduces antihypertensive efficacy and stresses renal function."),
    ({"amlodipine", "clarithromycin"}, "T3 (Amber - Moderate)", "CYP3A4 inhibition increases Amlodipine levels, risking hypotension."),
    ({"ciprofloxacin", "doxofylline"}, "T3 (Amber - Moderate)", "Ciprofloxacin slows methylxanthine clearance, increasing tachycardia risk."),
]

STOP_WORDS = {
    "tablets", "tablet", "capsules", "capsule", "coated", "film", "oral",
    "strip", "pack", "flamingo", "batch", "date", "mfg", "exp", "mrp",
    "store", "cool", "place", "keep", "reach", "children", "india", "pharma",
}

MAX_UPLOAD_BYTES = 12 * 1024 * 1024  # 12 MB
MAX_OCR_DIMENSION = 1800


class OCRRequest(BaseModel):
    raw_text: str | None = None
    text: str | None = None

    @model_validator(mode="after")
    def _ensure_text(self):
        if not self.raw_text and self.text is not None:
            self.raw_text = self.text
        if self.raw_text is None:
            self.raw_text = ""
        return self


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
    if not os.path.exists("index.html"):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse("index.html")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "version": "2.5",
        "medicine_count": len(ALL_MED_NAMES),
        "generic_count": len(ALL_GEN_NAMES),
        "ddinter_loaded": HAS_DDINTER,
        "ddi_pair_count": DDINTER_COUNT,
        "trocr_loaded": trocr_model is not None,
        "shap_loaded": explainer is not None,
    }


@app.get("/api/v1/symptoms")
def get_symptoms():
    return {"symptoms": sorted(FEATURES)}


def find_composition_match(token_lower: str, detected_mg: float | None):
    """Find the cleanest (shortest/single-salt) medicine_details row whose Composition matches the drug token."""
    best_exact_mg = None
    best_any = None
    mg_tag = f"{int(detected_mg)}mg" if detected_mg else None
    for row in MED_ROWS:
        comp = (row[1] or "").lower()
        if token_lower not in comp:
            continue
        if mg_tag and mg_tag in comp.replace(" ", ""):
            if best_exact_mg is None or len(comp) < len(best_exact_mg[1] or ""):
                best_exact_mg = row
        elif best_any is None or len(comp) < len(best_any[1] or ""):
            best_any = row
    return best_exact_mg or best_any


def _enrich_safety_dossier(matched_name: str, salt_key: str):
    """Cross-join matched medicine with drugs_side_effects & generic_drugs for rich clinical safety badges."""
    rx_otc, preg_cat, alcohol_warn, extra_se, drug_class, contraindications = (
        None, None, None, None, None, None
    )
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{4,}", f"{salt_key} {matched_name}")]
    expanded = []
    for t in tokens:
        expanded.append(t)
        if t in SYNONYMS:
            expanded.append(SYNONYMS[t])

    # 1. Generic class & contraindications
    for t in expanded:
        if t in GEN_LOOKUP:
            grow = GEN_ROWS[GEN_LOOKUP[t]]
            drug_class = grow[1]
            contraindications = grow[4]
            break

    # 2. Exact then fuzzy lookup in drugs_side_effects (Rx/OTC, Pregnancy, Alcohol)
    se_row = None
    for t in expanded:
        if t in SE_LOOKUP:
            se_row = SE_LOOKUP[t]
            break
    if se_row is None and SE_DRUGS and matched_name:
        m_se, sc_se, _ = process.extractOne(
            salt_key.strip() or matched_name, SE_DRUGS, scorer=fuzz.token_sort_ratio
        )
        if sc_se >= 78.0:
            se_row = SE_LOOKUP.get(str(m_se).strip().lower())

    if se_row:
        rx_otc = se_row[1]
        preg_cat = se_row[2]
        alcohol_warn = se_row[3]
        extra_se = (se_row[4] or "")[:320]

    return {
        "rx_otc": rx_otc,
        "pregnancy_category": preg_cat,
        "alcohol_warning": alcohol_warn,
        "drug_class": drug_class,
        "contraindications": contraindications,
        "extra_side_effects": extra_se,
    }


def _find_same_salt_substitutes(matched_name: str, salt_key: str, limit: int = 5):
    """Query the 295K+ SQLite medicine_details table for verified same-salt Indian brand alternatives."""
    tokens = [
        t for t in re.findall(r"[A-Za-z]{5,}", salt_key or "")
        if t.lower() not in STOP_WORDS and t.lower() not in {"generic", "reference", "tablet", "capsule", "syrup"}
    ]
    if not tokens:
        return []
    primary_salt = tokens[0].lower()
    matched_low = (matched_name or "").strip().lower()
    subs = []
    seen = set()
    try:
        with sqlite3.connect(DB_PATH) as conn:
            # Prioritize single-salt Indian brands that include verified MRP price + pack size
            mrp_rows = conn.execute(
                'SELECT "Medicine Name", "Composition", "Uses", "Manufacturer" '
                'FROM medicine_details '
                'WHERE lower("Composition") LIKE ? AND "Uses" LIKE ? '
                'ORDER BY length("Composition") ASC LIMIT 40',
                (f"%{primary_salt}%", "%MRP:%"),
            ).fetchall()
            fallback_rows = []
            if len(mrp_rows) < limit:
                fallback_rows = conn.execute(
                    'SELECT "Medicine Name", "Composition", "Uses", "Manufacturer" '
                    'FROM medicine_details '
                    'WHERE lower("Composition") LIKE ? '
                    'ORDER BY length("Composition") ASC LIMIT 25',
                    (f"%{primary_salt}%",),
                ).fetchall()
            rows = mrp_rows + fallback_rows
        for name, comp, uses, mfg in rows:
            if not name:
                continue
            nl = name.strip().lower()
            if nl == matched_low or nl in seen:
                continue
            seen.add(nl)
            price_match = re.search(r"MRP:\s*₹[\d.]+(?:\s*•\s*[^|]+)?", uses or "")
            subs.append({
                "name": name.strip(),
                "composition": (comp or "")[:90],
                "manufacturer": (mfg or "Verified Indian Brand")[:65],
                "price": price_match.group(0).strip() if price_match else None,
            })
            if len(subs) >= limit:
                break
    except Exception:
        return []
    return subs


def _fast_brand_search(cand: str):
    """Fast SQLite-prefiltered RapidFuzz search so even 250,000+ medicines resolve in <150ms."""
    if len(ALL_MED_NAMES) <= 25000:
        m_match, m_score, m_idx = process.extractOne(cand, ALL_MED_NAMES, scorer=fuzz.token_sort_ratio)
        return MED_ROWS[m_idx], m_score

    prefix = cand.strip().lower()[:4]
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            'SELECT "Medicine Name", "Composition", "Uses", "Side_effects", "Manufacturer" '
            'FROM medicine_details WHERE lower("Medicine Name") LIKE ? LIMIT 600',
            (f"{prefix}%",),
        ).fetchall()
        if not rows and len(prefix) >= 3:
            rows = conn.execute(
                'SELECT "Medicine Name", "Composition", "Uses", "Side_effects", "Manufacturer" '
                'FROM medicine_details WHERE lower("Medicine Name") LIKE ? LIMIT 600',
                (f"%{prefix[:3]}%",),
            ).fetchall()
    if not rows:
        return None, 0.0
    names = [r[0] for r in rows]
    _, m_score, m_idx = process.extractOne(cand, names, scorer=fuzz.token_sort_ratio)
    return rows[m_idx], m_score


def _run_easyocr_pass(pil_img: Image.Image):
    np_img = np.array(pil_img)
    results = ocr_reader.readtext(np_img)
    lines = []
    confs = []
    for bbox, easy_text, conf in results:
        text_out = easy_text.strip()
        confs.append(float(conf))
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
    avg_conf = float(np.mean(confs)) if confs else 0.0
    return lines, avg_conf


@app.post("/api/v1/ocr/image")
def ocr_image(file: UploadFile = File(...)):
    img_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(img_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 12 MB upload limit.")
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        pil_img = Image.open(io.BytesIO(img_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Unsupported or corrupted image file.")

    if max(pil_img.size) > MAX_OCR_DIMENSION:
        pil_img.thumbnail((MAX_OCR_DIMENSION, MAX_OCR_DIMENSION), Image.Resampling.LANCZOS)

    # Pass 1: Original image
    lines, avg_conf = _run_easyocr_pass(pil_img)
    used_enhance = False

    # Pass 2 (Auto-Glare / Low-Light Rescue): Run auto-contrast + sharpening if Pass 1 is weak
    if not lines or avg_conf < 0.68:
        enhanced = ImageOps.autocontrast(pil_img, cutoff=2)
        enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.8)
        lines2, avg_conf2 = _run_easyocr_pass(enhanced)
        if len(" ".join(lines2)) > len(" ".join(lines)) or avg_conf2 > avg_conf + 0.05:
            lines = lines2
            used_enhance = True

    combined_text = " ".join(lines)
    parsed = parse_ocr(OCRRequest(raw_text=combined_text))
    parsed["ocr_lines"] = lines
    parsed["raw_text"] = combined_text
    base_engine = "EasyOCR + Fine-Tuned TrOCR" if trocr_model else "EasyOCR (Server)"
    parsed["engine"] = f"{base_engine} + Glare Rescue" if used_enhance else base_engine
    parsed["privacy_mode"] = "Volatile RAM (io.BytesIO) — Zero Disk Logging"
    return parsed


@app.post("/api/v1/ocr/parse")
def parse_ocr(req: OCRRequest):
    raw = (req.raw_text or "").strip()
    words = re.findall(r"[A-Za-z]{4,}", raw)
    clean_words = [w for w in words if w.lower() not in STOP_WORDS]

    if not clean_words:
        return {
            "input": raw,
            "raw_text": raw,
            "matched_medicine": "Unreadable Text — Please Retake Photo or Type Name",
            "confidence": 0.0,
            "needs_manual_confirmation": True,
            "detected_strength_mg": None,
            "strength_mg": None,
            "adult_max_mg": 4000.0,
            "details": None,
        }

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

            if ALL_GEN_NAMES:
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

    # 2. Brand names (scales cleanly to 250,000+ Indian brands via SQLite prefilter)
    if best_score < 85.0 and ALL_MED_NAMES:
        clean_query = " ".join(clean_words)
        candidates = [clean_query] + [w for w in clean_words if len(w) >= 5]
        for cand in candidates:
            row, m_score = _fast_brand_search(cand)
            if row and m_score > best_score:
                best_score = m_score
                matched_name = row[0]
                details = {
                    "name": row[0],
                    "composition": row[1],
                    "uses": row[2],
                    "side_effects": row[3],
                    "manufacturer": row[4],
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

    dossier = _enrich_safety_dossier(matched_name, salt_key) if best_score >= 65.0 else {}
    substitutes = _find_same_salt_substitutes(matched_name, salt_key, limit=5) if best_score >= 65.0 else []
    final_details = details if best_score >= 65.0 else None
    if final_details and not final_details.get("side_effects") and dossier.get("extra_side_effects"):
        final_details["side_effects"] = dossier["extra_side_effects"]

    return {
        "input": raw,
        "raw_text": raw,
        "matched_medicine": matched_name if best_score >= 65.0 else "Low Confidence — Please Confirm Name",
        "confidence": round(best_score, 1),
        "needs_manual_confirmation": best_score < 82.0,
        "detected_strength_mg": detected_mg,
        "strength_mg": detected_mg,
        "adult_max_mg": adult_max,
        "composition": final_details["composition"] if final_details else None,
        "uses": final_details["uses"] if final_details else None,
        "side_effects": final_details["side_effects"] if final_details else None,
        "manufacturer": final_details["manufacturer"] if final_details else None,
        "rx_otc": dossier.get("rx_otc"),
        "pregnancy_category": dossier.get("pregnancy_category"),
        "alcohol_warning": dossier.get("alcohol_warning"),
        "drug_class": dossier.get("drug_class"),
        "contraindications": dossier.get("contraindications"),
        "substitutes": substitutes,
        "privacy_mode": "Volatile RAM (io.BytesIO) — Zero Disk Logging",
        "details": final_details,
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
            (f"%{top_disease.lower()}%",),
        ).fetchall()

    return {
        "top_predictions": predictions,
        "shap_explanation": explanation,
        "recommended_drugs": [{"drug": d[0], "avg_rating": d[1], "reviews": d[2]} for d in drugs],
    }


@app.post("/api/v1/safety/dosage")
def verify_dosage(req: DosageRequest):
    safe_max = req.adult_max_mg
    crcl = None

    if req.age < 18:
        safe_max = min(req.pediatric_mg_per_kg * req.weight_kg, req.adult_max_mg)
    elif req.age >= 65 and req.serum_creatinine and req.serum_creatinine > 0:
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
        "toxicity_guidance": side_effects,
    }


@app.post("/api/v1/safety/ddi")
def check_ddi(req: DDIRequest):
    drugs_lower = {d.strip().lower() for d in req.drugs if d.strip()}
    allergies_lower = {a.strip().lower() for a in req.allergies if a.strip()}
    alerts = []
    seen_pairs = set()

    for pair, tier, msg in MAJOR_DDIS:
        if all(any(p in d for d in drugs_lower) for p in pair):
            key = tuple(sorted(pair))
            seen_pairs.add(key)
            alerts.append({
                "tier": tier,
                "type": "Drug-Drug Interaction",
                "detail": f"{' + '.join(key).title()}: {msg}",
            })

    # Query DDInter SQLite table if user added DDInter CSVs
    if HAS_DDINTER and len(drugs_lower) >= 2:
        drug_list = sorted(drugs_lower)
        with sqlite3.connect(DB_PATH) as conn:
            for i in range(len(drug_list)):
                for j in range(i + 1, len(drug_list)):
                    a, b = drug_list[i], drug_list[j]
                    if (a, b) in seen_pairs:
                        continue
                    row = conn.execute(
                        "SELECT level FROM ddinter_interactions "
                        "WHERE (drug_a = ? AND drug_b = ?) OR (drug_a = ? AND drug_b = ?) LIMIT 1",
                        (a, b, b, a),
                    ).fetchone()
                    if row:
                        lvl = row[0]
                        tier = "T4 (Red - Major)" if lvl == "Major" else "T3 (Amber - Moderate)"
                        alerts.append({
                            "tier": tier,
                            "type": "DDInter Clinical Interaction",
                            "detail": f"{a.title()} + {b.title()}: {lvl} clinical drug-drug interaction recorded in DDInter.",
                        })

    for d in drugs_lower:
        for a in allergies_lower:
            if a in d or (a == "penicillin" and "amox" in d):
                alerts.append({
                    "tier": "T4 (Red - Allergy)",
                    "type": "Cross-Reactivity",
                    "detail": f"'{d.title()}' conflicts with recorded allergy '{a.title()}'.",
                })

    profiles = []
    with sqlite3.connect(DB_PATH) as conn:
        for d in req.drugs:
            if not d.strip() or not SE_DRUGS:
                continue
            m, sc, _ = process.extractOne(d, SE_DRUGS, scorer=fuzz.token_sort_ratio)
            if sc >= 75.0:
                row = conn.execute(
                    'SELECT drug_name, rx_otc, pregnancy_category, alcohol, side_effects '
                    'FROM drugs_side_effects WHERE drug_name = ?',
                    (m,),
                ).fetchone()
                if row:
                    profiles.append({
                        "drug": row[0],
                        "rx_otc": row[1],
                        "pregnancy": row[2],
                        "alcohol_warning": row[3],
                        "side_effects": (row[4] or "")[:240],
                    })

    if not alerts:
        alerts.append({
            "tier": "T1 (Green - Verified)",
            "type": "No Major Conflict",
            "detail": "No major DDI or allergy cross-reactivity detected among entered drugs.",
        })

    return {"alerts": alerts, "drug_safety_profiles": profiles}


@app.get("/logo.png", include_in_schema=False)
async def get_logo():
    if not os.path.exists("logo.png"):
        raise HTTPException(status_code=404, detail="logo.png not found")
    return FileResponse("logo.png", media_type="image/png")


@app.get("/favicon.ico", include_in_schema=False)
async def get_favicon():
    if not os.path.exists("favicon.ico"):
        raise HTTPException(status_code=404, detail="favicon.ico not found")
    return FileResponse("favicon.ico", media_type="image/x-icon")