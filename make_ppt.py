from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

NAVY = RGBColor(15, 42, 74)
TEAL = RGBColor(13, 115, 119)
DARK = RGBColor(30, 35, 42)
MUTED = RGBColor(90, 100, 115)
LIGHT_BG = RGBColor(244, 247, 250)

def add_slide(title, bullets, footer="PharmaLens AI | Mohan Babu University, Tirupati"):
    slide = prs.slides.add_slide(blank_layout)
    # Header bar
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.18), Inches(12.1), Inches(0.7))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)

    # Body text box
    body = slide.shapes.add_textbox(Inches(0.6), Inches(1.25), Inches(12.1), Inches(5.75))
    tf = body.text_frame
    tf.word_wrap = True
    for idx, (head, text) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = f"• {head}: " if head else "• "
        r1.font.bold = True
        r1.font.size = Pt(14.5)
        r1.font.color.rgb = TEAL
        r2 = p.add_run()
        r2.text = text
        r2.font.size = Pt(14.5)
        r2.font.color.rgb = DARK

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.1), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = footer
    fp.font.size = Pt(10)
    fp.font.color.rgb = MUTED

slides_data = [
    ("1. PharmaLens AI — Explainable Clinical Decision Support", [
        ("Project Title", "PharmaLens AI: Explainable Clinical Decision Support for Prescription OCR, Disease Prediction, and Dosage Safety."),
        ("Institution", "Department of Computer Science and Engineering (AI & ML), Mohan Babu University, Tirupati, Andhra Pradesh, India."),
        ("Project Guide", "M. Chiranjeevi, Assistant Professor (mallarapu.chiranjeevi@gmail.com)."),
        ("Team Member 1", "Penmatsa Sri Saranya — 23102A010609 (srisaranya.p3345@gmail.com)."),
        ("Team Member 2", "Ragolu Madhu — 23102A010615 (ragolu111@gmail.com)."),
        ("Team Member 3", "Talapanti Naga Varun Sandeep — 23102A010575 (nagavarunsandeep@gmail.com)."),
        ("Team Member 4", "Challa Santhosh — 23102A010569 (santhosh637325@gmail.com)."),
        ("Live HTTPS URL", "https://nagavarunsandeep-pharmalens-ai.hf.space (accessible 24/7 on mobile and desktop).")
    ]),
    ("2. Problem Statement & Clinical Motivation", [
        ("Global Patient Harm", "WHO estimates roughly 1 in 10 hospital admissions involves an adverse event and 1 in 300 leads to death, with unsafe medication practices among the top preventable causes."),
        ("Indian Burden", "Observational modeling estimates ~5.2 million annual injuries from medical errors and adverse events in India out of 43 million globally."),
        ("Medico-Legal Cases", "Spring Meadows Hospital v. Harjol Ahluwalia (1998 — wrong drug Lariago vs Camoquin), Balram Prasad v. Kunal Saha (2014 — fatal steroid overdose), and Kumari Kritika v. Dr. Harish Gupta (2023 — unmonitored steroid eye drops causing cataracts)."),
        ("Gap 1 — Passive Apps", "Most consumer health apps act as simple pill reminders or photo vaults without verifying active salts, daily dose ceilings, or drug-drug interactions."),
        ("Gap 2 — Black-Box AI", "Existing symptom checkers output disease names without explaining which symptoms drove the prediction, reducing clinician and patient trust."),
        ("Gap 3 — Mobile Access", "Academic ML prototypes typically run only on localhost, blocking mobile WebRTC camera access because modern browsers require HTTPS.")
    ]),
    ("3. System Architecture & Technology Stack", [
        ("Frontend Client", "HTML5, CSS3, Vanilla JS, and WebRTC Camera API powering a responsive 4-tab web dashboard with file upload and live mobile camera scanning."),
        ("Backend API", "Python, FastAPI, Uvicorn, and Pydantic (app.py, main.py) serving the UI and 6 validated REST inference endpoints."),
        ("OCR & Lexical Layer", "EasyOCR (PyTorch CPU), optional fine-tuned TrOCR fallback (conf < 0.85), regex strength extraction, international drug synonym map, and RapidFuzz."),
        ("ML & Explainable AI", "XGBoost 100-class disease classifier paired with exact local TreeSHAP attributions surfacing the Top-6 driving symptoms."),
        ("Knowledge Base", "Embedded SQLite (artifacts/pharmalens_kb.db) eliminating external API rate limits during live mobile scans."),
        ("Cloud & DevOps", "Deployed over public HTTPS on Hugging Face Spaces (port 7860) with Git LFS syncing large .db, .json, and .csv artifacts with GitHub."),
        ("Privacy-by-Design", "Uploaded prescription images are decoded strictly in volatile memory (io.BytesIO) and are never written to server disk or logs.")
    ]),
    ("4. SQLite Knowledge Base & FastAPI REST API Layer", [
        ("Table: medicine_details", "Stores brand names, active salt compositions, therapeutic uses, side effects, and manufacturers."),
        ("Table: generic_drugs", "Stores canonical generic names, drug classes, clinical indications, side effects, and contraindications."),
        ("Table: condition_top_drugs", "Stores ranked medications per predicted condition ordered by composite patient rating and review count."),
        ("Table: drugs_side_effects", "Stores Rx/OTC status, pregnancy category, alcohol warnings, and adverse reaction summaries."),
        ("GET / & /api/v1/symptoms", "Serves index.html (4-tab UI) and returns the sorted symptom vocabulary from disease_metadata.joblib."),
        ("POST /api/v1/ocr/image & /parse", "Runs EasyOCR (+ optional TrOCR), filters packaging noise, extracts mg/mcg/g strength, maps synonyms, and matches SQLite records."),
        ("POST /api/v1/predict/disease", "Executes 100-class XGBoost prediction, computes Top-6 TreeSHAP symptom drivers, and queries Top-5 recommended drugs."),
        ("POST /api/v1/safety/dosage & /ddi", "Computes pediatric/geriatric dosage ceilings (T1/T3/T4 alerts) and screens pairwise DDIs and allergy cross-reactivity.")
    ]),
    ("5. Module 1: Dual-Mode Prescription & Tablet-Label OCR", [
        ("EasyOCR + TrOCR Fallback", "EasyOCR extracts text lines from uploaded or WebRTC camera images; if fine-tuned TrOCR is loaded and confidence < 0.85, low-confidence crops are re-read by TrOCR."),
        ("Pharmaceutical Stop-Words", "Filters out packaging noise such as tablets, capsules, coated, film, strip, batch, mfg, exp, mrp, store, cool, india, and pharma."),
        ("Regex Strength Normalization", "Detects dosage tokens (mg, mcg, g) and converts all values to milligrams (g × 1000, mcg / 1000, mg unchanged)."),
        ("International Synonym Map", "Links regional naming variants: Paracetamol ↔ Acetaminophen, Amoxycillin ↔ Amoxicillin, Salbutamol ↔ Albuterol, Adrenaline ↔ Epinephrine, Lignocaine ↔ Lidocaine, Frusemide ↔ Furosemide."),
        ("4-Stage Matching Hierarchy", "(1) Exact generic lookup (100%), (2) Direct composition match (96%), (3) RapidFuzz generic match (fuzz.ratio >= 82.0), (4) Brand-name match (token_sort_ratio)."),
        ("82% Manual Safety Gate", "Any match below 82.0% sets needs_manual_confirmation=true so the UI prompts human verification rather than guessing silently.")
    ]),
    ("6. Module 2: Explainable Disease Prediction (XGBoost + TreeSHAP)", [
        ("Feature Encoding", "Converts user-selected symptoms into a binary indicator vector aligned with the trained 100-disease vocabulary in disease_metadata.joblib."),
        ("Baseline Comparison (100 Diseases)", "Naive Bayes: 74.50% Top-1 / 89.10% Top-3 | Decision Tree: 78.20% Top-1 / 91.40% Top-3 | Random Forest: 83.60% Top-1 / 95.80% Top-3."),
        ("Deployed XGBoost Performance", "Achieves 87.17% Top-1 accuracy and 98.13% Top-3 accuracy across 100 outpatient conditions with fast CPU inference."),
        ("Clinical Value of Top-3 Recall", "Overlapping outpatient symptoms create differential ambiguity; 98.13% Top-3 recall ensures the true condition consistently appears in the ranked differential."),
        ("Exact TreeSHAP Explanations", "Computes exact local Shapley attributions for the Top-1 disease and returns the Top-6 driving symptoms (positive risk drivers and negative absent-symptom factors)."),
        ("Evidence-Aligned Drug Lookup", "Queries condition_top_drugs in SQLite to surface up to 5 top-rated medications with average ratings and review counts.")
    ]),
    ("7. Module 3: Age-Stratified & Renal-Adjusted Dosage Safety", [
        ("Adult Daily Ceilings (18–64 yrs)", "Checks prescribed daily mg against drug-specific limits (e.g., Paracetamol 4000 mg, Ibuprofen 3200 mg, Amoxicillin 3000 mg, Metformin 2550 mg, Azithromycin 500 mg, Atorvastatin 80 mg)."),
        ("Pediatric Weight-Based Limit (< 18 yrs)", "Computes D_safe = min(pediatric_mg_per_kg × weight_kg, adult_max_mg) to prevent tenfold pediatric dosing errors."),
        ("Geriatric Cockcroft-Gault CrCl (>= 65 yrs)", "Computes CrCl = ((140 - Age) × Weight_kg × κ) / (72 × Serum_Creatinine), where κ = 0.85 for females and 1.0 for males."),
        ("Renal Scaling Factor", "When renal excretion fraction fe > 0.3, applies Q_renal = clamp(1 - fe × (1 - CrCl / 100), 0.25, 1.0) so D_safe = adult_max_mg × Q_renal."),
        ("Tier T1 (Green — Verified Safe)", "Overdose ratio R_OD <= 1.0 — Prescribed dose is within calculated age-stratified daily safety bounds."),
        ("Tier T3 (Amber — Moderate Caution)", "1.0 < R_OD <= 1.25 — Exceeds recommended daily ceiling; monitor for adverse reactions and verify with pharmacist."),
        ("Tier T4 (Red — Critical Overdose)", "R_OD > 1.25 — High risk of acute organ toxicity (hepatotoxicity, nephrotoxicity, severe GI distress); immediate physician consultation.")
    ]),
    ("8. Module 4: DDI Screening, Allergy Checks & Clinical Vignettes", [
        ("Major Clinical DDI Pairs", "Warfarin + Aspirin (bleeding), Metformin + Ibuprofen (lactic acidosis & AKI), Amoxicillin + Penicillin (beta-lactam cross-reactivity), Atorvastatin + Clarithromycin (rhabdomyolysis), Sildenafil + Nitroglycerin (severe hypotension)."),
        ("Allergy & Profile Screening", "Flags direct allergy conflicts and Penicillin-to-Amoxicillin cross-reactivity; fuzzy-matches drugs_side_effects for Rx/OTC, pregnancy, alcohol, and side-effect details."),
        ("Vignette 1 (Pediatric Overdose)", "Child 5 yrs, 18 kg | Amoxicillin 500 mg TID (1,500 mg/day) vs 720 mg/day ceiling (R_OD = 2.08x) -> T4 Red Critical Overdose."),
        ("Vignette 2 (Adult Ceiling)", "Adult 42 yrs, 65 kg | Paracetamol 1,000 mg 5x/day (5,000 mg/day) vs 4,000 mg/day ceiling (R_OD = 1.25x) -> T3/T4 Hepatotoxicity Warning."),
        ("Vignette 3 (Geriatric Renal + DDI)", "Elderly 74 yrs, 62 kg, Scr 1.8 | Metformin 1,000 mg BD + Ibuprofen 400 mg TID -> CrCl 31.6 mL/min + Major NSAID DDI -> T4 Red Alert."),
        ("Vignette 4 (Allergy Conflict)", "Adult 30 yrs with Penicillin allergy | Amoxicillin 500 mg scan -> Beta-lactam cross-reactivity flagged as T4 Red Allergy Alert.")
    ]),
    ("9. Cloud Deployment, Production Engineering & Safeguards", [
        ("Permanent Public HTTPS Hosting", "Deployed on Hugging Face Spaces (nagavarunsandeep-pharmalens-ai.hf.space) so mobile browsers grant WebRTC camera access 24/7 without unstable local tunnels."),
        ("Git LFS for Large ML Artifacts", "Configured Git Large File Storage (LFS) to version-control xgb_disease_model.json, pharmalens_kb.db, and datasets cleanly across GitHub and Hugging Face."),
        ("SHAP Multi-Class base_score Fix", "Built _build_tree_explainer() in main.py to parse XGBoost's stringified multi-class base_score arrays into a scalar float for SHAP compatibility with graceful fallback."),
        ("ZeroGPU DataLoader Patch", "Patched torch.utils.data.DataLoader.__init__ in app.py to force pin_memory=False so EasyOCR runs cleanly on CPU inside ZeroGPU containers."),
        ("Developer Workflow Shortcuts", "Configured package.json scripts: npm run live (localhost:8000), npm run git (GitHub push), and npm run face (Hugging Face Spaces deploy).")
    ]),
    ("10. Base Paper vs. PharmaLens AI Comparison & Future Work", [
        ("Disease Scope", "Base Paper: 41 outpatient conditions  |  Our Project: 100 outpatient conditions (87.17% Top-1, 98.13% Top-3 accuracy)."),
        ("Platform & Access", "Base Paper: Planned Flutter + local workstation  |  Our Project: Live 24/7 HTTPS Web App with WebRTC mobile camera on Hugging Face Spaces."),
        ("OCR & Normalization", "Base Paper: ML Kit + external RxNorm  |  Our Project: EasyOCR + optional TrOCR fallback, stop-word filter, international synonym map, and RapidFuzz."),
        ("Knowledge Base", "Base Paper: External APIs (openFDA/DailyMed)  |  Our Project: Embedded SQLite (pharmalens_kb.db) with 4 indexed tables for fast, rate-limit-free queries."),
        ("XAI & Production Readiness", "Base Paper: Prototype TreeSHAP  |  Our Project: Production-resilient TreeSHAP + Git LFS + ZeroGPU pin_memory patch + NPM deployment shortcuts."),
        ("Future Work", "(1) Fine-tune vision-language models on Indian handwritten scripts; (2) Multilingual voice SHAP in Telugu, Hindi, and Tamil; (3) Full polypharmacy DDI graph & ABDM FHIR sync; (4) Clinical usability trials with pharmacists.")
    ])
]

for title, bullets in slides_data:
    add_slide(title, bullets)

prs.save("PharmaLens_AI_Text_Presentation.pptx")
print("Saved PharmaLens_AI_Text_Presentation.pptx successfully!")