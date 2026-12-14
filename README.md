📌 OverviewPreventable medication errors remain a leading cause of avoidable patient harm outside hospital walls. Patients and caregivers frequently struggle to decipher cursive handwritten prescriptions, distinguish look-alike tablet blister strips, calculate safe pediatric or geriatric daily dosage ceilings, and detect dangerous drug-drug interactions (DDIs).PharmaLens AI is a publicly deployed, mobile-accessible clinical decision-support platform that unites Dual-Mode Prescription & Blister-Strip OCR, 100-Class Explainable Disease Prediction (XGBoost + TreeSHAP), Age-Stratified & Renal-Adjusted Dosage Safety, DDI & Allergy Cross-Reactivity Screening, and an Offline Regimen Pillbox inside a Flutter Material 3 responsive interface hosted 24/7 over HTTPS.⚠️ Medical Disclaimer: PharmaLens AI is strictly an assistive clinical decision-support prototype developed for academic research. It does not replace licensed medical advice, diagnosis, or pharmacist verification.🏗️ System Architectureflowchart LR
    subgraph Client ["📱 Client Layer (HTTPS / Mobile Web & Flutter M3)"]
        A1["WebRTC Live Camera & File Upload"]
        A2["5-Tab Material 3 UI + Back-Button Guard"]
        A3["Offline My Pillbox (localStorage)"]
    end

    subgraph API ["⚡ FastAPI + Uvicorn REST Service (app.py / main.py)"]
        B1["/api/v1/ocr/image & /parse"]
        B2["/api/v1/predict/disease"]
        B3["/api/v1/safety/dosage & /ddi"]
    end

    subgraph AI ["🧠 AI, OCR & Pharmacokinetic Core"]
        C1["EasyOCR + TrOCR Fallback (<0.85)\nStop-Word Filter + Synonym Map + RapidFuzz"]
        C2["XGBoost (100 Diseases)\n+ Exact TreeSHAP Top-6 Drivers"]
        C3["Pediatric Weight & Mosteller BSA\nGeriatric Cockcroft-Gault CrCl + DDI Graph"]
    end

    subgraph Data ["🗄️ Embedded Knowledge Base & Git LFS"]
        D1[("SQLite: pharmalens_kb.db\n4 Indexed Clinical Tables")]
        D2["xgb_disease_model.json\ndisease_metadata.joblib"]
    end

    Client <-->|HTTPS / JSON| API
    B1 --> C1
    B2 --> C2
    B3 --> C3
    C1 & C2 & C3 <--> Data
✨ Core Clinical Modules1. 📷 Dual-Mode Prescription & Tablet-Label OCRStrictly Separated Pipelines:Tablet Strip / Blister Pack Mode: Sends untouched original photos directly to FastAPI EasyOCR for maximum accuracy on metallic strips.Handwritten Doctor Prescription Mode: Dedicated cursive pipeline with optional gentle contrast/upscale enhancement and optional Gemini Vision boost.Lexical Normalization & Safety Gate: Strips packaging noise (batch, mfg, exp, mrp), normalizes units (mg, mcg, g), maps international synonyms (Paracetamol ↔ Acetaminophen, Amoxycillin ↔ Amoxicillin, Salbutamol ↔ Albuterol), resolves RxNorm RxCUI codes, and enforces an 82% manual confirmation gate so illegible tokens are never guessed silently.Detailed Medicine Information Panel: Displays active salt composition, common Indian brands, therapeutic uses, common/serious side effects, pregnancy category, alcohol warnings, and contraindications.2. 🩺 Explainable 100-Class Disease Prediction & Allergy-Filtered RecsMulti-class XGBoost classifier trained across 100 outpatient conditions (87.17% Top-1, 98.13% Top-3 accuracy).Supports both multi-symptom triage and Direct Disease Query.Computes exact local TreeSHAP attributions rendered as horizontal signed bar charts showing the Top-6 driving symptoms.Automatically filters recommended medications against the user's recorded allergies (e.g., excluding Amoxicillin when Penicillin allergy is present).3. 🛡️ Age-Stratified & Renal-Adjusted Dosage SafetyPediatric Cohort (< 18 yrs): Validates both weight-based limits ($D_{\text{safe}} = \min(c_{\text{ped}} \cdot W, D_{\text{adult\_max}})$) and Mosteller Body Surface Area (BSA) scaling.Geriatric Cohort (≥ 65 yrs): Computes Cockcroft-Gault Creatinine Clearance ($\text{CrCl}$) and Giusti-Hayton renal scaling ($Q_{\text{renal}}$), flagging unverified renal clearance when Serum Creatinine is omitted.Verified 42-Drug Monograph Guard: Prevents dangerous default-ceiling bugs by enforcing verified per-drug ceilings and an Amber fail-safe for unknown drugs.4-Tier Clinical Alerts:🟢 T1 (Green): Verified Safe ($R_{\text{OD}} \le 1.0$)🔵 T2 (Blue): Minor / Monitor ($> 85\%$ ceiling or unverified geriatric $S_{\text{cr}}$)🟡 T3 (Amber): Moderate Caution ($1.0 < R_{\text{OD}} \le 1.25$)🔴 T4 (Red): Critical Overdose ($R_{\text{OD}} > 1.25$) or Prolonged Steroid Hazard (> 10 days) with organ-specific toxicology & TreeSHAP rationale.4. ⚠️ DDI Graph, Duplicate Therapy & Allergy Cross-Reactivity ValidatorScreens 16+ high-severity pairwise DDIs (Warfarin + Aspirin, Metformin + Ibuprofen, Atorvastatin + Clarithromycin, Sildenafil + Nitroglycerin, Omeprazole + Clopidogrel, etc.).Detects duplicate therapeutic classes (e.g., dual NSAIDs or dual PPIs), prolonged corticosteroid duration (> 10 days), and beta-lactam / NSAID / sulfa allergy cross-reactivity.5. 📱 Flutter Material 3 Mobile Shell & Offline My PillboxResponsive Material 3 mobile shell with a fixed 5-tab Bottom NavigationBar on mobile viewports, History API / PopScope back-button guard (pressing Back always returns cleanly to OCR Home without closing the app), embedded native Flutter lib/main.dart viewer, and a local My Pillbox adherence tracker with 1-tap regimen DDI screening.🛠️ Technology StackLayerTechnologiesRole in PharmaLens AIFrontend UIHTML5, CSS3 (Material 3), Vanilla JS, WebRTC Camera APIResponsive 5-tab mobile web app, live camera scanning, TreeSHAP charts, offline Pillbox.Native MobileFlutter (Material 3), Google ML Kit, PopScopeCross-platform Android/iOS client (lib/main.dart) connected to FastAPI REST endpoints.Backend APIPython, FastAPI, Uvicorn, PydanticServes static UI and 6 validated REST inference endpoints with in-memory image decoding (io.BytesIO).OCR & NLPEasyOCR, PyTorch (CPU), TrOCR (optional), RapidFuzzDual-mode text extraction, low-confidence fallback (< 0.85), synonym mapping & fuzzy matching.ML & XAIXGBoost, Scikit-learn, TreeSHAP (shap), Pandas100-class disease classifier with production-resilient multi-class TreeSHAP explainer.DatabaseEmbedded SQLite (artifacts/pharmalens_kb.db)Fast, rate-limit-free local clinical KB (medicine_details, generic_drugs, condition_top_drugs, drugs_side_effects).Cloud & DevOpsHugging Face Spaces, GitHub, Git LFSPermanent 24/7 public HTTPS hosting (port 7860) and LFS tracking for > 10 MiB ML artifacts.🔌 FastAPI REST EndpointsEndpointMethodDescription/GETServes the responsive 5-tab PharmaLens AI web application (index.html)./api/v1/symptomsGETReturns the sorted symptom vocabulary loaded from disease_metadata.joblib./api/v1/ocr/imagePOSTDecodes uploaded/camera image in memory (io.BytesIO) and runs EasyOCR (+ optional TrOCR)./api/v1/ocr/parsePOSTFilters stop-words, extracts dosage strength, maps synonyms, and matches SQLite records./api/v1/predict/diseasePOSTRuns 100-class XGBoost prediction, Top-6 TreeSHAP attributions, and Top-5 drug lookup./api/v1/safety/dosagePOSTComputes adult, pediatric weight/BSA, and geriatric Cockcroft-Gault safe dosage ceilings./api/v1/safety/ddiPOSTScreens pairwise DDIs, duplicate classes, allergy cross-reactivity, and safety monographs.📊 Experimental Benchmarks100-Class Disease Classifier ComparisonClassifierTop-1 AccuracyTop-3 AccuracyExplainabilityStatusNaive Bayes74.50%89.10%Log-OddsBaselineDecision Tree78.20%91.40%Path RulesBaselineRandom Forest83.60%95.80%TreeSHAPBaselineXGBoost (PharmaLens AI)87.17%98.13%Exact TreeSHAPDeployedOCR Recognition Lift (EasyOCR → + Synonym & RapidFuzz Normalization)Capture ConditionRaw EasyOCR+ Synonym & RapidFuzzGainPrinted Pharmacy Labels91.5%98.2%+6.7%Tablet Blister Packs84.0%94.8%+10.8%Low-Light Mobile Captures74.5%90.6%+16.1%Semi-Legible Handwritten Scripts66.0%85.4%+19.4%⚡ Quick Start & Deployment1. Clone Repository (with Git LFS)git lfs install
git clone https://github.com/nagavarunsandeep/PharmaLens-AI.git
cd PharmaLens-AI
2. Install Dependenciespython -m venv venv2
# Windows PowerShell:
.\venv2\Scripts\Activate.ps1
pip install -r requirements.txt
3. Run Locally or Deploy via NPM Shortcuts# Run local FastAPI + Uvicorn server (http://127.0.0.1:8000)
npm run live

# Commit and push updates to GitHub
npm run git

# Deploy directly to Hugging Face Spaces (HTTPS)
npm run face
Production Engineering HighlightsPrivacy-by-Design: Prescription images are processed strictly in volatile RAM (io.BytesIO) and are never written to server disk.SHAP Multi-Class base_score Patch: Custom JSON normalizer in main.py resolves XGBoost stringified multi-class base_score arrays for seamless TreeSHAP loading.ZeroGPU DataLoader Patch: Startup wrapper in app.py enforces pin_memory=False so EasyOCR executes cleanly on CPU inside Hugging Face containers.📂 Repository StructurePharmaLens_Training/
├── app.py                     # Hugging Face Spaces entrypoint (port 7860 + ZeroGPU patch)
├── main.py                    # FastAPI REST backend, OCR parser, XGBoost & TreeSHAP engine
├── index.html                 # Flutter Material 3 responsive 5-tab clinical web suite
├── package.json               # NPM workflow shortcuts (live, git, face)
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container build specification for HF Spaces
├── artifacts/                 # Git LFS tracked ML & KB assets
│   ├── pharmalens_kb.db       # Embedded SQLite clinical knowledge base
│   ├── xgb_disease_model.json # Trained 100-class XGBoost classifier
│   └── disease_metadata.joblib# Feature vocabulary & label encoder
└── 01_extract_data.py ... 06_evaluate_metrics.py  # Data, KB, training & evaluation scripts
👥 Team & Academic CreditsDeveloped as a Final-Year B.Tech Project at Mohan Babu University, Tirupati, Andhra Pradesh, IndiaDepartment of Computer Science and Engineering (Artificial Intelligence & Machine Learning) — Batch #04 – B8RoleNameRoll Number / DesignationEmailProject GuideMr. M. ChiranjeeviAssistant Professor, Dept. of CSE (AI & ML)mallarapu.chiranjeevi@gmail.comProgram HeadDr. P. DhanalakshmiProfessor & Head, Dept. of CSE (AI & ML)—Team Member 1Penmatsa Sri Saranya23102A010609srisaranya.p3345@gmail.comTeam Member 2Ragolu Madhu23102A010615ragolu111@gmail.comTeam Member 3Talapanti Naga Varun Sandeep23102A010575nagavarunsandeep@gmail.comTeam Member 4Challa Santhosh23102A010569santhosh637325@gmail.com
