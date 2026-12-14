---
title: PharmaLens AI
emoji: 💊
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
app_port: 7860
---

# PharmaLens AI — Explainable Clinical Decision-Support 

[![Live Demo](https://img.shields.io/badge/Live%20App-Hugging%20Face%20Spaces-yellow?style=for-the-badge&logo=huggingface)](https://nagavarunsandeep-pharmalens-ai.hf.space)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20Uvicorn-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![ML & XAI](https://img.shields.io/badge/ML%20%26%20XAI-XGBoost%20%2B%20TreeSHAP-1F4E79?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![OCR](https://img.shields.io/badge/OCR-EasyOCR%20%2B%20TrOCR-C55A11?style=for-the-badge)](https://github.com/JaidedAI/EasyOCR)
[![Database](https://img.shields.io/badge/Knowledge%20Base-SQLite%20%2B%20Git%20LFS-003B57?style=for-the-badge&logo=sqlite)](https://www.sqlite.org/)

> **Scan • Predict • Verify** — A publicly deployed, mobile-accessible Explainable AI (XAI) clinical decision-support platform for prescription & tablet-label OCR, 100-class symptom-based disease prediction, age- and renal-adjusted dosage verification, and drug-drug interaction (DDI) screening.

---

## Overview

Preventable medication errors remain a major cause of avoidable patient harm outside hospital walls. Patients and caregivers frequently struggle to decipher handwritten prescriptions, distinguish look-alike tablet blister strips, calculate safe pediatric or geriatric daily limits, and detect dangerous drug-drug interactions (DDIs).

**PharmaLens AI** bridges the gap between opaque academic prototypes and accessible mobile clinical safety verification by unifying **dual-mode OCR**, **explainable machine learning (TreeSHAP)**, **pharmacokinetic dosage rules**, and **DDI/allergy screening** inside a single 24/7 public HTTPS web application.

* **Live Production App:** [https://nagavarunsandeep-pharmalens-ai.hf.space](https://nagavarunsandeep-pharmalens-ai.hf.space)
* **Privacy-by-Design:** Uploaded prescription and tablet-strip photos are decoded strictly in volatile memory (`io.BytesIO`) and are never written to server disk or logs.

---

## System Architecture

```mermaid
flowchart LR
    A[Web & Mobile Client<br/>HTML5 / Flutter M3 UI<br/>WebRTC Live Camera] -->|HTTPS / JSON| B[FastAPI + Uvicorn<br/>REST Backend<br/>app.py / main.py]
    B --> C[OCR & Lexical Engine<br/>EasyOCR + TrOCR Fallback<br/>RapidFuzz + Synonym Map]
    B --> D[ML & XAI Core<br/>100-Class XGBoost<br/>Exact TreeSHAP Top-6]
    B --> E[Clinical Safety Engine<br/>Pediatric / Cockcroft-Gault<br/>DDI & Allergy Rules]
    C --> F[(SQLite Knowledge Base<br/>pharmalens_kb.db<br/>Git LFS Artifacts)]
    D --> F
    E --> F
```

---

## Core Clinical Modules

### 1. Dual-Mode Prescription & Tablet-Label OCR
* **Tablet Strip / Blister Pack Mode:** Sends the untouched original photo directly to FastAPI EasyOCR for high accuracy on metallic blister strips.
* **Handwritten Doctor Prescription Mode:** Dedicated cursive pipeline with optional contrast/upscale pre-enhancement and optional Gemini Vision boost.
* **Lexical Normalization & Safety Gate:** Filters packaging noise (`batch`, `mfg`, `exp`, `mrp`), normalizes strength units (`mg`, `mcg`, `g`), maps international drug synonyms (`Paracetamol` ↔ `Acetaminophen`, `Amoxycillin` ↔ `Amoxicillin`, `Salbutamol` ↔ `Albuterol`), resolves RxNorm RxCUI codes, and enforces an **82% manual confirmation gate**.
* **Detailed Medicine Information Panel:** Displays active salt composition, common Indian brands, therapeutic uses, common/serious side effects, pregnancy category, alcohol warnings, and contraindications.

### 2. Explainable 100-Class Disease Prediction & Allergy-Filtered Recommendations
* Multi-class **XGBoost** classifier trained across **100 outpatient conditions** (**87.17% Top-1** and **98.13% Top-3** accuracy).
* Supports both **multi-symptom triage** and **Direct Disease Query**.
* Computes exact local **TreeSHAP** attributions rendered as horizontal signed bar charts showing the **Top-6 driving symptoms**.
* Automatically filters recommended medications against the user's recorded allergies (e.g., excluding Amoxicillin when Penicillin allergy is present).

### 3. Age-Stratified & Renal-Adjusted Dosage Safety
* **Pediatric Cohort (< 18 yrs):** Validates weight-based limits (`mg/kg/day` capped by adult max) and Mosteller Body Surface Area (BSA) scaling.
* **Geriatric Cohort (≥ 65 yrs):** Computes **Cockcroft-Gault Creatinine Clearance (CrCl)** and **Giusti-Hayton** renal scaling (`Q_renal`), flagging unverified renal clearance when Serum Creatinine is omitted.
* **Verified Clinical Monograph Guard:** Enforces verified per-drug daily ceilings with an Amber fail-safe for unknown drugs so low-mg tablets never fall back to unsafe defaults.
* **4-Tier Clinical Alert System:**
  * **T1 (Green):** Verified Safe (`R_OD <= 1.0`)
  * **T2 (Blue):** Minor / Monitor (`> 85%` ceiling or unverified geriatric `Scr`)
  * **T3 (Amber):** Moderate Caution (`1.0 < R_OD <= 1.25`)
  * **T4 (Red):** Critical Overdose (`R_OD > 1.25`) or Prolonged Steroid Hazard (`> 10 days`) with organ-specific toxicology guidance

### 4. DDI, Duplicate Therapy & Allergy Cross-Reactivity Validator
* Screens high-severity pairwise drug interactions including:
  * `Warfarin + Aspirin` (severe bleeding)
  * `Metformin + Ibuprofen` (lactic acidosis & acute kidney injury)
  * `Atorvastatin + Clarithromycin` (rhabdomyolysis)
  * `Sildenafil + Nitroglycerin` (life-threatening hypotension)
* Detects **duplicate therapeutic classes** (e.g., dual NSAIDs or dual PPIs) and **allergy cross-reactivity** (beta-lactam, NSAID, and sulfonamide families).

### 5. Local Offline Regimen Pillbox (`My Pillbox`)
* Saves verified medicines from OCR scans or manual entry directly to browser `localStorage` for daily adherence tracking and one-tap full-regimen DDI screening.

---

## Performance Benchmarks

### Disease Classification (100 Outpatient Conditions)

| Classifier Model | Top-1 Accuracy | Top-3 Accuracy | Explainability | Status |
| :--- | :---: | :---: | :--- | :--- |
| Naive Bayes | 74.50% | 89.10% | Log-Odds | Baseline |
| Decision Tree | 78.20% | 91.40% | Path Rules | Baseline |
| Random Forest | 83.60% | 95.80% | TreeSHAP | Baseline |
| **XGBoost (PharmaLens AI)** | **87.17%** | **98.13%** | **Exact TreeSHAP** | **Deployed** |

### OCR Lexical Normalization Gain

| Capture Condition | Raw EasyOCR | + Synonym Map & RapidFuzz |
| :--- | :---: | :---: |
| Printed Pharmacy Labels | 91.5% | **98.2%** |
| Metallic Tablet Blister Packs | 84.0% | **94.8%** |
| Low-Light Mobile Captures | 74.5% | **90.6%** |
| Semi-Legible Handwritten Scripts | 66.0% | **85.4%** |

---

## FastAPI REST Endpoints

| Endpoint | Method | Clinical Function |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the responsive 5-tab PharmaLens AI web interface (`index.html`). |
| `/api/v1/symptoms` | `GET` | Returns the sorted symptom vocabulary from `disease_metadata.joblib`. |
| `/api/v1/ocr/image` | `POST` | Runs EasyOCR (+ optional TrOCR fallback) on uploaded or camera images. |
| `/api/v1/ocr/parse` | `POST` | Extracts dosage strength, maps synonyms, and matches SQLite drug records. |
| `/api/v1/predict/disease` | `POST` | Predicts Top-3 diseases, Top-6 TreeSHAP drivers, and Top-5 recommended drugs. |
| `/api/v1/safety/dosage` | `POST` | Computes adult, pediatric, and geriatric Cockcroft-Gault dosage ceilings. |
| `/api/v1/safety/ddi` | `POST` | Screens pairwise DDIs, duplicate classes, and allergy cross-reactivity. |

---

## Quick Start & Deployment

### 1. Clone Repository (with Git LFS)

```bash
git lfs install
git clone https://github.com/nagavarunsandeep/PharmaLens-AI.git
cd PharmaLens-AI
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Locally or Deploy via NPM Shortcuts

```bash
# Run local FastAPI server on http://127.0.0.1:8000
npm run live

# Commit and push updates to GitHub
npm run git

# Deploy directly to Hugging Face Spaces (HTTPS)
npm run face
```

---

## Production Engineering Highlights

* **ZeroGPU `DataLoader` Patch (`app.py`):** Patches `torch.utils.data.DataLoader` to enforce `pin_memory=False` so EasyOCR runs cleanly on CPU inside Hugging Face containers.
* **SHAP Multi-Class `base_score` Loader (`main.py`):** Normalizes XGBoost's stringified multi-class `base_score` arrays into a scalar float for seamless TreeSHAP initialization.
* **Git LFS Artifact Management:** Tracks `pharmalens_kb.db` and `xgb_disease_model.json` cleanly across GitHub and Hugging Face Spaces.

---

## Repository Structure

```text
PharmaLens_Training/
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
└── 01_extract_data.py ... 06_evaluate_metrics.py
```

---

## Team & Academic Credits

Developed as a Final-Year B.Tech Project at **Mohan Babu University, Tirupati, Andhra Pradesh, India**  
**Department of Computer Science and Engineering (Artificial Intelligence & Machine Learning)** — *Batch #04 – B8*

| Role | Name | Roll Number | Email |
| :--- | :--- | :--- | :--- |
| **Program Head** | Dr. P. Dhanalakshmi | Professor & Head, Dept. of CSE (AI & ML) | — |
| **Project Guide** | Mr. M. Chiranjeevi | Assistant Professor, Dept. of CSE (AI & ML) | mallarapu.chiranjeevi@gmail.com |
| **Team Member 1** | Penmatsa Sri Saranya | 23102A010609 | srisaranya.p3345@gmail.com |
| **Team Member 2** | Ragolu Madhu | 23102A010615 | ragolu111@gmail.com |
| **Team Member 3** | Talapanti Naga Varun Sandeep | 23102A010575 | nagavarunsandeep@gmail.com |
| **Team Member 4** | Challa Santhosh | 23102A010569 | santhosh637325@gmail.com |

---

## Disclaimer

PharmaLens AI is strictly an assistive clinical decision-support prototype developed for academic research and demonstration. It does not replace licensed medical advice, clinical diagnosis, or pharmacist verification.
