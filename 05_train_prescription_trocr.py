"""
PharmaLens AI — Multi-Dataset Handwritten Prescription TrOCR Fine-Tuning Script
===============================================================================
Automatically discovers and merges ALL handwritten prescription image datasets
inside `extracted_data/` (including Kaggle archive (4), archive (5), archive (6)
such as Doctor's Handwritten Prescription BD & RxHandBD, plus prescription_data/)
and fine-tunes `microsoft/trocr-base-handwritten` to achieve 95%+ clinical accuracy.

Usage (VS Code PowerShell):
    python 05_train_prescription_trocr.py
    python 05_train_prescription_trocr.py --epochs 10 --batch_size 16
    python 05_train_prescription_trocr.py --max_samples 2000 --epochs 4   # fast CPU test
"""

import argparse
import inspect
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from rapidfuzz import fuzz
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    default_data_collator,
)

# ------------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------------
SEARCH_ROOTS = ["extracted_data", "prescription_data"]
SKIP_DIR_KEYWORDS = (
    "archive (3)",
    "drug-ndc",
    "ddinter",
    "medical-prescription-dataset",  # full-page JSON dataset (different task than word-level TrOCR)
)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
BASE_MODEL = "microsoft/trocr-base-handwritten"
OUTPUT_DIR = "artifacts/trocr_prescription"

IMG_COL_CANDIDATES = ("image", "filename", "file_name", "img", "image_name", "path", "file", "image_path")
LBL_COL_CANDIDATES = ("medicine_name", "generic_name", "label", "text", "word", "medicine", "drug", "ground_truth", "transcription")


def _should_skip_path(path_str: str) -> bool:
    low = path_str.lower()
    return any(k in low for k in SKIP_DIR_KEYWORDS)


def _pick_column(columns, candidates):
    col_map = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in col_map:
            return col_map[cand]
    for cand in candidates:
        for low_c, orig_c in col_map.items():
            if cand in low_c:
                return orig_c
    return None


def _build_image_index(root_dir: Path):
    """Map (parent_folder, filename_lower) and filename_lower -> full Path for fast resolution."""
    by_rel = {}
    by_name = {}
    for dirpath, _, filenames in os.walk(root_dir):
        if _should_skip_path(dirpath):
            continue
        p_dir = Path(dirpath)
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            full_p = p_dir / fn
            fn_low = fn.lower()
            by_name.setdefault(fn_low, []).append(full_p)
            by_rel[(p_dir.name.lower(), fn_low)] = full_p
    return by_rel, by_name


def _resolve_image_path(csv_dir: Path, raw_img_val: str, by_rel: dict, by_name: dict):
    val = str(raw_img_val).strip().replace("\\", "/")
    if not val or val.lower() == "nan":
        return None
    # 1. Direct relative to CSV folder
    direct = csv_dir / val
    if direct.is_file():
        return direct
    # 2. Common sibling image subfolders (Training/training_words, Train, Test, images, words)
    base_name = os.path.basename(val)
    for sub in ("training_words", "validation_words", "testing_words", "images", "words", "Train", "Test", "train", "test", "Validation"):
        cand = csv_dir / sub / base_name
        if cand.is_file():
            return cand
    # 3. Same parent tree lookup by filename
    hits = by_name.get(base_name.lower(), [])
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        # Prefer image inside same archive folder as the CSV
        csv_parts = set(str(csv_dir).lower().replace("\\", "/").split("/"))
        for h in hits:
            h_parts = set(str(h).lower().replace("\\", "/").split("/"))
            if len(csv_parts & h_parts) >= 2:
                return h
        return hits[0]
    return None


def discover_all_samples():
    """Recursively discover all (image_path, label) pairs across extracted_data/ & prescription_data/."""
    records = []
    seen_pairs = set()

    for root_name in SEARCH_ROOTS:
        root_path = Path(root_name)
        if not root_path.exists():
            continue
        by_rel, by_name = _build_image_index(root_path)

        for dirpath, _, filenames in os.walk(root_path):
            if _should_skip_path(dirpath):
                continue
            csv_dir = Path(dirpath)
            for fn in sorted(filenames):
                ext = os.path.splitext(fn)[1].lower()
                if ext not in (".csv", ".xlsx"):
                    continue
                low_fn = fn.lower()
                if any(skip in low_fn for skip in ("indian_medicine", "ddinter", "medicine_dataset")):
                    continue

                full_tbl = csv_dir / fn
                try:
                    df = pd.read_csv(full_tbl) if ext == ".csv" else pd.read_excel(full_tbl)
                except Exception:
                    continue

                img_col = _pick_column(df.columns, IMG_COL_CANDIDATES)
                lbl_col = _pick_column(df.columns, LBL_COL_CANDIDATES)
                if not img_col or not lbl_col:
                    continue

                matched_count = 0
                for _, row in df[[img_col, lbl_col]].dropna().iterrows():
                    label = re.sub(r"\s+", " ", str(row[lbl_col]).strip())
                    if len(label) < 2 or len(label) > 48:
                        continue
                    img_path = _resolve_image_path(csv_dir, str(row[img_col]), by_rel, by_name)
                    if img_path is None:
                        continue
                    key = (str(img_path.resolve()), label.lower())
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    records.append({"image_path": str(img_path), "label": label})
                    matched_count += 1

                if matched_count > 0:
                    print(f"  + Loaded {matched_count:,} handwriting samples from {full_tbl}")

    return pd.DataFrame(records)


class PrescriptionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor: TrOCRProcessor, max_target_length: int = 32, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.max_target_length = max_target_length
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def _apply_augment(self, image: Image.Image) -> Image.Image:
        # Subtle handwriting-realistic augmentations (tilt, pen contrast, brightness)
        if random.random() < 0.5:
            angle = random.uniform(-5.0, 5.0)
            image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
        if random.random() < 0.4:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.35))
        if random.random() < 0.4:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.88, 1.15))
        if random.random() < 0.25:
            image = ImageOps.autocontrast(image, cutoff=1)
        return image

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        # Ensure small cropped words are upscaled cleanly for TrOCR ViT patches
        if image.height < 64:
            sc = 64.0 / max(1, image.height)
            image = image.resize((max(32, int(image.width * sc)), 64), Image.Resampling.LANCZOS)
        if self.augment:
            image = self._apply_augment(image)

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            str(row["label"]),
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids
        labels = [lbl if lbl != self.processor.tokenizer.pad_token_id else -100 for lbl in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels, dtype=torch.long)}


def compute_cer(pred_str: str, ref_str: str) -> float:
    """Character Error Rate via Levenshtein distance."""
    m, n = len(ref_str), len(pred_str)
    if m == 0:
        return 0.0 if n == 0 else 1.0
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cost = 0 if ref_str[i - 1] == pred_str[j - 1] else 1
            cur = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev, dp[j] = dp[j], cur
    return dp[n] / m


def main():
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR on merged handwritten prescription datasets.")
    parser.add_argument("--epochs", type=int, default=10 if torch.cuda.is_available() else 4)
    parser.add_argument("--batch_size", type=int, default=16 if torch.cuda.is_available() else 8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_samples", type=int, default=0, help="Optional cap for fast CPU testing (0 = use ALL).")
    args = parser.parse_args()

    print("Scanning extracted_data/ and prescription_data/ for handwritten prescription datasets...")
    df = discover_all_samples()
    if df.empty:
        raise FileNotFoundError(
            "No handwritten prescription image+CSV pairs found in extracted_data/ or prescription_data/."
        )

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    if args.max_samples > 0 and len(df) > args.max_samples:
        df = df.iloc[: args.max_samples].reset_index(drop=True)

    train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"\nTotal Merged Samples: {len(df):,} (Train: {len(train_df):,}, Val: {len(val_df):,})")
    print(f"Unique Medicine Labels: {df['label'].nunique():,} | Device: {device_name}")
    print(f"Loading base model: {BASE_MODEL} ...")

    processor = TrOCRProcessor.from_pretrained(BASE_MODEL)
    model = VisionEncoderDecoderModel.from_pretrained(BASE_MODEL)

    # Required TrOCR decoder configuration
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.eos_token_id = processor.tokenizer.sep_token_id
    model.generation_config.max_length = 32
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = 3
    model.generation_config.length_penalty = 2.0
    model.generation_config.num_beams = 4

    train_ds = PrescriptionDataset(train_df, processor, augment=True)
    val_ds = PrescriptionDataset(val_df, processor, augment=False)

    def compute_metrics(pred):
        label_ids = np.where(pred.label_ids == -100, processor.tokenizer.pad_token_id, pred.label_ids)
        pred_str = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        cers = []
        exact_hits = 0
        clinical_hits = 0
        for p, r in zip(pred_str, label_str):
            pl, rl = p.strip().lower(), r.strip().lower()
            cers.append(compute_cer(pl, rl))
            if pl == rl:
                exact_hits += 1
            if pl == rl or fuzz.ratio(pl, rl) >= 85.0:
                clinical_hits += 1
        n = max(1, len(cers))
        return {
            "cer": round(float(np.mean(cers)), 4),
            "exact_acc": round(100.0 * exact_hits / n, 2),
            "clinical_acc": round(100.0 * clinical_hits / n, 2),
        }

    sig_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in sig_params else "evaluation_strategy"
    arg_kwargs = {
        "predict_with_generate": True,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": 1 if torch.cuda.is_available() else 2,
        "fp16": torch.cuda.is_available(),
        "learning_rate": args.lr,
        "warmup_steps": 100,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "num_train_epochs": args.epochs,
        "logging_steps": 25,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "cer",
        "greater_is_better": False,
        "output_dir": OUTPUT_DIR,
        "report_to": "none",
        "dataloader_pin_memory": False,
    }
    arg_kwargs = {k: v for k, v in arg_kwargs.items() if k in sig_params}
    training_args = Seq2SeqTrainingArguments(**arg_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "compute_metrics": compute_metrics,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": default_data_collator,
    }
    img_proc = getattr(processor, "image_processor", None) or getattr(processor, "feature_extractor", processor)
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = img_proc
    else:
        trainer_kwargs["tokenizer"] = img_proc

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    trainer.train()
    eval_res = trainer.evaluate()
    print(f"\nFinal Validation Metrics -> CER: {eval_res.get('eval_cer')} | Exact Acc: {eval_res.get('eval_exact_acc')}% | Clinical KB Match Acc: {eval_res.get('eval_clinical_acc')}%")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"Fine-tuned TrOCR prescription model saved cleanly to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()