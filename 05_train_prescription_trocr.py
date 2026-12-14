import inspect
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)

# ------------------------------------------------------------------
# 1. PATHS & HYPERPARAMETERS
# ------------------------------------------------------------------
CSV_PATH = "prescription_data/labels.csv"
IMG_DIR = "prescription_data/images"
BASE_MODEL = "microsoft/trocr-base-handwritten"
OUTPUT_DIR = "artifacts/trocr_prescription"


class PrescriptionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: str, processor: TrOCRProcessor, max_target_length: int = 32):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, str(row["filename"]))
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)

        labels = self.processor.tokenizer(
            str(row["label"]),
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids
        # Ignore PAD tokens in CrossEntropyLoss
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
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Place prescription word crops in '{IMG_DIR}' and labels in '{CSV_PATH}'."
        )

    df = pd.read_csv(CSV_PATH).dropna(subset=["filename", "label"])
    train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)

    print(f"Loading {BASE_MODEL} (Train: {len(train_df)}, Val: {len(val_df)})...")
    processor = TrOCRProcessor.from_pretrained(BASE_MODEL)
    model = VisionEncoderDecoderModel.from_pretrained(BASE_MODEL)

    # Required TrOCR decoder token configuration
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.eos_token_id = processor.tokenizer.sep_token_id
    model.generation_config.max_length = 32
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = 3
    model.generation_config.length_penalty = 2.0
    model.generation_config.num_beams = 4

    train_ds = PrescriptionDataset(train_df, IMG_DIR, processor)
    val_ds = PrescriptionDataset(val_df, IMG_DIR, processor)

    def compute_metrics(pred):
        label_ids = np.where(pred.label_ids == -100, processor.tokenizer.pad_token_id, pred.label_ids)
        pred_str = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        cers = [compute_cer(p.strip().lower(), r.strip().lower()) for p, r in zip(pred_str, label_str)]
        return {"cer": round(float(np.mean(cers)), 4)}

    training_args = Seq2SeqTrainingArguments(
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        fp16=torch.cuda.is_available(),
        learning_rate=4e-5,
        num_train_epochs=8,
        logging_steps=20,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        output_dir=OUTPUT_DIR,
        report_to="none",
    )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "compute_metrics": compute_metrics,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": default_data_collator,
    }
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    trainer.train()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"Fine-tuned TrOCR prescription model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()