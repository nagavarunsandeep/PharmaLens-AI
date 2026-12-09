import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split
import evaluate
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)

# ---------------- CONFIGURATION ----------------
DATA_DIR = "rx_dataset"                      # Folder containing images
CSV_PATH = "rx_dataset/labels.csv"           # Must have columns: 'image', 'text'
MODEL_NAME = "microsoft/trocr-base-handwritten"
OUTPUT_DIR = "artifacts/trocr_prescription"
EPOCHS = 8
BATCH_SIZE = 16
LR = 4e-5
# ------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)
cer_metric = evaluate.load("cer")

# Augmentation pipeline to handle any camera angle, lighting, or font blur
train_augment = transforms.Compose([
    transforms.RandomRotation(degrees=4, fill=255),
    transforms.ColorJitter(brightness=0.25, contrast=0.25),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
])

class PrescriptionDataset(Dataset):
    def __init__(self, df, root_dir, processor, augment=False, max_target_length=48):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.processor = processor
        self.augment = augment
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = str(self.df.loc[idx, "image"])
        text = str(self.df.loc[idx, "text"]).strip()

        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.augment:
            image = train_augment(image)

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids
        # Ignore padding tokens in loss calculation
        labels = [lbl if lbl != self.processor.tokenizer.pad_token_id else -100 for lbl in labels]

        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

def main():
    df = pd.read_csv(CSV_PATH).dropna(subset=["image", "text"])
    train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

    # Required decoder config for TrOCR
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.max_length = 48
    model.config.num_beams = 4

    train_ds = PrescriptionDataset(train_df, DATA_DIR, processor, augment=True)
    val_ds = PrescriptionDataset(val_df, DATA_DIR, processor, augment=False)

    def compute_metrics(pred):
        labels_ids = pred.label_ids
        pred_ids = pred.predictions
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
        label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)
        cer = cer_metric.compute(predictions=pred_str, references=label_str)
        exact = sum(p.strip().lower() == l.strip().lower() for p, l in zip(pred_str, label_str)) / len(label_str)
        return {"cer": round(cer, 4), "exact_acc": round(exact * 100, 2)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        logging_steps=25,
        save_total_limit=2,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=processor.feature_extractor,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )

    print("Starting TrOCR fine-tuning...")
    trainer.train()

    # Save final model & processor for FastAPI
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned prescription OCR model to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()