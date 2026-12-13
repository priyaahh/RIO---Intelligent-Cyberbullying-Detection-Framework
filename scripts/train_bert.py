"""
scripts/train_bert.py

Fine-tunes the original BERT model (bert-base-uncased) on the combined datasets_zip
dataset (train + val + disjoint Jigsaw threats + Formspring cyberbullying, with
zero test leakage) using sqrt-inverse-frequency class weights.

Saves the trained checkpoint to saved_model/ for both model_module/predict.py
and ClassificationAgent.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.config import (
    BERT_MODEL_PATH,
    ID2LABEL,
    LABEL2ID,
    MAX_LENGTH,
    SHARED_LABELS,
)
from scripts.train_combined_model import build_combined_training_df


def train(
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 2e-5,
    max_samples: int = None,
    include_val: bool = False,
):
    print("=" * 70)
    print("TRAINING BERT-BASE-UNCASED ON COMBINED DATASETS_ZIP")
    print("=" * 70)

    try:
        import torch
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, classification_report, f1_score
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        print(f"Error: Required libraries not found ({exc}). Install transformers, datasets, accelerate.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Output directory: {BERT_MODEL_PATH}")

    train_df, test_df, sources = build_combined_training_df(include_val=include_val)
    # Use val.csv as eval_df when not merged into training; otherwise evaluate on test_df
    import pandas as pd
    from scripts.train_combined_model import _resolve_split_path

    eval_df = test_df if include_val else pd.read_csv(_resolve_split_path("val.csv"))

    if max_samples:
        train_df = train_df.head(max_samples)
        eval_df = eval_df.head(max(1, max_samples // 4))

    print("Training sources:", sources)
    print(f"Train samples: {len(train_df)} | Eval samples: {len(eval_df)} | Test samples: {len(test_df)}")

    counts = np.bincount(train_df["label_id"].to_numpy(dtype=np.int64), minlength=len(SHARED_LABELS))
    weights = 1.0 / np.sqrt(np.maximum(counts, 1))
    weights = weights / weights.sum() * len(counts)
    class_weights = torch.tensor(weights, dtype=torch.float)
    print("Sqrt class weights:", weights.round(3).tolist())

    model_name = "bert-base-uncased"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(SHARED_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    def prep(df):
        sub = df[["cleaned_text", "label_id"]].rename(columns={"label_id": "labels"}).copy()
        sub["cleaned_text"] = sub["cleaned_text"].fillna("").astype(str)
        ds = Dataset.from_pandas(sub, preserve_index=False)
        ds = ds.map(lambda b: tok(b["cleaned_text"], truncation=True, max_length=MAX_LENGTH), batched=True)
        return ds.remove_columns(["cleaned_text"])

    train_ds = prep(train_df)
    eval_ds = prep(eval_df)
    test_ds = prep(test_df.head(max_samples // 4) if max_samples else test_df)
    collator = DataCollatorWithPadding(tok)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits,
                labels,
                weight=class_weights.to(outputs.logits.device),
            )
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(p):
        preds = p.predictions.argmax(-1)
        return {
            "accuracy": accuracy_score(p.label_ids, preds),
            "macro_f1": f1_score(p.label_ids, preds, average="macro", zero_division=0),
        }

    training_args = TrainingArguments(
        output_dir=str(BERT_MODEL_PATH / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=200,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    out = trainer.predict(test_ds)
    preds = out.predictions.argmax(-1)
    print("\nTest Set Evaluation:")
    print(classification_report(out.label_ids, preds, target_names=SHARED_LABELS, digits=3, zero_division=0))

    BERT_MODEL_PATH.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(BERT_MODEL_PATH))
    tok.save_pretrained(str(BERT_MODEL_PATH))
    print(f"\n[DONE] BERT model saved to: {BERT_MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BERT model on combined datasets_zip")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--include-val", action="store_true", help="Merge val.csv into training set")
    args = parser.parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_samples=args.max_samples,
        include_val=args.include_val,
    )
