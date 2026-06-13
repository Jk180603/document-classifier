import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score, accuracy_score
import pandas as pd
import numpy as np
import mlflow
import json
import os
import time

# ── Import model ─────────────────────────────────────────────────────────────
from src.model import DocumentClassifier
from src.dataset import load_bbc_data


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(self.labels[idx], dtype=torch.long)
        }


def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    return total_loss / len(loader), accuracy, f1, all_preds, all_labels


def main():
    # ── Config ───────────────────────────────────────────────────────────────
    EPOCHS = 5
    BATCH_SIZE = 16
    LR = 2e-5
    MAX_LEN = 256
    DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print(f"Using device: {DEVICE}")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_df, val_df, test_df, label_map = load_bbc_data()
    inv_label_map = {v: k for k, v in label_map.items()}

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    train_dataset = TextDataset(
        train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, MAX_LEN
    )
    val_dataset = TextDataset(
        val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, MAX_LEN
    )
    test_dataset = TextDataset(
        test_df["text"].tolist(), test_df["label"].tolist(), tokenizer, MAX_LEN
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")

    # ── Model ────────────────────────────────────────────────────────────────
    num_classes = len(label_map)
    model = DocumentClassifier(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal params: {total_params:,} | Trainable: {trainable:,}")

    # ── Training with MLflow ─────────────────────────────────────────────────
    mlflow.set_experiment("document-classifier")

    with mlflow.start_run(run_name="distilbert-finetune"):
        mlflow.log_params({
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "max_len": MAX_LEN,
            "model": "distilbert-base-uncased",
            "num_classes": num_classes,
            "device": str(DEVICE)
        })

        best_val_f1 = 0
        print("\nStarting training...\n")

        for epoch in range(1, EPOCHS + 1):
            start = time.time()
            train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, scheduler, criterion, DEVICE
            )
            val_loss, val_acc, val_f1, _, _ = evaluate(
                model, val_loader, criterion, DEVICE
            )
            elapsed = time.time() - start

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1
            }, step=epoch)

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
                f"Time: {elapsed:.0f}s"
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                os.makedirs("models", exist_ok=True)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "label_map": label_map,
                    "config": {
                        "num_classes": num_classes,
                        "max_len": MAX_LEN,
                        "model_name": "distilbert-base-uncased"
                    }
                }, "models/best_model.pt")
                print(f"  -> Best model saved (F1: {best_val_f1:.4f})")

        # ── Final test evaluation ────────────────────────────────────────────
        print("\nLoading best model for test evaluation...")
        checkpoint = torch.load("models/best_model.pt", map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])

        test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(
            model, test_loader, criterion, DEVICE
        )

        target_names = [inv_label_map[i] for i in range(num_classes)]
        report = classification_report(
            test_labels, test_preds, target_names=target_names
        )

        print(f"\nTest Results:")
        print(f"Accuracy: {test_acc:.4f}")
        print(f"F1 Score: {test_f1:.4f}")
        print(f"\n{report}")

        mlflow.log_metrics({
            "test_accuracy": test_acc,
            "test_f1": test_f1,
            "best_val_f1": best_val_f1
        })

        # Save config
        config = {
            "test_accuracy": float(test_acc),
            "test_f1": float(test_f1),
            "best_val_f1": float(best_val_f1),
            "label_map": label_map,
            "num_classes": num_classes,
            "max_len": MAX_LEN,
            "model_name": "distilbert-base-uncased",
            "epochs": EPOCHS
        }
        with open("models/config.json", "w") as f:
            json.dump(config, f, indent=2)

        print(f"\nConfig: {json.dumps(config, indent=2)}")
        print("\nTraining complete. All artifacts saved to models/")


if __name__ == "__main__":
    main()