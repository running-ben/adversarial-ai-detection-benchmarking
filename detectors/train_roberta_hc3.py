#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fine_tune_roberta_hc3.py
=========================
中文 RoBERTa (hfl/chinese-roberta-wwm-ext) 在 HC3-Chinese 上微调。

用法:
    python fine_tune_roberta_hc3.py                   # 全量训练 (CPU)
    python fine_tune_roberta_hc3.py --epochs 3        # 3 epochs
    python fine_tune_roberta_hc3.py --max-len 256     # 更短文本

依赖:
    pip install transformers datasets scikit-learn torch
"""
import os, sys, json, time, argparse, random
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support
from tqdm import tqdm

# ─── Config ───────────────────────────────────────────────
MODEL_NAME   = "hfl/chinese-roberta-wwm-ext"
DATA_PATH    = Path(__file__).parent / "attacks/datasets/HC3-Chinese/all.jsonl"
OUT_DIR      = Path(__file__).parent / "detectors/checkpoints"
MAX_LEN      = 256
BATCH_SIZE   = 16
EPOCHS       = 4
LR           = 2e-5
WARMUP_RATIO = 0.1
SEED         = 42
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15

# ─── Seed ─────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ─── Data loading ──────────────────────────────────────────
def load_hc3_data(data_path: Path, min_len: int = 10):
    """返回 [(text, label), ...]，label: 0=human, 1=AI"""
    texts, labels = [], []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            q  = d.get("question", "").strip()
            ha = d.get("human_answers", [])
            ca = d.get("chatgpt_answers", [])
            h  = ha[0].strip() if (isinstance(ha, list) and ha) else ""
            c  = ca[0].strip() if (isinstance(ca, list) and ca) else ""
            if h and len(h) >= min_len:
                texts.append(q + " " + h if q else h)
                labels.append(0)
            if c and len(c) >= min_len:
                texts.append(q + " " + c if q else c)
                labels.append(1)
    return texts, labels

# ─── Dataset ───────────────────────────────────────────────
class MGTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts  = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }

# ─── Training ──────────────────────────────────────────────
def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc="Training", leave=False):
        optimizer.zero_grad()
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss    = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def eval_epoch(model, dataloader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
    acc  = accuracy_score(all_labels, all_preds)
    try:
        auc  = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0
    p, r, f, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary", zero_division=0)
    return {
        "loss":    total_loss / len(dataloader),
        "acc":     acc,
        "auc":     auc,
        "prec":    p,
        "recall":  r,
        "f1":      f,
    }

# ─── Main ─────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     default=str(DATA_PATH))
    parser.add_argument("--out-dir",  default=str(OUT_DIR))
    parser.add_argument("--epochs",   type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-len",  type=int, default=MAX_LEN)
    parser.add_argument("--lr",       type=float, default=LR)
    parser.add_argument("--min-len",  type=int, default=10)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading data from {args.data} ...")
    texts, labels = load_hc3_data(Path(args.data), min_len=args.min_len)
    print(f"[INFO] Total samples: {len(texts)}  (human={labels.count(0)}, AI={labels.count(1)})")

    # Shuffle and split
    indices = list(range(len(texts)))
    random.shuffle(indices)
    n = len(indices)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    train_idx = indices[:n_train]
    val_idx   = indices[n_train:n_train+n_val]
    test_idx  = indices[n_train+n_val:]

    print(f"[INFO] Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    train_texts = [texts[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_texts    = [texts[i] for i in val_idx]
    val_labels   = [labels[i] for i in val_idx]
    test_texts   = [texts[i] for i in test_idx]
    test_labels  = [labels[i] for i in test_idx]

    print("[INFO] Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("[INFO] Loading model ...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )
    model.to(device)

    train_ds = MGTDataset(train_texts, train_labels, tokenizer, args.max_len)
    val_ds   = MGTDataset(val_texts,   val_labels,   tokenizer, args.max_len)
    test_ds  = MGTDataset(test_texts,  test_labels,  tokenizer, args.max_len)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size*2, num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=args.batch_size*2, num_workers=0)

    total_steps = len(train_dl) * args.epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_auc = 0.0
    results_log  = []

    print(f"\n[INFO] Starting training: {args.epochs} epochs ...")
    t0 = time.time()
    for epoch in range(args.epochs):
        t_ep = time.time()
        train_loss = train_epoch(model, train_dl, optimizer, scheduler, device)
        val_metrics = eval_epoch(model, val_dl, device)
        elapsed_ep  = time.time() - t_ep

        print(
            f"Epoch {epoch+1}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  "
            f"val_acc={val_metrics['acc']:.4f}  "
            f"val_auc={val_metrics['auc']:.4f}  "
            f"val_f1={val_metrics['f1']:.4f}  "
            f"({elapsed_ep:.0f}s)"
        )
        results_log.append({
            "epoch":       epoch + 1,
            "train_loss":  round(train_loss, 4),
            "val_acc":     round(val_metrics["acc"], 4),
            "val_auc":     round(val_metrics["auc"], 4),
            "val_f1":      round(val_metrics["f1"], 4),
            "val_prec":    round(val_metrics["prec"], 4),
            "val_recall":  round(val_metrics["recall"], 4),
            "elapsed_s":   round(elapsed_ep, 1),
        })

        # Save best
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            ckpt = OUT_DIR / "best_model"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            print(f"  -> Best model saved (val_auc={best_val_auc:.4f})")

    # Final test evaluation
    print("\n[INFO] Final test set evaluation ...")
    test_metrics = eval_epoch(model, test_dl, device)
    total_time = time.time() - t0
    print(
        f"\n{'='*60}\n"
        f"  FINAL TEST RESULTS\n"
        f"  Accuracy: {test_metrics['acc']:.4f}\n"
        f"  AUC:     {test_metrics['auc']:.4f}\n"
        f"  F1:      {test_metrics['f1']:.4f}\n"
        f"  Prec:    {test_metrics['prec']:.4f}\n"
        f"  Recall:  {test_metrics['recall']:.4f}\n"
        f"  Total time: {total_time:.0f}s\n"
        f"{'='*60}"
    )

    # Save results
    out_json = {
        "model":      MODEL_NAME,
        "dataset":    str(DATA_PATH),
        "n_train":    len(train_idx),
        "n_val":      len(val_idx),
        "n_test":     len(test_idx),
        "epochs":     args.epochs,
        "batch_size": args.batch_size,
        "max_len":    args.max_len,
        "best_val_auc": round(best_val_auc, 4),
        "test_metrics": {
            "accuracy": round(test_metrics["acc"], 4),
            "auc":      round(test_metrics["auc"], 4),
            "f1":       round(test_metrics["f1"], 4),
            "prec":     round(test_metrics["prec"], 4),
            "recall":   round(test_metrics["recall"], 4),
        },
        "epoch_log": results_log,
        "total_time_s": round(total_time, 1),
    }
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = OUT_DIR / f"training_results_{ts}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVED] Results -> {out_file}")
    print(f"[SAVED] Model   -> {OUT_DIR / 'best_model'}")


if __name__ == "__main__":
    main()
