#!/usr/bin/env python
"""
calibrate_qwen_binoculars.py
===========================
校准 Qwen-Binoculars 阈值。

数据来源：HC3-Chinese all.jsonl
  human_answers[0]   → label=0 (人类)
  chatgpt_answers[0] → label=1 (AI)

用法（需 GPU 环境）：
  python calibrate_qwen_binoculars.py --limit 500 --max-len 512 --subset all

依赖（conda/pip）：
  pip install torch transformers tiktoken protobuf scikit-learn
  # GPU: CUDA 驱动 + cudnn
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, accuracy_score

# ── Add Binoculars to path ────────────────────────────────────────────────────
FILE_DIR = Path(__file__).parent
sys.path.insert(0, str(FILE_DIR))

# ── Imports must happen after path fix ───────────────────────────────────────
try:
    from binoculars_qwen import BinocularsQwen
    from transformers import AutoTokenizer
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    print("  Run from workspace directory:")
    print("  cd C:\\\\Users\\\\44758\\\\.qclaw\\\\workspace")
    print("  python detectors/calibrate_qwen_binoculars.py ...")
    sys.exit(1)

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Calibrate Qwen-Binoculars on HC3-Chinese")
parser.add_argument("--data", default="../attacks/datasets/HC3-Chinese/all.jsonl",
                    help="Path to HC3-Chinese JSONL (relative to Binoculars dir)")
parser.add_argument("--limit", type=int, default=300,
                    help="Max total samples (human+AI) to use for calibration")
parser.add_argument("--max-len", type=int, default=512,
                    help="Max tokens per sample (truncation)")
parser.add_argument("--subset", default="all",
                    choices=["all", "finance", "medicine", "open_qa", "baike"],
                    help="Which HC3-Chinese subset to use")
parser.add_argument("--fpr-target", type=float, default=0.01,
                    help="Target FPR for low-fpr threshold mode")
parser.add_argument("--out", default="calibration_results.json",
                    help="Output JSON filename")
parser.add_argument("--use-bf16", action="store_true", default=True,
                    help="Use BF16 (default True, needs GPU)")
parser.add_argument("--use-fp16", action="store_true",
                    help="Use FP16 instead of BF16")
parser.add_argument("--skip-model-load", action="store_true",
                    help="Skip model loading (syntax-check only)")
args = parser.parse_args()

DATA_PATH = FILE_DIR / args.data
OUT_PATH  = FILE_DIR / args.out

# ── Device check ───────────────────────────────────────────────────────────────
gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
device_info = f"{gpu_count} GPU(s) available" if gpu_count else "NO GPU — will run on CPU (slow)"
print(f"[INFO] {device_info}")
if gpu_count == 0:
    print("[WARN] No GPU detected. Inference will be very slow.")

# ── Load HC3-Chinese data ────────────────────────────────────────────────────
print(f"\n[STEP 1] Loading HC3-Chinese data from {DATA_PATH} ...")
if not DATA_PATH.exists():
    print(f"[ERROR] Data file not found: {DATA_PATH}")
    print("  Download from: https://github.com/Hello-Simple-Chat/chatgpt-comparison-detection")
    sys.exit(1)

human_texts, ai_texts = [], []
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        ha = d.get("human_answers", [])
        ca = d.get("chatgpt_answers", d.get("chatgpt_answers", []))
        if ha and isinstance(ha[0], str) and len(ha[0].strip()) > 10:
            human_texts.append(ha[0].strip())
        if ca and isinstance(ca[0], str) and len(ca[0].strip()) > 10:
            ai_texts.append(ca[0].strip())
        if args.subset != "all" and d.get("source") != args.subset:
            continue

print(f"  Total: {len(human_texts)} human, {len(ai_texts)} AI")

# Balance and limit
n = args.limit // 2
human_texts = human_texts[:n]
ai_texts    = ai_texts[:n]
all_texts   = human_texts + ai_texts
all_labels  = [0]*len(human_texts) + [1]*len(ai_texts)

print(f"  Using {n} human + {n} AI = {len(all_texts)} samples")
print(f"  Avg human text length: {np.mean([len(t) for t in human_texts]):.0f} chars")
print(f"  Avg AI text length:    {np.mean([len(t) for t in ai_texts]):.0f} chars")

# ── Load BinocularsQwen ───────────────────────────────────────────────────────
print(f"\n[STEP 2] Loading BinocularsQwen (this may take 5-10 min on first run) ...")
t0 = time.time()

use_bf16 = args.use_bf16 and not args.use_fp16
use_fp16 = args.use_fp16

det = BinocularsQwen(
    observer_name_or_path="Qwen/Qwen-7B",
    performer_name_or_path="Qwen/Qwen-7B-Chat",
    use_bfloat16=use_bf16,
    max_token_observed=args.max_len,
    mode="placeholder",   # Will be overwritten by calibration
)
print(f"  Loaded in {time.time()-t0:.1f}s")

# ── Compute scores ────────────────────────────────────────────────────────────
print(f"\n[STEP 3] Computing Qwen-Binoculars scores for {len(all_texts)} samples ...")
t1 = time.time()
scores = det.compute_score(all_texts)
elapsed = time.time() - t1
print(f"  Done in {elapsed:.1f}s ({elapsed/len(all_texts)*1000:.1f}ms/sample)")
print(f"  Score range: [{min(scores):.4f}, {max(scores):.4f}]")
print(f"  Human scores: mean={np.mean(scores[:n]):.4f}, std={np.std(scores[:n]):.4f}")
print(f"  AI scores:    mean={np.mean(scores[n:]):.4f}, std={np.std(scores[n:]):.4f}")

# ── Threshold search ──────────────────────────────────────────────────────────
print(f"\n[STEP 4] Searching optimal threshold (FPR target={args.fpr_target}) ...")

# Grid search across score range
thresholds = np.linspace(min(scores), max(scores), 500)
results_grid = []
for thr in thresholds:
    preds = [1 if s < thr else 0 for s in scores]
    p, r, f, _ = precision_recall_fscore_support(
        all_labels, preds, labels=[0,1], average=None, zero_division=0)
    f1_ai = f[1]
    fpr   = 1 - p[0]   # human → AI misclass rate
    results_grid.append({"thr": thr, "f1": f1_ai, "fpr": fpr, "recall": r[1], "prec": p[1]})

# Best F1
best_f1_row  = max(results_grid, key=lambda x: x["f1"])
# Nearest FPR target
nearest_fpr  = min(results_grid, key=lambda x: abs(x["fpr"] - args.fpr_target))

# ── AUC ──────────────────────────────────────────────────────────────────────
try:
    auc = roc_auc_score(all_labels, [-s for s in scores])
except:
    auc = None

# ── Print summary ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  CALIBRATION RESULTS (Qwen-7B + Qwen-7B-Chat)")
print(f"  Dataset: HC3-Chinese, N={len(all_texts)} (human={n}, AI={n})")
print(f"  Model: Qwen-7B base → Qwen-7B-Chat")
print(f"{'='*60}")
print(f"  Best F1 threshold:   {best_f1_row['thr']:.6f}  (F1={best_f1_row['f1']:.4f}, FPR={best_f1_row['fpr']:.4f}, Recall={best_f1_row['recall']:.4f})")
print(f"  Target FPR={args.fpr_target}: {nearest_fpr['thr']:.6f}  (F1={nearest_fpr['f1']:.4f}, FPR={nearest_fpr['fpr']:.4f})")
if auc:
    print(f"  AUC: {auc:.4f}")
print(f"{'='*60}")
print(f"\n  Recommended threshold (best F1): {best_f1_row['thr']:.6f}")
print(f"  Add to binoculars_qwen.py:  BINOCULARS_ACCURACY_THRESHOLD = {best_f1_row['thr']:.10f}")
print(f"  For low-FPR use: {nearest_fpr['thr']:.6f}")
print(f"\n{'='*60}")

# ── Score distribution stats ──────────────────────────────────────────────────
print("\n  Score distribution:")
for pct in [10, 25, 50, 75, 90]:
    v = np.percentile(scores, pct)
    print(f"    {pct}th percentile: {v:.4f}")

# ── Save results ──────────────────────────────────────────────────────────────
output = {
    "model": "Qwen/Qwen-7B + Qwen/Qwen-7B-Chat",
    "dataset": str(DATA_PATH),
    "n_samples": len(all_texts),
    "n_human": n,
    "n_ai": n,
    "max_token": args.max_len,
    "best_f1_threshold": round(best_f1_row["thr"], 8),
    "best_f1_score":    round(best_f1_row["f1"], 4),
    "best_f1_fpr":      round(best_f1_row["fpr"], 4),
    "best_f1_recall":   round(best_f1_row["recall"], 4),
    "best_f1_precision":round(best_f1_row["prec"], 4),
    "target_fpr_threshold": round(nearest_fpr["thr"], 8),
    "target_fpr":            round(nearest_fpr["fpr"], 4),
    "target_fpr_f1":         round(nearest_fpr["f1"], 4),
    "auc": round(auc, 4) if auc else None,
    "score_stats": {
        "human_mean": round(float(np.mean(scores[:n])), 4),
        "human_std":  round(float(np.std(scores[:n])), 4),
        "ai_mean":    round(float(np.mean(scores[n:])), 4),
        "ai_std":    round(float(np.std(scores[n:])), 4),
    },
    "per_sample": [
        {"idx": i, "label": l, "score": round(float(scores[i]), 6),
         "text": t[:100]}
        for i, (t, l) in enumerate(zip(all_texts, all_labels))
    ],
}

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\n[SAVED] Results → {OUT_PATH}")
