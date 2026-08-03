# -*- coding: utf-8 -*-
"""
Adversarial Sample Evaluator for MGT Detection - v2
=====================================================

Features:
  1. Multi-detector evaluation (RoBERTa, GPTZeroQwen, BinocularsQwen)
  2. Comprehensive metrics (Accuracy, F1, Precision, Recall, ROC-AUC, Escape Rate)
  3. Publication-quality visualizations (all English labels)
  4. Heatmap summary for cross-attack comparison

Usage:
    python attacks/evaluator_v2.py --input attacks/output/char_low.json --detector roberta
    python attacks/evaluator_v2.py --input attacks/output/*.json --detector all --formats png,pdf
"""

import os
import sys
import json
import argparse
import gc
import numpy as np

# Mock transformers_stream_generator (not compatible with current transformers)
import types
_mock_tsg = types.ModuleType("transformers_stream_generator")
_mock_tsg.init_stream_support = lambda: None
sys.modules["transformers_stream_generator"] = _mock_tsg
import warnings
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    roc_curve, confusion_matrix
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)


# ============================================================
# Data Structures
# ============================================================

@dataclass
class SampleResult:
    """Per-sample detection result."""
    sample_id: int
    label: int
    original_score: float
    adversarial_score: float
    original_pred: int
    adversarial_pred: int
    escaped: bool


@dataclass 
class EvaluationReport:
    """Aggregated metrics for one attack file."""
    attack_type: str
    level: str
    detector: str
    n_samples: int
    n_human: int
    n_ai: int
    
    # Original metrics
    original_accuracy: float
    original_precision_ai: float
    original_recall_ai: float
    original_f1_ai: float
    original_auc: float
    
    # Adversarial metrics
    adversarial_accuracy: float
    adversarial_precision_ai: float
    adversarial_recall_ai: float
    adversarial_f1_ai: float
    adversarial_auc: float
    
    # Attack effectiveness
    escape_rate: float
    accuracy_drop: float
    f1_drop: float
    auc_drop: float
    
    threshold: float
    
    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# Detector Wrapper
# ============================================================

class DetectorWrapper:
    """Unified interface for all detectors."""
    
    def __init__(self, detector_type: str = "roberta", device: str = "auto"):
        self.detector_type = detector_type.lower()
        self.device = self._get_device() if device == "auto" else device
        self._model = None
        self._tokenizer = None
        self.threshold = 0.5
        self._load()
    
    def _get_device(self) -> str:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    
    def _load(self):
        if self.detector_type == "roberta":
            self._load_roberta()
        elif self.detector_type == "gptzero":
            self._load_gptzero()
        elif self.detector_type == "binoculars":
            self._load_binoculars()
        else:
            raise ValueError(f"Unknown detector: {self.detector_type}")
    
    def _load_roberta(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        ckpt_path = Path(__file__).parent.parent / "detectors" / "checkpoints" / "best_model"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"RoBERTa checkpoint not found: {ckpt_path}")
        
        print(f"[RoBERTa] Loading from {ckpt_path}...")
        self._tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
        self._model = AutoModelForSequenceClassification.from_pretrained(ckpt_path)
        self._model.to(self.device)
        self._model.eval()
        self.threshold = 0.5
        print(f"[RoBERTa] Ready on {self.device}")
    
    def _load_gptzero(self):
        sys.path.insert(0, str(Path(__file__).parent.parent / "detectors"))
        from gptzero_qwen import GPTZeroQwen, DEFAULT_THRESHOLD
        
        print("[GPTZeroQwen] Loading...")
        self._model = GPTZeroQwen(mode="placeholder")
        self._model.threshold = DEFAULT_THRESHOLD
        self.threshold = DEFAULT_THRESHOLD
        print(f"[GPTZeroQwen] Ready (threshold={self.threshold:.4f})")
    
    def _load_binoculars(self):
        sys.path.insert(0, str(Path(__file__).parent.parent / "detectors"))
        from binoculars_qwen import BinocularsQwen
        
        print("[BinocularsQwen] Loading...")
        self._model = BinocularsQwen(mode="accuracy")
        self.threshold = self._model.threshold
        print(f"[BinocularsQwen] Ready (threshold={self.threshold:.4f})")
    
    def detect_batch(self, texts: List[str]) -> Tuple[List[float], List[int]]:
        """Detect batch. Returns (scores, preds). Higher score = more likely AI."""
        if self.detector_type == "roberta":
            return self._detect_roberta(texts)
        elif self.detector_type == "gptzero":
            return self._detect_gptzero(texts)
        else:
            return self._detect_binoculars(texts)
    
    def _detect_roberta(self, texts: List[str]) -> Tuple[List[float], List[int]]:
        """Batched RoBERTa inference with DataLoader."""
        from torch.utils.data import DataLoader, TensorDataset
        
        self._model.eval()
        batch_size = 16 if self.device != "cpu" else 8
        
        # Tokenize with dynamic padding (faster than max_length)
        encodings = self._tokenizer(
            texts, max_length=256, truncation=True,
            padding=True, return_tensors="pt"
        )
        dataset = TensorDataset(
            encodings['input_ids'], encodings['attention_mask']
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        scores, preds = [], []
        n = len(texts)
        with torch.no_grad():
            for i, (input_ids, attention_mask) in enumerate(loader):
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                logits = self._model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                scores.extend(probs.tolist())
                preds.extend((probs > self.threshold).astype(int).tolist())
                done = min((i+1)*batch_size, n)
                print(f"    RoBERTa: {done}/{n}", flush=True)
        return scores, preds
    
    def _detect_gptzero(self, texts: List[str]) -> Tuple[List[float], List[int]]:
        """GPTZero with progress output + NaN guard."""
        raw_scores = []
        n = len(texts)
        nan_count = 0
        for i, text in enumerate(texts):
            s = self._model.compute_score(text)
            if not np.isfinite(s):
                # Fallback for zero-width chars / empty text that break perplexity
                s = 2.0  # neutral score, near threshold (1.9)
                nan_count += 1
            raw_scores.append(s)
            if (i + 1) % 50 == 0:
                print(f"    GPTZero: {i+1}/{n}", flush=True)
        if nan_count:
            print(f"    GPTZero: {nan_count} NaN→fallback", flush=True)
        scores = [-s for s in raw_scores]
        preds = [1 if s < self.threshold else 0 for s in raw_scores]
        return scores, preds
    
    def _detect_binoculars(self, texts: List[str]) -> Tuple[List[float], List[int]]:
        """Binoculars: observer all→CPU, performer all→score, O(1) model loads."""
        raw_scores = self._model.compute_score_batched(texts, sub_batch_size=100)
        print(f"    Binoculars: done ({len(raw_scores)} texts)", flush=True)
        # RAW CE ratios: AI≈0.85, Human≈1.03 (lower=AI). Threshold calibrated in positive space.
        # NaN guard (char_high zero-width chars can break CE computation)
        nan_count = 0
        for i in range(len(raw_scores)):
            if not np.isfinite(raw_scores[i]):
                raw_scores[i] = self.threshold  # neutral, at boundary
                nan_count += 1
        if nan_count:
            print(f"    Binoculars: {nan_count} NaN→threshold fallback", flush=True)
        # Preds: use raw scores (s < threshold → AI)
        preds = [1 if s < self.threshold else 0 for s in raw_scores]
        # ROC: negate so higher=AI (roc_auc_score expects positive class = higher score)
        scores = [-s for s in raw_scores]
        return scores, preds
    
    def get_name(self) -> str:
        return {"roberta": "RoBERTa", "gptzero": "GPTZeroQwen", 
                "binoculars": "BinocularsQwen"}.get(self.detector_type, self.detector_type)


# ============================================================
# Metrics Calculator
# ============================================================

def compute_metrics(labels: List[int], scores: List[float], 
                    preds: List[int]) -> Dict[str, float]:
    """Compute all metrics."""
    acc = accuracy_score(labels, preds)
    p, r, f, _ = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], average=None, zero_division=0)
    
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = 0.0
    
    return {
        'accuracy': round(acc, 4),
        'precision_human': round(p[0], 4),
        'recall_human': round(r[0], 4),
        'f1_human': round(f[0], 4),
        'precision_ai': round(p[1], 4),
        'recall_ai': round(r[1], 4),
        'f1_ai': round(f[1], 4),
        'auc': round(auc, 4)
    }


def compute_escape_rate(original_preds: List[int], adversarial_preds: List[int],
                        labels: List[int]) -> float:
    """
    Escape rate = # originally correct AI -> now wrong / # originally correct AI
    """
    n_correct_ai = sum(1 for i, (p, l) in enumerate(zip(original_preds, labels))
                       if l == 1 and p == 1)
    if n_correct_ai == 0:
        return 0.0
    
    n_escaped = sum(1 for i, (op, ap, l) in enumerate(zip(original_preds, adversarial_preds, labels))
                    if l == 1 and op == 1 and ap == 0)
    return round(n_escaped / n_correct_ai, 4)


# ============================================================
# Visualizer
# ============================================================

class Visualizer:
    """Generate publication-quality visualizations."""
    
    def __init__(self, output_dir: Path, formats: List[str] = ["png"], dpi: int = 300):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.formats = formats
        self.dpi = dpi
        
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = {
            'original': '#3274A1',
            'adversarial': '#E1812C',
            'escape': '#C03D3E',
            'correct': '#3A923A'
        }
    
    def _save(self, fig, name: str):
        for fmt in self.formats:
            path = self.output_dir / f"{name}.{fmt}"
            fig.savefig(path, dpi=self.dpi, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
        plt.close(fig)
    
    def plot_all(self, original_scores, adversarial_scores, labels,
                 orig_metrics, adv_metrics, escape_rate):
        """Generate all 4 plots."""
        self.plot_score_distribution(original_scores, adversarial_scores, labels)
        self.plot_roc_curve(original_scores, adversarial_scores, labels,
                           orig_metrics['auc'], adv_metrics['auc'])
        self.plot_confusion_matrices(labels, 
                                     self._get_preds(original_scores, labels),
                                     self._get_preds(adversarial_scores, labels))
        self.plot_escape_scatter(original_scores, adversarial_scores, labels, escape_rate)
    
    def _get_preds(self, scores, labels):
        return [1 if s > 0.5 else 0 for s in scores]  # Simplified
    
    def plot_score_distribution(self, orig, adv, labels):
        """KDE plot for AI samples only."""
        fig, ax = plt.subplots(figsize=(8, 5))
        
        ai_idx = [i for i, l in enumerate(labels) if l == 1]
        orig_ai = [orig[i] for i in ai_idx]
        adv_ai = [adv[i] for i in ai_idx]
        
        if len(orig_ai) > 1 and len(adv_ai) > 1:
            try:
                import pandas as pd
                df = pd.DataFrame({
                    'Score': orig_ai + adv_ai,
                    'Type': ['Original']*len(orig_ai) + ['Adversarial']*len(adv_ai)
                })
                sns.kdeplot(data=df, x='Score', hue='Type', ax=ax,
                           fill=True, alpha=0.5, linewidth=2,
                           palette={'Original': self.colors['original'],
                                   'Adversarial': self.colors['adversarial']})
            except Exception:
                ax.hist(orig_ai, bins=30, alpha=0.5, label='Original', color=self.colors['original'])
                ax.hist(adv_ai, bins=30, alpha=0.5, label='Adversarial', color=self.colors['adversarial'])
        
        ax.set_xlabel('Detection Score (higher = more likely AI)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title('Score Distribution: Original vs Adversarial', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        
        self._save(fig, 'score_distribution')
    
    def plot_roc_curve(self, orig, adv, labels, orig_auc, adv_auc):
        """ROC curves comparison."""
        fig, ax = plt.subplots(figsize=(7, 7))
        
        orig = np.array(orig, dtype=np.float64)
        adv = np.array(adv, dtype=np.float64)
        labels = np.array(labels, dtype=np.int32)
        
        # Mask out NaN samples
        mask = ~(np.isnan(orig) | np.isnan(adv))
        if not mask.all():
            print(f"    [plot_roc] Dropped {(~mask).sum()} NaN samples", flush=True)
            orig = orig[mask]
            adv = adv[mask]
            labels = labels[mask]
        
        if len(orig) < 2:
            print("    [plot_roc] Too few samples, skipping", flush=True)
            plt.close(fig)
            return
        
        fpr_o, tpr_o, _ = roc_curve(labels, orig)
        fpr_a, tpr_a, _ = roc_curve(labels, adv)
        
        ax.plot(fpr_o, tpr_o, color=self.colors['original'], linewidth=2,
               label=f'Original (AUC = {orig_auc:.3f})')
        ax.plot(fpr_a, tpr_a, color=self.colors['adversarial'], linewidth=2,
               label=f'Adversarial (AUC = {adv_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        
        self._save(fig, 'roc_curve')
    
    def plot_confusion_matrices(self, labels, orig_preds, adv_preds):
        """Side-by-side confusion matrices."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        for ax, preds, title in [(axes[0], orig_preds, 'Original'),
                                  (axes[1], adv_preds, 'Adversarial')]:
            cm = confusion_matrix(labels, preds, labels=[0, 1])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Human', 'AI'], yticklabels=['Human', 'AI'],
                       cbar=False)
            ax.set_xlabel('Predicted', fontsize=11)
            ax.set_ylabel('Actual', fontsize=11)
            ax.set_title(f'Confusion Matrix: {title}', fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        self._save(fig, 'confusion_matrix')
    
    def plot_escape_scatter(self, orig, adv, labels, escape_rate):
        """Scatter plot showing score shifts for AI samples."""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ai_idx = [i for i, l in enumerate(labels) if l == 1]
        x = [orig[i] for i in ai_idx]
        y = [adv[i] for i in ai_idx]
        
        # Color: escaped (y < threshold) vs not
        colors = [self.colors['escape'] if yi < 0.5 else self.colors['correct'] 
                  for yi in y]
        
        ax.scatter(x, y, c=colors, alpha=0.6, s=30)
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='y=x (no change)')
        
        # Shade escape zone
        ax.fill_between([0, 1], [0, 0], [0.5, 0.5], alpha=0.1, 
                        color=self.colors['escape'], label='Escape zone')
        
        ax.set_xlabel('Original Score', fontsize=12)
        ax.set_ylabel('Adversarial Score', fontsize=12)
        ax.set_title(f'Score Shift: Adversarial Attack Effect\nEscape Rate: {escape_rate:.1%}', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.set_xlim(min(x)-0.05, max(x)+0.05)
        ax.set_ylim(min(y)-0.05, max(y)+0.05)
        
        self._save(fig, 'scatter_escape')


# ============================================================
# Evaluator
# ============================================================

class AdversarialEvaluator:
    """Main evaluator class."""
    
    def __init__(self, detector_type: str, output_base: Path, formats: List[str],
                 max_samples: int = 0):
        self.detector = DetectorWrapper(detector_type)
        self.output_base = Path(output_base)
        self.formats = formats
        self.max_samples = max_samples  # 0 = all
    
    def evaluate_file(self, input_path: Path) -> Optional[EvaluationReport]:
        """Evaluate one attack JSON file."""
        print(f"\n{'='*60}")
        print(f"Evaluating: {input_path.name}")
        print(f"{'='*60}")
        
        # Load data
        with open(input_path, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        
        if not samples:
            print("  [WARN] Empty file, skipping.")
            return None
        
        # Extract fields
        attack_type = samples[0].get('attack_type', 'unknown')
        level = samples[0].get('level', 'unknown')
        
        # Filter changed samples
        changed = [s for s in samples if s.get('changed', True)]
        if not changed:
            changed = samples
        
        # Random subsample if needed
        if self.max_samples and len(changed) > self.max_samples:
            import random
            random.seed(42)
            changed = random.sample(changed, self.max_samples)
            print(f"  Subsampled {self.max_samples} from {len(samples)} (changed: filtered)")
        
        original_texts = [s.get('original_text', '') for s in changed]
        adversarial_texts = [s.get('adversarial_text', '') for s in changed]
        labels = [s.get('label', 0) for s in changed]
        
        n_samples = len(changed)
        n_human = labels.count(0)
        n_ai = labels.count(1)
        
        print(f"  Total in file: {len(samples)}, changed: {len(changed)}")
        print(f"  Evaluating: {n_samples} (human={n_human}, AI={n_ai})")
        print(f"  Attack: {attack_type} / {level}")
        
        # Detect all at once (each detector handles batching/OOM internally)
        print(f"  Detecting original {n_samples} texts...")
        orig_scores, orig_preds = self.detector.detect_batch(original_texts)
        print(f"  Detecting adversarial {n_samples} texts...")
        adv_scores, adv_preds = self.detector.detect_batch(adversarial_texts)
        
        # Compute metrics
        orig_metrics = compute_metrics(labels, orig_scores, orig_preds)
        adv_metrics = compute_metrics(labels, adv_scores, adv_preds)
        escape_rate = compute_escape_rate(orig_preds, adv_preds, labels)
        
        # Build report
        report = EvaluationReport(
            attack_type=attack_type,
            level=level,
            detector=self.detector.get_name(),
            n_samples=n_samples,
            n_human=n_human,
            n_ai=n_ai,
            original_accuracy=orig_metrics['accuracy'],
            original_precision_ai=orig_metrics['precision_ai'],
            original_recall_ai=orig_metrics['recall_ai'],
            original_f1_ai=orig_metrics['f1_ai'],
            original_auc=orig_metrics['auc'],
            adversarial_accuracy=adv_metrics['accuracy'],
            adversarial_precision_ai=adv_metrics['precision_ai'],
            adversarial_recall_ai=adv_metrics['recall_ai'],
            adversarial_f1_ai=adv_metrics['f1_ai'],
            adversarial_auc=adv_metrics['auc'],
            escape_rate=escape_rate,
            accuracy_drop=round(orig_metrics['accuracy'] - adv_metrics['accuracy'], 4),
            f1_drop=round(orig_metrics['f1_ai'] - adv_metrics['f1_ai'], 4),
            auc_drop=round(orig_metrics['auc'] - adv_metrics['auc'], 4),
            threshold=self.detector.threshold
        )
        
        # Print summary
        print(f"\n  Results:")
        print(f"    Original:  Acc={orig_metrics['accuracy']:.2%}  F1={orig_metrics['f1_ai']:.4f}  AUC={orig_metrics['auc']:.4f}")
        print(f"    Adversarial: Acc={adv_metrics['accuracy']:.2%}  F1={adv_metrics['f1_ai']:.4f}  AUC={adv_metrics['auc']:.4f}")
        print(f"    Escape Rate: {escape_rate:.2%}")
        print(f"    Drops: Acc={report.accuracy_drop:.2%}  F1={report.f1_drop:.4f}  AUC={report.auc_drop:.4f}")
        
        # Generate visualizations
        output_dir = self.output_base / f"{attack_type}_{level}"
        viz = Visualizer(output_dir, self.formats)
        viz.plot_all(orig_scores, adv_scores, labels, 
                    orig_metrics, adv_metrics, escape_rate)
        
        # Save reports
        self._save_reports(report, output_dir, samples, 
                          orig_scores, adv_scores, orig_preds, adv_preds, labels)
        
        return report
    
    def _save_reports(self, report: EvaluationReport, output_dir: Path,
                      samples, orig_scores, adv_scores, orig_preds, adv_preds, labels):
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # JSON report
        report_dict = report.to_dict()
        report_dict['per_sample'] = [
            {
                'id': i,
                'label': l,
                'original_score': round(os, 4),
                'adversarial_score': round(ads, 4),
                'original_pred': op,
                'adversarial_pred': ap,
                'escaped': (l == 1 and op == 1 and ap == 0)
            }
            for i, (l, os, ads, op, ap) in enumerate(
                zip(labels, orig_scores, adv_scores, orig_preds, adv_preds))
        ]
        
        with open(output_dir / 'report.json', 'w', encoding='utf-8') as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)
        
        # Markdown report
        md = self._format_md(report)
        with open(output_dir / 'report.md', 'w', encoding='utf-8') as f:
            f.write(md)
        
        print(f"  Reports saved to: {output_dir}")
    
    def _format_md(self, r: EvaluationReport) -> str:
        return f"""# Evaluation Report

## Attack Info
- **Type:** {r.attack_type}
- **Level:** {r.level}
- **Detector:** {r.detector}
- **Samples:** {r.n_samples} (Human: {r.n_human}, AI: {r.n_ai})

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | {r.original_accuracy:.2%} |
| Precision (AI) | {r.original_precision_ai:.4f} |
| Recall (AI) | {r.original_recall_ai:.4f} |
| F1 (AI) | {r.original_f1_ai:.4f} |
| AUC | {r.original_auc:.4f} |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | {r.adversarial_accuracy:.2%} |
| Precision (AI) | {r.adversarial_precision_ai:.4f} |
| Recall (AI) | {r.adversarial_recall_ai:.4f} |
| F1 (AI) | {r.adversarial_f1_ai:.4f} |
| AUC | {r.adversarial_auc:.4f} |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **{r.escape_rate:.2%}** |
| Accuracy Drop | {r.accuracy_drop:.2%} |
| F1 Drop | {r.f1_drop:.4f} |
| AUC Drop | {r.auc_drop:.4f} |

## Threshold
{r.threshold:.4f}
"""


# ============================================================
# Summary Heatmap
# ============================================================

def generate_heatmap(reports: List[EvaluationReport], output_base: Path, 
                     formats: List[str]):
    """Generate 4x3 heatmap for escape rates."""
    if not reports:
        return
    
    # Build matrix
    attack_types = ['char', 'word', 'sentence', 'llm']
    levels = ['low', 'medium', 'high']
    
    matrix = np.zeros((len(attack_types), len(levels)))
    count = np.zeros((len(attack_types), len(levels)))
    
    for r in reports:
        if r.attack_type in attack_types and r.level in levels:
            i = attack_types.index(r.attack_type)
            j = levels.index(r.level)
            matrix[i, j] = r.escape_rate
            count[i, j] = 1
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(matrix * 100, annot=True, fmt='.1f', cmap='RdYlGn_r',
               xticklabels=[l.upper() for l in levels],
               yticklabels=[t.upper() for t in attack_types],
               cbar_kws={'label': 'Escape Rate (%)'},
               ax=ax, vmin=0, vmax=100)
    
    ax.set_xlabel('Intensity', fontsize=12)
    ax.set_ylabel('Attack Type', fontsize=12)
    ax.set_title('Escape Rate by Attack Type and Intensity', 
                fontsize=14, fontweight='bold')
    
    output_dir = Path(output_base) / 'summary'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for fmt in formats:
        fig.savefig(output_dir / f'escape_heatmap.{fmt}', dpi=300, 
                   bbox_inches='tight', facecolor='white')
    
    plt.close(fig)
    print(f"\nHeatmap saved to: {output_dir}")
    
    # Save summary JSON/MD
    summary = {
        'attack_types': attack_types,
        'levels': levels,
        'escape_rates': {r.attack_type: {r.level: r.escape_rate} for r in reports},
        'reports': [r.to_dict() for r in reports]
    }
    
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # Markdown
    md = "# Evaluation Summary\n\n## Escape Rate Matrix\n\n"
    md += "| Attack Type | LOW | MEDIUM | HIGH |\n|-------------|-----|--------|------|\n"
    for at in attack_types:
        row = f"| **{at.upper()}** |"
        for lv in levels:
            val = next((r.escape_rate for r in reports 
                       if r.attack_type == at and r.level == lv), 0.0)
            row += f" {val:.1%} |"
        md += row + "\n"
    
    with open(output_dir / 'summary.md', 'w', encoding='utf-8') as f:
        f.write(md)


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Adversarial Sample Evaluator")
    parser.add_argument("--input", "-i", required=True, nargs="+",
                       help="Input JSON file(s)")
    parser.add_argument("--detector", "-d", default="roberta",
                       choices=["roberta", "gptzero", "binoculars"],
                       help="Detector to use")
    parser.add_argument("--output", "-o", default="eval_results",
                       help="Output directory")
    parser.add_argument("--formats", "-f", default="png",
                       help="Output formats (comma-separated: png,pdf,svg)")
    parser.add_argument("--samples", "-n", type=int, default=0,
                       help="Max samples per file (0=all, e.g. 1000)")
    
    args = parser.parse_args()
    
    formats = [f.strip() for f in args.formats.split(",")]
    output_base = Path(args.output)
    
    evaluator = AdversarialEvaluator(args.detector, output_base, formats,
                                      max_samples=args.samples)
    
    reports = []
    for input_path in args.input:
        path = Path(input_path)
        if not path.exists():
            print(f"[WARN] File not found: {path}")
            continue
        
        report = evaluator.evaluate_file(path)
        if report:
            reports.append(report)
    
    # Generate summary heatmap
    if len(reports) > 1:
        generate_heatmap(reports, output_base, formats)
    
    print(f"\n{'='*60}")
    print(f"Evaluation complete. {len(reports)} files processed.")
    print(f"Output: {output_base}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
