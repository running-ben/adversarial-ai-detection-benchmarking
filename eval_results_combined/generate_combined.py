"""Generate combined visualizations for each attack type (low/medium/high on same plot)"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc

BASE_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results"
OUTPUT_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results_combined"

ATTACK_TYPES = ['char', 'word', 'sentence', 'llm']
LEVELS = ['low', 'medium', 'high']

COLORS = {'low': '#2ecc71', 'medium': '#3498db', 'high': '#e74c3c'}
LEVEL_LABELS = {'low': 'Low', 'medium': 'Medium', 'high': 'High'}

def load_report_json(attack_type, level):
    """Load report.json from each subdirectory"""
    path = os.path.join(BASE_DIR, f"{attack_type}_{level}", "report.json")
    if not os.path.exists(path):
        print(f"Missing: {path}")
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_scores(attack_type, level):
    """Load per-sample scores for ROC curve"""
    report = load_report_json(attack_type, level)
    if not report or 'per_sample' not in report:
        return None, None
    
    scores = []
    labels = []
    for ps in report.get('per_sample', []):
        scores.append(ps['adversarial_score'])
        labels.append(ps['label'])
    
    return np.array(scores), np.array(labels)

def plot_combined_roc():
    """ROC curves: 4 attack types x 3 levels = 12 curves"""
    print("\n[ROC Curves]")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, attack_type in enumerate(ATTACK_TYPES):
        ax = axes[idx]
        
        for level in LEVELS:
            scores, labels = load_scores(attack_type, level)
            if scores is None:
                continue
            
            # Compute ROC
            fpr, tpr, _ = roc_curve(labels, scores)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, color=COLORS[level], lw=2, 
                   label=f"{LEVEL_LABELS[level]} (AUC={roc_auc:.3f})")
        
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=10)
        ax.set_ylabel('True Positive Rate', fontsize=10)
        ax.set_title(f'{attack_type.upper()} Attack - ROC Curve', fontsize=12)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "roc_curves_combined.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

def plot_combined_score_distribution():
    """Score distributions: 4 attack types x 3 levels - from per_sample data"""
    print("\n[Score Distributions]")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, attack_type in enumerate(ATTACK_TYPES):
        ax = axes[idx]
        
        for level in LEVELS:
            scores, labels = load_scores(attack_type, level)
            if scores is None:
                continue
            
            # Compute histogram from per-sample data
            ai_scores = scores[labels == 1]
            human_scores = scores[labels == 0]
            
            ax.hist(human_scores, bins=30, alpha=0.6, color=COLORS[level], 
                   label=f'{LEVEL_LABELS[level]} Human', hatch='//')
            ax.hist(ai_scores, bins=30, alpha=0.9, color=COLORS[level], 
                   label=f'{LEVEL_LABELS[level]} AI')
        
        ax.set_xlabel('Detection Score', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.set_title(f'{attack_type.upper()} Attack - Score Distribution', fontsize=12)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "score_distributions_combined.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

def create_summary_table():
    """Create combined summary table"""
    print("\n[Summary Table]")
    
    summary = []
    summary.append("Attack Type,Level,Accuracy,Precision,Recall,F1,AUC,Escape Rate")
    
    for attack_type in ATTACK_TYPES:
        for level in LEVELS:
            report = load_report_json(attack_type, level)
            if not report:
                continue
            
            row = f"{attack_type},{level},"
            row += f"{report.get('adversarial_accuracy', 0):.3f},"
            row += f"{report.get('adversarial_precision_ai', 0):.3f},"
            row += f"{report.get('adversarial_recall_ai', 0):.3f},"
            row += f"{report.get('adversarial_f1_ai', 0):.3f},"
            row += f"{report.get('adversarial_auc', 0):.3f},"
            row += f"{report.get('escape_rate', 0):.3f}"
            summary.append(row)
    
    out_path = os.path.join(OUTPUT_DIR, "summary.csv")
    with open(out_path, 'w') as f:
        f.write('\n'.join(summary))
    print(f"Saved: {out_path}")
    
    return '\n'.join(summary)

if __name__ == '__main__':
    print("Generating combined visualizations...")
    print(f"Input: {BASE_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    
    plot_combined_roc()
    plot_combined_score_distribution()
    table = create_summary_table()
    
    print("\n[Complete]")
    print(table)