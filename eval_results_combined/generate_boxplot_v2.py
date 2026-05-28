"""Generate box plots with both RoBERTa and GPTZero detectors"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROBERTA_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results"
GPTZERO_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results_gptzero"
OUTPUT_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results_combined"

ATTACK_TYPES = ['char', 'word', 'sentence', 'llm']
LEVELS = ['low', 'medium', 'high']
LEVEL_LABELS = ['Low', 'Medium', 'High']
LEVEL_COLORS = ['#2ecc71', '#3498db', '#e74c3c']
DET_COLORS = {'RoBERTa': '#e74c3c', 'GPTZero': '#3498db'}

def load_scores(base_dir, attack_type, level):
    path = os.path.join(base_dir, f"{attack_type}_{level}", "report.json")
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    return [ps.get('adversarial_score', 0) for ps in r.get('per_sample', []) if ps.get('label', 1) == 1]

def plot_boxplot_by_attack():
    """Box plot: for each attack type, compare RoBERTa vs GPTZero across levels"""
    print("\n[Box Plot - By Attack Type]")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, at in enumerate(ATTACK_TYPES):
        ax = axes[idx]

        positions = []
        data = []
        labels = []
        colors = []
        tick_pos = []

        pos = 0
        for li, lv in enumerate(LEVELS):
            for det_name, det_dir in [('RoBERTa', ROBERTA_DIR), ('GPTZero', GPTZERO_DIR)]:
                scores = load_scores(det_dir, at, lv)
                if scores:
                    data.append(scores)
                    colors.append(DET_COLORS[det_name])
                    tick_pos.append(pos)
                    labels.append(f'{det_name}\n{LEVEL_LABELS[li]}')
                    pos += 1
            pos += 0.5  # gap between levels

        bp = ax.boxplot(data, positions=tick_pos, patch_artist=True, widths=0.6)
        for patch, c in zip(bp['boxes'], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.5)

        ax.set_xticks(tick_pos)
        ax.set_xticklabels(labels, fontsize=7, rotation=45, ha='right')
        ax.set_ylabel('Detection Score', fontsize=10)
        ax.set_title(f'{at.upper()} Attack', fontsize=12)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "boxplot_confidence.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

def plot_boxplot_by_level():
    """Box plot: for each level, compare all attack types across detectors"""
    print("\n[Box Plot - By Level]")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, lv in enumerate(LEVELS):
        ax = axes[idx]

        positions = []
        data = []
        colors = []
        tick_pos = []
        tick_labels = []

        pos = 0
        for at in ATTACK_TYPES:
            for det_name, det_dir in [('RoBERTa', ROBERTA_DIR), ('GPTZero', GPTZERO_DIR)]:
                scores = load_scores(det_dir, at, lv)
                if scores:
                    data.append(scores)
                    colors.append(DET_COLORS[det_name])
                    tick_pos.append(pos)
                    tick_labels.append(f'{at.upper()}\n{det_name}')
                    pos += 1
            pos += 0.5

        bp = ax.boxplot(data, positions=tick_pos, patch_artist=True, widths=0.6)
        for patch, c in zip(bp['boxes'], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.5)

        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, fontsize=6, rotation=45, ha='right')
        ax.set_ylabel('Detection Score', fontsize=10)
        ax.set_title(f'{LEVEL_LABELS[idx]} Intensity', fontsize=12)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "boxplot_by_level.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == '__main__':
    print("Regenerating box plots with both detectors...")
    plot_boxplot_by_attack()
    plot_boxplot_by_level()
    print("\n[Complete]")
