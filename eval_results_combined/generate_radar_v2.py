"""Generate radar chart with both RoBERTa and GPTZero detectors"""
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

COLORS = {'low': '#2ecc71', 'medium': '#3498db', 'high': '#e74c3c'}

def load_escape_rate(base_dir, attack_type, level):
    path = os.path.join(base_dir, f"{attack_type}_{level}", "report.json")
    if not os.path.exists(path):
        return 0
    with open(path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    return r.get('escape_rate', 0) * 100

def plot_radar_comparison():
    """Radar chart comparing RoBERTa vs GPTZero escape rates"""
    print("\n[Radar Chart - RoBERTa vs GPTZero]")

    n_vars = len(ATTACK_TYPES)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw=dict(polar=True))

    for idx, level in enumerate(LEVELS):
        ax = axes[idx]

        # RoBERTa
        roberta_rates = [load_escape_rate(ROBERTA_DIR, at, level) for at in ATTACK_TYPES]
        roberta_rates += roberta_rates[:1]

        # GPTZero
        gptzero_rates = [load_escape_rate(GPTZERO_DIR, at, level) for at in ATTACK_TYPES]
        gptzero_rates += gptzero_rates[:1]

        ax.plot(angles, roberta_rates, 'o-', linewidth=2.5, label='RoBERTa', color='#e74c3c')
        ax.fill(angles, roberta_rates, alpha=0.1, color='#e74c3c')
        ax.plot(angles, gptzero_rates, 's-', linewidth=2.5, label='GPTZero', color='#3498db')
        ax.fill(angles, gptzero_rates, alpha=0.1, color='#3498db')

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([at.upper() for at in ATTACK_TYPES], fontsize=11)
        ax.set_ylim(0, 70)
        ax.set_yticks([10, 20, 30, 40, 50, 60, 70])
        ax.set_yticklabels(['10%', '20%', '30%', '40%', '50%', '60%', '70%'], fontsize=8)
        ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=9)
        ax.set_title(f'{LEVEL_LABELS[idx]} Intensity', fontsize=13, pad=15)
        ax.grid(True)

    fig.suptitle('Escape Rate: RoBERTa vs GPTZero', fontsize=16, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "radar_escape_rates.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

def plot_radar_single():
    """Radar chart with all 3 levels overlaid (both detectors)"""
    print("\n[Radar Chart - All Levels Overlay]")

    n_vars = len(ATTACK_TYPES)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), subplot_kw=dict(polar=True))

    detectors = [('RoBERTa', ROBERTA_DIR, '#e74c3c'), ('GPTZero', GPTZERO_DIR, '#3498db')]

    for ax_idx, (det_name, det_dir, det_color) in enumerate(detectors):
        ax = axes[ax_idx]

        for level in LEVELS:
            rates = [load_escape_rate(det_dir, at, level) for at in ATTACK_TYPES]
            rates += rates[:1]

            ax.plot(angles, rates, 'o-', linewidth=2.5,
                    label=LEVEL_LABELS[LEVELS.index(level)], color=COLORS[level])
            ax.fill(angles, rates, alpha=0.1, color=COLORS[level])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([at.upper() for at in ATTACK_TYPES], fontsize=12)
        ax.set_ylim(0, 70)
        ax.set_yticks([10, 20, 30, 40, 50, 60, 70])
        ax.set_yticklabels(['10%', '20%', '30%', '40%', '50%', '60%', '70%'], fontsize=8)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.15), fontsize=10)
        ax.set_title(det_name, fontsize=14, pad=15)
        ax.grid(True)

    fig.suptitle('Escape Rate by Attack Type & Intensity', fontsize=16, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "radar_escape_by_detector.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == '__main__':
    print("Regenerating radar charts...")
    plot_radar_comparison()
    plot_radar_single()
    print("\n[Complete]")
