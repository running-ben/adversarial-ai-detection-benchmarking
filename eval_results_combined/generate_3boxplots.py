"""Generate 3 separate box plots (one per detector) showing confidence score
distributions across 4 attack types and 3 intensity levels."""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results_combined"

DETECTORS = [
    ('RoBERTa', r"C:\Users\44758\.qclaw\workspace\eval_results", '#e74c3c'),
    ('GPTZero', r"C:\Users\44758\.qclaw\workspace\eval_results_gptzero", '#3498db'),
    ('Binoculars', r"C:\Users\44758\.qclaw\workspace\eval_results_binoculars", '#2ecc71'),
]

ATTACK_TYPES = ['char', 'word', 'sentence', 'llm']
ATTACK_LABELS = ['CHAR', 'WORD', 'SENT', 'LLM']
LEVELS = ['low', 'medium', 'high']
LEVEL_LABELS = ['Low', 'Medium', 'High']
LEVEL_COLORS = ['#2ecc71', '#3498db', '#e74c3c']


def load_scores(base_dir, attack_type, level, label_filter=1):
    """Load adversarial detection scores for AI-generated samples (label=1)."""
    path = os.path.join(base_dir, f"{attack_type}_{level}", "report.json")
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    return [ps.get('adversarial_score', 0) for ps in r.get('per_sample', [])
            if ps.get('label', 1) == label_filter]


def plot_single_boxplot(det_name, det_dir, det_color):
    """Generate a single box plot for one detector."""
    # Collect all data
    all_data = {}
    for at in ATTACK_TYPES:
        for lv in LEVELS:
            scores = load_scores(det_dir, at, lv)
            all_data[(at, lv)] = scores

    # Check if any data exists
    has_data = any(len(v) > 0 for v in all_data.values())
    if not has_data:
        print(f"[SKIP] {det_name}: no data found")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    # Layout: 4 groups (attack types) × 3 boxes per group (levels)
    data_list = []
    positions = []
    colors = []
    tick_positions = []
    tick_labels = []

    group_width = 3.0
    box_width = 0.7
    group_gap = 1.0

    for at_idx, at in enumerate(ATTACK_TYPES):
        base_pos = at_idx * (group_width + group_gap)
        for lv_idx, lv in enumerate(LEVELS):
            scores = all_data.get((at, lv), [])
            if scores:
                pos = base_pos + lv_idx * box_width
                data_list.append(scores)
                positions.append(pos)
                colors.append(LEVEL_COLORS[lv_idx])

        # Center tick for this attack type
        tick_positions.append(base_pos + box_width)
        tick_labels.append(ATTACK_LABELS[at_idx])

    if not data_list:
        print(f"[SKIP] {det_name}: no score data")
        plt.close()
        return

    bp = ax.boxplot(data_list, positions=positions, patch_artist=True, widths=0.6,
                    showfliers=False,  # Hide outliers for cleaner look
                    medianprops=dict(color='black', linewidth=1.5))

    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=12, fontweight='bold')
    ax.set_ylabel('Detection Score (AI confidence)', fontsize=12)
    ax.set_title(f'{det_name} — Score Distribution by Attack Type & Intensity',
                fontsize=14, fontweight='bold')

    # Legend for levels
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=LEVEL_COLORS[i], alpha=0.6, label=LEVEL_LABELS[i])
                      for i in range(len(LEVELS))]
    ax.legend(handles=legend_patches, loc='upper right', fontsize=10)

    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(-0.5, max(positions) + 1.5)

    plt.tight_layout()
    fname = f"boxplot_{det_name.lower()}.png"
    out_path = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[{det_name}] Saved: {out_path}")
    return out_path


def main():
    print("Generating 3 separate box plots...\n")

    for det_name, det_dir, det_color in DETECTORS:
        if not os.path.exists(det_dir):
            print(f"[SKIP] {det_name}: directory not found ({det_dir})")
            continue
        plot_single_boxplot(det_name, det_dir, det_color)

    print("\n[Complete]")


if __name__ == '__main__':
    main()
