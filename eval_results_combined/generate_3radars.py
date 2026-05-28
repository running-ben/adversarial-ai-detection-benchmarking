"""Generate 3 separate radar charts (one per detector) showing escape rates
across 4 attack types and 3 intensity levels, with auto-scaled y-axis."""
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


def load_escape_rate(base_dir, attack_type, level):
    path = os.path.join(base_dir, f"{attack_type}_{level}", "report.json")
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    return r.get('escape_rate', 0) * 100


def load_all_escape_rates(det_dir):
    """Load all escape rates for a detector, return dict keyed by (attack, level)."""
    rates = {}
    for at in ATTACK_TYPES:
        for lv in LEVELS:
            val = load_escape_rate(det_dir, at, lv)
            rates[(at, lv)] = val if val is not None else 0
    return rates


def plot_single_radar(det_name, det_dir, det_color, rates):
    """Generate a single radar chart for one detector."""
    n_vars = len(ATTACK_TYPES)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    # Auto-scale: find max escape rate, round up to next 10%
    all_rates = [v for v in rates.values() if v is not None]
    max_rate = max(all_rates) if all_rates else 50
    y_max = int(np.ceil(max_rate / 10) * 10) + 5  # Add headroom
    y_max = max(y_max, 15)  # Minimum scale

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for idx, level in enumerate(LEVELS):
        escape_rates = [rates.get((at, level), 0) for at in ATTACK_TYPES]
        escape_rates += escape_rates[:1]  # Close

        ax.plot(angles, escape_rates, 'o-', linewidth=2.5, markersize=8,
                label=LEVEL_LABELS[idx], color=LEVEL_COLORS[idx])
        ax.fill(angles, escape_rates, alpha=0.12, color=LEVEL_COLORS[idx])

        # Annotate data points
        for i, (angle, rate) in enumerate(zip(angles[:-1], escape_rates[:-1])):
            if rate is not None and rate > 0:
                offset = 3
                ax.annotate(f'{rate:.1f}%',
                           xy=(angle, rate),
                           fontsize=9, fontweight='bold',
                           ha='center', va='bottom',
                           color=LEVEL_COLORS[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(ATTACK_LABELS, fontsize=13, fontweight='bold')
    ax.set_ylim(0, y_max)
    
    # Set y-tick labels
    n_ticks = min(6, y_max // 5)
    tick_vals = np.linspace(0, y_max, n_ticks + 1)
    ax.set_yticks(tick_vals)
    ax.set_yticklabels([f'{int(v)}%' for v in tick_vals], fontsize=8, color='gray')

    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), fontsize=11,
             framealpha=0.9, edgecolor='gray')
    ax.set_title(f'{det_name} — Escape Rate', fontsize=16, pad=25, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = f"radar_{det_name.lower()}.png"
    out_path = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[{det_name}] Saved: {out_path}  (y_max={y_max}%)")
    return out_path


def main():
    print("Generating 3 separate radar charts...\n")

    for det_name, det_dir, det_color in DETECTORS:
        if not os.path.exists(det_dir):
            print(f"[SKIP] {det_name}: directory not found ({det_dir})")
            continue

        rates = load_all_escape_rates(det_dir)
        
        # Check if any data was loaded
        has_data = any(v is not None and v > 0 for v in rates.values())
        if not has_data:
            print(f"[SKIP] {det_name}: no data found")
            continue

        # Print rates for reference
        print(f"\n{det_name} escape rates:")
        for lv in LEVELS:
            row = "  " + lv + ": "
            for at in ATTACK_TYPES:
                val = rates.get((at, lv), 0)
                row += f"{at}={val:.1f}%  "
            print(row)

        plot_single_radar(det_name, det_dir, det_color, rates)

    print("\n[Complete]")


if __name__ == '__main__':
    main()
