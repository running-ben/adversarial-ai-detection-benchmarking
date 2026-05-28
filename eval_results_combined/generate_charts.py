"""Generate radar chart and box plot for escape rate and confidence distribution"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

BASE_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results"
OUTPUT_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results_combined"

ATTACK_TYPES = ['char', 'word', 'sentence', 'llm']
LEVELS = ['low', 'medium', 'high']
LEVEL_LABELS = ['Low', 'Medium', 'High']

COLORS = {'low': '#2ecc71', 'medium': '#3498db', 'high': '#e74c3c'}

def load_report_json(attack_type, level):
    path = os.path.join(BASE_DIR, f"{attack_type}_{level}", "report.json")
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_all_scores():
    """Load all per-sample scores grouped by attack type and level"""
    data = {at: {lv: [] for lv in LEVELS} for at in ATTACK_TYPES}
    
    for at in ATTACK_TYPES:
        for lv in LEVELS:
            report = load_report_json(at, lv)
            if report and 'per_sample' in report:
                for ps in report['per_sample']:
                    data[at][lv].append({
                        'score': ps.get('adversarial_score', 0),
                        'label': ps.get('label', 0)
                    })
    return data

def plot_radar_chart():
    """Radar chart: escape rates for each attack type across levels"""
    print("\n[Radar Chart]")
    
    # Data: for each attack type, escape rates at each level
    labels = ATTACK_TYPES
    n_vars = len(labels)
    
    # Compute angles for radar chart
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]  # Close the circle
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    for level in LEVELS:
        escape_rates = []
        for at in ATTACK_TYPES:
            report = load_report_json(at, level)
            if report:
                escape_rates.append(report.get('escape_rate', 0) * 100)
            else:
                escape_rates.append(0)
        escape_rates += escape_rates[:1]  # Close
        
        ax.plot(angles, escape_rates, 'o-', linewidth=2, 
               label=LEVEL_LABELS[LEVELS.index(level)], color=COLORS[level])
        ax.fill(angles, escape_rates, alpha=0.15, color=COLORS[level])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([at.upper() for at in ATTACK_TYPES], fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Escape Rate (%)', fontsize=10, labelpad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax.set_title('Escape Rate by Attack Type and Intensity', fontsize=14, pad=20)
    ax.grid(True)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "radar_escape_rates.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

def plot_boxplot():
    """Box plot: score distribution by attack type and level"""
    print("\n[Box Plot - Confidence Distribution]")
    
    scores_data = load_all_scores()
    
    # Prepare data for seaborn boxplot
    plot_data = []
    for at in ATTACK_TYPES:
        for lv in LEVELS:
            for item in scores_data[at][lv]:
                plot_data.append({
                    'Attack': at.upper(),
                    'Level': LEVEL_LABELS[LEVELS.index(lv)],
                    'Score': item['score'],
                    'Label': 'AI' if item['label'] == 1 else 'Human'
                })
    
    if not plot_data:
        print("No data to plot!")
        return
    
    # Convert to dataframe-like structure
    attacks = [d['Attack'] for d in plot_data]
    levels = [d['Level'] for d in plot_data]
    scores = [d['Score'] for d in plot_data]
    labels = [d['Label'] for d in plot_data]
    
    # Create 2x2 subplots: one for each attack type
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, at in enumerate(ATTACK_TYPES):
        ax = axes[idx]
        
        # Filter data for this attack type
        mask = [a == at.upper() for a in attacks]
        
        data_by_level = {}
        for lv in LEVEL_LABELS:
            level_scores = [scores[i] for i, (a, l) in enumerate(zip(attacks, levels)) if a == at.upper() and l == lv]
            if level_scores:
                data_by_level[lv] = level_scores
        
        # Create box plot
        positions = range(len(LEVEL_LABELS))
        box_data = [data_by_level.get(lv, []) for lv in LEVEL_LABELS]
        
        bp = ax.boxplot(box_data, positions=positions, patch_artist=True)
        
        for patch, lv in zip(bp['boxes'], LEVEL_LABELS):
            patch.set_facecolor(COLORS[lv.lower()])
            patch.set_alpha(0.6)
        
        ax.set_xticks(positions)
        ax.set_xticklabels(LEVEL_LABELS)
        ax.set_xlabel('Level', fontsize=10)
        ax.set_ylabel('Detection Score', fontsize=10)
        ax.set_title(f'{at.upper()} Attack - Score Distribution', fontsize=12)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "boxplot_confidence.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

def plot_boxplot_grouped():
    """Alternative box plot: grouped by level (comparing all attack types)"""
    print("\n[Box Plot - Grouped by Level]")
    
    scores_data = load_all_scores()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, level in enumerate(LEVELS):
        ax = axes[idx]
        
        data_by_attack = {}
        for at in ATTACK_TYPES:
            at_scores = [item['score'] for item in scores_data[at][level]]
            if at_scores:
                data_by_attack[at.upper()] = at_scores
        
        positions = range(len(ATTACK_TYPES))
        box_data = [data_by_attack.get(at.upper(), []) for at in ATTACK_TYPES]
        
        bp = ax.boxplot(box_data, positions=positions, patch_artist=True)
        
        for patch in bp['boxes']:
            patch.set_facecolor('#3498db')
            patch.set_alpha(0.6)
        
        ax.set_xticks(positions)
        ax.set_xticklabels([at.upper() for at in ATTACK_TYPES])
        ax.set_xlabel('Attack Type', fontsize=10)
        ax.set_ylabel('Detection Score', fontsize=10)
        ax.set_title(f'{LEVEL_LABELS[idx]} Intensity', fontsize=12)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "boxplot_by_level.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == '__main__':
    print("Generating additional charts...")
    plot_radar_chart()
    plot_boxplot()
    plot_boxplot_grouped()
    print("\n[Complete]")