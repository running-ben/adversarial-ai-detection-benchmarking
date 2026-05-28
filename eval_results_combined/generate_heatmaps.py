"""Generate heatmap and multi-detector comparison"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Base directories for each detector
DETECTOR_DIRS = {
    'RoBERTa': r"C:\Users\44758\.qclaw\workspace\eval_results",
    'GPTZero': r"C:\Users\44758\.qclaw\workspace\eval_results_gptzero"
}
OUTPUT_DIR = r"C:\Users\44758\.qclaw\workspace\eval_results_combined"

ATTACK_TYPES = ['char', 'word', 'sentence', 'llm']
LEVELS = ['low', 'medium', 'high']

def load_escape_rates(detector_name):
    """Load escape rates for all attack/level combinations"""
    base_dir = DETECTOR_DIRS.get(detector_name)
    if not base_dir or not os.path.exists(base_dir):
        print(f"Missing dir: {base_dir}")
        return None
    
    matrix = np.zeros((len(ATTACK_TYPES), len(LEVELS)))
    
    for i, at in enumerate(ATTACK_TYPES):
        for j, lv in enumerate(LEVELS):
            path = os.path.join(base_dir, f"{at}_{lv}", "report.json")
            if os.path.exists(path):
                with open(path, 'r') as f:
                    data = json.load(f)
                    matrix[i, j] = data.get('escape_rate', 0) * 100  # Convert to %
    
    return matrix

def plot_heatmaps():
    """Create heatmaps for each detector"""
    print("\n[Heatmaps]")
    
    n_detectors = len([d for d in DETECTOR_DIRS.values() if os.path.exists(d)])
    
    if n_detectors == 0:
        print("No detector directories found!")
        return
    
    fig, axes = plt.subplots(1, n_detectors, figsize=(6 * n_detectors, 5))
    if n_detectors == 1:
        axes = [axes]
    
    for idx, (detector_name, base_dir) in enumerate(DETECTOR_DIRS.items()):
        if not os.path.exists(base_dir):
            continue
        
        matrix = load_escape_rates(detector_name)
        if matrix is None:
            continue
        
        ax = axes[idx]
        sns.heatmap(matrix, annot=True, fmt='.1f', cmap='YlOrRd',
                   xticklabels=LEVELS, yticklabels=ATTACK_TYPES,
                   ax=ax, cbar_kws={'label': 'Escape Rate (%)'})
        ax.set_title(f'{detector_name} - Escape Rate (%)', fontsize=12)
        ax.set_xlabel('Level')
        ax.set_ylabel('Attack Type')
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "escape_heatmaps.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

def plotDetectorComparison():
    """Compare all detectors in one heatmap"""
    print("\n[Detector Comparison Heatmap]")
    
    all_data = {}
    for detector_name, base_dir in DETECTOR_DIRS.items():
        if os.path.exists(base_dir):
            all_data[detector_name] = load_escape_rates(detector_name)
    
    if not all_data:
        print("No data found!")
        return
    
    fig, axes = plt.subplots(1, len(all_data), figsize=(5 * len(all_data), 4))
    if len(all_data) == 1:
        axes = [axes]
    
    for idx, (detector_name, matrix) in enumerate(all_data.items()):
        ax = axes[idx]
        sns.heatmap(matrix, annot=True, fmt='.1f', cmap='YlOrRd',
                   xticklabels=LEVELS, yticklabels=ATTACK_TYPES,
                   ax=ax, cbar_kws={'label': 'Escape Rate (%)'})
        ax.set_title(f'{detector_name}', fontsize=12)
        ax.set_xlabel('Level')
        ax.set_ylabel('Attack Type')
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "detector_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == '__main__':
    print("Generating heatmaps...")
    plotDetectorComparison()
    print("\n[Complete]")