# -*- coding: utf-8 -*-
"""三防御策略对比可视化"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

layers = ['Char', 'Word', 'Sentence', 'LLM']
x = np.arange(len(layers))
w = 0.35

binoc_asr = [61.0, 25.6, 20.0, 46.0]
sdp_asr   = [0.9, 1.9, 2.7, 14.4]
shift_1s  = [75.6, 32.6, 55.0, 37.8]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1.2, 1]})

# ═══ Left: SDP vs Binoculars ASR ═══
bars1 = ax1.bar(x - w/2, binoc_asr, w, label='Binoculars', color='#d62728', edgecolor='black', linewidth=1)
bars2 = ax1.bar(x + w/2, sdp_asr, w, label='SDP', color='#1f77b4', edgecolor='black', linewidth=1)
ax1.set_ylabel('ASR (%)', fontsize=13)
ax1.set_title('Attack Success Rate: SDP vs Binoculars', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(layers, fontsize=12)
ax1.set_ylim(0, 80)
ax1.legend(fontsize=12, loc='upper right')
ax1.grid(axis='y', alpha=0.3)
for b in bars1:
    h = b.get_height()
    ax1.text(b.get_x()+b.get_width()/2., h+1.5, f'{h:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
for b in bars2:
    h = b.get_height()
    ax1.text(b.get_x()+b.get_width()/2., h+1.5, f'{h:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1f77b4')
ax1.annotate('SDP: nearly immune!', xy=(0.175, 0.06), xytext=(0.3, 55),
             arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=2),
             fontsize=11, color='#1f77b4', fontweight='bold', transform=ax1.transAxes)
ax1.annotate('Binoculars\ncollapses on Char', xy=(0.08, 0.78), xytext=(0.22, 68),
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=2),
             fontsize=11, color='#d62728', fontweight='bold', transform=ax1.transAxes)

# ═══ Right: Effectiveness Heatmap ═══
strategies = ['Input\nSanitize', 'Conf.\nShift', 'SDP']
effectiveness = np.array([
    [23.0, 75.6, 99.1],   # char
    [0,    32.6, 98.1],   # word
    [0,    55.0, 97.3],   # sentence
    [0,    37.8, 85.6],   # llm
])
im = ax2.imshow(effectiveness, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
ax2.set_xticks(np.arange(len(strategies)))
ax2.set_yticks(np.arange(len(layers)))
ax2.set_xticklabels(strategies, fontsize=12)
ax2.set_yticklabels(layers, fontsize=12)
for i in range(4):
    for j in range(3):
        v = effectiveness[i][j]
        c = 'white' if v > 55 else 'black'
        t = f'{v:.0f}%' if v > 0 else 'N/A'
        ax2.text(j, i, t, ha='center', va='center', fontsize=12, fontweight='bold', color=c)
ax2.set_title('Defense Effectiveness Matrix', fontsize=14, fontweight='bold')
cbar = fig.colorbar(im, ax=ax2, shrink=0.8)
cbar.set_label('Effectiveness (%)', fontsize=11)
fig.text(0.5, 0.01,
         'Input Sanitize: ZWC ASR reduction (char only) | Conf. Shift: 1σ alert rate | SDP: 100% - ASR',
         ha='center', fontsize=10, style='italic', color='gray')

plt.tight_layout(rect=[0, 0.04, 1, 1])
out = 'defense_experiments/defense_comparison_chart.png'
plt.savefig(out, dpi=200, bbox_inches='tight')
print(f'OK: {out}')