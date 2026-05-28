# -*- coding: utf-8 -*-
"""两张独立条形图：置信度跳变(Binoculars) / SDP — 各含 Orig Accuracy + ASR"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

layers = ['Char', 'Word', 'Sentence', 'LLM']
x = np.arange(len(layers))
w = 0.35

# ── Data ──
# Binoculars (from conf_shift: n_correct/total, n_escaped/n_correct)
bino_acc = [20.5, 21.5, 10.0, 18.5]
bino_asr = [61.0, 25.6, 20.0, 46.0]

# SDP (from sdp_defense_results.json)
sdp_acc = [65.5, 62.9, 82.4, 61.9]
sdp_asr = [0.9, 1.9, 2.7, 14.4]

# Colors
ACC_C = '#1f77b4'
ASR_C = '#d62728'

# ═══════════════════════════════════════
# Figure 1: Binoculars (Confidence Shift base)
# ═══════════════════════════════════════
fig1, ax1 = plt.subplots(figsize=(12, 6))
b1 = ax1.bar(x - w/2, bino_acc, w, label='Orig Accuracy', color=ACC_C, edgecolor='black', linewidth=1.2)
b2 = ax1.bar(x + w/2, bino_asr, w, label='ASR', color=ASR_C, edgecolor='black', linewidth=1.2)
ax1.set_ylabel('Rate (%)', fontsize=13)
ax1.set_title('Confidence Shift Defense (Binoculars) — Orig Accuracy vs ASR', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(layers, fontsize=13)
ax1.set_ylim(0, 85)
ax1.legend(fontsize=13, loc='upper right')
ax1.grid(axis='y', alpha=0.3)
for b in b1:
    h = b.get_height()
    ax1.text(b.get_x()+b.get_width()/2., h+1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color=ACC_C)
for b in b2:
    h = b.get_height()
    ax1.text(b.get_x()+b.get_width()/2., h+1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color=ASR_C)
ax1.text(0.5, -0.14, '(n=200 per layer | accuracy = correct/total | ASR = escaped/correct)',
         ha='center', fontsize=10, style='italic', color='gray', transform=ax1.transAxes)
ax1.text(0.98, 0.95, '⚠ Binoculars\nbaseline very low\n(10-22%)', transform=ax1.transAxes, fontsize=10, color='#888',
         ha='right', va='top', style='italic')
fig1.tight_layout(rect=[0, 0.05, 1, 1])
fig1.savefig('defense_experiments/chart_conf_shift.png', dpi=200, bbox_inches='tight')
print('OK: chart_conf_shift.png', flush=True)

# ═══════════════════════════════════════
# Figure 2: SDP
# ═══════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(12, 6))
c1 = ax2.bar(x - w/2, sdp_acc, w, label='Orig Accuracy', color=ACC_C, edgecolor='black', linewidth=1.2)
c2 = ax2.bar(x + w/2, sdp_asr, w, label='ASR', color=ASR_C, edgecolor='black', linewidth=1.2)
ax2.set_ylabel('Rate (%)', fontsize=13)
ax2.set_title('SDP Defense — Orig Accuracy vs ASR', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(layers, fontsize=13)
ax2.set_ylim(0, 100)
ax2.legend(fontsize=13, loc='upper right')
ax2.grid(axis='y', alpha=0.3)
for b in c1:
    h = b.get_height()
    ax2.text(b.get_x()+b.get_width()/2., h+1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color=ACC_C)
for b in c2:
    h = b.get_height()
    ax2.text(b.get_x()+b.get_width()/2., h+1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color=ASR_C)
# Stars on near-zero ASR
ax2.annotate('★ Nearly\n  Immune!', xy=(0.5, 62), xytext=(0.15, 72),
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.5),
             fontsize=11, color='#d62728', fontweight='bold', ha='center')
ax2.text(0.5, -0.14, '(n=200 per layer | SDP threshold=0.82 | bert-base-chinese)',
         ha='center', fontsize=10, style='italic', color='gray', transform=ax2.transAxes)
ax2.text(0.98, 0.95, '✓ Char/Word/Sentence\n  nearly immune\n  (ASR < 3%)', transform=ax2.transAxes, fontsize=10, color='#1f77b4',
         ha='right', va='top', fontweight='bold')
fig2.tight_layout(rect=[0, 0.05, 1, 1])
fig2.savefig('defense_experiments/chart_sdp.png', dpi=200, bbox_inches='tight')
print('OK: chart_sdp.png', flush=True)

plt.close('all')
print('Done.', flush=True)