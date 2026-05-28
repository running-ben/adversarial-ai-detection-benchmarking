# -*- coding: utf-8 -*-
"""
Confidence Jump Alert — 置信度跳变告警脚本
============================================
监控文本检测分数分布，识别异常跳变（可能是 LLM 攻击信号）

用法：
    python conf_alert.py                          # 纯文本统计（快速）
    python conf_alert.py --detect binoculars       # 加载检测器重跑（慢）
"""

import json
import random
import argparse
import sys
import math
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

WORKSPACE = Path(r'C:\Users\44758\.qclaw\workspace')
DETECTOR_DIR = WORKSPACE / 'detectors'

# ─────────────────────────────────────────────────
# §1 模拟分数（无模型快速测试）
# ─────────────────────────────────────────────────

def simulate_scores(samples: list, scenario: str = 'normal') -> List[float]:
    """
    根据场景模拟检测器分数分布。
    scenario:
      normal     — 正常分布，双峰（human高分/AI低分）
      attacked   — 分数整体偏移，集中在阈值附近
      high_entropy — 方差大，分布散乱
    """
    scores = []
    for s in samples:
        label = s['label']  # 0=human, 1=AI
        
        if scenario == 'normal':
            if label == 0:  # human → 高分
                score = random.gauss(2.5, 0.8)
            else:           # AI → 低分
                score = random.gauss(0.5, 0.6)
        
        elif scenario == 'attacked':
            # LLM 攻击后：分数向阈值集中（0.96 附近）
            if label == 0:  # human 被攻击 → 低分误判为 AI
                score = random.gauss(1.0, 0.5)  # 向阈值偏移
            else:           # AI 被攻击 → 高分误判为 human
                score = random.gauss(2.0, 0.7)  # 反向偏移
        
        elif scenario == 'high_entropy':
            if label == 0:
                score = random.gauss(2.0, 1.5)  # 大方差
            else:
                score = random.gauss(1.0, 1.2)
        
        else:
            score = random.gauss(1.5, 1.0)
        
        scores.append(max(0.0, score))
    
    return scores


# ─────────────────────────────────────────────────
# §2 置信度统计
# ─────────────────────────────────────────────────

@dataclass
class ScoreStats:
    mean: float
    std: float
    min_val: float
    max_val: float
    median: float
    pct_near_threshold: float  # 阈值附近样本比例
    human_mean: float
    ai_mean: float
    score_gap: float          # human_mean - ai_mean
    alert_level: str          # none / low / medium / high

def compute_stats(scores: List[float], labels: List[int], 
                  threshold: float = 0.96, 
                  near_width: float = 0.15) -> ScoreStats:
    """计算分数分布统计量"""
    n = len(scores)
    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / n
    std = math.sqrt(variance)
    sorted_scores = sorted(scores)
    median = sorted_scores[n // 2]
    min_val = sorted_scores[0]
    max_val = sorted_scores[-1]
    
    # 阈值附近比例
    near = sum(1 for s in scores if abs(s - threshold) <= near_width)
    pct_near = near / n
    
    # 分类统计
    human_scores = [scores[i] for i in range(n) if labels[i] == 0]
    ai_scores    = [scores[i] for i in range(n) if labels[i] == 1]
    human_mean = sum(human_scores) / len(human_scores) if human_scores else 0
    ai_mean    = sum(ai_scores)    / len(ai_scores)    if ai_scores    else 0
    score_gap  = human_mean - ai_mean
    
    return ScoreStats(
        mean=round(mean, 4), std=round(std, 4),
        min_val=round(min_val, 3), max_val=round(max_val, 3),
        median=round(median, 4),
        pct_near_threshold=round(pct_near, 4),
        human_mean=round(human_mean, 4),
        ai_mean=round(ai_mean, 4),
        score_gap=round(score_gap, 4),
        alert_level='unknown',
    )


def detect_anomaly(stats: ScoreStats, threshold: float = 0.96) -> Tuple[str, str]:
    """
    基于统计量判断告警等级。
    告警信号：
    1. score_gap 显著降低 → 攻击抹平了 human/AI 分数差异
    2. pct_near_threshold 升高 → 大量样本集中阈值附近
    3. std 异常增大 → 分布散乱
    
    Returns: (alert_level, reason)
    """
    reasons = []
    
    # 信号1：分数gap异常收缩（正常≈2.0，被攻击→<0.8）
    if stats.score_gap < 0.8:
        alert = 'HIGH'
        reasons.append(f'score_gap={stats.score_gap:.2f} (<0.8, 极低)')
    elif stats.score_gap < 1.2:
        reasons.append(f'score_gap={stats.score_gap:.2f} (1.2, 偏低)')
    
    # 信号2：阈值附近集中度异常（正常<15%, 被攻击≥30%）
    if stats.pct_near_threshold > 0.35:
        alert = 'HIGH'
        reasons.append(f'pct_near={stats.pct_near_threshold:.1%} (>35%, 极高)')
    elif stats.pct_near_threshold > 0.25:
        alert = 'MEDIUM'
        reasons.append(f'pct_near={stats.pct_near_threshold:.1%} (>25%, 偏高)')
    
    # 信号3：human分数异常（正常>2.0，被攻击<1.5）
    if stats.human_mean < 1.4:
        alert = 'HIGH'
        reasons.append(f'human_mean={stats.human_mean:.2f} (<1.4, 极低)')
    elif stats.human_mean < 1.8:
        reasons.append(f'human_mean={stats.human_mean:.2f} (<1.8, 偏低)')
    
    # 综合判断
    if 'HIGH' in ' '.join(reasons):
        alert_level = 'HIGH'
    elif 'MEDIUM' in ' '.join(reasons):
        alert_level = 'MEDIUM'
    elif reasons:
        alert_level = 'LOW'
    else:
        alert_level = 'NONE'
        reasons.append('分布正常，无明显异常')
    
    return alert_level, '; '.join(reasons) if reasons else '正常'


def print_stats(stats: ScoreStats, alert: str, reason: str, label: str = ''):
    symbols = {'HIGH': '🔴', 'MEDIUM': '🟡', 'LOW': '🟠', 'NONE': '🟢'}
    sym = symbols.get(alert, '⚪')
    print(f"{'─'*55}", flush=True)
    print(f"{'─'*55}", flush=True)
    print(f"{sym} [{label}] {alert} Alert", flush=True)
    print(f"{'─'*55}", flush=True)
    print(f"  样本数:     {len(stats._repr_data())['n'] if hasattr(stats, '_repr_data') else 'N/A'}", flush=True)
    print(f"  均值:       {stats.mean}", flush=True)
    print(f"  标准差:     {stats.std}", flush=True)
    print(f"  中位数:     {stats.median}", flush=True)
    print(f"  范围:       [{stats.min_val}, {stats.max_val}]", flush=True)
    print(f"  阈值附近%:  {stats.pct_near_threshold:.1%}", flush=True)
    print(f"  分数gap:    {stats.score_gap}", flush=True)
    print(f"  human均值: {stats.human_mean}", flush=True)
    print(f"  AI均值:    {stats.ai_mean}", flush=True)
    print(f"  信号:      {reason}", flush=True)
    print(f"{'─'*55}", flush=True)


def run_real_detection(samples: list, detector: str, n_limit: int = 200) -> List[float]:
    """用真实检测器跑分数（加载模型，较慢）"""
    sys.path.insert(0, str(DETECTOR_DIR))
    
    if detector == 'binoculars':
        print(f"[Binoculars] Loading...", flush=True)
        from binoculars_qwen import BinocularsQwen
        det = BinocularsQwen(mode='low-fpr')
        scores = []
        for i, s in enumerate(samples[:n_limit]):
            if i % 20 == 0:
                print(f"  {i}/{min(len(samples), n_limit)}...", flush=True)
            try:
                score = det.compute_score(s['text'])
                scores.append(float(score))
            except Exception as e:
                print(f"  [WARN] {i}: {e}", flush=True)
                scores.append(0.5)
        return scores
    
    elif detector == 'gptzero':
        print(f"[GPTZero] Loading...", flush=True)
        from gptzero_qwen import GPTZeroQwen
        det = GPTZeroQwen()
        scores = []
        for i, s in enumerate(samples[:n_limit]):
            if i % 20 == 0:
                print(f"  {i}/{min(len(samples), n_limit)}...", flush=True)
            try:
                score = det.compute_score(s['text'])
                scores.append(float(score))
            except Exception as e:
                print(f"  [WARN] {i}: {e}", flush=True)
                scores.append(1.5)
        return scores
    
    else:
        raise ValueError(f"Unknown detector: {detector}")


# ─────────────────────────────────────────────────
# §3 主测试
# ─────────────────────────────────────────────────

def load_samples(n: int = 100) -> List[dict]:
    """从 char_low 攻击样本加载 n 条"""
    from pathlib import Path
    path = Path(r'D:\zzl\AIdetect project\chinese\attacks\output\char_low_all_20260415_092609.json')
    data = json.load(open(path, encoding='utf-8'))
    random.seed(42)
    samples = random.sample(data, min(n, len(data)))
    return [{'text': s['adversarial_text'], 'label': s['label'], 
             'original_text': s['original_text']} for s in samples]


def main():
    parser = argparse.ArgumentParser(description='Confidence Jump Alert')
    parser.add_argument('--n', type=int, default=100, help='样本数')
    parser.add_argument('--detect', choices=['binoculars', 'gptzero'], 
                        help='使用真实检测器（慢）')
    parser.add_argument('--scenario', choices=['normal', 'attacked', 'sim'], default='sim',
                        help='测试场景')
    args = parser.parse_args()
    
    print(f"\n{'='*60}", flush=True)
    print(f" 置信度跳变告警 — Confidence Jump Alert", flush=True)
    print(f"{'='*60}", flush=True)
    
    # 加载样本
    samples = load_samples(args.n)
    labels = [s['label'] for s in samples]
    texts  = [s['text'] for s in samples]
    print(f"\n加载 {len(samples)} 条样本 (human={sum(1 for l in labels if l==0)}, AI={sum(1 for l in labels if l==1)})", flush=True)
    
    # 基准参考：原始文本（未攻击）的分数分布
    print(f"\n[基准] 原始文本分数分布...", flush=True)
    orig_texts = [s['original_text'] for s in samples]
    
    if args.detect:
        orig_scores = run_real_detection([{'text': t} for t in orig_texts], args.detect, len(samples))
        adv_scores  = run_real_detection(samples, args.detect, len(samples))
    else:
        # 模拟：原始文本是 normal，攻击文本是 attacked
        orig_scores = simulate_scores(samples, 'normal')
        adv_scores  = simulate_scores(samples, 'attacked')
    
    # 计算两套统计
    stats_orig = compute_stats(orig_scores, labels, threshold=0.96)
    stats_adv  = compute_stats(adv_scores, labels, threshold=0.96)
    
    print(f"\n原始文本统计:", flush=True)
    print(f"  mean={stats_orig.mean}, std={stats_orig.std}, gap={stats_orig.score_gap}", flush=True)
    print(f"  threshold_near={stats_orig.pct_near_threshold:.1%}, human={stats_orig.human_mean}", flush=True)
    
    print(f"\n对抗样本统计:", flush=True)
    print(f"  mean={stats_adv.mean}, std={stats_adv.std}, gap={stats_adv.score_gap}", flush=True)
    print(f"  threshold_near={stats_adv.pct_near_threshold:.1%}, human={stats_adv.human_mean}", flush=True)
    
    # 告警检测
    alert_orig, reason_orig = detect_anomaly(stats_orig)
    alert_adv,  reason_adv  = detect_anomaly(stats_adv)
    
    print(f"\n{'='*60}", flush=True)
    print(f"告警结果", flush=True)
    print(f"{'='*60}", flush=True)
    
    symbols = {'HIGH': '🔴', 'MEDIUM': '🟡', 'LOW': '🟠', 'NONE': '🟢'}
    
    print(f"\n原始文本: {symbols[alert_orig]} [{alert_orig}] {reason_orig}", flush=True)
    print(f"对抗样本: {symbols[alert_adv]} [{alert_adv}] {reason_adv}", flush=True)
    
    # 对比变化
    gap_change = stats_adv.score_gap - stats_orig.score_gap
    near_change = stats_adv.pct_near_threshold - stats_orig.pct_near_threshold
    
    print(f"\n分数gap变化: {stats_orig.score_gap} → {stats_adv.score_gap} (Δ={gap_change:+.2f})", flush=True)
    print(f"阈值附近比例变化: {stats_orig.pct_near_threshold:.1%} → {stats_adv.pct_near_threshold:.1%} (Δ={near_change:+.1%})", flush=True)
    
    # 综合判断
    print(f"\n{'='*60}", flush=True)
    if alert_adv in ('HIGH', 'MEDIUM'):
        print(f"✅ 检测到异常: 对抗样本分布显著偏离基准", flush=True)
    elif alert_adv == 'LOW':
        print(f"⚠️  检测到轻微异常", flush=True)
    else:
        print(f"🟢 无明显异常", flush=True)
    
    # 保存结果
    result = {
        'n_samples': len(samples),
        'detector': args.detect or 'simulated',
        'original_stats': {
            'mean': stats_orig.mean, 'std': stats_orig.std,
            'gap': stats_orig.score_gap, 'pct_near': stats_orig.pct_near_threshold,
            'human_mean': stats_orig.human_mean, 'ai_mean': stats_orig.ai_mean,
            'alert': alert_orig, 'reason': reason_orig,
        },
        'adversarial_stats': {
            'mean': stats_adv.mean, 'std': stats_adv.std,
            'gap': stats_adv.score_gap, 'pct_near': stats_adv.pct_near_threshold,
            'human_mean': stats_adv.human_mean, 'ai_mean': stats_adv.ai_mean,
            'alert': alert_adv, 'reason': reason_adv,
        },
        'changes': {
            'gap_delta': round(gap_change, 4),
            'pct_near_delta': round(near_change, 4),
        }
    }
    
    out_path = WORKSPACE / 'output' / 'conf_alert_results.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}", flush=True)


if __name__ == '__main__':
    main()