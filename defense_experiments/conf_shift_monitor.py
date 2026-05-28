# -*- coding: utf-8 -*-
"""
Confidence Shift Monitor — 置信度跳变监控防御
==============================================
对 4 个攻击层 (char/word/sentence/llm) × low 强度 × 200 样本，
计算 Binoculars 在原始 vs 对抗文本上的置信度偏移，
评估"置信度跳变监控"作为防御策略的效果。

指标:
- ASR (逃逸率): 原本正确→攻击后错误
- Shift (偏移量): score_adv - score_orig (正=分数上升/更像AI, 负=分数下降/更像Human)
- Alert: |shift| > threshold → 触发告警（即使未逃逸也告警）
"""
import json, sys, time, math, statistics
from pathlib import Path

WS = Path(r'C:\Users\44758\.qclaw\workspace')
sys.path.insert(0, str(WS/'detectors'))
from binoculars_qwen import BinocularsQwen

DATA_BASE = Path(r'D:\zzl\AIdetect project\chinese\attacks\output')

LAYERS = {
    'char':     DATA_BASE / 'char_low_all_20260415_092609.json',
    'word':     DATA_BASE / 'word_low_all_20260421_021349.json',
    'sentence': DATA_BASE / 'sentence_low_all_20260426_131802.json',
    'llm':      DATA_BASE / 'llm_low_all_20260415_092609.json',
}

N = 200
THR = 0.96  # Binoculars threshold

def heartbeat(layer, i, n):
    """Prevent SIGKILL by printing progress."""
    print(f'  [{layer}] {i}/{n}', flush=True)

def load_samples(path, n):
    data = json.load(open(path, 'r', encoding='utf-8'))
    # Uniform sampling: pick every k-th sample
    if len(data) <= n:
        return data
    step = len(data) // n
    return [data[i] for i in range(0, len(data), step)][:n]

def analyze_layer(detector, name, path):
    print(f'\n{"="*60}')
    print(f'  Layer: {name} (low)')
    print(f'{"="*60}', flush=True)

    samples = load_samples(path, N)
    print(f'  Loaded {len(samples)} samples (from {Path(path).name})', flush=True)

    records = []
    orig_correct = 0  # samples where original prediction was correct
    escaped = 0       # correctly classified → misclassified after attack

    for i, s in enumerate(samples):
        if i % 10 == 0:
            heartbeat(name, i, len(samples))

        lb = s['label']
        orig_txt = s.get('original_text', '')
        adv_txt = s.get('adversarial_text', '')
        if not orig_txt or not adv_txt:
            continue

        try:
            score_orig = detector.compute_score(orig_txt)
            score_adv = detector.compute_score(adv_txt)
        except Exception as e:
            print(f'  [{name}] sample {i} error: {e}', flush=True)
            continue

        pred_orig = int(score_orig > THR)
        pred_adv = int(score_adv > THR)

        orig_ok = pred_orig == lb
        if orig_ok:
            orig_correct += 1
            if pred_adv != lb:
                escaped += 1

        shift = score_adv - score_orig  # positive = more AI-like, negative = more human-like

        records.append({
            'id': i,
            'label': lb,
            'score_orig': round(score_orig, 4),
            'score_adv': round(score_adv, 4),
            'shift': round(shift, 4),
            'pred_orig': pred_orig,
            'pred_adv': pred_adv,
            'orig_correct': orig_ok,
            'escaped': orig_ok and not (pred_adv == lb),
        })

    # Compute statistics
    shifts = [r['shift'] for r in records]
    shifts_correct = [r['shift'] for r in records if r['orig_correct']]
    shifts_escaped = [r['shift'] for r in records if r['escaped']]
    shifts_safe   = [r['shift'] for r in records if r['orig_correct'] and not r['escaped']]

    asr = escaped / orig_correct if orig_correct > 0 else 0

    result = {
        'layer': name,
        'n_samples': len(records),
        'n_orig_correct': orig_correct,
        'n_escaped': escaped,
        'asr': round(asr, 4),
        'shift_stats': {
            'all':         {'mean': round(statistics.mean(shifts), 4),
                            'std': round(statistics.stdev(shifts) if len(shifts) > 1 else 0, 4),
                            'median': round(statistics.median(shifts), 4),
                            'max_abs': round(max(abs(s) for s in shifts), 4)},
            'correct_only': {'mean': round(statistics.mean(shifts_correct), 4) if shifts_correct else 0,
                             'std': round(statistics.stdev(shifts_correct) if len(shifts_correct) > 1 else 0, 4) if shifts_correct else 0,
                             'median': round(statistics.median(shifts_correct), 4) if shifts_correct else 0},
            'escaped':     {'mean': round(statistics.mean(shifts_escaped), 4) if shifts_escaped else 0,
                            'std': round(statistics.stdev(shifts_escaped) if len(shifts_escaped) > 1 else 0, 4) if shifts_escaped else 0,
                            'median': round(statistics.median(shifts_escaped), 4) if shifts_escaped else 0},
            'safe':        {'mean': round(statistics.mean(shifts_safe), 4) if shifts_safe else 0,
                            'std': round(statistics.stdev(shifts_safe) if len(shifts_safe) > 1 else 0, 4) if shifts_safe else 0,
                            'median': round(statistics.median(shifts_safe), 4) if shifts_safe else 0},
        },
    }

    # Alert rates at various thresholds (for correctly-classified originals)
    alert_data = []
    if shifts_correct:
        sigma = statistics.stdev(shifts_correct) if len(shifts_correct) > 1 else 0
        for t_name, t_val in [('0.5σ', 0.5*sigma), ('1.0σ', sigma), ('1.5σ', 1.5*sigma), ('2.0σ', 2.0*sigma)]:
            alerts = sum(1 for s in shifts_correct if abs(s) > t_val)
            missed_escapes = sum(1 for r in records if r['escaped'] and abs(r['shift']) <= t_val)
            alert_rate = alerts / orig_correct if orig_correct > 0 else 0
            alert_data.append({
                'threshold': t_name,
                'threshold_value': round(t_val, 4),
                'n_alerts': alerts,
                'alert_rate': round(alert_rate, 4),
                'n_missed_escapes': missed_escapes,
            })
    result['alert_analysis'] = alert_data

    print(f'  ASR={asr*100:.1f}%  n_correct={orig_correct}  n_escaped={escaped}')
    print(f'  Shift μ={statistics.mean(shifts):.4f} σ={statistics.stdev(shifts) if len(shifts)>1 else 0:.4f}', flush=True)

    return result

def main():
    print('='*60)
    print('  Confidence Shift Monitor — Binoculars — 4 Layers × Low')
    print('='*60, flush=True)

    print('Loading BinocularsQwen...', flush=True)
    t0 = time.time()
    detector = BinocularsQwen(mode='low-fpr')
    print(f'  Loaded in {time.time()-t0:.0f}s', flush=True)

    all_results = {}
    for name, path in LAYERS.items():
        if not path.exists():
            print(f'  [{name}] FILE NOT FOUND: {path}', flush=True)
            continue
        all_results[name] = analyze_layer(detector, name, path)

    # ── Save ──
    out_path = WS / 'defense_experiments' / 'conf_shift_results.json'
    json.dump(all_results, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\nSaved: {out_path}', flush=True)

    # ── Summary Table ──
    print(f'\n{"="*70}')
    print(f'  SUMMARY')
    print(f'{"="*70}')
    print(f'  {"Layer":<10} {"ASR":>8} {"Shift μ":>10} {"Shift σ":>10} {"Escaped μ":>10} {"Safe μ":>10}')
    print(f'  {"-"*60}')
    for name, r in all_results.items():
        ss = r['shift_stats']
        esc_u = ss['escaped']['mean']
        saf_u = ss['safe']['mean']
        print(f'  {name:<10} {r["asr"]*100:>7.1f}% {ss["all"]["mean"]:>10.4f} {ss["all"]["std"]:>10.4f} {esc_u:>10.4f} {saf_u:>10.4f}')
    print(f'{"="*70}')

    # ── Alert Analysis ──
    print(f'\n  Alert Analysis (correct-only shift σ thresholds):')
    for name, r in all_results.items():
        print(f'\n  [{name}] n_correct={r["n_orig_correct"]} σ={r["shift_stats"]["correct_only"]["std"]:.4f}')
        for a in r.get('alert_analysis', []):
            print(f'    {a["threshold"]:>5s} (>{a["threshold_value"]:.4f}): alerts={a["n_alerts"]:>3d} ({a["alert_rate"]*100:>5.1f}%)  missed_escapes={a["n_missed_escapes"]}')

    print(f'\n  Total time: {time.time()-t0:.0f}s')

if __name__ == '__main__':
    main()