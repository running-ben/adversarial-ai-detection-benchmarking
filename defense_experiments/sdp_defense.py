# -*- coding: utf-8 -*-
"""
SDP Defense — 4 Attack Layers × Low × 200 samples
==================================================
语义自一致性检测(SDP)作为防御策略
threshold=0.82 (calibrated, 79.9% balanced acc)
avg_sim > 0.82 → AI (label=1), otherwise Human (label=0)
"""
import json, sys, time, statistics
from pathlib import Path
from sentence_transformers import SentenceTransformer

WS = Path(r'C:\Users\44758\.qclaw\workspace')
DATA_BASE = Path(r'D:\zzl\AIdetect project\chinese\attacks\output')

LAYERS = {
    'char':     DATA_BASE / 'char_low_all_20260415_092609.json',
    'word':     DATA_BASE / 'word_low_all_20260421_021349.json',
    'sentence': DATA_BASE / 'sentence_low_all_20260426_131802.json',
    'llm':      DATA_BASE / 'llm_low_all_20260415_092609.json',
}

N = 200
N_SENT_MAX = 10
THRESHOLD = 0.82

def split_sentences(text):
    delimiters = '。！？；\n!?;'
    sentences = []
    current = ''
    for ch in text:
        current += ch
        if ch in delimiters:
            s = current.strip()
            if s and len(s) > 2:
                sentences.append(s)
            current = ''
    if current.strip() and len(current.strip()) > 2:
        sentences.append(current.strip())
    if len(sentences) > N_SENT_MAX:
        sentences = sentences[:N_SENT_MAX]
    return sentences

def avg_pairwise_sim(sentences, embedder):
    if len(sentences) < 2:
        return 0.5
    emb = embedder.encode(sentences, convert_to_tensor=True, show_progress_bar=False)
    emb = emb / (emb.norm(dim=1, keepdim=True) + 1e-8)
    sim = emb @ emb.T
    n = len(sentences)
    total, count = 0.0, 0
    for i in range(n):
        for j in range(i+1, n):
            total += sim[i, j].item()
            count += 1
    return total / count if count else 0.5

def heartbeat(layer, i, n):
    print(f'  [{layer}] {i}/{n}', flush=True)

def load_samples(path, n):
    data = json.load(open(path, 'r', encoding='utf-8'))
    if len(data) <= n:
        return data
    step = len(data) // n
    return [data[i] for i in range(0, len(data), step)][:n]

def analyze_layer(embedder, name, path):
    print(f'\n{"="*60}')
    print(f'  Layer: {name} (low) — SDP')
    print(f'{"="*60}', flush=True)

    samples = load_samples(path, N)
    print(f'  Loaded {len(samples)} samples', flush=True)
    t0 = time.time()

    records = []
    orig_correct = 0
    escaped = 0
    skipped = 0

    for i, s in enumerate(samples):
        if i % 10 == 0:
            heartbeat(name, i, len(samples))

        lb = s['label']
        ot = s.get('original_text', '')
        at = s.get('adversarial_text', '')
        if not ot or not at:
            skipped += 1; continue

        osent = split_sentences(ot)
        asent = split_sentences(at)
        if len(osent) < 2 or len(asent) < 2:
            skipped += 1; continue

        o_sim = avg_pairwise_sim(osent, embedder)
        a_sim = avg_pairwise_sim(asent, embedder)

        po = int(o_sim > THRESHOLD)
        pa = int(a_sim > THRESHOLD)

        ok = po == lb
        if ok:
            orig_correct += 1
            if pa != lb:
                escaped += 1

        records.append({
            'id': i, 'label': lb,
            'avg_sim_orig': round(o_sim, 4), 'avg_sim_adv': round(a_sim, 4),
            'pred_orig': po, 'pred_adv': pa,
            'orig_correct': ok, 'escaped': ok and pa != lb,
        })

    asr = escaped / orig_correct if orig_correct > 0 else 0
    orig_acc = orig_correct / len(records) if records else 0

    # Stats by label
    o_human = [r['avg_sim_orig'] for r in records if r['label'] == 0]
    o_ai    = [r['avg_sim_orig'] for r in records if r['label'] == 1]
    a_human = [r['avg_sim_adv'] for r in records if r['label'] == 0]
    a_ai    = [r['avg_sim_adv'] for r in records if r['label'] == 1]
    shifts = [r['avg_sim_adv'] - r['avg_sim_orig'] for r in records]
    shifts_esc = [r['avg_sim_adv'] - r['avg_sim_orig'] for r in records if r['escaped']]
    shifts_safe = [r['avg_sim_adv'] - r['avg_sim_orig'] for r in records if r['orig_correct'] and not r['escaped']]

    def s(arr): return round(statistics.mean(arr), 4) if arr else 0
    def d(arr): return round(statistics.stdev(arr), 4) if len(arr) > 1 else 0

    result = {
        'layer': name, 'n_valid': len(records), 'n_skipped': skipped,
        'n_orig_correct': orig_correct, 'n_escaped': escaped,
        'asr': round(asr, 4), 'orig_accuracy': round(orig_acc, 4),
        'orig_by_label': {
            'human': {'n': len(o_human), 'mean_avg_sim': s(o_human), 'std': d(o_human)},
            'ai':    {'n': len(o_ai),    'mean_avg_sim': s(o_ai),    'std': d(o_ai)},
        },
        'adv_by_label': {
            'human': {'n': len(a_human), 'mean_avg_sim': s(a_human), 'std': d(a_human)},
            'ai':    {'n': len(a_ai),    'mean_avg_sim': s(a_ai),    'std': d(a_ai)},
        },
        'shift': {
            'all': {'mean': s(shifts), 'std': d(shifts)},
            'escaped': {'mean': s(shifts_esc), 'std': d(shifts_esc)},
            'safe': {'mean': s(shifts_safe), 'std': d(shifts_safe)},
        },
        'per_sample': records,
    }

    print(f'  Valid={len(records)} Skip={skipped}  OrigAcc={orig_acc*100:.1f}%  ASR={asr*100:.1f}%')
    print(f'  Orig: Human μ={s(o_human):.4f}  AI μ={s(o_ai):.4f}')
    print(f'  Adv:  Human μ={s(a_human):.4f}  AI μ={s(a_ai):.4f}')
    print(f'  Shift μ={s(shifts):.4f}  esc_shift μ={s(shifts_esc):.4f}  safe_shift μ={s(shifts_safe):.4f}')
    print(f'  Time: {time.time()-t0:.0f}s', flush=True)

    return result

def main():
    print('='*60)
    print('  SDP Defense — 4 Layers × Low × 200 samples')
    print(f'  Threshold: avg_sim > {THRESHOLD} → AI')
    print('='*60, flush=True)

    print('Loading bert-base-chinese...', flush=True)
    t0 = time.time()
    embedder = SentenceTransformer('bert-base-chinese')
    print(f'  Loaded in {time.time()-t0:.0f}s', flush=True)

    all_results = {}
    for name, path in LAYERS.items():
        if not path.exists():
            print(f'  [{name}] FILE NOT FOUND: {path}', flush=True)
            continue
        all_results[name] = analyze_layer(embedder, name, path)

    out_path = WS / 'defense_experiments' / 'sdp_defense_results.json'
    # Strip per_sample for compact JSON
    for r in all_results.values():
        del r['per_sample']
    json.dump(all_results, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\nSaved: {out_path}', flush=True)

    print(f'\n{"="*70}')
    print(f'  SDP DEFENSE SUMMARY  (threshold={THRESHOLD})')
    print(f'{"="*70}')
    print(f'  {"Layer":<10} {"Valid":>6} {"OrigAcc":>8} {"ASR":>8} {"Shift μ":>8} {"EscShift":>9} {"SafeShift":>9}')
    print(f'  {"-"*65}')
    for name, r in all_results.items():
        print(f'  {name:<10} {r["n_valid"]:>6} {r["orig_accuracy"]*100:>7.1f}% {r["asr"]*100:>7.1f}% '
              f'{r["shift"]["all"]["mean"]:>8.4f} {r["shift"]["escaped"]["mean"]:>9.4f} {r["shift"]["safe"]["mean"]:>9.4f}')
    print(f'{"="*70}')
    print(f'\n  Total time: {time.time()-t0:.0f}s')

if __name__ == '__main__':
    main()