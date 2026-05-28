# -*- coding: utf-8 -*-
"""
Input Sanitization Defense — Full Verification
================================================
加载 100条 char_low 攻击样本，对比 Binoculars/GPTZero 在：
  (A) adversarial text（攻击后）
  (B) sanitized text（清洗后）
两种情况下的 ASR
"""
import json
import random
import sys
from pathlib import Path

DATA_PATH = Path(r'D:\zzl\AIdetect project\chinese\attacks\output\char_low_all_20260415_092609.json')
WORKSPACE = Path(r'C:\Users\44758\.qclaw\workspace')
DETECTOR_DIR = WORKSPACE / 'detectors'

# Zero-width characters
ZWC_CHARS = ['\u200B', '\u200C', '\u200D', '\uFEFF']

PUNCT_FULL_TO_HALF = {
    '\u3002': '.', '\uff0c': ',', '\uff01': '!', '\uff1f': '?',
    '\uff1b': ';', '\uff1a': ':', '\uff08': '(', '\uff09': ')',
    '\u3010': '[', '\u3011': ']', '\u300c': '"', '\u300d': '"',
    '\u3001': ',', '\u2014': '-', '\uff5e': '~', '\u00b7': '.',
}

def sanitize(text):
    for c in ZWC_CHARS:
        text = text.replace(c, '')
    for full, half in PUNCT_FULL_TO_HALF.items():
        text = text.replace(full, half)
    return text

def main():
    # Load 100 samples
    print("Loading data...", flush=True)
    data = json.load(open(DATA_PATH, encoding='utf-8'))
    random.seed(42)
    samples = random.sample(data, 100)
    print(f"Loaded {len(samples)} samples", flush=True)
    
    results = {}
    
    for detector_name in ['binoculars', 'gptzero']:
        print(f"\n{'='*60}", flush=True)
        print(f"Loading {detector_name}...", flush=True)
        sys.path.insert(0, str(DETECTOR_DIR))
        
        if detector_name == 'binoculars':
            from binoculars_qwen import BinocularsQwen
            det = BinocularsQwen(mode='low-fpr')
            threshold = 0.96
            def predict(text):
                score = det.compute_score(text)
                return (score > threshold, score)  # > threshold = AI
        else:
            from gptzero_qwen import GPTZeroQwen
            det = GPTZeroQwen()
            threshold = 1.9
            def predict(text):
                score = det.score(text)
                return (score < threshold, score)  # low = AI
        
        n_orig_correct = 0
        n_adv_escaped = 0
        n_san_escaped = 0
        per_sample = []
        
        for i, s in enumerate(samples):
            if i % 10 == 0:
                print(f"  {i}/{len(samples)}...", flush=True)
            
            label = s['label']  # 0=human, 1=AI
            orig = s['original_text']
            adv = s['adversarial_text']
            san = sanitize(adv)
            
            try:
                orig_pred, orig_score = predict(orig)
                adv_pred, adv_score = predict(adv)
                san_pred, san_score = predict(san)
            except Exception as e:
                print(f"  [WARN] Sample {i}: {e}", flush=True)
                orig_pred = label; adv_pred = label; san_pred = label
                orig_score = 0.5; adv_score = 0.5; san_score = 0.5
            
            if orig_pred == label:
                n_orig_correct += 1
                if adv_pred != label:
                    n_adv_escaped += 1
                if san_pred != label:
                    n_san_escaped += 1
            
            per_sample.append({
                'id': s.get('id', i),
                'label': label,
                'orig_pred': orig_pred, 'orig_score': round(orig_score, 4),
                'adv_pred': adv_pred, 'adv_score': round(adv_score, 4),
                'san_pred': san_pred, 'san_score': round(san_score, 4),
                'adv_escaped': (adv_pred != label) and (orig_pred == label),
                'san_escaped': (san_pred != label) and (orig_pred == label),
            })
        
        asr_adv = n_adv_escaped / n_orig_correct if n_orig_correct else 0
        asr_san = n_san_escaped / n_orig_correct if n_orig_correct else 0
        
        results[detector_name] = {
            'n_samples': len(samples),
            'n_orig_correct': n_orig_correct,
            'n_adv_escaped': n_adv_escaped,
            'n_san_escaped': n_san_escaped,
            'asr_before': round(asr_adv, 4),
            'asr_after': round(asr_san, 4),
            'asr_reduction': round(asr_adv - asr_san, 4),
            'per_sample': per_sample,
        }
        
        print(f"\n{detector_name.upper()} Results:", flush=True)
        print(f"  原文正确检测: {n_orig_correct}/{len(samples)}", flush=True)
        print(f"  ASR (攻击后):   {asr_adv*100:.1f}%", flush=True)
        print(f"  ASR (清洗后):   {asr_san*100:.1f}%", flush=True)
        print(f"  ASR 降幅:       {(asr_adv-asr_san)*100:.1f}%", flush=True)
    
    # Save
    out_path = WORKSPACE / 'output' / 'sanitize_asr_results.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {out_path}", flush=True)

if __name__ == '__main__':
    main()