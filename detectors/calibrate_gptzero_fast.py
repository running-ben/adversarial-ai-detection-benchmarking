# -*- coding: utf-8 -*-
"""
GPTZeroQwen 极速版 v2 — 核心优化：
1. 模型只加载一次（删除 reload 开销）
2. Overall perplexity 批量计算（5条/次前向）
3. Sentence perplexity 逐文本处理（避免长文本 OOM）
4. Checkpoint 每500条写一次
"""
import sys, os, pathlib, time, json, gc, math, re

WORKSPACE = pathlib.Path(__file__).parent
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE / ".." / "attacks"))
os.chdir(WORKSPACE)

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

import torch, numpy as np
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
log(f"Device: {DEVICE}")

_SENT_SPLIT = re.compile(r'[。！？.!?]+')

def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text)
    return [s.strip() for s in parts if s.strip()]

_CE = torch.nn.CrossEntropyLoss(reduction="none")

def _ce_from_logits(input_ids, logits, attention_mask):
    shifted_logits = logits[..., :-1, :].contiguous()
    shifted_labels = input_ids[..., 1:].contiguous()
    shifted_mask   = attention_mask[..., 1:].contiguous()
    ce = (_CE(shifted_logits.transpose(1, 2), shifted_labels)
          * shifted_mask).sum(1) / shifted_mask.sum(1)
    return ce.to("cpu").float().numpy()

# ── 模型（只加载一次） ──────────────────────────────────────────
log("Loading Qwen2-0.5B ...")
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2-0.5B", device_map={"": DEVICE},
    trust_remote_code=True, torch_dtype=torch.bfloat16 if DEVICE == "cuda:0" else torch.float32)
model.eval()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B", trust_remote_code=True)
if not tok.pad_token:
    tok.pad_token = tok.eos_token
log(f"Model ready. vocab={tok.vocab_size}")

MAX_LEN  = 512
BATCH_OV = 5   # overall perplexity batch size

# ═══════════════════════════════════════════════════════════════════
# 核心：每条文本单独计算 GPTZero 分数
# Overall perplexity: 5条 batch；Sentence perplexity: 逐文本
# ═══════════════════════════════════════════════════════════════════
def gptzero_score_one(text: str) -> float | None:
    """单条文本的 GPTZero 分数（perplexity / (1 + burstiness)）"""
    text = text[:2000]
    sents = split_sentences(text)
    valid_sents = [s for s in sents if len(s) > 2]

    # Overall perplexity
    try:
        enc = tok(text, return_tensors="pt", truncation=True,
                  max_length=MAX_LEN, return_token_type_ids=False).to(DEVICE)
        with torch.inference_mode():
            logits = model(**enc).logits
        ce_ov = _ce_from_logits(enc.input_ids, logits, enc.attention_mask)[0]
        if math.isnan(ce_ov):
            return None
    except Exception:
        return None

    # 单文本句子 batch（最多30句，防止OOM）
    if len(valid_sents) >= 2:
        try:
            enc_s = tok(valid_sents[:30], return_tensors="pt", truncation=True,
                        max_length=MAX_LEN, padding=True).to(DEVICE)
            with torch.inference_mode():
                logits_s = model(**enc_s).logits
            ce_s = _ce_from_logits(enc_s.input_ids, logits_s, enc_s.attention_mask)
            ppls = [float(c) for c in ce_s if not math.isnan(c)]
            if len(ppls) >= 2:
                burst = float(np.std(ppls))
                score = ce_ov / (1.0 + burst)
                return float(score) if not math.isnan(score) else float(ce_ov)
        except Exception:
            pass

    return float(ce_ov)

def gptzero_score_batch(texts: list[str]) -> list[float | None]:
    """批量：overall perplexity 5条/次前向，句子逐文本处理"""
    texts = [t[:2000] for t in texts]

    # Stage 1: overall perplexity batch
    enc_ov = tok(texts, return_tensors="pt", truncation=True,
                 max_length=MAX_LEN, padding=True).to(DEVICE)
    with torch.inference_mode():
        logits_ov = model(**enc_ov).logits
    ce_ov = _ce_from_logits(enc_ov.input_ids, logits_ov, enc_ov.attention_mask)

    # Stage 2: 句子 perplexity，逐文本
    sent_masks = []
    for t in texts:
        vs = [s for s in split_sentences(t) if len(s) > 2]
        sent_masks.append(vs[:30])

    # 逐文本计算句子 PPL（不 batch，防止 OOM）
    sent_ppls = []
    for vs in sent_masks:
        if len(vs) >= 2:
            try:
                enc_s = tok(vs, return_tensors="pt", truncation=True,
                            max_length=MAX_LEN, padding=True).to(DEVICE)
                with torch.inference_mode():
                    logits_s = model(**enc_s).logits
                ce_s = _ce_from_logits(enc_s.input_ids, logits_s, enc_s.attention_mask)
                sent_ppls.append([float(c) for c in ce_s if not math.isnan(c)])
            except Exception:
                sent_ppls.append([])
        else:
            sent_ppls.append([])

    # Stage 3: 组装结果
    results = []
    for i, text in enumerate(texts):
        ce_i = ce_ov[i]
        if math.isnan(ce_i):
            results.append(None)
            continue
        pps = sent_ppls[i]
        if len(pps) >= 2:
            burst = float(np.std(pps))
            score = ce_i / (1.0 + burst)
            results.append(float(score) if not math.isnan(score) else float(ce_i))
        else:
            results.append(float(ce_i))
    return results

# ── 数据加载 ─────────────────────────────────────────────────────
N = 1000
CKPT_DIR = WORKSPACE / "output" / "gptzero_calib_fast"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

log("Loading HC3-Chinese ...")
from attacks.sentence_attack import load_hc3_chinese
samples = load_hc3_chinese(limit=N + 500)

human_texts, ai_texts = [], []
for s in samples:
    h = s.get('human_answer', '')
    a = s.get('chatgpt_answer', '')
    if h and a and 10 <= len(h) <= 1500 and 10 <= len(a) <= 1500:
        human_texts.append(h)
        ai_texts.append(a)
    if len(human_texts) >= N and len(ai_texts) >= N:
        break

human_texts = human_texts[:N]
ai_texts = ai_texts[:N]
log(f"Data: {len(human_texts)} human, {len(ai_texts)} AI")

# ── 评分循环 ─────────────────────────────────────────────────────
def load_ckpt(path):
    if path.exists():
        return json.load(open(path, encoding='utf-8'))
    return []

def save_ckpt(path, scores):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(scores, f)

def score_all(texts, ckpt_path, label):
    scores = load_ckpt(ckpt_path)
    start = len(scores)
    n = len(texts)
    t0 = time.time()
    last_save = start

    for i in range(start, n, BATCH_OV):
        batch = texts[i:i + BATCH_OV]
        batch_scores = gptzero_score_batch(batch)
        for s in batch_scores:
            scores.append(float(s) if s is not None else None)

        elapsed = time.time() - t0
        done = len(scores) - start
        speed = done / elapsed if elapsed > 0 else 0
        eta  = (n - len(scores)) / speed / 60 if speed > 0 else 0

        log(f"  [{label}] {len(scores)}/{n} | {speed:.1f}/s | ETA {eta:.1f}min")

        # 每500条写盘
        if len(scores) - last_save >= 500:
            save_ckpt(ckpt_path, scores)
            last_save = len(scores)

    save_ckpt(ckpt_path, scores)
    log(f"{label}: done {len(scores)}/{n}")
    return scores

# ── 运行 ─────────────────────────────────────────────────────────
t_start = time.time()

human_scores = score_all(human_texts, CKPT_DIR / "human_scores.json", "Human")
gc.collect(); torch.cuda.empty_cache()
log(f"Human done. Mean={np.nanmean([s for s in human_scores if s is not None]):.3f}")

ai_scores = score_all(ai_texts, CKPT_DIR / "ai_scores.json", "AI")
gc.collect(); torch.cuda.empty_cache()
log(f"AI done. Mean={np.nanmean([s for s in ai_scores if s is not None]):.3f}")

# ── 校准结果 ─────────────────────────────────────────────────────
h_clean = [s for s in human_scores if s is not None and not math.isnan(s)]
a_clean = [s for s in ai_scores     if s is not None and not math.isnan(s)]
log(f"Valid: human={len(h_clean)}, ai={len(a_clean)}")

best_f1, best_th, best_acc = 0, 0, 0
for th in np.arange(0.5, 8.0, 0.05):
    tp = sum(1 for s in a_clean if s <= th)
    fp = sum(1 for s in h_clean if s <= th)
    fn = sum(1 for s in a_clean if s > th)
    tn = sum(1 for s in h_clean if s > th)
    acc = (tp + tn) / (len(h_clean) + len(a_clean))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    if f1 > best_f1:
        best_f1, best_th, best_acc = f1, th, acc
        best_tp, best_fp, best_fn, best_tn = tp, fp, fn, tn

prec_ai = best_tp / (best_tp + best_fp) if (best_tp + best_fp) > 0 else 0
rec_ai  = best_tp / (best_tp + best_fn) if (best_tp + best_fn) > 0 else 0
prec_h  = best_tn / (best_tn + best_fn) if (best_tn + best_fn) > 0 else 0
rec_h   = best_tn / (best_tn + best_fp) if (best_tn + best_fp) > 0 else 0

log(f"\n{'='*40}")
log(f"  Threshold:    {best_th:.3f}")
log(f"  F1_AI:        {best_f1:.4f}")
log(f"  Accuracy:     {best_acc:.4f}")
log(f"  AI  Prec/Rec: {prec_ai:.4f} / {rec_ai:.4f}")
log(f"  Hu  Prec/Rec: {prec_h:.4f} / {rec_h:.4f}")
log(f"  FPR (Hu→AI):  {best_fp/len(h_clean):.4f}")
log(f"{'='*40}")

total_time = time.time() - t_start
log(f"Total time: {total_time/60:.1f} min")

result = {
    "threshold": float(best_th), "f1_ai": float(best_f1),
    "accuracy": float(best_acc), "precision_ai": float(prec_ai),
    "recall_ai": float(rec_ai), "precision_human": float(prec_h),
    "recall_human": float(rec_h), "fpr_human": float(best_fp/len(h_clean)),
    "n_samples": len(h_clean) + len(a_clean),
    "human_mean": float(np.mean(h_clean)), "ai_mean": float(np.mean(a_clean)),
    "total_time_min": round(total_time/60, 1),
}
out_path = WORKSPACE / "output" / f"gptzero_fast_{time.strftime('%Y%m%d_%H%M%S')}.json"
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
log(f"Saved: {out_path}")
