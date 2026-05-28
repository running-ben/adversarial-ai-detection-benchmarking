# -*- coding: utf-8 -*-
"""
Semantic Self-Consistency Detection (SDP) - bert-base-chinese version
======================================================================
基于语义自一致性区分 Human vs AI 文本。

假设：AI 生成的文本句子间语义更均匀（avg_sim 高、std_sim 低），
      人类写的文本句子间语义波动大。

方法：
  1. 切分句子
  2. 用 bert-base-chinese（已缓存）编码每个句子（mean pooling）
  3. 计算句子间余弦相似度矩阵
  4. 提取特征 + 简单阈值分类
"""

import json
import random
import math
import torch
import numpy as np
from pathlib import Path

# ── 配置 ─────────────────────────────────────────────
DATA_DIR = Path(r'D:\zzl\AIdetect project\chinese\attacks\datasets\HC3-Chinese')
N_SAMPLES      = 100
N_SENTENCES_MAX = 10
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

# ── 句子切分 ─────────────────────────────────────────
def split_sentences(text: str) -> list:
    delimiters = set('。！？；\n!?;')
    sentences, current = [], ''
    for ch in text:
        current += ch
        if ch in delimiters:
            s = current.strip()
            if s and len(s) > 2:
                sentences.append(s)
            current = ''
    if current.strip() and len(current.strip()) > 2:
        sentences.append(current.strip())
    return sentences[:N_SENTENCES_MAX]

# ── 加载数据 ─────────────────────────────────────────
def load_data(n: int) -> list:
    samples = []
    with open(DATA_DIR / 'all.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            ha = d.get('human_answers', [])
            ca = d.get('chatgpt_answers', [])
            if ha and ca:
                samples.append({'human': ha[0], 'ai': ca[0], 'q': d.get('question', '')})
            if len(samples) >= n:
                break
    return samples

# ── BERT 编码器（使用已缓存的 bert-base-chinese） ────
class BertEncoder:
    def __init__(self):
        from transformers import BertModel, BertTokenizer
        print('  Loading bert-base-chinese (cached)...', flush=True)
        self.tokenizer = BertTokenizer.from_pretrained(
            'bert-base-chinese', cache_dir=None)
        self.model = BertModel.from_pretrained(
            'bert-base-chinese', cache_dir=None)
        self.model.eval()
        # CPU，fp32
        self.device = 'cpu'

    def encode_sentences(self, sentences: list) -> np.ndarray:
        """Mean pooling over last hidden state -> (n_sents, 768)"""
        embeddings = []
        with torch.no_grad():
            for sent in sentences:
                tokens = self.tokenizer(
                    sent, return_tensors='pt',
                    truncation=True, max_length=64)
                out = self.model(**tokens)
                # mean pooling with attention mask
                last = out.last_hidden_state[0]   # (seq_len, 768)
                mask = tokens['attention_mask'][0].unsqueeze(-1).float()
                emb  = (last * mask).sum(dim=0) / (mask.sum() + 1e-8)
                embeddings.append(emb.numpy())
        return np.array(embeddings)  # (n, 768)

# ── SDP 特征计算 ─────────────────────────────────────
def compute_sdp_features(sent_emb: np.ndarray) -> dict:
    """从句子嵌入矩阵计算自一致性特征"""
    n = len(sent_emb)
    if n < 2:
        return None

    # L2 归一化
    norms = np.linalg.norm(sent_emb, axis=1, keepdims=True)
    emb = sent_emb / (norms + 1e-8)

    # 余弦相似度矩阵
    sim = emb @ emb.T  # (n, n)

    # 所有 pair（不含对角线）
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append(float(sim[i, j]))

    if not pairs:
        return None

    avg_sim     = np.mean(pairs)
    std_sim     = np.std(pairs)
    adj_sims    = [float(sim[i, i + 1]) for i in range(n - 1)]
    adj_sim     = np.mean(adj_sims) if adj_sims else avg_sim
    first_last  = float(sim[0, -1])
    high_density = sum(1 for s in pairs if s > 0.5) / len(pairs)
    coherence   = adj_sim / avg_sim if avg_sim > 0 else 1.0

    return {
        'avg_sim':     round(avg_sim, 4),
        'std_sim':     round(std_sim, 4),
        'adj_sim':     round(adj_sim, 4),
        'first_last':  round(first_last, 4),
        'sim_density': round(high_density, 4),
        'coherence':   round(coherence, 4),
        'n_sents':     n,
    }

# ── 阈值分类 ─────────────────────────────────────────
def classify(avg_sim: float, std_sim: float, adj_sim: float) -> tuple:
    """
    AI 文本特征：avg_sim 高、std_sim 低、adj_sim 高
    0 = human, 1 = AI
    """
    score = 0.0
    if avg_sim > 0.50: score += 0.40
    elif avg_sim > 0.40: score += 0.15
    if std_sim < 0.15: score += 0.35
    elif std_sim < 0.20: score += 0.15
    if adj_sim > 0.50: score += 0.25
    elif adj_sim > 0.40: score += 0.10
    pred = 1 if score >= 0.50 else 0
    return pred, round(score, 3)

# ── 聚合统计 ─────────────────────────────────────────
def agg(features: list) -> dict:
    if not features:
        return {}
    result = {}
    for k in features[0]:
        vs = [f[k] for f in features]
        m = sum(vs) / len(vs)
        v = math.sqrt(sum((x - m) ** 2 for x in vs) / len(vs))
        result[k] = {'mean': round(m, 4), 'std': round(v, 4)}
    return result

# ── 主程序 ───────────────────────────────────────────
def main():
    print('=' * 60)
    print('  Semantic Self-Consistency Detection (SDP)')
    print('=' * 60)

    print(f'\nLoading {N_SAMPLES} samples...', flush=True)
    samples = load_data(N_SAMPLES)
    print(f'  Loaded {len(samples)}', flush=True)

    encoder = BertEncoder()

    h_feat, a_feat = [], []
    print(f'\nEncoding...', flush=True)
    for i, s in enumerate(samples):
        if i % 20 == 0:
            print(f'  [{i}/{len(samples)}]', flush=True)
        hs = split_sentences(s['human'])
        as_ = split_sentences(s['ai'])
        if len(hs) >= 2:
            h_emb = encoder.encode_sentences(hs)
            f = compute_sdp_features(h_emb)
            if f:
                h_feat.append(f)
        if len(as_) >= 2:
            a_emb = encoder.encode_sentences(as_)
            f = compute_sdp_features(a_emb)
            if f:
                a_feat.append(f)

    h_agg = agg(h_feat)
    a_agg = agg(a_feat)

    # 打印对比
    print()
    print('=' * 60)
    print('  SDP Feature Comparison (Human vs AI)')
    print('=' * 60)
    print(f'  valid samples: human={len(h_feat)}, ai={len(a_feat)}')
    print()
    print(f'  {"Feature":<18}  {"Human":>10}  {"AI":>10}  {"Diff":>10}')
    print('  ' + '-' * 52)
    feat_order = ['avg_sim', 'std_sim', 'adj_sim', 'first_last', 'sim_density', 'coherence']
    for k in feat_order:
        if k in h_agg and k in a_agg:
            hm = h_agg[k]['mean']
            am = a_agg[k]['mean']
            d  = am - hm
            sign = '+' if d > 0 else ''
            print(f'  {k:<18}  {hm:>10.4f}  {am:>10.4f}  {sign}{d:>9.4f}')
    print('=' * 60)

    # 分类准确率
    correct_h = sum(1 for f in h_feat if classify(f['avg_sim'], f['std_sim'], f['adj_sim'])[0] == 0)
    correct_a = sum(1 for f in a_feat if classify(f['avg_sim'], f['std_sim'], f['adj_sim'])[0] == 1)
    acc_h = correct_h / len(h_feat) if h_feat else 0
    acc_a = correct_a / len(a_feat) if a_feat else 0
    acc   = (correct_h + correct_a) / (len(h_feat) + len(a_feat))

    print()
    print('  [Classification Results]')
    print(f'  Human correctly detected:  {correct_h}/{len(h_feat)} ({acc_h*100:.1f}%)')
    print(f'  AI correctly detected:     {correct_a}/{len(a_feat)} ({acc_a*100:.1f}%)')
    print(f'  Overall accuracy:           {acc*100:.1f}%')
    print('=' * 60)

    # 保存
    out_path = Path(r'C:\Users\44758\.qclaw\workspace\output\sdp_results.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        'n_loaded': len(samples),
        'n_human': len(h_feat),
        'n_ai': len(a_feat),
        'human_features': h_agg,
        'ai_features': a_agg,
        'accuracy': {
            'human': round(acc_h, 4),
            'ai': round(acc_a, 4),
            'total': round(acc, 4),
        }
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f'\nSaved: {out_path}')
    return out

if __name__ == '__main__':
    main()