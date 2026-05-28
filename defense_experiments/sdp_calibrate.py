# -*- coding: utf-8 -*-
"""快速校准 SDP avg_sim 阈值"""
import json, math
import numpy as np
import torch
from transformers import BertModel, BertTokenizer

# SAME as sdp_detect.py
def split_sents(text):
    delims = set('。！？；\n!?;')
    sents, cur = [], ''
    for ch in text:
        cur += ch
        if ch in delims:
            s = cur.strip()
            if s and len(s) > 2: sents.append(s)
            cur = ''
    if cur.strip() and len(cur.strip()) > 2: sents.append(cur.strip())
    return sents[:10]

tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
model = BertModel.from_pretrained('bert-base-chinese')
model.eval()

def encode(sents):
    embs = []
    with torch.no_grad():
        for sent in sents:
            tok = tokenizer(sent, return_tensors='pt', truncation=True, max_length=64)
            out = model(**tok)
            last = out.last_hidden_state[0]
            mask = tok['attention_mask'][0].unsqueeze(-1).float()
            emb = (last * mask).sum(dim=0) / (mask.sum() + 1e-8)
            embs.append(emb.numpy())
    emb = np.array(embs)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / (norms + 1e-8)
    return emb

samples = []
with open(r'D:\zzl\AIdetect project\chinese\attacks\datasets\HC3-Chinese\all.jsonl', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 100: break
        d = json.loads(line)
        ha = d.get('human_answers', [])
        ca = d.get('chatgpt_answers', [])
        if ha and ca:
            samples.append({'human': ha[0], 'ai': ca[0]})

h_scores, a_scores = [], []
for i, s in enumerate(samples):
    if i % 20 == 0:
        print(f'  [{i}/{len(samples)}]', flush=True)
    for label, text in [('human', s['human']), ('ai', s['ai'])]:
        sent = split_sents(text)
        if len(sent) >= 2:
            emb = encode(sent)
            sim = emb @ emb.T
            n = len(emb)
            pairs = [float(sim[i, j]) for i in range(n) for j in range(i + 1, n)]
            if pairs:
                score = np.mean(pairs)
                if label == 'human':
                    h_scores.append(score)
                else:
                    a_scores.append(score)

print(f'\nHuman avg_sim: mean={np.mean(h_scores):.4f}, std={np.std(h_scores):.4f}, range=[{min(h_scores):.4f}, {max(h_scores):.4f}]')
print(f'AI avg_sim:    mean={np.mean(a_scores):.4f}, std={np.std(a_scores):.4f}, range=[{min(a_scores):.4f}, {max(a_scores):.4f}]')

mid = (np.mean(h_scores) + np.mean(a_scores)) / 2
print(f'\nMidpoint: {mid:.4f}')
print(f'\nThreshold search:')
print(f'  {"t":>8s}  {"Human":>8s}  {"AI":>8s}  {"Acc":>8s}  {"Bal":>8s}')

best_bal, best_t = 0, 0.50
for t in [x / 100.0 for x in range(78, 88)]:
    h_c = sum(1 for s in h_scores if s < t)
    a_c = sum(1 for s in a_scores if s > t)
    h_r = h_c / len(h_scores) if h_scores else 0
    a_r = a_c / len(a_scores) if a_scores else 0
    acc = (h_c + a_c) / (len(h_scores) + len(a_scores))
    bal = (h_r + a_r) / 2
    if bal > best_bal:
        best_bal, best_t = bal, t
    marker = ' <--' if bal == best_bal else ''
    print(f'  {t:8.4f}  {h_r*100:7.1f}%  {a_r*100:7.1f}%  {acc*100:7.1f}%  {bal*100:7.1f}%{marker}')

print(f'\nBest threshold: {best_t:.4f} (balanced acc: {best_bal*100:.1f}%)')