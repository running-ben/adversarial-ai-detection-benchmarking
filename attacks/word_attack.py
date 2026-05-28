import sys, os, json, random, argparse, gc
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

"""
word_attack.py (v2 - 句子级拆分)
====================================
修复：BERTScore 内存溢出导致 98% 样本 unchanged 的问题。
方案：将输入文本按句界标点拆分，逐句构建候选并计算 BERTScore，
      大幅降低单次 BERTScore 调用的文本长度和候选数量。

内存优化：单次 token 数从 ~30,000 降至 ~4,000（6-8x）
"""

# ── 依赖检查 ──────────────────────────────────────────────────────────────
_deps_ok = True

try:
    import jieba
except ImportError:
    _deps_ok = False
    print("[WordAttack] jieba 未安装: pip install jieba")

try:
    from bert_score import BERTScorer
except ImportError:
    BERTScorer = None
    _deps_ok = False
    print("[WordAttack] bert-score 未安装: pip install bert-score")

# ── 强度预设 ──────────────────────────────────────────────────────────────
PRESETS = {
    'low': {
        'replace_prob': 0.20,
        'max_replacements': 3,
        'similarity_threshold': 0.90,
    },
    'medium': {
        'replace_prob': 0.25,
        'max_replacements': 5,
        'similarity_threshold': 0.80,
    },
    'high': {
        'replace_prob': 0.40,
        'max_replacements': 8,
        'similarity_threshold': 0.70,
    },
}

# ── 句子拆分参数 ──────────────────────────────────────────────────────────
_SENT_ENDINGS = set('。！？\n')
_MAX_CANDS_PER_SENTENCE = 60      # 单句最大候选数，防止极端长句 OOM
_MIN_SENTENCE_WORDS = 3            # 少于此数的句子跳过（无替换价值）
_MAX_SENTENCE_CHARS = 300          # 超长句再次切分（按逗号/分号）


# ── 同义词林加载 ──────────────────────────────────────────────────────────
def load_cilin(filepath: str = 'cilin.txt') -> dict:
    if not os.path.exists(filepath):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          os.path.basename(filepath))
        if os.path.exists(alt):
            filepath = alt

    syn_dict = {}
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line or '=' not in line:
                continue
            parts = line.split('=', 1)
            if len(parts) != 2:
                continue
            words = [w.strip() for w in parts[1].split() if w.strip()]
            if len(words) < 2:
                continue
            for w in words:
                syn_dict.setdefault(w, [])
                for other in words:
                    if other != w:
                        syn_dict[w].append(other)

    for w in syn_dict:
        syn_dict[w] = list(dict.fromkeys(syn_dict[w]))

    print(f"[Cilin] loaded {len(syn_dict)} entries")
    return syn_dict


# ── BERTScore 评估器（单例）────────────────────────────────────────────────
class BertScoreEvaluator:
    _instance = None

    def __init__(self, lang='zh'):
        if BERTScorer is None:
            raise ImportError("bert-score not installed")
        self.scorer = BERTScorer(lang=lang, rescale_with_baseline=True)
        print("[BERTScore] evaluator initialized")

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def batch_score(self, candidates: list, reference: str) -> list:
        refs = [reference] * len(candidates)
        _, _, f1 = self.scorer.score(candidates, refs)
        return [float(x) for x in f1.numpy()]


# ── 句子拆分 ──────────────────────────────────────────────────────────────
def _split_to_sentences(words: list) -> list:
    """
    将 jieba 分词结果按句界标点拆分为句子段。

    Returns:
        list of dict, each with:
            text, words, indices, global_to_local
    """
    sentences = []
    cur_words = []
    cur_indices = []
    start_idx = 0

    for i, w in enumerate(words):
        cur_words.append(w)
        cur_indices.append(i)
        if w and any(w.endswith(c) for c in _SENT_ENDINGS):
            text = ''.join(cur_words)
            if text.strip():
                g2l = {g: l for l, g in enumerate(cur_indices)}
                sentences.append({
                    'text': text,
                    'words': cur_words[:],
                    'indices': cur_indices[:],
                    'global_to_local': g2l,
                })
            cur_words = []
            cur_indices = []
            start_idx = i + 1

    # remaining words after last sentence ending
    if cur_words:
        text = ''.join(cur_words)
        if text.strip():
            g2l = {g: l for l, g in enumerate(cur_indices)}
            sentences.append({
                'text': text,
                'words': cur_words[:],
                'indices': cur_indices[:],
                'global_to_local': g2l,
            })

    # safety: 超长句按逗号/分号二次切分
    final = []
    _SUB_ENDINGS = set('，；；')
    for sent in sentences:
        if len(sent['text']) <= _MAX_SENTENCE_CHARS:
            final.append(sent)
            continue
        sub_words = []
        sub_indices = []
        for j, w in enumerate(sent['words']):
            sub_words.append(w)
            sub_indices.append(sent['indices'][j])
            if w and any(w.endswith(c) for c in _SUB_ENDINGS):
                t = ''.join(sub_words)
                if t.strip():
                    g2l = {g: l for l, g in enumerate(sub_indices)}
                    final.append({
                        'text': t, 'words': sub_words[:], 'indices': sub_indices[:],
                        'global_to_local': g2l,
                    })
                sub_words = []
                sub_indices = []
        if sub_words:
            t = ''.join(sub_words)
            if t.strip():
                g2l = {g: l for l, g in enumerate(sub_indices)}
                final.append({
                    'text': t, 'words': sub_words[:], 'indices': sub_indices[:],
                    'global_to_local': g2l,
                })

    return final


# ── 核心攻击函数 ──────────────────────────────────────────────────────────
def synonym_attack(
    text: str,
    syn_dict: dict,
    replace_prob: float = 0.25,
    max_replacements: int = 5,
    similarity_threshold: float = 0.85,
    seed: int = 42,
) -> dict:
    """
    词汇级同义词替换攻击（v2: 句子级拆分，放开全部候选）

    将输入文本拆分为句子，逐句用全部同义词构建候选并计算 BERTScore，
    阈值 ≥ 0.80 保证语义质量。
    """
    if not _deps_ok:
        return {'attacked_text': text, 'attack_info': [],
                'num_replaced': 0, 'avg_bertscore': 0.0}

    random.seed(seed)
    words = jieba.lcut(text)
    sentences = _split_to_sentences(words)

    all_selected = []
    total_replaced = 0
    failed_sentences = 0

    for sent in sentences:
        # skip very short sentences
        if len(sent['words']) < _MIN_SENTENCE_WORDS:
            continue

        # find replaceable words within this sentence (use ALL synonyms)
        replaceable = []
        for global_idx, w in zip(sent['indices'], sent['words']):
            if w in syn_dict and len(syn_dict[w]) > 0 and random.random() < replace_prob:
                local_idx = sent['global_to_local'][global_idx]
                replaceable.append(
                    (global_idx, local_idx, w, syn_dict[w])  # 全部同义词
                )

        if not replaceable:
            continue

        # build candidates (only modify words in this sentence)
        candidates = []
        for global_idx, local_idx, word, cands in replaceable:
            for cand in cands:
                if len(candidates) >= _MAX_CANDS_PER_SENTENCE:
                    break
                sent_words = sent['words'][:]
                sent_words[local_idx] = cand
                candidates.append({
                    'global_idx': global_idx,
                    'local_idx': local_idx,
                    'word': word,
                    'cand': cand,
                    'sent_text': ''.join(sent_words),
                })

        if not candidates:
            continue

        # BERTScore per sentence (memory-friendly)
        try:
            scorer = BertScoreEvaluator.get_instance()
            cand_texts = [c['sent_text'] for c in candidates]
            scores = scorer.batch_score(cand_texts, sent['text'])
            for c, s in zip(candidates, scores):
                c['score'] = s
        except Exception as e:
            failed_sentences += 1
            continue
        finally:
            # free references to help GC
            del cand_texts

        # select top (one replacement per position)
        candidates.sort(key=lambda x: x['score'], reverse=True)
        used_local = set()
        for c in candidates:
            if c['local_idx'] in used_local:
                continue
            if c['score'] < similarity_threshold:
                continue
            all_selected.append(c)
            used_local.add(c['local_idx'])
            total_replaced += 1
            if total_replaced >= max_replacements:
                break

        if total_replaced >= max_replacements:
            break

    if failed_sentences > 0:
        print(f"  [WARN] {failed_sentences} sentences had BERTScore errors")

    # apply replacements to global word list
    new_words = words.copy()
    attack_info = []
    for item in all_selected:
        new_words[item['global_idx']] = item['cand']
        attack_info.append({
            'word': item['word'],
            'replacement': item['cand'],
            'score': item['score'],
        })

    return {
        'attacked_text': ''.join(new_words),
        'attack_info': attack_info,
        'num_replaced': len(attack_info),
        'avg_bertscore': (sum(x['score'] for x in attack_info) / len(attack_info)
                          if attack_info else 0.0),
    }


# ── 评估函数 ──────────────────────────────────────────────────────────────
def compute_similarity(original: str, attacked: str) -> float:
    def chars(s):
        return set(c for c in s if c.strip())
    a, b = chars(original), chars(attacked)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_attack_strength(num_replaced: int, original_text: str) -> float:
    if num_replaced == 0:
        return 0.0
    word_count = max(len(jieba.lcut(original_text)), 1)
    return min(1.0, num_replaced / word_count)


# ── 重试配置 ──────────────────────────────────────────────────────────────
# 策略：保持攻击强度一致性
#   1) 首次：preset prob + seed
#   2) 重试：同 prob + 换种子（最多3次，不同随机词选择）
#   3) 兜底：prob=1.0（确保词典覆盖的词全部参与）
RETRY_SEED_OFFSETS = [999, 1999, 2999]   # 换种子的偏移量
RETRY_REPLACE_PROB = 1.0                  # 兜底概率


# ── 数据加载 ─────────────────────────────────────────────────────────────
HC3_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'datasets', 'HC3-Chinese')
SUBSETS = ['open_qa', 'baike', 'finance', 'law', 'medicine',
           'nlpcc_dbqa', 'psychology']


def _load_jsonl(path: str) -> list:
    items = []
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def extract_text(val) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list) and val:
        first = val[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            return first.get('text', '')
    return ''


def load_hc3_chinese(subset: str = None, limit: int = None) -> list:
    if not os.path.exists(HC3_DIR):
        raise FileNotFoundError(f"HC3-Chinese directory not found: {HC3_DIR}")

    if subset:
        paths = [os.path.join(HC3_DIR, f"{subset}.jsonl")]
        subset_name = subset
    else:
        paths = [os.path.join(HC3_DIR, f"{s}.jsonl") for s in SUBSETS
                 if os.path.exists(os.path.join(HC3_DIR, f"{s}.jsonl"))]
        subset_name = 'all'

    all_items = []
    for p in paths:
        if os.path.exists(p):
            all_items.extend(_load_jsonl(p))

    if limit:
        all_items = all_items[:limit]

    result = []
    for i, item in enumerate(all_items):
        question = item.get('question', '')
        if not question:
            continue

        human_text = extract_text(item.get('human_answers', []))
        ai_text = extract_text(item.get('chatgpt_answers', []))

        if human_text:
            result.append({
                'id': i * 2,
                'subset': subset_name,
                'question': question,
                'text': human_text,
                'text_type': 'human_answer',
                'label': 0,
            })
        if ai_text:
            result.append({
                'id': i * 2 + 1,
                'subset': subset_name,
                'question': question,
                'text': ai_text,
                'text_type': 'chatgpt_answer',
                'label': 1,
            })

    return result


# ── 逐样本处理 ────────────────────────────────────────────────────────────
def process_sample(sample: dict, syn_dict: dict, preset: dict, seed: int, level: str) -> list:
    original_text = sample['text']
    results = []

    # 首次尝试
    result = synonym_attack(
        original_text, syn_dict,
        replace_prob=preset['replace_prob'],
        max_replacements=preset['max_replacements'],
        similarity_threshold=preset['similarity_threshold'],
        seed=seed + sample['id'],
    )
    attacked = result['attacked_text']
    strength = compute_attack_strength(result['num_replaced'], original_text)

    results.append({
        'id': sample['id'],
        'subset': sample.get('subset', 'all'),
        'question': sample['question'],
        'text_type': sample.get('text_type', 'unknown'),
        'label': sample['label'],
        'original_text': original_text,
        'adversarial_text': attacked,
        'attack_type': 'word',
        'attack_method': 'cilin_synonym_bertscore',
        'similarity_score': compute_similarity(original_text, attacked),
        'attack_strength': strength,
        'changed': attacked != original_text,
        'level': level,
        'num_replaced': result['num_replaced'],
        'avg_bertscore': result['avg_bertscore'],
    })

    # 首次 0 替换 → 换种子重试（保持同 prob），仍 0 → 兜底 prob=1.0
    if result['num_replaced'] == 0:
        # 阶段1：同 prob 换种子，最多3次
        for offset in RETRY_SEED_OFFSETS:
            r = synonym_attack(
                original_text, syn_dict,
                replace_prob=preset['replace_prob'],
                max_replacements=preset['max_replacements'],
                similarity_threshold=preset['similarity_threshold'],
                seed=seed + sample['id'] + offset,
            )
            if r['num_replaced'] > 0:
                results.append({
                    'id': sample['id'],
                    'subset': sample.get('subset', 'all'),
                    'question': sample['question'],
                    'text_type': sample.get('text_type', 'unknown'),
                    'label': sample['label'],
                    'original_text': original_text,
                    'adversarial_text': r['attacked_text'],
                    'attack_type': 'word',
                    'attack_method': 'cilin_synonym_bertscore_retry',
                    'similarity_score': compute_similarity(original_text, r['attacked_text']),
                    'attack_strength': compute_attack_strength(r['num_replaced'], original_text),
                    'changed': True,
                    'level': level,
                    'num_replaced': r['num_replaced'],
                    'avg_bertscore': r['avg_bertscore'],
                })
                break

        # 阶段2：所有换种子仍 0 → 放开 prob=1.0 兜底
        if results[-1]['num_replaced'] == 0:
            r = synonym_attack(
                original_text, syn_dict,
                replace_prob=RETRY_REPLACE_PROB,
                max_replacements=preset['max_replacements'],
                similarity_threshold=preset['similarity_threshold'],
                seed=seed + sample['id'] + 9999,
            )
            if r['num_replaced'] > 0:
                results.append({
                    'id': sample['id'],
                    'subset': sample.get('subset', 'all'),
                    'question': sample['question'],
                    'text_type': sample.get('text_type', 'unknown'),
                    'label': sample['label'],
                    'original_text': original_text,
                    'adversarial_text': r['attacked_text'],
                    'attack_type': 'word',
                    'attack_method': 'cilin_synonym_bertscore_fullprob',
                    'similarity_score': compute_similarity(original_text, r['attacked_text']),
                    'attack_strength': compute_attack_strength(r['num_replaced'], original_text),
                    'changed': True,
                    'level': level,
                    'num_replaced': r['num_replaced'],
                    'avg_bertscore': r['avg_bertscore'],
                })

    return results


# ── 主入口 ────────────────────────────────────────────────────────────────
def run(subset: str = None, batch: int = 10, output: str = None,
        seed: int = 42, level: str = 'low') -> str:
    if not _deps_ok:
        print("[WordAttack] missing dependencies, skipping")
        return output

    random.seed(seed)
    preset = PRESETS[level]

    print(f"[WordAttack] level: {level.upper()} (sentence-split, all candidates)")
    print(f"  replace_prob={preset['replace_prob']}, "
          f"max_rep={preset['max_replacements']}, "
          f"threshold={preset['similarity_threshold']}")

    cilin_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cilin.txt')
    syn_dict = load_cilin(cilin_path)

    samples = load_hc3_chinese(subset, limit=batch)
    print(f"[WordAttack] loaded: {len(samples)} samples")

    all_results = []
    for idx, sample in enumerate(samples):
        all_results.extend(process_sample(sample, syn_dict, preset, seed, level))
        if (idx + 1) % 100 == 0:
            changed = sum(1 for r in all_results if r['changed'])
            print(f"  [{idx+1}/{len(samples)}] changed={changed}")

    total = len(all_results)
    changed_count = sum(1 for r in all_results if r['changed'])
    human_count = sum(1 for r in all_results if r['label'] == 0)
    ai_count = total - human_count
    avg_sim = sum(r['similarity_score'] for r in all_results) / max(total, 1)
    avg_str = sum(r['attack_strength'] for r in all_results) / max(total, 1)
    replaced_avg = sum(r['num_replaced'] for r in all_results) / max(total, 1)

    print(f"[WordAttack] human: {human_count}, AI: {ai_count}")
    print(f"[WordAttack] changed: {changed_count}/{total}")
    print(f"[WordAttack] avg replacements: {replaced_avg:.1f}")
    print(f"[WordAttack] avg similarity: {avg_sim:.2%}")
    print(f"[WordAttack] avg strength: {avg_str:.2%}")

    if output:
        os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
        with open(output, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"[WordAttack] saved: {output}")

    return output


def _print_presets():
    print("\nPresets (all synonyms, BERTScore threshold ensures quality):")
    for name, cfg in PRESETS.items():
        print(f"  {name.upper():6s}  prob={cfg['replace_prob']*100:.0f}%  "
              f"max_rep={cfg['max_replacements']}  threshold={cfg['similarity_threshold']}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='word attack (v2 sentence-split)')
    parser.add_argument('--subset', '-s', choices=SUBSETS, default=None)
    parser.add_argument('--batch', '-b', type=int, default=10)
    parser.add_argument('--output', '-o', default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--level', '-l', choices=['low', 'medium', 'high'],
                        default='low')
    args = parser.parse_args()
    _print_presets()
    run(subset=args.subset, batch=args.batch, output=args.output,
        seed=args.seed, level=args.level)
