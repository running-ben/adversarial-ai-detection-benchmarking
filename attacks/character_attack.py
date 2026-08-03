# -*- coding: utf-8 -*-
"""
Character-level Attack Module
==============================
从本地 HC3-Chinese 数据集加载数据，执行字符级攻击，输出标准化结果。

依赖:
    pip install opencc datasets

形近字表:
    similar_mapping.json  (需放在项目根目录或 datasets/ 下)
"""
import os
import sys
import json
import random
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple

# ============================================================
# 路径配置
# ============================================================
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / 'datasets' / 'HC3-Chinese'
SUBSETS = ['open_qa', 'baike', 'finance', 'law', 'medicine', 'test',
           'nlpcc_dbqa', 'psychology', 'unified']

SIMILAR_MAP_PATH = SCRIPT_DIR / 'similar_mapping.json'
if not SIMILAR_MAP_PATH.exists():
    SIMILAR_MAP_PATH = SCRIPT_DIR / 'datasets' / 'similar_mapping.json'

# ============================================================
# 外部依赖
# ============================================================
import opencc
s2t_converter = opencc.OpenCC('s2t')
t2s_converter = opencc.OpenCC('t2s')

# ============================================================
# 标点映射
# ============================================================
PUNCT_FULL_TO_HALF = {
    '\u3002': '.', '\uff0c': ',', '\uff01': '!', '\uff1f': '?',
    '\uff1b': ';', '\uff1a': ':', '\uff08': '(', '\uff09': ')',
    '\u3010': '[', '\u3011': ']', '\u300c': '"', '\u300d': '"',
    '\u3001': ',', '\u2014': '-', '\uff5e': '~', '\u00b7': '.',
}
PUNCT_HALF_TO_FULL = {v: k for k, v in PUNCT_FULL_TO_HALF.items()}
ZWC_CHARS = ['\u200B', '\u200C', '\u200D', '\uFEFF']

# ============================================================
# 攻击配置
# ============================================================
# 攻击强度预设
# ============================================================
class CharAttackConfig:
    """字符级攻击配置，支持低/中/高三档强度预设"""

    def __init__(self, level: str = 'low'):
        self.level = level
        preset = PRESETS.get(level, PRESETS['low'])
        self.punct_ratio = preset['punct_ratio']
        self.zwc_ratio = preset['zwc_ratio']
        self.similar_prob = preset['similar_prob']
        self.trad_prob = preset['trad_prob']


PRESETS = {
    'low': {
        'punct_ratio': 0.1,
        'zwc_ratio': 0.005,
        'similar_prob': 0.0005,
        'trad_prob': 0.005,
    },
    'medium': {
        'punct_ratio': 0.3,
        'zwc_ratio': 0.02,
        'similar_prob': 0.002,
        'trad_prob': 0.02,
    },
    'high': {
        'punct_ratio': 0.6,
        'zwc_ratio': 0.05,
        'similar_prob': 0.005,
        'trad_prob': 0.05,
    },
}


def _print_presets():
    print("\n=== 攻击强度预设 ===")
    for name, p in PRESETS.items():
        print(f"\n【{name.upper()}】")
        print(f"  标点互换比例:    {p['punct_ratio']:.1%}")
        print(f"  零宽字符比例:    {p['zwc_ratio']:.2%}")
        print(f"  形近字概率:      {p['similar_prob']:.4f}")
        print(f"  繁简转换概率:    {p['trad_prob']:.2%}")
    print()

# ============================================================
# 形近字表加载
# ============================================================
def load_similar_chars_map(json_path: str = None) -> dict:
    if json_path is None:
        json_path = str(SIMILAR_MAP_PATH)
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

SIMILAR_CHARS_MAP = load_similar_chars_map()

# ============================================================
# 数据加载
# ============================================================
def load_hc3_chinese(subset: str = None, limit: int = None) -> List[Dict]:
    if subset:
        path = DATA_DIR / f"{subset}.jsonl"
    else:
        path = DATA_DIR / "all.jsonl"

    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")

    samples = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            try:
                record = json.loads(line.strip())
                q = record.get('question', '')
                human = record.get('human_answers', [])
                chatgpt = record.get('chatgpt_answers', [])
                if not q.strip() or (not human and not chatgpt):
                    continue
                samples.append({
                    'id': i,
                    'subset': subset or 'all',
                    'question': q,
                    'human_answer': human[0] if human else '',
                    'chatgpt_answer': chatgpt[0] if chatgpt else '',
                })
            except json.JSONDecodeError:
                continue
    return samples

# ============================================================
# 攻击函数（各自独立含重试逻辑）
# ============================================================

def full_half_width_punctuation_swap(text, swap_ratio=0.3, mode='both',
                                      max_retries: int = 20) -> Tuple[str, str, bool]:
    """
    标点全半角互换
    失败条件: 文本中无可互换的标点，或随机抽样后未选中任何标点
    重试策略: 更换随机种子重试
    """
    for attempt in range(max_retries):
        if attempt > 0:
            random.seed(random.randint(0, 2**31))

        text_chars = list(text)
        swap_indices = []

        for i, char in enumerate(text_chars):
            if mode in ['half2full', 'both'] and char in PUNCT_HALF_TO_FULL:
                swap_indices.append(i)
            elif mode in ['full2half', 'both'] and char in PUNCT_FULL_TO_HALF:
                swap_indices.append(i)

        if not swap_indices:
            return text, 'punct_swap(0)', False

        num_to_swap = max(1, int(len(swap_indices) * swap_ratio))
        selected = random.sample(swap_indices, min(num_to_swap, len(swap_indices)))
        for idx in selected:
            char = text_chars[idx]
            if mode == 'half2full' and char in PUNCT_HALF_TO_FULL:
                text_chars[idx] = PUNCT_HALF_TO_FULL[char]
            elif mode == 'full2half' and char in PUNCT_FULL_TO_HALF:
                text_chars[idx] = PUNCT_FULL_TO_HALF[char]
            elif mode == 'both':
                if char in PUNCT_HALF_TO_FULL:
                    text_chars[idx] = PUNCT_HALF_TO_FULL[char]
                elif char in PUNCT_FULL_TO_HALF:
                    text_chars[idx] = PUNCT_FULL_TO_HALF[char]

        result = ''.join(text_chars)
        if result != text:
            return result, f'punct_swap({len(selected)})', True

    return text, 'punct_swap(0)', False


def insert_zero_width_chars(text, insertion_ratio=0.02, zwc_type='mixed',
                             max_retries: int = 20) -> Tuple[str, str, bool]:
    """
    插入零宽字符
    失败条件: 随机概率未选中任何字符插入
    重试策略: 更换随机种子重试
    """
    for attempt in range(max_retries):
        if attempt > 0:
            random.seed(random.randint(0, 2**31))

        if zwc_type == 'mixed':
            chars_to_use = ZWC_CHARS
        else:
            chars_map = {
                'space': '\u200b', 'joiner': '\u200d',
                'non-joiner': '\u200c', 'no-break': '\ufeff',
            }
            chars_to_use = [chars_map.get(zwc_type, '\u200b')]

        result = []
        inserted = 0
        for char in text:
            result.append(char)
            if random.random() < insertion_ratio:
                result.append(random.choice(chars_to_use))
                inserted += 1

        result_str = ''.join(result)
        if result_str != text:
            return result_str, f'zwc({inserted})', True

    return text, 'zwc(0)', False


def typo_attack(text, similar_prob=0.001, trad_prob=0.01, seed=None,
                max_retries: int = 20) -> Tuple[str, str, bool]:
    """
    综合错别字攻击（形近字 + 繁简转换）
    失败条件: 无中文字符，或概率未选中任何字符
    重试策略: 更换随机种子重试
    """
    for attempt in range(max_retries):
        if attempt > 0:
            random.seed(random.randint(0, 2**31))

        chars = list(text)
        replaced = 0

        for i, ch in enumerate(chars):
            if not ('\u4e00' <= ch <= '\u9fff'):
                continue

            attacked = False

            # 形近字攻击
            if not attacked and similar_prob > 0 and random.random() < similar_prob:
                if ch in SIMILAR_CHARS_MAP:
                    candidates = SIMILAR_CHARS_MAP[ch]
                    if candidates:
                        chars[i] = random.choice(candidates)
                        attacked = True
                        replaced += 1

            # 繁简转换攻击
            if not attacked and trad_prob > 0 and random.random() < trad_prob:
                direction = random.choice(['s2t', 't2s'])
                converter = s2t_converter if direction == 's2t' else t2s_converter
                converted = converter.convert(ch)
                if converted != ch:
                    chars[i] = converted
                    attacked = True
                    replaced += 1

        result = ''.join(chars)
        if result != text:
            return result, f'typo({replaced})', True

    return text, 'typo(0)', False


def combined_attack(text, punctuation_ratio=0.2, zwc_ratio=0.015,
                    similar_prob=0.001, trad_prob=0.01, seed=None,
                    max_retries: int = 20) -> Tuple[str, str, bool]:
    """
    组合攻击：标点互换 → 零宽字符 → 形近字/繁简
    每个子攻击独立重试，只要任一有变化就算整体成功
    """
    if seed is not None:
        random.seed(seed)

    methods = []
    changed_any = False

    # 标点互换
    text, method, changed = full_half_width_punctuation_swap(
        text, swap_ratio=punctuation_ratio, mode='both', max_retries=max_retries
    )
    methods.append(method)
    if changed:
        changed_any = True

    # 零宽字符
    text, method, changed = insert_zero_width_chars(
        text, insertion_ratio=zwc_ratio, zwc_type='mixed', max_retries=max_retries
    )
    methods.append(method)
    if changed:
        changed_any = True

    # 形近字/繁简
    text, method, changed = typo_attack(
        text, similar_prob=similar_prob, trad_prob=trad_prob, seed=seed, max_retries=max_retries
    )
    methods.append(method)
    if changed:
        changed_any = True

    method_str = '+'.join(m for m in methods
                          if m not in ['punct_swap(0)', 'zwc(0)', 'typo(0)']) or 'none'

    return text, method_str, changed_any

# ============================================================
# 处理单个样本
# ============================================================
def process_sample(sample: Dict, config: CharAttackConfig = None,
                   seed: int = None, max_retries: int = 20,
                   level: str = 'low') -> List[Dict]:
    if seed is not None:
        random.seed(seed + sample['id'])
    if config is None:
        config = CharAttackConfig(level=level)

    results = []

    def attack_and_record(text_type: str, label: int, text: str):
        if not text:
            return

        adv_text, method, changed = combined_attack(
            text,
            punctuation_ratio=config.punct_ratio,
            zwc_ratio=config.zwc_ratio,
            similar_prob=config.similar_prob,
            trad_prob=config.trad_prob,
            seed=seed,
            max_retries=max_retries,
        )

        if changed:
            change_ratio = sum(1 for a, b in zip(text, adv_text) if a != b) / max(len(text), 1)
            sim = len(set(text) & set(adv_text)) / max(len(set(text)), len(set(adv_text)), 1)
            results.append({
                'id': sample['id'],
                'subset': sample['subset'],
                'question': sample['question'],
                'text_type': text_type,
                'label': label,
                'original_text': text,
                'adversarial_text': adv_text,
                'attack_type': 'char',
                'attack_method': method,
                'similarity_score': sim,
                'attack_strength': change_ratio,
                'changed': changed,
                'level': level,
            })

    attack_and_record('human_answer', 0, sample['human_answer'])
    attack_and_record('chatgpt_answer', 1, sample['chatgpt_answer'])

    return results

# ============================================================
# 主处理函数
# ============================================================
def run(subset: str = None, batch: int = None,
        output: str = None, seed: int = 42,
        level: str = 'low') -> str:
    random.seed(seed)

    subset_name = subset or 'all'
    samples = load_hc3_chinese(subset, limit=batch)

    all_results = []
    config = CharAttackConfig(level=level)

    for sample in samples:
        results = process_sample(sample, config, seed=seed, level=level)
        all_results.extend(results)

    total = len(all_results)
    human_count = sum(1 for r in all_results if r['label'] == 0)
    ai_count = sum(1 for r in all_results if r['label'] == 1)
    avg_sim = sum(r['similarity_score'] for r in all_results) / max(total, 1)
    avg_str = sum(r['attack_strength'] for r in all_results) / max(total, 1)

    print(f"[CharAttack] 强度: {level}")
    print(f"[CharAttack] 加载: {len(samples)} 条样本")
    print(f"[CharAttack] 人类回答: {human_count} 条变化")
    print(f"[CharAttack] AI回答: {ai_count} 条变化")
    print(f"[CharAttack] 总样本: {total}")
    print(f"[CharAttack] 平均相似度: {avg_sim:.2%}")
    print(f"[CharAttack] 平均强度: {avg_str:.2%}")

    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = f"output/char_{subset_name}_{timestamp}.json"

    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"[CharAttack] 结果已保存: {output}")
    return output

# ============================================================
# 命令行入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='字符级攻击模块')
    parser.add_argument('--subset', '-s', choices=SUBSETS, default=None)
    parser.add_argument('--batch', '-b', type=int, default=10)
    parser.add_argument('--output', '-o', default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--level', '-l', choices=['low', 'medium', 'high'],
                        default='low',
                        help='攻击强度: low(默认)/medium/high')

    args = parser.parse_args()
    _print_presets()
    run(subset=args.subset, batch=args.batch,
        output=args.output, seed=args.seed, level=args.level)
