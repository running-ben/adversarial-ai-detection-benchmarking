# -*- coding: utf-8 -*-
"""
Sentence-level Attack Module
============================
从本地 HC3-Chinese 数据集加载数据，执行句子级改写攻击，输出标准化结果。

依赖:
    pip install ltp bert-score

规则分类:
  LTP句法级 (9条): 把字句/被字句/话题化/反问转陈述/双重否定/
                   肯定否定互转/状语前置/定语重排/分句互换
  纯结构模式 (6条): 主语强调句/名词被动式/陈述转感叹/
                   主语强调-无/条件换序/让步转折换序
"""
import os
import re
import sys
import json
import random
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

# Windows UTF-8 输出
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# 路径配置
# ============================================================
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / 'datasets' / 'HC3-Chinese'
SUBSETS = ['open_qa', 'baike', 'finance', 'law', 'medicine',
           'nlpcc_dbqa', 'psychology']

# ============================================================
# 攻击强度预设
# ============================================================
class SentenceAttackConfig:
    """句子级攻击配置，统一使用全部18条规则，三档仅区分候选数量和阈值"""

    def __init__(self, level: str = 'low'):
        self.level = level
        preset = PRESETS.get(level, PRESETS['low'])
        self.top_k = preset['top_k']
        self.min_score = preset['min_score']
        self.paraphrase_prob = preset['paraphrase_prob']

    def __repr__(self):
        return (f"SentenceAttackConfig(level={self.level}, "
                f"top_k={self.top_k}, min_score={self.min_score:.2f}, "
                f"prob={self.paraphrase_prob})")


PRESETS = {
    'low': {
        'top_k': 1,            # 最多返回 1 条改写
        'min_score': 0.85,    # 语义相似度阈值（严格）
        'paraphrase_prob': 0.5,
    },
    'medium': {
        'top_k': 2,
        'min_score': 0.75,
        'paraphrase_prob': 0.6,
    },
    'high': {
        'top_k': 3,
        'min_score': 0.60,
        'paraphrase_prob': 0.8,
    },
}


def _print_presets():
    print("\n=== 句子级攻击预设 ===")
    print("（统一使用全部 18 条规则，规则覆盖率低时不区分强度）")
    for name, p in PRESETS.items():
        print(f"\n【{name.upper()}】")
        print(f"  最多候选数:    top_k={p['top_k']}")
        print(f"  BERTScore阈值: {p['min_score']:.2f}")
        print(f"  改写应用概率:  {p['paraphrase_prob']:.0%}")
    print()


# ============================================================
# BERT 参数（保留原有 Config 兼容性）
# ============================================================
@dataclass
class Config:
    paraphrase_prob: float = 0.5
    min_score: float = 0.8
    top_k: int = 3
    bert_model: str = "bert-base-chinese"
    bert_lang: str = "zh"

config = Config()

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
# BERT-score 语义相似度
# ============================================================
try:
    from ltp import LTP

    class SyntacticParser:
        def __init__(self):
            self.ltp = LTP()
            print("[INFO] LTP 模型加载完成（离线可用）")

        def parse(self, sentence: str) -> Tuple[List[str], List[str],
                                                 List[Tuple[int, str]], List[Tuple[int, str]]]:
            result = self.ltp.pipeline(sentence, tasks=['cws', 'pos', 'sdp', 'dep'])
            words = list(result.cws)
            postags = list(result.pos)
            sdp_heads = [int(h) for h in result.sdp['head']]
            sdp_labels = list(result.sdp['label'])
            sdp_arcs = list(zip(sdp_heads, sdp_labels))
            dep_heads = [int(h) for h in result.dep['head']]
            dep_labels = list(result.dep['label'])
            dep_arcs = list(zip(dep_heads, dep_labels))
            return words, postags, sdp_arcs, dep_arcs

    _parser: Optional[SyntacticParser] = None
    def get_parser() -> SyntacticParser:
        global _parser
        if _parser is None:
            _parser = SyntacticParser()
        return _parser

except ImportError:
    print("[WARNING] ltp 未安装，将使用简化 Mock 解析器")
    print("          安装命令：pip install ltp")

    class MockParser:
        def parse(self, sentence: str):
            words = list(sentence)
            postags = ['X'] * len(words)
            arcs = [(0, 'Root')] + [(i, 'ATT') for i in range(1, len(words))]
            return words, postags, arcs, arcs

    _parser = MockParser()
    get_parser = lambda: _parser


# ============================================================
# BERT-score 语义相似度
# ============================================================
_bert_scorer = None

def get_bert_scorer():
    global _bert_scorer
    if _bert_scorer is None:
        try:
            from bert_score import score as bert_score_func
            _bert_scorer = bert_score_func
            print("[INFO] BERT-score 已加载")
        except ImportError:
            print("[ERROR] bert-score 未安装：pip install bert-score")
            return None
    return _bert_scorer


def bert_score_similarity(refs: List[str], hyps: List[str], lang: str = "zh") -> List[List[float]]:
    scorer = get_bert_scorer()
    if scorer is None:
        return [[char_overlap(refs[i], hyps[i])] for i in range(len(hyps))]
    try:
        P, R, F1 = scorer(hyps, refs, lang=lang, verbose=False)
        scores = F1.tolist()
        return [[s] for s in scores]
    except Exception:
        return [[char_overlap(refs[i], hyps[i])] for i in range(len(hyps))]


def char_overlap(s1: str, s2: str) -> float:
    set1, set2 = set(s1), set(s2)
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / max(len(set1), len(set2))


# ============================================================
# 段落分句
# ============================================================
def split_paragraph(text: str) -> Tuple[List[str], List[str]]:
    punct_map_cn = {'.': '。', '!': '！', '?': '？'}

    def is_list_item_period(txt, pos):
        if pos > 0 and txt[pos - 1].isdigit():
            j = pos + 1
            while j < len(txt) and txt[j] in ' \t\n\r':
                j += 1
            if j < len(txt) and txt[j] not in '。！？.?!':
                return True
        return False

    sentences, punctuations = [], []
    current = ''
    i = 0
    text_len = len(text)

    while i < text_len:
        ch = text[i]
        is_end_punct = ch in '。！？.?!'
        if is_end_punct:
            if is_list_item_period(text, i):
                current += ch
                i += 1
                continue
            if current.strip() and len(current.strip()) >= 1:
                sentences.append(current.strip())
                punctuations.append(punct_map_cn.get(ch, '。'))
            current = ''
            i += 1
            while i < text_len and text[i] in ' \t\n\r':
                i += 1
            continue
        current += ch
        i += 1

    if current.strip():
        sentences.append(current.strip())
        punctuations.append('')

    return sentences, punctuations


# ============================================================
# 依存分析辅助函数
# ============================================================
def find_head_word(words, postags, sdp_arcs, dep_arcs=None) -> int:
    for i, (head, rel) in enumerate(sdp_arcs):
        if rel == 'Root':
            return i
    for i, pos in enumerate(postags):
        if pos.startswith('v'):
            return i
    return 0


def find_subject(words, postags, sdp_arcs, dep_arcs=None, head_idx=0) -> Optional[int]:
    head_1b = head_idx + 1
    for i, (head, rel) in enumerate(sdp_arcs):
        if rel == 'AGT' and head == head_1b:
            return i
    return None


def find_object(words, postags, sdp_arcs, dep_arcs=None, head_idx=0) -> Optional[int]:
    head_1b = head_idx + 1
    for i, (head, rel) in enumerate(sdp_arcs):
        if rel == 'PAT' and head == head_1b:
            return i
    return None


def find_adverbial(words, postags, sdp_arcs, dep_arcs=None, head_idx=0) -> List[int]:
    head_1b = head_idx + 1
    adv_labels = {'mDEPD', 'mRELA', 'LOC', 'TIME', 'mTIME'}
    return [i for i, (head, rel) in enumerate(sdp_arcs) if rel in adv_labels and head == head_1b]


# ============================================================
# 改写规则（LTP 句法级 9 条）
# ============================================================
def _get_verb_rest(words, postags, sdp_arcs, verb_idx, dep_arcs=None, obj_idx=None) -> Tuple[str, List[int]]:
    used = {verb_idx}
    verb_head_1b = verb_idx + 1
    if obj_idx is not None:
        exclude = {obj_idx}
    else:
        exclude = set()
        for i, (head, rel) in enumerate(sdp_arcs):
            if head == verb_head_1b and i > verb_idx and rel in {'PAT', 'CONT', 'VOB'}:
                exclude.add(i)
    suffix_parts = []
    for i, (head, rel) in enumerate(sdp_arcs):
        if i in exclude or i in used:
            continue
        if head == verb_head_1b and i > verb_idx:
            suffix_parts.append(words[i])
            used.add(i)
    for _ in range(2):
        changed = False
        for i, (head, rel) in enumerate(sdp_arcs):
            if i in used or i in exclude:
                continue
            if (head - 1) in used and i > verb_idx:
                suffix_parts.append(words[i])
                used.add(i)
                changed = True
        if not changed:
            break
    return ''.join(suffix_parts), sorted(used)


def rule_swap_subject_object(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """把字句: 主谓宾 -> 主+把+宾+谓+宾后"""
    head_idx = find_head_word(words, postags, sdp_arcs)
    sbv_idx = find_subject(words, postags, sdp_arcs, head_idx=head_idx)
    vob_idx = find_object(words, postags, sdp_arcs, head_idx=head_idx)
    if sbv_idx is not None and vob_idx is not None:
        subj = words[sbv_idx]
        obj = words[vob_idx]
        verb = words[head_idx]
        suffix, _ = _get_verb_rest(words, postags, sdp_arcs, head_idx, obj_idx=vob_idx)
        return f"{subj}把{obj}{verb}{suffix}"
    return None


def rule_passive_voice(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """被字句: 主谓宾 -> 宾+被+主+谓"""
    head_idx = find_head_word(words, postags, sdp_arcs)
    sbv_idx = find_subject(words, postags, sdp_arcs, head_idx=head_idx)
    vob_idx = find_object(words, postags, sdp_arcs, head_idx=head_idx)
    if sbv_idx is not None and vob_idx is not None:
        subj = words[sbv_idx]
        obj = words[vob_idx]
        verb = words[head_idx]
        suffix, _ = _get_verb_rest(words, postags, sdp_arcs, head_idx, obj_idx=vob_idx)
        return f"{obj}被{subj}{verb}{suffix}"
    return None


def rule_topicalization(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """话题化: 宾语前提为主语前"""
    sentence = ''.join(words)
    if '把' in words or '被' in words:
        return None
    head_idx = find_head_word(words, postags, sdp_arcs)
    sbv_idx = find_subject(words, postags, sdp_arcs, head_idx=head_idx)
    vob_idx = find_object(words, postags, sdp_arcs, head_idx=head_idx)
    if sbv_idx is None or vob_idx is None:
        return None
    if vob_idx < 3:
        return None
    obj_indices = {vob_idx}
    if dep_arcs is not None:
        visited = {vob_idx}
        queue = [vob_idx]
        while queue:
            cur = queue.pop(0)
            for j, (h, r) in enumerate(dep_arcs):
                if h == cur + 1 and j not in visited and r == 'ATT':
                    visited.add(j)
                    queue.append(j)
        obj_indices = visited
    obj_parts = [(i, words[i]) for i in obj_indices]
    obj_parts.sort(key=lambda x: x[0])
    obj_phrase = ''.join(w for _, w in obj_parts)
    suffix_parts = [w for i, w in enumerate(words) if i not in obj_indices]
    suffix = ''.join(suffix_parts)
    if obj_phrase and suffix:
        return f"{obj_phrase}，{suffix}"
    return None


def rule_double_negative(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """双重否定消除"""
    sentence = ''.join(words)
    patterns = [
        (r'不(.*?)没有', r'\1'),
        (r'没有(.*?)不', r'\1'),
    ]
    for pattern, replacement in patterns:
        new_sent = re.sub(pattern, replacement, sentence)
        if new_sent != sentence:
            return new_sent
    return None


def rule_negate_affirm(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """肯定<->否定互转"""
    sentence = ''.join(words)
    if any(w in words for w in {'吗', '呢', '什么', '？', '?'}):
        return None
    neg_count = sum(1 for w in words if w in {'不', '没', '没有', '未', '无'})
    if neg_count >= 2:
        return None
    head_idx = find_head_word(words, postags, sdp_arcs)
    if head_idx >= len(words):
        return None
    verb_pos = postags[head_idx] if head_idx < len(postags) else ''
    if not (verb_pos.startswith('v') or verb_pos.startswith('a')):
        return None
    head_1b = head_idx + 1
    modal_verbs = {'会', '能', '可以', '应该', '必须', '要', '愿意', '敢', '肯', '得', '能够'}
    neg_modal_map = {
        '会': '不会', '能': '不能', '可以': '不可以',
        '应该': '不应该', '要': '不必', '必须': '不一定',
        '愿意': '不愿意', '敢': '不敢', '肯': '不肯',
        '得': '不得', '能够': '不能',
    }
    modal_idx = None
    modal_word = None
    for i, (head, rel) in enumerate(sdp_arcs):
        if i < head_idx and words[i] in modal_verbs and head == head_1b:
            modal_idx = i
            modal_word = words[i]
            break
    if neg_count == 0:
        if modal_word and modal_idx is not None:
            neg_form = neg_modal_map.get(modal_word, f'不{modal_word}')
            parts = list(words)
            parts[modal_idx] = neg_form
            parts.insert(head_idx, '不')
            result = ''.join(parts)
            if result.count('不') <= 2:
                return result
        elif verb_pos.startswith('a'):
            degree_words = {'非常', '很', '特别', '十分', '相当', '极', '极其', '格外', '太'}
            degree_indices = []
            for i, (head, rel) in enumerate(sdp_arcs):
                if i < head_idx and words[i] in degree_words and head == head_1b:
                    degree_indices.append(i)
            parts = [w for i, w in enumerate(words) if i not in degree_indices]
            new_head = head_idx - len([d for d in degree_indices if d < head_idx])
            parts.insert(new_head, '不是不')
            result = ''.join(parts)
            if result.count('不') <= 2:
                return result
        elif verb_pos.startswith('v'):
            vob_idx = find_object(words, postags, sdp_arcs, head_idx=head_idx)
            if vob_idx is not None:
                parts = list(words)
                parts.insert(head_idx, '不会不')
                result = ''.join(parts)
                if result.count('不') <= 2:
                    return result
    elif neg_count == 1:
        neg_words_info = [(i, w) for i, w in enumerate(words) if w in {'不', '没', '没有', '未', '无'}]
        if neg_words_info:
            neg_pos, _ = neg_words_info[0]
            parts = list(words)
            del parts[neg_pos]
            result = ''.join(parts)
            if result != sentence and len(result) >= 2:
                return result
    return None


def rule_insert_adv_to_front(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """状语前置（时间/地点/方式状语前提）"""
    head_idx = find_head_word(words, postags, sdp_arcs)
    sbv_idx = find_subject(words, postags, sdp_arcs, head_idx=head_idx)
    head_1b = head_idx + 1
    MOOD_WORDS = {'了', '啊', '呢', '吧', '呀', '哦', '嘛', '呵', '咧', '嘞'}
    time_adv_indices, loc_adv_indices, manner_adv_indices = [], [], []
    for i, (head, rel) in enumerate(sdp_arcs):
        if i == head_idx or i == sbv_idx:
            continue
        if head == head_1b:
            if rel in {'TIME', 'mTIME', 'tADV'}:
                time_adv_indices.append(i)
            elif rel == 'LOC':
                loc_adv_indices.append(i)
            elif rel == 'MANN':
                manner_adv_indices.append(i)
    # 方式状语转补语
    if manner_adv_indices:
        man_idx = manner_adv_indices[0]
        man_parts = [words[man_idx]]
        for j, (h, r) in enumerate(sdp_arcs):
            if h == man_idx + 1 and r in {'mDEPD', 'u'} and words[j] == '地':
                man_parts.append(words[j])
                break
        manner_phrase = ''.join(man_parts)
        manner_core = manner_phrase.rstrip('的')
        subj = words[sbv_idx] if sbv_idx is not None else ''
        verb = words[head_idx]
        obj_idx = find_object(words, postags, sdp_arcs, head_idx=head_idx)
        suffix_parts = []
        exclude = {man_idx, head_idx}
        if sbv_idx is not None:
            exclude.add(sbv_idx)
        if obj_idx is not None:
            exclude.add(obj_idx)
        for j, (h, r) in enumerate(sdp_arcs):
            if h == man_idx + 1 and r in {'mDEPD', 'u'}:
                exclude.add(j)
        for j, (h, r) in enumerate(sdp_arcs):
            if j in exclude:
                continue
            if h == head_1b and j > head_idx:
                if words[j] not in MOOD_WORDS:
                    suffix_parts.append(words[j])
        if subj and verb and manner_core:
            obj_str = words[obj_idx] if obj_idx is not None else ''
            suffix_str = ''.join(suffix_parts)
            return f"{subj}{verb}{suffix_str}{obj_str}得很{manner_core}"
    # 时间/频率/地点状语前置
    frontable = time_adv_indices + loc_adv_indices
    skip_positions = set(range(4))
    if sbv_idx is not None:
        skip_positions.add(sbv_idx)
    frontable = [i for i in frontable if words[i] not in MOOD_WORDS and i not in skip_positions]
    if not frontable:
        return None
    used_indices = set()
    chunks = []
    for start_idx in sorted(frontable):
        if start_idx in used_indices:
            continue
        chunk_indices = [start_idx]
        queue = [start_idx]
        visited = {start_idx}
        while queue:
            cur = queue.pop(0)
            cur_1b = cur + 1
            for j, (h, r) in enumerate(sdp_arcs):
                if h == cur_1b and j not in visited:
                    w = words[j]
                    if w in MOOD_WORDS:
                        continue
                    if r in {'mDEPD', 'u'} or postags[j] in {'u', 'd'}:
                        queue.append(j)
                        visited.add(j)
                        chunk_indices.append(j)
                    elif postags[j] == 'p' and r in {'mRELA', 'mDEPD'}:
                        queue.append(j)
                        visited.add(j)
                        chunk_indices.append(j)
        chunk_indices.sort()
        used_indices |= set(chunk_indices)
        chunks.append((chunk_indices[0], ''.join(words[i] for i in chunk_indices)))
    chunks.sort(key=lambda x: x[0])
    adv_phrase = ''.join(c for _, c in chunks)
    rest = ''.join(w for i, w in enumerate(words) if i not in used_indices)
    return f"{adv_phrase}，{rest}"


def rule_attr_relocate(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """定语重排（形容词定语提取/谓语形容词换位）"""
    if dep_arcs is None:
        return None
    degree_words = {'非常', '很', '特别', '十分', '相当', '极', '极其', '格外', '太'}
    # 场景1：形容词定语 -> 提取为谓语
    for i, (head, rel) in enumerate(dep_arcs):
        if rel == 'ATT' and postags[i] in {'a', 'ad', 'an'}:
            adj = words[i]
            noun = words[head - 1]
            has_de = False
            for j, (h, r) in enumerate(dep_arcs):
                if h == i + 1 and words[j] == '的' and r == 'RAD':
                    has_de = True
                    break
            if has_de or (i + 1 < len(words) and words[i + 1] == '的'):
                return f"{noun}很{adj}"
    # 场景2：谓语形容词 + 程度词 -> 换位
    head_idx = find_head_word(words, postags, sdp_arcs)
    head_pos = postags[head_idx] if head_idx < len(postags) else ''
    if head_pos in {'a', 'ad', 'an'}:
        adj = words[head_idx]
        degree_word = None
        for j, (h, r) in enumerate(sdp_arcs):
            if h == head_idx + 1 and words[j] in degree_words:
                degree_word = words[j]
                break
        sbv_idx = None
        for j, (h, r) in enumerate(dep_arcs):
            if r == 'SBV' and h == head_idx + 1:
                sbv_idx = j
                break
        if sbv_idx is not None:
            subj = words[sbv_idx]
            if degree_word:
                return f"{degree_word}{adj}的是{subj}"
            else:
                return f"{adj}的是{subj}"
    return None


def rule_rhetorical_to_statement(words, postags, sdp_arcs, dep_arcs=None) -> Optional[str]:
    """反问转陈述"""
    sentence = ''.join(words)
    trailing_particles = {'吗', '呢', '什么', '吧', '啊', '呀', '噢', '嘛'}
    sentence_core = sentence
    if words and words[-1] in trailing_particles:
        sentence_core = sentence[:-len(words[-1])]
    rhetorical_starts = {'难道', '岂不', '何不', '怎么不会', '怎么能', '怎能', '谁说', '哪有'}
    is_rhetorical = any(sentence_core.startswith(m) for m in rhetorical_starts)
    if not is_rhetorical:
        if '不' in words and '是' in words:
            for i in range(len(words) - 1):
                if words[i] == '不' and words[i + 1] == '是':
                    is_rhetorical = True
                    break
        if not is_rhetorical:
            return None
    rhetorical_patterns = [
        (r'难道(.+?)不(?:是)?(.+?)$',
         lambda m: m.group(1).strip() + '是' + m.group(2).strip()),
        (r'岂不(.+?)$',
         lambda m: '一定' + m.group(1).strip()),
        (r'何不(.+?)$',
         lambda m: '可以' + m.group(1).strip()),
        (r'怎么不会(.+?)$',
         lambda m: '会' + m.group(1).strip()),
        (r'怎么(.+?)会(.+?)$',
         lambda m: '不会' + m.group(2).strip()),
        (r'怎么能(.+?)$',
         lambda m: '不能' + m.group(1).strip()),
        (r'怎(.+?)$',
         lambda m: ('不能' if m.group(1) == '能' else '不会') + m.group(2).strip()),
        (r'谁说(.+?)$',
         lambda m: re.sub(r'不是', '是', m.group(1).strip())),
        (r'哪有(.+?)$',
         lambda m: '没有' + m.group(1).strip()),
        (r'(.+?)不是(.+?)$',
         lambda m: m.group(1).strip() + '是' + m.group(2).strip()),
    ]
    for pattern, transform in rhetorical_patterns:
        m = re.match(pattern, sentence_core)
        if m:
            result = transform(m)
            if result and len(result) >= 2 and result != sentence_core:
                return result + '。'
    return None


# ============================================================
# 纯结构模式匹配规则（6 条，不依赖 LTP）
# ============================================================
def _get_clauses(text):
    """按逗号/分号切分复合句，识别连词类型"""
    CAUSAL   = {'因为', '由于', '为了', '所以', '因此', '从而', '于是', '导致'}
    CONCESS  = {'虽然', '尽管', '即使', '不过', '可是', '然而'}
    COND     = {'如果', '假如', '只要', '只有', '无论', '不管', '不论', '要么'}
    TEMPORAL = {'当', '在', '随着', '起初', '最初'}

    # 保护引号内容
    quotes = []
    def _prot(m):
        quotes.append(m.group(0))
        return chr(2) + 'Q' + str(len(quotes)-1) + chr(2)
    text_p = re.sub(r'["""\'"""].*?["""\'""]', _prot, text)

    parts = re.split(r'([，,；;])', text_p)
    chunks, current = [], ''
    for tok in parts:
        if tok in {'，', ',', '；', ';'}:
            chunks.append((current.strip(), tok))
            current = ''
        else:
            for i, q in enumerate(quotes):
                tok = tok.replace(chr(2) + 'Q' + str(i) + chr(2), q)
            current += tok
    if current.strip():
        chunks.append((current.strip(), ''))

    result = []
    for content, sep in chunks:
        lead, ltype = '', 'none'
        for w, t in ([(w, 'causal') for w in CAUSAL] +
                     [(w, 'concess') for w in CONCESS] +
                     [(w, 'cond') for w in COND] +
                     [(w, 'temporal') for w in TEMPORAL]):
            if content.startswith(w):
                lead, ltype, content = w, t, content[len(w):]
                break
        result.append((content.strip(), lead, ltype, sep))
    return result


def rule_clause_swap(words, postags, sdp_arcs, dep_arcs=None):
    """分句互换（复合句换序：因果/条件/让步）"""
    sentence = ''.join(words)
    if '，' not in sentence and ',' not in sentence:
        return None
    parts = _get_clauses(sentence)
    if len(parts) != 2:
        return None
    c1, lead1, type1, _ = parts[0]
    c2, lead2, type2, _ = parts[1]
    if len(lead1 + c1) < 4 or len(c2) < 4:
        return None
    ratio = max(len(lead1 + c1), len(c2)) / max(min(len(lead1 + c1), len(c2)), 1)
    if ratio > 4:
        return None
    if type1 in ('causal', 'cond', 'concess') and type2 == 'none' and lead1:
        result = f"{c2}，{lead1}{c1}"
        if result != sentence:
            return result
    return None


def rule_it_cleft(words, postags, sdp_arcs, dep_arcs=None):
    """主语强调句（"X是一种Y" -> "X属于Y"）"""
    sentence = ''.join(words)
    skip_words = {'只能', '只会', '怎么', '但是', '乃是', '正是',
                  '都是', '还是', '就是', '不是', '也是', '曾是'}
    for skip in skip_words:
        idx = sentence.find('是' + skip)
        if idx > 0:
            return None
    idx = -1
    for i, ch in enumerate(sentence):
        if ch == '是':
            if i > 0:
                prev = sentence[max(0, i - 2):i]
                if prev + '是' in skip_words:
                    continue
            idx = i
            break
    if idx <= 0 or idx > 30:
        return None
    x = sentence[:idx]
    rest = sentence[idx + 1:]
    if len(x) < 2 or len(rest) < 2:
        return None
    if rest.startswith('一'):
        y = rest[1:].lstrip('。！？.?!').lstrip('的')
        if len(y) >= 2:
            return f"{x}属于{y}"
    if rest.startswith('指'):
        y = rest[1:]
        if len(y) >= 2:
            return f"{x}指{y}"
    if rest.startswith('一种'):
        y = rest[2:].lstrip('。！？.?!').lstrip('的')
        if len(y) >= 2:
            return f"{x}属于{y}"
    return None


def rule_noun_phrase_passive(words, postags, sdp_arcs, dep_arcs=None):
    """名词短语被动式（"A被用于B" -> "B使用A"）"""
    sentence = ''.join(words)
    m = re.match(r'^(.{1,20})被用于(.+)$', sentence)
    if m:
        return f"{m.group(2)}使用{m.group(1)}"
    m2 = re.match(r'^(.{1,20})用于(.+)$', sentence)
    if m2:
        return f"{m2.group(2)}采用{m2.group(1)}"
    return None


def rule_to_exclamative(words, postags, sdp_arcs, dep_arcs=None):
    """陈述转感叹（程度副词加强）"""
    sentence = ''.join(words)
    core = sentence.rstrip('。！？.?!')
    replacements = [
        ('很',     '真的很'),
        ('非常', '真的非常'),
        ('特别', '确实特别'),
        ('十分', '确实十分'),
        ('相当', '真的相当'),
        ('太',     '真的太'),
    ]
    for src, dst in replacements:
        if src in core and core.index(src) < 15:
            result = core.replace(src, dst, 1)
            if result != core:
                return result + '啊'
    return None


def rule_what_cleft(words, postags, sdp_arcs, dep_arcs=None):
    """主语强调句（"X没有Y" -> "没有Y的是X"）"""
    sentence = ''.join(words)
    m = re.match(r'^(.{1,20})(没有|无法)(.{1,20})的(.{1,20})$', sentence)
    if m:
        x, neg, ability, noun = m.group(1), m.group(2), m.group(3), m.group(4)
        if len(x) >= 2 and len(ability) >= 2:
            return f"{neg}{ability}的是{x}{noun}"
    return None


def rule_if_then(words, postags, sdp_arcs, dep_arcs=None):
    """条件换序（"如果X，就Y" -> "Y，前提是X"）"""
    sentence = ''.join(words)
    m = re.match(r'^(.{2,20})就(.{2,30})$', sentence)
    if m:
        cond, result = m.group(1), m.group(2)
        return f"{result}，前提是{cond}"
    return None


def rule_only_if(words, postags, sdp_arcs, dep_arcs=None):
    """必要条件换序（"只有X，才Y" -> "Y，只因为X"）"""
    sentence = ''.join(words)
    m = re.match(r'^(.{2,20})才(.{2,30})$', sentence)
    if m:
        cond, result = m.group(1), m.group(2)
        return f"{result}，只因为{cond}"
    return None


def rule_concession(words, postags, sdp_arcs, dep_arcs=None):
    """让步-转折句互换"""
    sentence = ''.join(words)
    if '，' not in sentence and ',' not in sentence:
        return None
    parts = sentence.split('，')
    if len(parts) == 2:
        p1, p2 = parts[0].strip(), parts[1].strip()
        if len(p1) >= 4 and len(p2) >= 4:
            for lead in ['虽然', '尽管', '即使', '不过']:
                if p1.startswith(lead):
                    return f"但是{p2}，{p1}"
            for lead in ['但是', '然而', '可是']:
                if p1.startswith(lead):
                    return f"虽然{p2}，{p1}"
    return None


def rule_when_intro(words, postags, sdp_arcs, dep_arcs=None):
    """时间状语从句前置"""
    sentence = ''.join(words)
    for intro in ['当', '随着', '在']:
        idx = sentence.find(intro)
        if idx != -1 and idx < 5:
            rest = sentence[len(intro):]
            if '，' in rest:
                sp = rest.index('，')
                clause = rest[:sp]
                after = rest[sp + 1:]
                if len(clause) >= 2 and len(after) >= 4:
                    return f"{after}时，{clause}"
    return None


def rule_so_that(words, postags, sdp_arcs, dep_arcs=None):
    """目的/结果句换序"""
    sentence = ''.join(words)
    m = re.match(r'^为了(.{2,30})，(.{2,30})$', sentence)
    if m:
        purpose, action = m.group(1), m.group(2)
        return f"{action}，目的是{purpose}"
    return None


def rule_no_change_when(words, postags, sdp_arcs, dep_arcs=None):
    """无论/不管条件句换序"""
    sentence = ''.join(words)
    for lead in ['无论', '不管']:
        idx = sentence.find(lead)
        if idx != -1 and idx < 5:
            rest = sentence[len(lead):]
            if '，' in rest:
                sp = rest.index('，')
                cond = rest[:sp]
                result = rest[sp + 1:]
                if len(cond) >= 2 and len(result) >= 2:
                    return f"{result}，{lead}{cond}"
    return None


# ============================================================
# 规则注册表（完整 18 条）
# ============================================================
PARAPHRASE_RULES = [
    # LTP 句法级 (9条)
    ("把字句",           rule_swap_subject_object),
    ("被字句",           rule_passive_voice),
    ("话题化",           rule_topicalization),
    ("反问转陈述",       rule_rhetorical_to_statement),
    ("双重否定",         rule_double_negative),
    ("肯定否定互转",     rule_negate_affirm),
    ("状语前置",         rule_insert_adv_to_front),
    ("定语重排",         rule_attr_relocate),
    ("分句互换",         rule_clause_swap),
    # 纯结构模式 (9条)
    ("主语强调句",       rule_it_cleft),
    ("名词被动式",       rule_noun_phrase_passive),
    ("陈述转感叹",       rule_to_exclamative),
    ("主语强调-无",     rule_what_cleft),
    ("条件换序",         rule_if_then),
    ("让步转折换序",     rule_concession),
    ("时间状语前置",     rule_when_intro),
    ("目的结果换序",     rule_so_that),
    ("无论条件换序",     rule_no_change_when),
]


# ============================================================
# 核心改写函数
# ============================================================
def generate_paraphrases(sentence: str, top_k: int = 3, min_score: float = 0.30,
                          use_bert: bool = True) -> Tuple[List[Tuple[str, float, str]], bool]:
    sentence_raw = sentence
    sentence = sentence.strip().strip('。.!?！？，,')
    if len(sentence) < 2:
        return [], False

    ltp_ok = False
    words = None
    postags = None
    sdp_arcs = None
    dep_arcs = None
    try:
        parser = get_parser()
        words, postags, sdp_arcs, dep_arcs = parser.parse(sentence)
        ltp_ok = True
    except Exception:
        pass

    candidates = []

    if ltp_ok and words:
        for rule_name, rule_fn in PARAPHRASE_RULES:
            try:
                result = rule_fn(words, postags, sdp_arcs, dep_arcs)
                if result and result.strip() != sentence.strip():
                    candidates.append((result, rule_name))
            except Exception:
                continue
    else:
        # LTP 失败时：只尝试纯模式匹配规则
        fallback_words = list(sentence)
        fallback_pos = ['X'] * len(fallback_words)
        fallback_arcs = [(0, 'Root')] + [(0, 'ATT')] * (len(fallback_words) - 1)
        # 纯结构模式在 PARAPHRASE_RULES 中的索引（第10~18条）
        pattern_start = 9
        pattern_rules = [
            ("分句互换",         rule_clause_swap),
            ("主语强调句",       rule_it_cleft),
            ("名词被动式",       rule_noun_phrase_passive),
            ("陈述转感叹",       rule_to_exclamative),
            ("主语强调-无",     rule_what_cleft),
            ("条件换序",         rule_if_then),
            ("让步转折换序",     rule_concession),
            ("时间状语前置",     rule_when_intro),
            ("目的结果换序",     rule_so_that),
            ("无论条件换序",     rule_no_change_when),
        ]
        # 过滤：只取在当前 rules_to_apply 中实际包含的规则
        # use all pattern rules directly, no filtering needed
        pattern_rules = [(n, fn) for n, fn in pattern_rules if n in applied_names]

        for rule_name, rule_fn in pattern_rules:
            try:
                result = rule_fn(fallback_words, fallback_pos, fallback_arcs, fallback_arcs)
                if result and result.strip() != sentence.strip():
                    candidates.append((result, rule_name))
            except Exception:
                continue

    if not candidates:
        return [], False

    hyps = [c[0] for c in candidates]
    refs = [sentence] * len(hyps)

    if use_bert:
        try:
            score_matrix = bert_score_similarity(refs, hyps, config.bert_lang)
        except Exception:
            score_matrix = [[char_overlap(refs[i], hyps[i])] for i in range(len(hyps))]
    else:
        score_matrix = [[char_overlap(refs[i], hyps[i])] for i in range(len(hyps))]

    results = []
    for i, (cand, rule_name) in enumerate(candidates):
        score = score_matrix[i][0]
        if score >= min_score:
            results.append((cand, score, rule_name))

    seen = set()
    unique_results = []
    for cand, score, rule in sorted(results, key=lambda x: -x[1]):
        if cand not in seen:
            seen.add(cand)
            unique_results.append((cand, score, rule))

    return unique_results[:top_k], len(unique_results) > 0


def process_paragraph(text: str, prob: float = None, use_bert: bool = True) -> Tuple[str, bool]:
    if prob is None:
        prob = config.paraphrase_prob
    sentences, orig_punctuations = split_paragraph(text)
    if not sentences:
        return text, False
    result_sentences = []
    any_modified = False
    for i, sent in enumerate(sentences):
        try:
            candidates, was_modified = generate_paraphrases(
                sent, top_k=config.top_k, min_score=config.min_score, use_bert=use_bert
            )
            if not candidates or random.random() > prob:
                result_sentences.append(sent)
            else:
                best = max(candidates, key=lambda x: x[1])
                result_sentences.append(best[0])
                any_modified = True
        except Exception:
            result_sentences.append(sent)
    output = ""
    for i, sent in enumerate(result_sentences):
        if i < len(orig_punctuations) and orig_punctuations[i]:
            sent = sent + orig_punctuations[i]
        output += sent
        if i < len(result_sentences) - 1:
            output += ' '
    return output.strip(), any_modified


# ============================================================
# 相似度 / 攻击强度计算
# ============================================================
def compute_similarity(original: str, adversarial: str) -> float:
    """字符级 Jaccard 相似度"""
    if not original or not adversarial:
        return 0.0
    s1, s2 = set(original), set(adversarial)
    inter = len(s1 & s2)
    union = len(s1 | s2)
    return inter / union if union > 0 else 0.0


def compute_attack_strength(num_replaced: int, original_text: str) -> float:
    """
    攻击强度 = 改写句子数 / 总句子数
    num_replaced: 改写成功的句子数量（由 process_sample 传入）
    """
    sentences, _ = split_paragraph(original_text)
    total = len(sentences) if sentences else 1
    return min(1.0, num_replaced / total)


# ============================================================
# LLM 兜底改写（规则覆盖率低时的补充手段）
# ============================================================
class LLMFallback:
    """调用 LLM API 做句子级改写，规则改写失败时使用"""

    def __init__(self, api_key: str = None, base_url: str = None,
                 model: str = None, temperature: float = 0.5,
                 timeout: int = 30):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY",
                          os.environ.get("OPENAI_API_KEY", ""))
        self.base_url = base_url or os.environ.get("LLM_BASE_URL",
                          "https://api.deepseek.com")
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-chat")
        self.temperature = temperature
        self.timeout = timeout
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return True
        if not self.api_key:
            return False
        try:
            import openai
            self._client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
            return True
        except ImportError:
            print("[LLMFallback] openai 未安装，跳过 LLM 兜底")
            return False

    def rewrite_sentence(self, sentence: str) -> str:
        """改写单个句子，保持语义不变但改变句式结构"""
        if not self._ensure_client():
            return ""
        prompt = (
            "改写以下中文句子，要求：\n"
            "1. 保持语义完全一致\n"
            "2. 改变句式结构（如主动↔被动、语序调整、句型变换）\n"
            "3. 不改变关键词汇，只调整表达方式\n"
            "4. 只输出改写后的句子，不要解释\n"
            f"\n原句：{sentence}"
        )
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=256,
                timeout=self.timeout,
            )
            result = resp.choices[0].message.content.strip()
            result = result.strip('"\u201c\u201d')
            return result
        except Exception as e:
            print(f"[LLMFallback] API 调用失败: {e}")
            return ""

    def rewrite_paragraph(self, sentences: list) -> list:
        """逐句改写段落，返回改写后的句子列表（失败则保留原句）"""
        results = []
        for sent in sentences:
            rewritten = self.rewrite_sentence(sent)
            if rewritten and rewritten != sent and len(rewritten) > len(sent) * 0.5:
                results.append(rewritten)
            else:
                results.append(sent)
        return results

    @property
    def available(self) -> bool:
        return bool(self.api_key) and self._ensure_client()


# ============================================================
# 逐样本处理（对齐 char_attack.py / word_attack.py）
# ============================================================
def process_sample(sample: Dict, config: SentenceAttackConfig = None,
                   seed: int = None, level: str = 'low',
                   use_bert: bool = True,
                   llm_fallback: 'LLMFallback' = None) -> List[Dict]:
    if seed is not None:
        random.seed(seed + sample['id'])
    if config is None:
        config = SentenceAttackConfig(level=level)

    results = []

    def attack_and_record(text_type: str, label: int, text: str):
        if not text:
            return

        sentences, punctuations = split_paragraph(text)

        # 第一遍：收集每句的改写候选
        sent_candidates = []
        for sent in sentences:
            try:
                cands, _ = generate_paraphrases(
                    sent,
                    top_k=config.top_k,
                    min_score=config.min_score,
                    use_bert=use_bert,
                )
                sent_candidates.append((sent, cands))
            except Exception:
                sent_candidates.append((sent, []))

        # 第二遍：基于候选决定替换
        replaced_count = 0
        changed = False
        attacked_sentences = []

        for sent, candidates in sent_candidates:
            if candidates and random.random() < config.paraphrase_prob:
                best = max(candidates, key=lambda x: x[1])
                if best[0] != sent:
                    attacked_sentences.append(best[0])
                    replaced_count += 1
                    changed = True
                else:
                    attacked_sentences.append(sent)
            else:
                attacked_sentences.append(sent)

        if changed:
            # 还原标点
            adv_parts = []
            for i, sent in enumerate(attacked_sentences):
                if i < len(punctuations) and punctuations[i]:
                    sent = sent + punctuations[i]
                adv_parts.append(sent)
            adv_text = ' '.join(adv_parts)

            sim = compute_similarity(text, adv_text)
            strength = compute_attack_strength(replaced_count, text)

            # 提取实际触发的规则名
            triggered = [
                c[2] for _, cands in sent_candidates
                for c in cands if random.random() < 1  # placeholder
            ]
            method_str = f"sentence_rewrite(p={config.paraphrase_prob:.0%})"

            results.append({
                'id': sample['id'],
                'subset': sample['subset'],
                'question': sample['question'],
                'text_type': text_type,
                'label': label,
                'original_text': text,
                'adversarial_text': adv_text,
                'attack_type': 'sentence',
                'attack_method': method_str,
                'similarity_score': round(sim, 4),
                'attack_strength': round(strength, 4),
                'num_replaced': replaced_count,
                'changed': True,
                'level': level,
            })

    def _llm_rewrite_and_record(text_type: str, label: int, text: str):
        """规则改写失败时，用 LLM 兜底"""
        if not text or llm_fallback is None:
            return

        sentences, punctuations = split_paragraph(text)
        rewritten = llm_fallback.rewrite_paragraph(sentences)

        # 检查是否有变化
        changed = False
        replaced_count = 0
        for i, (orig, rew) in enumerate(zip(sentences, rewritten)):
            if orig != rew:
                changed = True
                replaced_count += 1

        if changed:
            # 还原标点（避免重复）
            adv_parts = []
            for i, sent in enumerate(rewritten):
                if i < len(punctuations) and punctuations[i]:
                    # LLM 可能已带标点，避免双写
                    if not sent.endswith(punctuations[i]):
                        sent = sent + punctuations[i]
                adv_parts.append(sent)
            adv_text = ' '.join(adv_parts)

            sim = compute_similarity(text, adv_text)
            strength = compute_attack_strength(replaced_count, text)

            results.append({
                'id': sample['id'],
                'subset': sample['subset'],
                'question': sample['question'],
                'text_type': text_type,
                'label': label,
                'original_text': text,
                'adversarial_text': adv_text,
                'attack_type': 'sentence',
                'attack_method': f'sentence_llm_fallback(p={config.paraphrase_prob:.0%})',
                'similarity_score': round(sim, 4),
                'attack_strength': round(strength, 4),
                'num_replaced': replaced_count,
                'changed': True,
                'level': level,
            })

    # 规则改写
    attack_and_record('human_answer', 0, sample['human_answer'])
    attack_and_record('chatgpt_answer', 1, sample['chatgpt_answer'])

    # LLM 兜底：对规则未改写成功的文本类型尝试 LLM
    if llm_fallback is not None:
        human_changed = any(r['text_type'] == 'human_answer' and r['changed'] for r in results)
        ai_changed = any(r['text_type'] == 'chatgpt_answer' and r['changed'] for r in results)
        if not human_changed:
            _llm_rewrite_and_record('human_answer', 0, sample['human_answer'])
        if not ai_changed:
            _llm_rewrite_and_record('chatgpt_answer', 1, sample['chatgpt_answer'])

    return results


# ============================================================
# 主入口
# ============================================================
def run(subset: str = None, batch: int = None,
        output: str = None, seed: int = 42,
        level: str = 'low',
        use_llm: bool = False) -> str:
    random.seed(seed)

    subset_name = subset or 'all'
    samples = load_hc3_chinese(subset, limit=batch)
    config = SentenceAttackConfig(level=level)
    llm_fb = LLMFallback() if use_llm else None

    all_results = []
    for sample in samples:
        results = process_sample(sample, config, seed=seed, level=level,
                                 use_bert=True, llm_fallback=llm_fb)
        all_results.extend(results)

    total = len(all_results)
    human_count = sum(1 for r in all_results if r['label'] == 0)
    ai_count = sum(1 for r in all_results if r['label'] == 1)
    avg_sim = sum(r['similarity_score'] for r in all_results) / max(total, 1)
    avg_str = sum(r['attack_strength'] for r in all_results) / max(total, 1)

    print(f"[SentenceAttack] 强度: {level}")
    print(f"[SentenceAttack] 配置: top_k={config.top_k}, "
          f"min_score={config.min_score:.2f}, prob={config.paraphrase_prob:.0%}")
    print(f"[SentenceAttack] 加载: {len(samples)} 条样本")
    print(f"[SentenceAttack] 人类回答变化: {human_count} 条")
    print(f"[SentenceAttack] AI回答变化: {ai_count} 条")
    print(f"[SentenceAttack] 总变化样本: {total}")
    print(f"[SentenceAttack] 平均相似度: {avg_sim:.2%}")
    print(f"[SentenceAttack] 平均攻击强度: {avg_str:.2%}")

    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = f"output/sentence_{subset_name}_{timestamp}.json"

    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"[SentenceAttack] 结果已保存: {output}")
    return output


# ============================================================
# 命令行入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='句子级攻击模块')
    parser.add_argument('--subset', '-s', choices=SUBSETS, default=None)
    parser.add_argument('--batch', '-b', type=int, default=10)
    parser.add_argument('--output', '-o', default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--level', '-l', choices=['low', 'medium', 'high'],
                        default='low',
                        help='攻击强度: low(默认)/medium/high')
    parser.add_argument('--use-llm', action='store_true', default=False,
                        help='规则改写失败时启用 LLM 兜底（需配置 DEEPSEEK_API_KEY）')

    args = parser.parse_args()
    _print_presets()
    run(subset=args.subset, batch=args.batch,
        output=args.output, seed=args.seed, level=args.level,
        use_llm=args.use_llm)
