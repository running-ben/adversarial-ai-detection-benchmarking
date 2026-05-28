# -*- coding: utf-8 -*-
"""
MGT对抗样本数据集构建引擎
===============================
统一调度：字符级 / 词汇级 / 句子级 / LLM级 四层攻击

使用方法:
    from attack_engine import AttackEngine

    engine = AttackEngine()
    result = engine.attack("这是一段人类写的文本", label=0, attack_types=["char", "word"])
    print(result.adversarial_text)
"""

import random
import os
import sys
import json
import time
import re
import hashlib
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Windows UTF-8
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# 模块级依赖加载标志（跨实例持久化，避免 BERT/模型重复加载）
# ============================================================
_word_deps_loaded = False
_sent_deps_loaded = False


# ============================================================
# 数据结构
# ============================================================

@dataclass
class AdversarialSample:
    """单个对抗样本"""
    original_text: str
    adversarial_text: str
    attack_type: str          # 'char' | 'word' | 'sentence' | 'llm'
    attack_method: str        # 具体方法名
    label: int                # 0=人类, 1=AI生成
    new_label: Optional[int] = None
    similarity_score: float = 0.0
    attack_strength: float = 0.0
    changed: bool = False     # 对抗文本是否与原文不同
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d['attack_strength'] = round(d['attack_strength'], 4)
        d['similarity_score'] = round(d['similarity_score'], 4)
        return d


@dataclass
class AttackConfig:
    """攻击配置"""
    # 字符级攻击
    char_punct_ratio: float = 0.2
    char_zwc_ratio: float = 0.02
    char_similar_prob: float = 0.001
    char_trad_prob: float = 0.01

    # 词汇级攻击
    word_replace_prob: float = 0.1
    word_similarity_threshold: float = 0.8

    # 句子级攻击
    sentence_prob: float = 0.5
    sentence_top_k: int = 1

    # LLM级攻击
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_base_url: str = "https://api.deepseek.com"
    llm_temperature: float = 0.7
    llm_timeout: int = 30

    # 通用
    random_seed: int = 42
    use_cache: bool = True
    cache_dir: str = "./attack_cache"


# ============================================================
# 辅助函数
# ============================================================

def compute_char_overlap(s1: str, s2: str) -> float:
    """字符级重叠率（简单高效）"""
    if not s1 or not s2:
        return 0.0
    set1, set2 = set(s1), set(s2)
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0


def compute_edit_distance_ratio(s1: str, s2: str) -> float:
    """编辑距离变化率（攻击强度）"""
    if s1 == s2:
        return 0.0
    len_sum = len(s1) + len(s2)
    if len_sum == 0:
        return 0.0
    diff = abs(len(s1) - len(s2)) + sum(
        1 for c1, c2 in zip(s1, s2) if c1 != c2
    )
    max_diff = len_sum
    return min(diff / max_diff, 1.0)


def _make_sample(
    original: str,
    attacked: str,
    attack_type: str,
    attack_method: str,
    label: int,
    sim: float = None,
    strength: float = None,
    **metadata
) -> AdversarialSample:
    """工厂函数：创建 AdversarialSample，自动计算 changed/sim/strength"""
    changed = attacked != original
    if sim is None:
        sim = compute_char_overlap(original, attacked)
    if strength is None:
        strength = compute_edit_distance_ratio(original, attacked)
    return AdversarialSample(
        original_text=original,
        adversarial_text=attacked,
        attack_type=attack_type,
        attack_method=attack_method,
        label=label,
        similarity_score=sim,
        attack_strength=strength,
        changed=changed,
        metadata=metadata
    )


def text_hash(text: str) -> str:
    """生成短文本哈希作为样本ID"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()[:12]


def load_json_cache(path: str) -> dict:
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {}


def save_json_cache(data: dict, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================
# 字符级攻击
# ============================================================

class CharLevelAttacker:
    """字符级对抗攻击：标点/零宽字符/形近字/繁简"""

    def __init__(self, config: AttackConfig):
        self.cfg = config
        self._similar_map = None
        self._opencc_s2t = None
        self._opencc_t2s = None
        self._init_opencc()
        self._init_similar_map()

    def _init_opencc(self):
        try:
            import opencc
            self._opencc_s2t = opencc.OpenCC('s2t')
            self._opencc_t2s = opencc.OpenCC('t2s')
        except ImportError:
            pass

    def _init_similar_map(self):
        path = "similar_mapping.json"
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self._similar_map = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._similar_map = {}
        else:
            self._similar_map = {}

    def full_half_swap(self, text: str, ratio: float = None) -> str:
        if ratio is None:
            ratio = self.cfg.char_punct_ratio
        full_to_half = {
            '，': ',', '。': '.', '！': '!', '？': '?', '；': ';', '：': ':',
            '「': '[', '」': ']', '（': '(', '）': ')', '、': ',', '～': '~',
        }
        half_to_full = {v: k for k, v in full_to_half.items()}
        combined = {**full_to_half, **half_to_full}
        chars = list(text)
        swappable = [i for i, c in enumerate(chars) if c in combined]
        if not swappable:
            return text
        n = max(1, int(len(swappable) * ratio))
        for idx in random.sample(swappable, min(n, len(swappable))):
            chars[idx] = combined[chars[idx]]
        return ''.join(chars)

    def insert_zwc(self, text: str, ratio: float = None) -> str:
        if ratio is None:
            ratio = self.cfg.char_zwc_ratio
        zwc_chars = ['\u200b', '\u200d', '\u200c', '\ufeff']
        result = []
        for ch in text:
            result.append(ch)
            if random.random() < ratio:
                result.append(random.choice(zwc_chars))
        return ''.join(result)

    def typo_attack(self, text: str, prob: float = None,
                    trad_prob: float = None) -> str:
        if prob is None:
            prob = self.cfg.char_similar_prob
        if trad_prob is None:
            trad_prob = self.cfg.char_trad_prob
        chars = list(text)
        for i, ch in enumerate(chars):
            if not ('\u4e00' <= ch <= '\u9fff'):
                continue
            attacked = False
            if not attacked and self._similar_map and random.random() < prob:
                if ch in self._similar_map and self._similar_map[ch]:
                    chars[i] = random.choice(self._similar_map[ch])
                    attacked = True
            if not attacked and random.random() < trad_prob:
                if self._opencc_s2t and self._opencc_t2s:
                    conv = random.choice([self._opencc_s2t, self._opencc_t2s])
                    converted = conv.convert(ch)
                    if converted != ch:
                        chars[i] = converted
                        attacked = True
        return ''.join(chars)

    def attack(self, text: str, label: int = 0) -> AdversarialSample:
        random.seed(self.cfg.random_seed + hash(text) % 10000)
        original = text
        text = self.full_half_swap(text)
        text = self.insert_zwc(text)
        text = self.typo_attack(text)
        return _make_sample(original, text, 'char', 'combined_char', label)


# ============================================================
# 词汇级攻击
# ============================================================

class WordLevelAttacker:
    """词汇级对抗攻击：同义词替换（基于同义词林 + BERTScore约束）"""

    def __init__(self, config: AttackConfig):
        self.cfg = config
        self._syn_dict = {}
        self._scorer = None
        self._jieba = None
        # 注意：不在这里设置 self._loaded，改用模块级变量

    def _ensure_deps(self):
        global _word_deps_loaded
        if _word_deps_loaded:
            return
        _word_deps_loaded = True

        # jieba
        try:
            import jieba
            self._jieba = jieba
        except ImportError:
            pass

        # BERTScore（CPU 上极慢，强制禁用，统一用字符重叠率）
        # BERTScore 加载一次需要 30-60s（CPU），且每次 _score() 调用都要数秒，
        # 在同义词替换场景下不可接受。改为直接禁用，用 compute_char_overlap 替代。
        self._scorer = None

        # 同义词林
        cilin_path = "cilin.txt"
        if os.path.exists(cilin_path):
            self._syn_dict = self._load_cilin(cilin_path)
        else:
            pass

    def _load_cilin(self, filepath: str) -> dict:
        syn_dict = {}
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if '=' not in line:
                        continue
                    words = line.strip().split('=')[-1].split()
                    for w in words:
                        if w not in syn_dict:
                            syn_dict[w] = set()
                        for other in words:
                            if other != w:
                                syn_dict[w].add(other)
        except Exception:
            return {}
        return {w: list(syns) for w, syns in syn_dict.items()}

    def _seg(self, text: str) -> List[str]:
        if self._jieba:
            return self._jieba.lcut(text)
        return list(text)

    def _score(self, cand: str, ref: str) -> float:
        # 优先用 BERTScore，回退到简单字符重叠率
        if self._scorer:
            try:
                _, _, f1 = self._scorer.score([cand], [ref])
                return float(f1[0])
            except Exception:
                pass
        # 回退：字符重叠率
        return compute_char_overlap(cand, ref)

    def attack(self, text: str, label: int = 0) -> AdversarialSample:
        self._ensure_deps()
        random.seed(self.cfg.random_seed + hash(text) % 10000)
        original = text
        orig_words = self._seg(text)

        if not self._syn_dict:
            return _make_sample(
                original, text, 'word', 'synonym_replacement', label,
                sim=1.0, strength=0.0,
                note='synonym_dict_unavailable'
            )

        new_words = []
        total_score = 0.0
        replaced_count = 0

        for idx, w in enumerate(orig_words):
            if w in self._syn_dict and random.random() < self.cfg.word_replace_prob:
                candidates = self._syn_dict[w]
                if not candidates:
                    new_words.append(w)
                    continue
                best_cand = w
                best_score = 0.0
                for cand in candidates:
                    temp_words = orig_words.copy()
                    temp_words[idx] = cand
                    temp_sent = ''.join(temp_words)
                    score = self._score(temp_sent, original)
                    if score > best_score:
                        best_score = score
                        best_cand = cand
                if best_score >= self.cfg.word_similarity_threshold:
                    new_words.append(best_cand)
                    total_score += best_score
                    replaced_count += 1
                else:
                    new_words.append(w)
            else:
                new_words.append(w)

        attacked_text = ''.join(new_words)
        avg_sim = total_score / replaced_count if replaced_count > 0 else 1.0
        return _make_sample(
            original, attacked_text, 'word', 'synonym_replacement', label,
            sim=avg_sim,
            words_replaced=replaced_count
        )


# ============================================================
# 句子级攻击
# ============================================================

class SentenceLevelAttacker:
    """句子级对抗攻击：调用 sentence_paraphrase.py 的8条规则"""

    def __init__(self, config: AttackConfig):
        self.cfg = config
        self._parser = None
        self._generate = None

    def _ensure_deps(self):
        global _sent_deps_loaded
        if _sent_deps_loaded:
            return
        _sent_deps_loaded = True

        try:
            import sys as _sys
            _workspace = r'C:\Users\44758\.qclaw\workspace'
            if _workspace not in _sys.path:
                _sys.path.insert(0, _workspace)

            import importlib.util
            ltp_spec = importlib.util.find_spec('ltp')
            if ltp_spec is None:
                return

            _sp_file = _workspace + '\\sentence_paraphrase.py'
            _sp_spec = importlib.util.spec_from_file_location('sentence_paraphrase', _sp_file)
            if _sp_spec is None or _sp_spec.loader is None:
                return

            _sp_module = importlib.util.module_from_spec(_sp_spec)
            _sys.modules['sentence_paraphrase'] = _sp_module
            _sp_spec.loader.exec_module(_sp_module)

            self._generate = _sp_module.generate_paraphrases
            try:
                self._parser = _sp_module.get_parser()
            except Exception:
                self._parser = None

        except Exception:
            pass

    def attack(self, text: str, label: int = 0) -> AdversarialSample:
        self._ensure_deps()
        random.seed(self.cfg.random_seed + hash(text) % 10000)
        original = text

        if self._parser is None or self._generate is None:
            return _make_sample(
                original, text, 'sentence', 'sentence_paraphrase', label,
                sim=1.0, strength=0.0,
                note='ltp_unavailable'
            )

        try:
            results, modified = self._generate(
                text,
                top_k=self.cfg.sentence_top_k,
                use_bert=False
            )
        except Exception as e:
            return _make_sample(
                original, text, 'sentence', 'sentence_paraphrase', label,
                sim=1.0, strength=0.0,
                error=str(e)
            )

        if not results:
            return _make_sample(
                original, text, 'sentence', 'sentence_paraphrase', label,
                sim=1.0, strength=0.0,
                note='no_paraphrase_found'
            )

        best_text, score, rule = results[0]
        return _make_sample(
            original, best_text, 'sentence', rule, label,
            sim=score,
            rule=rule
        )


# ============================================================
# LLM级攻击
# ============================================================

class LLMLevelAttacker:
    """LLM级对抗攻击：调用大模型API进行语义保留改写"""

    def __init__(self, config: AttackConfig):
        self.cfg = config
        self._client = None
        self._lock = threading.Lock()

    def _ensure_client(self):
        if self._client is not None:
            return
        with self._lock:
            if self._client is not None:
                return
            try:
                import openai
                self._client = openai.OpenAI(
                    api_key=self.cfg.llm_api_key or os.environ.get("OPENAI_API_KEY", ""),
                    base_url=self.cfg.llm_base_url
                )
            except ImportError:
                self._client = None

    def _call(self, prompt: str) -> str:
        self._ensure_client()
        if self._client is None:
            return ""
        try:
            resp = self._client.chat.completions.create(
                model=self.cfg.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.cfg.llm_temperature,
                max_tokens=500,
                timeout=self.cfg.llm_timeout
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return ""

    def _build_prompt(self, text: str, attack_type: str) -> str:
        prompts = {
            "humanize": (
                f"将以下文本改写为更像人类写作的表达方式。\n"
                f"要求：保持语义完全一致，但改变词汇选择和句式结构，使其更难被检测为AI生成。\n"
                f"只输出改写后的文本，不要解释。\n\n文本：{text}"
            ),
            "paraphrase": (
                f"用完全不同的表达方式重写以下句子，保持原意不变。\n"
                f"只输出改写后的文本，不要解释。\n\n文本：{text}"
            ),
            "active_to_passive": (
                f"将以下句子改写成被动句，保持原意不变。\n"
                f"只输出改写后的文本，不要解释。\n\n文本：{text}"
            ),
            "add_modifiers": (
                f"在以下句子的适当位置添加一些自然的修饰词或插入语，"
                f"不改变核心语义，只增加表达的自然度和复杂度。\n"
                f"只输出改写后的文本，不要解释。\n\n文本：{text}"
            ),
            "split_sentence": (
                f"将以下长句拆分成多个短句，保持语义不变。\n"
                f"只输出改写后的文本，不要解释。\n\n文本：{text}"
            ),
            "change_topic": (
                f"将以下文本的话题结构进行调整（例如将宾语前置），"
                f"保持语义不变。\n只输出改写后的文本，不要解释。\n\n文本：{text}"
            ),
        }
        return prompts.get(attack_type, prompts["paraphrase"])

    def attack(self, text: str, label: int = 0, attack_type: str = "humanize") -> AdversarialSample:
        random.seed(self.cfg.random_seed + hash(text) % 10000)
        original = text
        prompt = self._build_prompt(text, attack_type)
        adversarial = self._call(prompt)
        if not adversarial:
            return _make_sample(
                original, text, 'llm', attack_type, label,
                sim=1.0, strength=0.0,
                error='api_call_failed'
            )
        return _make_sample(
            original, adversarial, 'llm', attack_type, label,
            prompt_type=attack_type
        )

    def batch_attack(
        self,
        texts: List[str],
        label: int = 0,
        attack_type: str = "humanize",
        max_workers: int = 4
    ) -> List[AdversarialSample]:
        results = []
        def worker(idx: int, text: str):
            results.append(self.attack(text, label=label, attack_type=attack_type))
            time.sleep(0.3)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, i, t): i for i, t in enumerate(texts)}
            for future in as_completed(futures):
                pass
        return results


# ============================================================
# 统一攻击引擎
# ============================================================

class AttackEngine:
    """
    统一攻击引擎

    支持四层攻击：
      - 'char': 字符级（全角/零宽/形近字/繁简）
      - 'word': 词汇级（同义词替换）
      - 'sentence': 句子级（句法改写）
      - 'llm': LLM级（大模型改写）
    """

    def __init__(self, config: Optional[AttackConfig] = None):
        self.cfg = config or AttackConfig()
        random.seed(self.cfg.random_seed)

        self._char = CharLevelAttacker(self.cfg)
        self._word = WordLevelAttacker(self.cfg)
        self._sentence = SentenceLevelAttacker(self.cfg)
        self._llm = LLMLevelAttacker(self.cfg)

        self._cache: Dict[str, List[dict]] = {}
        if self.cfg.use_cache:
            os.makedirs(self.cfg.cache_dir, exist_ok=True)
            self._cache = load_json_cache(
                os.path.join(self.cfg.cache_dir, "attack_cache.json")
            )

    def _cache_key(self, text: str, attack_types: List[str]) -> str:
        types_str = '+'.join(sorted(attack_types))
        return f"{types_str}::{text_hash(text)}"

    def attack(
        self,
        text: str,
        label: int,
        attack_types: Optional[List[str]] = None,
        attack_methods: Optional[Dict[str, str]] = None
    ) -> List[AdversarialSample]:
        if attack_types is None:
            attack_types = ['char', 'word', 'sentence']

        cache_key = self._cache_key(text, attack_types)
        if cache_key in self._cache:
            return [AdversarialSample(**x) for x in self._cache[cache_key]]

        results: List[AdversarialSample] = []

        for atype in attack_types:
            if atype == 'char':
                sample = self._char.attack(text, label=label)
            elif atype == 'word':
                sample = self._word.attack(text, label=label)
            elif atype == 'sentence':
                sample = self._sentence.attack(text, label=label)
            elif atype == 'llm':
                method = (attack_methods or {}).get('llm', 'humanize')
                sample = self._llm.attack(text, label=label, attack_type=method)
            else:
                continue
            results.append(sample)

        if self.cfg.use_cache and results:
            self._cache[cache_key] = [s.to_dict() for s in results]

        return results

    def batch_attack(
        self,
        samples: List[tuple],
        attack_types: Optional[List[str]] = None,
        attack_methods: Optional[Dict[str, str]] = None,
        show_progress: bool = True
    ) -> List[List[AdversarialSample]]:
        if attack_types is None:
            attack_types = ['char', 'word', 'sentence']
        all_results = []
        total = len(samples)
        for i, (text, label) in enumerate(samples):
            results = self.attack(text, label, attack_types, attack_methods)
            all_results.append(results)
            if show_progress and (i + 1) % 10 == 0:
                print(f"进度: {i+1}/{total} ({100*(i+1)//total}%)")
        return all_results

    def save_json(self, path: str):
        flat = []
        for samples in self._cache.values():
            for s in samples:
                flat.append(s)
        save_json_cache(flat if flat else {}, path)
        print(f"已保存 {len(flat)} 条对抗样本到 {path}")

    def save_hf_dataset(
        self,
        output_dir: str = "./output",
        dataset_name: str = "mgt_adversarial"
    ):
        try:
            from datasets import Dataset
        except ImportError:
            print("请安装 datasets: pip install datasets")
            return
        flat = []
        for samples in self._cache.values():
            for s in samples:
                flat.append(s)
        if not flat:
            print("没有数据可保存")
            return
        ds = Dataset.from_list(flat)
        os.makedirs(output_dir, exist_ok=True)
        ds.save_to_disk(os.path.join(output_dir, dataset_name))
        print(f"HuggingFace Dataset 已保存到 {output_dir}/{dataset_name}")

    def get_stats(self) -> dict:
        stats = {}
        for key, samples in self._cache.items():
            atype = key.split('::')[0]
            if atype not in stats:
                stats[atype] = {'count': 0, 'changed': 0, 'avg_sim': 0.0, 'avg_strength': 0.0}
            for s in samples:
                stats[atype]['count'] += 1
                stats[atype]['changed'] += int(s.get('changed', False))
                stats[atype]['avg_sim'] += s.get('similarity_score', 0)
                stats[atype]['avg_strength'] += s.get('attack_strength', 0)
        for atype in stats:
            n = stats[atype]['count']
            if n > 0:
                stats[atype]['avg_sim'] = round(stats[atype]['avg_sim'] / n, 4)
                stats[atype]['avg_strength'] = round(stats[atype]['avg_strength'] / n, 4)
                stats[atype]['change_rate'] = round(stats[atype]['changed'] / n, 4)
        return stats


# ============================================================
# 入口示例
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("MGT对抗样本数据集构建引擎 — 快速测试")
    print("=" * 60)

    engine = AttackEngine()

    test_texts = [
        ("人工智能正在改变我们的生活方式和工作模式。", 1),
        ("今天天气很好，我们去公园散步吧。", 0),
    ]

    for text, label in test_texts:
        print(f"\n原文 [{'AI' if label else '人类'}]: {text}")
        print("-" * 50)
        for atype in ['char', 'word', 'sentence']:
            results = engine.attack(text, label=label, attack_types=[atype])
            for r in results:
                changed_mark = "TRUE" if r.changed else "FALSE"
                print(f"  [{atype}] changed={changed_mark} -> {r.adversarial_text}")
                print(f"         sim={r.similarity_score:.2%}  "
                      f"strength={r.attack_strength:.2%}  "
                      f"method={r.attack_method}")
        print()

    stats = engine.get_stats()
    print("\n统计汇总:")
    for atype, s in stats.items():
        change_rate = s.get('change_rate', 0)
        print(f"  {atype}: {s['count']}条, "
              f"变化率={change_rate:.2%}, "
              f"平均相似度={s['avg_sim']:.2%}, "
              f"平均攻击强度={s['avg_strength']:.2%}")
