# -*- coding: utf-8 -*-
"""
LLM-level Attack Module
========================
从本地 HC3-Chinese 数据集加载数据，调用 LLM API 执行语义级改写攻击，输出标准化结果。

依赖:
    pip install openai

攻击类型（三种对抗策略）:
    style_perturbation     - 风格扰动（口语化、不规则、类似人类随意写作）
    distribution_attack    - 概率分布攻击（多样性、不可预测性、少见表达）
    humanization           - 人性化攻击（降低规律性、增加自然错误、避AI检测）
"""
import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

# Windows UTF-8 输出
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# 路径配置
# ============================================================
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / 'datasets' / 'HC3-Chinese'
SUBSETS = ['open_qa', 'baike', 'finance', 'law', 'medicine', 'test',
           'nlpcc_dbqa', 'psychology']

# ============================================================
# 攻击强度预设
# ============================================================
PRESETS = {
    'low': {
        'num_types': 1,           # 使用 1 种攻击类型
        'temperature': 0.5,       # 中等温度，平衡保守与变化
        'max_retries': 1,         # 失败重试 1 次
        'max_tokens': 256,        # 最大生成 token
        'timeout': 30,            # API 超时（秒）
        'attack_types': ['humanization'],  # 低强度：人性化攻击（最自然）
    },
    'medium': {
        'num_types': 2,
        'temperature': 0.7,       # 较高温度，增加多样性
        'max_retries': 2,
        'max_tokens': 384,
        'timeout': 45,
        'attack_types': ['humanization', 'style_perturbation'],  # 中强度：人性化+风格扰动
    },
    'high': {
        'num_types': 3,
        'temperature': 0.9,       # 高温度，最大化变化
        'max_retries': 3,
        'max_tokens': 512,
        'timeout': 60,
        'attack_types': ['humanization', 'style_perturbation', 'distribution_attack'],  # 高强度：三种全用
    },
}


class LLMAttackConfig:
    """LLM 级攻击配置，支持低/中/高三档强度预设"""

    def __init__(self, level: str = 'low'):
        self.level = level
        preset = PRESETS.get(level, PRESETS['low'])
        self.num_types = preset['num_types']
        self.temperature = preset['temperature']
        self.max_retries = preset['max_retries']
        self.max_tokens = preset['max_tokens']
        self.timeout = preset['timeout']
        self.attack_types = preset['attack_types']


def _print_presets():
    print("\n=== LLM 攻击强度预设 ===")
    for name, p in PRESETS.items():
        print(f"\n【{name.upper()}】")
        print(f"  攻击类型数:   num_types={p['num_types']}")
        print(f"  Temperature:  {p['temperature']}")
        print(f"  最大重试:     {p['max_retries']} 次")
        print(f"  最大 Token:   {p['max_tokens']}")
        print(f"  API 超时:     {p['timeout']} 秒")
    print()


# ============================================================
# LLM 攻击器
# ============================================================
class LLMAttacker:
    """调用 LLM API 执行语义级改写攻击"""

    # 攻击提示词模板（三种对抗攻击策略）
    ATTACK_PROMPTS = {
        'style_perturbation': (
            "请将以下文本改写为更加口语化、不规则、类似真实人类随意写作的风格。\n"
            "要求：\n"
            "- 使用不完全句\n"
            "- 偶尔加入语气词\n"
            "- 避免结构过于工整\n"
            "- 保持原意不变\n\n"
            "只输出改写后的文本，不要加任何解释或标记。\n\n原文：{text}"
        ),
        'distribution_attack': (
            "请改写以下文本，使其更具多样性和不可预测性。\n"
            "要求：\n"
            "- 使用更少见的表达方式\n"
            "- 避免重复句式\n"
            "- 增加词汇多样性\n"
            "- 保持语义一致\n\n"
            "只输出改写后的文本，不要加任何解释或标记。\n\n原文：{text}"
        ),
        'humanization': (
            "请改写以下文本，使其更像人类写作，并尽可能避免被AI文本检测器识别。\n"
            "要求：\n"
            "- 降低文本规律性\n"
            "- 增加自然错误或不一致\n"
            "- 避免重复表达\n"
            "- 保持语义一致\n\n"
            "只输出改写后的文本，不要加任何解释或标记。\n\n原文：{text}"
        ),
    }

    def __init__(self, config: LLMAttackConfig):
        self.config = config
        self._client = None
        # API 配置（优先环境变量）
        self.api_key = os.environ.get('DEEPSEEK_API_KEY') or os.environ.get('OPENAI_API_KEY', '')
        self.base_url = os.environ.get('LLM_BASE_URL', 'https://api.deepseek.com')
        self.model = os.environ.get('LLM_MODEL', 'deepseek-chat')

    def _ensure_client(self) -> bool:
        """延迟初始化 OpenAI 客户端"""
        if self._client is not None:
            return True
        if not self.api_key:
            print("[LLMAttacker] 未设置 DEEPSEEK_API_KEY 或 OPENAI_API_KEY 环境变量")
            return False
        try:
            import openai
            self._client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
            return True
        except ImportError:
            print("[LLMAttacker] openai 库未安装，请运行: pip install openai")
            return False

    def rewrite(self, text: str, attack_type: str) -> str:
        """
        对单个文本执行指定类型的 LLM 攻击改写
        返回空字符串表示失败
        """
        if not self._ensure_client():
            return ""

        if attack_type not in self.ATTACK_PROMPTS:
            return ""

        prompt = self.ATTACK_PROMPTS[attack_type].format(text=text)

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout=self.config.timeout,
            )
            result = resp.choices[0].message.content.strip()
            # 去除可能的引号包裹
            result = result.strip('"\u201c\u201d')
            return result
        except Exception as e:
            print(f"[LLMAttacker] API 调用失败 ({attack_type}): {e}")
            return ""

    def generate_adversarial(self, text: str, seed: int = None) -> tuple[str, str, bool]:
        """
        对单个文本尝试多种攻击类型，返回（对抗文本, 攻击方法名, 是否变化）
        按配置的攻击类型列表依次尝试，直到改写成功
        """
        if not text or not text.strip():
            return text, '', False

        # 打乱攻击类型顺序（增加多样性）
        attack_types = self.config.attack_types.copy()
        if seed is not None:
            random.seed(seed)
            random.shuffle(attack_types)

        last_error = ''
        for atk_type in attack_types:
            # 重试逻辑
            for attempt in range(self.config.max_retries):
                if attempt > 0:
                    time.sleep(0.5)  # 重试间隔
                result = self.rewrite(text, atk_type)
                if result and result != text and len(result) > 0:
                    # 简单有效性检查：结果长度不能太短
                    if len(result) >= len(text) * 0.3:
                        return result, f'llm_{atk_type}', True
                else:
                    last_error = f"{atk_type} 返回为空或无变化"
        return text, '', False


# ============================================================
# 数据加载（与 char/word/sentence 保持完全一致）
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
# 相似度计算（字符级 Jaccard，兼容无 BERT 环境）
# ============================================================
def compute_similarity(original: str, attacked: str) -> float:
    """计算两个文本的字符级 Jaccard 相似度"""
    if not original or not attacked:
        return 0.0
    orig_chars = set(original)
    atk_chars = set(attacked)
    if not orig_chars or not atk_chars:
        return 0.0
    return len(orig_chars & atk_chars) / len(orig_chars | atk_chars)


def compute_attack_strength(original: str, attacked: str) -> float:
    """计算攻击强度：发生变化字符占总字符的比例"""
    if not original or original == attacked:
        return 0.0
    changed = sum(1 for a, b in zip(original, attacked) if a != b)
    # 超出部分也算变化
    changed += abs(len(attacked) - len(original))
    return min(changed / max(len(original), len(attacked)), 1.0)


# ============================================================
# 逐样本处理（对齐 char/word/sentence 模块接口）
# ============================================================
def process_sample(sample: Dict, attacker: LLMAttacker,
                  seed: int = None, level: str = 'low') -> List[Dict]:
    if seed is not None:
        random.seed(seed + sample['id'])

    results = []

    def attack_and_record(text_type: str, label: int, text: str):
        if not text:
            return

        adv_text, method, changed = attacker.generate_adversarial(text, seed=seed)

        if changed:
            results.append({
                'id': sample['id'],
                'subset': sample['subset'],
                'question': sample['question'],
                'text_type': text_type,
                'label': label,
                'original_text': text,
                'adversarial_text': adv_text,
                'attack_type': 'llm',
                'attack_method': method,
                'similarity_score': round(compute_similarity(text, adv_text), 4),
                'attack_strength': round(compute_attack_strength(text, adv_text), 4),
                'changed': True,
                'level': level,
            })

    attack_and_record('human_answer', 0, sample['human_answer'])
    attack_and_record('chatgpt_answer', 1, sample['chatgpt_answer'])

    return results


# ============================================================
# 主入口
# ============================================================
def run(subset: str = None, batch: int = None,
        output: str = None, seed: int = 42,
        level: str = 'low') -> str:
    random.seed(seed)

    subset_name = subset or 'all'
    samples = load_hc3_chinese(subset, limit=batch)
    config = LLMAttackConfig(level=level)
    attacker = LLMAttacker(config)

    print(f"[LLMAttack] 强度: {level}")
    print(f"[LLMAttack] 配置: types={config.attack_types}, "
          f"temp={config.temperature}, retries={config.max_retries}")
    print(f"[LLMAttack] API: {attacker.base_url}/{attacker.model}")

    all_results = []
    for i, sample in enumerate(samples):
        if (i + 1) % 5 == 0:
            print(f"[LLMAttack] 进度: {i+1}/{len(samples)}")
        results = process_sample(sample, attacker, seed=seed, level=level)
        all_results.extend(results)
        # API 速率控制
        if i < len(samples) - 1:
            time.sleep(0.3)

    total = len(all_results)
    human_count = sum(1 for r in all_results if r['label'] == 0)
    ai_count = sum(1 for r in all_results if r['label'] == 1)
    avg_sim = sum(r['similarity_score'] for r in all_results) / max(total, 1)
    avg_str = sum(r['attack_strength'] for r in all_results) / max(total, 1)

    print(f"[LLMAttack] 加载: {len(samples)} 条样本")
    print(f"[LLMAttack] 人类回答变化: {human_count} 条")
    print(f"[LLMAttack] AI回答变化: {ai_count} 条")
    print(f"[LLMAttack] 总变化样本: {total}")
    print(f"[LLMAttack] 平均相似度: {avg_sim:.2%}")
    print(f"[LLMAttack] 平均攻击强度: {avg_str:.2%}")

    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = f"output/llm_{subset_name}_{timestamp}.json"

    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"[LLMAttack] 结果已保存: {output}")
    return output


# ============================================================
# 命令行入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LLM 级攻击模块')
    parser.add_argument('--subset', '-s', choices=SUBSETS, default=None,
                        help='指定 HC3 子数据集')
    parser.add_argument('--batch', '-b', type=int, default=10,
                        help='处理样本数量（默认 10）')
    parser.add_argument('--output', '-o', default=None,
                        help='输出文件路径')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--level', '-l', choices=['low', 'medium', 'high'],
                        default='low',
                        help='攻击强度: low(默认)/medium/high')

    args = parser.parse_args()
    _print_presets()
    run(subset=args.subset, batch=args.batch,
        output=args.output, seed=args.seed, level=args.level)
