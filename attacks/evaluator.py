# -*- coding: utf-8 -*-
"""
MGT对抗样本评估器
=================
功能：
  1. 语义相似度评估（BERTScore / BLEU / 字符重叠）
  2. 攻击强度统计（字符/词/句变化率）
  3. 检测器逃逸率测试（接入多种MGT检测器）
  4. 生成评估报告
"""

import os
import sys
import json
import random
import hashlib
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Callable
from collections import defaultdict

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')


# ============================================================
# 数据结构
# ============================================================

@dataclass
class EvaluationResult:
    """单次评估结果"""
    original_text: str
    adversarial_text: str
    attack_type: str
    attack_method: str
    label: int

    # 语义相似度
    bertscore_f1: float = 0.0
    char_overlap: float = 0.0
    bleu_score: float = 0.0

    # 攻击强度
    char_change_rate: float = 0.0   # 字符变化率
    word_change_rate: float = 0.0    # 词变化率
    edit_distance_ratio: float = 0.0  # 编辑距离比

    # 检测器评估
    detector_name: str = ""
    original_correct: bool = False  # 原文本检测是否正确
    adversarial_correct: bool = False  # 对抗样本检测是否正确
    evaded: bool = False  # 是否逃逸

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# 语义相似度评估
# ============================================================

class SemanticEvaluator:
    """语义相似度评估器"""

    def __init__(self, use_bertscore: bool = True, device: str = "cpu"):
        self.use_bertscore = use_bertscore
        self._bertscorer = None
        self._device = device
        self._loaded = False

    def _ensure_bertscore(self):
        if self._loaded:
            return
        self._loaded = True
        if self.use_bertscore:
            try:
                from bert_score import BERTScorer
                self._bertscorer = BERTScorer(lang='zh', device=self._device)
            except ImportError:
                print("警告: bert-score 未安装，将使用字符重叠率代替")

    def char_overlap(self, s1: str, s2: str) -> float:
        """字符级 Jaccard 重叠率"""
        if not s1 or not s2:
            return 0.0
        set1, set2 = set(s1), set(s2)
        inter = len(set1 & set2)
        union = len(set1 | set2)
        return inter / union if union > 0 else 0.0

    def bleu(self, reference: str, hypothesis: str, n: int = 3) -> float:
        """简化的 BLEU 分数（字符级n-gram）"""
        def ngrams(s: str, n: int) -> dict:
            return {tuple(s[i:i+n]) for i in range(len(s)-n+1)} if len(s) >= n else {}

        if not reference or not hypothesis:
            return 0.0

        precisions = []
        for i in range(1, min(n+1, min(len(reference), len(hypothesis))+1)):
            ref_ngrams = ngrams(reference, i)
            hyp_ngrams = ngrams(hypothesis, i)
            if not ref_ngrams:
                precisions.append(0.0)
            else:
                match = len(ref_ngrams & hyp_ngrams)
                total = len(hyp_ngrams)
                precisions.append(match / total if total > 0 else 0.0)

        if not precisions:
            return 0.0

        brevity = len(hypothesis) / len(reference) if reference else 0
        brevity_penalty = min(1.0, brevity)
        geo_mean = pow(sum(precisions) / len(precisions), 1.0 / len(precisions))
        return brevity_penalty * geo_mean

    def bertscore_f1(self, ref: str, hyp: str) -> float:
        """BERTScore F1"""
        self._ensure_bertscore()
        if not self._bertscorer:
            return self.char_overlap(ref, hyp)

        try:
            _, _, f1 = self._bertscorer.score([hyp], [ref])
            return float(f1[0])
        except Exception:
            return self.char_overlap(ref, hyp)

    def evaluate(self, original: str, adversarial: str) -> Dict[str, float]:
        """综合评估（多指标）"""
        return {
            'char_overlap': self.char_overlap(original, adversarial),
            'bleu': self.bleu(original, adversarial),
            'bertscore_f1': self.bertscore_f1(original, adversarial),
        }


# ============================================================
# 攻击强度评估
# ============================================================

class AttackStrengthEvaluator:
    """攻击强度评估器"""

    @staticmethod
    def char_change_rate(s1: str, s2: str) -> float:
        """字符级别变化率"""
        if not s1 and not s2:
            return 0.0
        if not s1 or not s2:
            return 1.0
        if len(s1) != len(s2):
            return abs(len(s1) - len(s2)) / max(len(s1), len(s2))
        diff = sum(1 for a, b in zip(s1, s2) if a != b)
        return diff / len(s1)

    @staticmethod
    def word_change_rate(s1: str, s2: str, seg_func=None) -> float:
        """词汇级别变化率"""
        if seg_func is None:
            try:
                import jieba
                seg_func = jieba.lcut
            except ImportError:
                seg_func = list

        w1, w2 = set(seg_func(s1)), set(seg_func(s2))
        if not w1 and not w2:
            return 0.0
        inter = len(w1 & w2)
        union = len(w1 | w2)
        return 1.0 - (inter / union if union > 0 else 0.0)

    @staticmethod
    def edit_distance_ratio(s1: str, s2: str) -> float:
        """编辑距离 / 最大长度（归一化）"""
        if s1 == s2:
            return 0.0
        len_sum = len(s1) + len(s2)
        if len_sum == 0:
            return 0.0

        # 动态规划编辑距离
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i-1] == s2[j-1] else 1
                dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)

        return dp[m][n] / len_sum

    def evaluate(self, original: str, adversarial: str) -> Dict[str, float]:
        return {
            'char_change_rate': self.char_change_rate(original, adversarial),
            'word_change_rate': self.word_change_rate(original, adversarial),
            'edit_distance_ratio': self.edit_distance_ratio(original, adversarial),
        }


# ============================================================
# MGT检测器接口
# ============================================================

class BaseDetector:
    """MGT检测器基类"""

    def detect(self, text: str) -> Tuple[int, float]:
        """
        检测文本是否为AI生成

        Returns:
            (label, confidence): label 0=人类, 1=AI生成; confidence 0-1
        """
        raise NotImplementedError


class FastTextDetector(BaseDetector):
    """基于n-gram特征的FastText检测器（示例）"""

    def __init__(self, model_path: str = ""):
        self.model_path = model_path
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return
        # TODO: 加载 FastText 模型
        print("注意: FastText 检测器需要训练模型，请使用 train_fasttext.py")

    def detect(self, text: str) -> Tuple[int, float]:
        # 示例：基于字符特征的简单启发式检测
        # 长度过长 + 重复模式多 → 更可能是AI生成
        score = 0.0
        score += min(len(text) / 500, 0.3)  # 长度分数
        # 重复词检测
        words = list(text)
        repeats = sum(1 for i in range(len(words)-1) if words[i] == words[i+1])
        score += min(repeats / len(text) * 5, 0.3)
        # 标点分数
        punct_ratio = sum(1 for c in text if c in '，。！？') / max(len(text), 1)
        score += punct_ratio * 0.2

        conf = min(score, 1.0)
        label = 1 if conf > 0.5 else 0
        return label, conf


class QwenDetector(BaseDetector):
    """基于Qwen API的MGT检测"""

    def __init__(self, api_key: str = "", model: str = "qwen-plus"):
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        self.model = model
        self._client = None

    def _call(self, prompt: str) -> str:
        if not self._client:
            try:
                import openai
                self._client = openai.OpenAI(
                    api_key=self.api_key,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
                )
            except ImportError:
                return ""

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return ""

    def detect(self, text: str) -> Tuple[int, float]:
        prompt = (
            f"判断以下文本是由人类写作还是由AI生成。只需回答'人类'或'AI'。\n\n文本：{text[:500]}"
        )
        response = self._call(prompt)
        if 'AI' in response:
            return 1, 0.85
        elif '人类' in response:
            return 0, 0.85
        return 0, 0.5


class RobertaDetector(BaseDetector):
    """基于RoBERTa的中文MGT检测器"""

    def __init__(self, model_name: str = "uer/roberta-base-chinese-cluecorpussmall"):
        self.model_name = model_name
        self._pipeline = None

    def _load_model(self):
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                device=-1  # CPU
            )
        except ImportError:
            print("警告: transformers 未安装，RoBERTa检测器不可用")

    def detect(self, text: str) -> Tuple[int, float]:
        self._load_model()
        if self._pipeline is None:
            return 0, 0.5

        try:
            result = self._pipeline(text[:512])[0]
            label = 1 if result['label'] in ['AI', 'LABEL_1', 1] else 0
            return label, float(result['score'])
        except Exception:
            return 0, 0.5


# ============================================================
# 综合评估器
# ============================================================

class AdversarialEvaluator:
    """
    综合对抗样本评估器

    支持：
      - 语义相似度评估
      - 攻击强度统计
      - 多检测器逃逸率测试
      - 生成JSON报告
    """

    def __init__(self, use_bertscore: bool = True):
        self._sem = SemanticEvaluator(use_bertscore=use_bertscore)
        self._strength = AttackStrengthEvaluator()
        self._detectors: Dict[str, BaseDetector] = {}

    def register_detector(self, name: str, detector: BaseDetector):
        """注册MGT检测器"""
        self._detectors[name] = detector
        print(f"已注册检测器: {name}")

    def evaluate_single(
        self,
        original: str,
        adversarial: str,
        attack_type: str,
        attack_method: str,
        label: int
    ) -> EvaluationResult:
        """评估单个对抗样本"""
        # 语义相似度
        sim = self._sem.evaluate(original, adversarial)
        # 攻击强度
        strength = self._strength.evaluate(original, adversarial)

        result = EvaluationResult(
            original_text=original,
            adversarial_text=adversarial,
            attack_type=attack_type,
            attack_method=attack_method,
            label=label,
            char_overlap=sim['char_overlap'],
            bleu_score=sim['bleu'],
            bertscore_f1=sim['bertscore_f1'],
            char_change_rate=strength['char_change_rate'],
            word_change_rate=strength['word_change_rate'],
            edit_distance_ratio=strength['edit_distance_ratio'],
        )

        # 检测器评估
        if self._detectors:
            det_name = list(self._detectors.keys())[0]
            detector = self._detectors[det_name]

            orig_label, orig_conf = detector.detect(original)
            adv_label, adv_conf = detector.detect(adversarial)

            result.detector_name = det_name
            result.original_correct = (orig_label == label)
            result.adversarial_correct = (adv_label == label)
            result.evaded = result.original_correct and not result.adversarial_correct

        return result

    def evaluate_batch(
        self,
        samples: List[dict]
    ) -> List[EvaluationResult]:
        """批量评估"""
        results = []
        for i, s in enumerate(samples):
            result = self.evaluate_single(
                original=s['original_text'],
                adversarial=s['adversarial_text'],
                attack_type=s.get('attack_type', 'unknown'),
                attack_method=s.get('attack_method', 'unknown'),
                label=s.get('label', 0)
            )
            results.append(result)
            if (i + 1) % 50 == 0:
                print(f"  评估进度: {i+1}/{len(samples)}")
        return results

    def generate_report(
        self,
        results: List[EvaluationResult],
        output_path: str = "evaluation_report.json"
    ) -> dict:
        """生成评估报告"""
        if not results:
            return {}

        # 按攻击类型分组统计
        by_type = defaultdict(list)
        for r in results:
            by_type[r.attack_type].append(r)

        report = {
            'total_samples': len(results),
            'by_attack_type': {},
        }

        for atype, res_list in by_type.items():
            n = len(res_list)
            report['by_attack_type'][atype] = {
                'count': n,
                'avg_char_overlap': round(
                    sum(r.char_overlap for r in res_list) / n, 4),
                'avg_bleu': round(
                    sum(r.bleu_score for r in res_list) / n, 4),
                'avg_bertscore_f1': round(
                    sum(r.bertscore_f1 for r in res_list) / n, 4),
                'avg_char_change_rate': round(
                    sum(r.char_change_rate for r in res_list) / n, 4),
                'avg_word_change_rate': round(
                    sum(r.word_change_rate for r in res_list) / n, 4),
                'avg_edit_distance_ratio': round(
                    sum(r.edit_distance_ratio for r in res_list) / n, 4),
            }

            # 检测器逃逸率（如果有）
            evaded = sum(1 for r in res_list if r.evaded)
            correct_orig = sum(1 for r in res_list if r.original_correct)
            if correct_orig > 0:
                report['by_attack_type'][atype]['evasion_rate'] = round(
                    evaded / correct_orig, 4)
                report['by_attack_type'][atype]['original_detection_rate'] = round(
                    correct_orig / n, 4)

        # 全局统计
        report['global'] = {
            'avg_char_overlap': round(
                sum(r.char_overlap for r in results) / len(results), 4),
            'avg_bertscore_f1': round(
                sum(r.bertscore_f1 for r in results) / len(results), 4),
            'avg_char_change_rate': round(
                sum(r.char_change_rate for r in results) / len(results), 4),
        }

        evaded_total = sum(1 for r in results if r.evaded)
        correct_orig_total = sum(1 for r in results if r.original_correct)
        if correct_orig_total > 0:
            report['global']['evasion_rate'] = round(
                evaded_total / correct_orig_total, 4)

        # 保存
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            # 先转dict再保存
            report_data = {
                'report': report,
                'per_sample': [r.to_dict() for r in results[:100]]  # 只存前100条
            }
            json.dump(report_data, f, ensure_ascii=False, indent=2)

        print(f"评估报告已保存: {output_path}")
        return report


# ============================================================
# 入口示例
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("MGT对抗样本评估器 — 快速测试")
    print("=" * 60)

    evaluator = AdversarialEvaluator(use_bertscore=True)

    # 注册检测器
    evaluator.register_detector("fasttext", FastTextDetector())
    evaluator.register_detector("qwen", QwenDetector())

    # 测试样本
    test_pairs = [
        {
            'original_text': '人工智能正在改变我们的生活方式和工作模式。',
            'adversarial_text': '人工智能正改变人类生活与工作方式。',
            'attack_type': 'word',
            'attack_method': 'synonym_replacement',
            'label': 1,
        },
        {
            'original_text': '他吃过这种水果。',
            'adversarial_text': '这种水果他吃过。',
            'attack_type': 'sentence',
            'attack_method': 'topic_shift',
            'label': 0,
        },
    ]

    results = evaluator.evaluate_batch(test_pairs)
    for r in results:
        print(f"\n[{r.attack_type}/{r.attack_method}]")
        print(f"  原文: {r.original_text}")
        print(f"  对抗: {r.adversarial_text}")
        print(f"  语义: char_overlap={r.char_overlap:.2%}  "
              f"bleu={r.bleu_score:.2%}  bertscore={r.bertscore_f1:.2%}")
        print(f"  强度: char_chg={r.char_change_rate:.2%}  "
              f"word_chg={r.word_change_rate:.2%}  edit={r.edit_distance_ratio:.2%}")

    report = evaluator.generate_report(results, "evaluation_report.json")
    print(f"\n汇总:")
    for atype, stats in report.get('by_attack_type', {}).items():
        print(f"  {atype}: {stats}")
