# -*- coding: utf-8 -*-
"""
GPTZero-style detector (perplexity + burstiness) using Qwen2-0.5B.

Reference: "GPTZero" (Tian et al., 2023) — https://gptzero.me
- Perplexity:  模型对整段文本的"惊讶程度"，AI 文本通常更低（更可预测）
- Burstiness:  句子间困惑度的方差，人类写作高低起伏大，AI 更均匀
- Score:       perplexity / (1 + burstiness)，低值 = AI

适配说明：
- 原版 GPTZero 用 GPT-2（英文），中文换用 Qwen2-0.5B
- 阈值同样需在 HC3-Chinese 上校准，此处为占位值
"""

import os
import re
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)

# ── perplexity（内联自 Binoculars/binoculars/metrics.py）───────────────
_CE_LOSS = torch.nn.CrossEntropyLoss(reduction="none")


def _perplexity(
    encoding: transformers.BatchEncoding,
    logits: torch.Tensor,
    temperature: float = 1.0,
) -> np.ndarray:
    shifted_logits  = logits[..., :-1, :].contiguous() / temperature
    shifted_labels = encoding.input_ids[..., 1:].contiguous()
    shifted_mask   = encoding.attention_mask[..., 1:].contiguous()
    ce = (_CE_LOSS(shifted_logits.transpose(1, 2), shifted_labels)
          * shifted_mask).sum(1) / shifted_mask.sum(1)
    return ce.to("cpu").float().numpy()

# ── 校准阈值（HC3-Chinese 1000样本）───────────────────────────
DEFAULT_THRESHOLD = 1.900  # F1=0.864, acc=0.857

# ── 设备策略 ─────────────────────────────────────────────────────
def _get_device():
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


# ── 句子切分 ─────────────────────────────────────────────────────
_CHINESE_PUNCT = r'[。！？！？\.!?]+'
_EN_PUNCT = r'[.!?]+'
_SENT_SPLIT = re.compile(f'{_CHINESE_PUNCT}|{_EN_PUNCT}')


def split_sentences(text: str) -> list[str]:
    """按中/英文标点切分句子，空段跳过。"""
    parts = _SENT_SPLIT.split(text)
    return [s.strip() for s in parts if s.strip()]


# ── Perplexity ────────────────────────────────────────────────────
def _compute_ppl_for_text(text: str,
                           model: transformers.PreTrainedModel,
                           tokenizer: transformers.PreTrainedTokenizer,
                           device: str,
                           max_len: int = 512) -> float:
    """对单段文本计算 perplexity，返回标量。"""
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
        return_token_type_ids=False
    ).to(device)

    with torch.inference_mode():
        logits = model(**enc).logits
        ppl_arr = _perplexity(enc, logits)  # shape (batch,)
    return float(ppl_arr[0])


# ── GPTZero 核心 ──────────────────────────────────────────────────
class GPTZeroQwen:
    """
    GPTZero 风格检测器，底层用 Qwen2-0.5B。

    Args:
        model_name_or_path: HuggingFace 模型名或本地路径，默认 Qwen2-0.5B
        use_bfloat16:       是否用 bfloat16（GPU 可用时自动启用）
        max_len:            最大 token 长度（句子级 perplexity 计算用）
        mode:               "placeholder" | "low-fpr"（阈值待校准）
    """

    def __init__(self,
                 model_name_or_path: str = "Qwen/Qwen2-0.5B",
                 use_bfloat16: bool = True,
                 max_len: int = 512,
                 mode: str = "placeholder"):

        self.model_name = model_name_or_path
        self.max_len = max_len

        device = _get_device()
        torch_dtype = (torch.bfloat16 if use_bfloat16
                       and device == "cuda:0"
                       else torch.float32)

        print(f"[GPTZeroQwen] Loading '{model_name_or_path}' on {device} …")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map={"": device},
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            local_files_only=True,
            token=os.environ.get("HF_TOKEN", None))
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=True)
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.device = device
        self.change_mode(mode)

        print(f"[GPTZeroQwen] Ready. vocab={self.tokenizer.vocab_size}, "
              f"device={device}, dtype={torch_dtype}")

    def change_mode(self, mode: str) -> None:
        if mode == "low-fpr":
            # FPR-oriented threshold（placeholder，需校准）
            self.threshold = 0.5
        elif mode == "accuracy":
            # Accuracy-oriented threshold（placeholder，需校准）
            self.threshold = 0.5
        elif mode == "placeholder":
            self.threshold = DEFAULT_THRESHOLD
        else:
            raise ValueError(f"Invalid mode: {mode}")

    # ── 公开 API ─────────────────────────────────────────────────

    def compute_score(self, input_text: str | list[str]) -> float | list[float]:
        """
        计算 GPTZero 分数。

        单文本: score = perplexity / (1 + burstiness)
        - 低分 → AI（困惑度低 + 句子间均匀）
        - 高分 → 人类（困惑度高 + 句子间起伏大）

        Args:
            input_text: 单段文本或文本列表

        Returns:
            float 或 list[float]
        """
        if isinstance(input_text, str):
            return self._score_single(input_text)

        return [self._score_single(t) for t in input_text]

    # ── 长度限制常量 ─────────────────────────────────────────────
    MAX_CHARS     = 1200   # 字符数上限（防止超长文本）
    MAX_SENTENCES = 25     # 句子数上限（防止句子过多导致OOM+速度慢）
    MAX_SENT_LEN  = 256    # 单句 token 上限

    def _score_normalize(self, texts: list[str]) -> list[float]:
        """
        将 perplexity + burstiness 合并为标准化分数。
        内部用，不暴露。
        """
        scores = []
        for text in texts:
            # 长度限制：截断 + 句子数上限
            text_trunc = text[:self.MAX_CHARS]
            sents = split_sentences(text_trunc)

            # Case 1: 无法切分或只有1句 → 纯 perplexity
            if not sents or len(sents) < 2:
                scores.append(self._raw_perplexity(text_trunc))
                continue

            # 取前 MAX_SENTENCES 句（防止句子过多导致 OOM）
            sents = sents[:self.MAX_SENTENCES]

            # 计算每句的 perplexity
            sent_ppls = []
            for sent in sents:
                if not sent.strip():
                    continue
                try:
                    p = self._raw_perplexity(sent)
                    if not np.isnan(p):
                        sent_ppls.append(p)
                except Exception:
                    pass

            # Case 2: 有效句子 < 2 → 纯 perplexity
            if len(sent_ppls) < 2:
                scores.append(self._raw_perplexity(text_trunc))
                continue

            # Case 3: 正常计算 burstiness
            overall_ppl  = self._raw_perplexity(text_trunc)
            burstiness   = float(np.std(sent_ppls))
            score        = overall_ppl / (1.0 + burstiness)
            scores.append(score)

        return scores

    def _score_single(self, text: str) -> float:
        normalized = self._score_normalize([text])
        return normalized[0]

    def _raw_perplexity(self, text: str) -> float:
        """纯 perplexity（用于单句/无法切分场景）。"""
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_len,
            return_token_type_ids=False
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**enc).logits
            ppl_arr = _perplexity(enc, logits)

        return float(ppl_arr[0])

    def predict(self, input_text: str | list[str]) -> str | list[str]:
        """
        预测标签。
        低分 → "Most likely AI-generated"
        高分 → "Most likely human-generated"
        """
        scores = (self.compute_score(input_text)
                  if isinstance(input_text, list)
                  else self.compute_score(input_text))
        scores_arr = np.atleast_1d(scores)
        preds = np.where(scores_arr < self.threshold,
                         "Most likely AI-generated",
                         "Most likely human-generated")
        return (preds.tolist()[0]
                if isinstance(input_text, str)
                else preds.tolist())

    # ── 校准（与 BinocularsQwen 接口一致）──────────────────────

    def calibrate(self,
                  human_texts: list[str],
                  ai_texts: list[str],
                  fpr_target: float = 0.01) -> dict:
        """
        在 HC3-Chinese 上校准阈值。

        Args:
            human_texts: 真人回答文本
            ai_texts:    AI 回答文本
            fpr_target:  目标假阳性率（真人被判为 AI）

        Returns:
            dict，包含 threshold, f1_ai, precision_ai, recall_ai, fpr_human 等
        """
        from sklearn.metrics import (precision_recall_fscore_support,
                                     accuracy_score)

        all_texts  = human_texts + ai_texts
        all_labels = [0] * len(human_texts) + [1] * len(ai_texts)  # 1 = AI

        print(f"[GPTZeroQwen.calibrate] Scoring {len(all_texts)} texts …")
        scores = self.compute_score(all_texts)

        best_f1, best_thr, best_metrics = 0, 1.0, {}
        score_range = np.linspace(min(scores), max(scores), 300)

        for thr in score_range:
            preds = [1 if s < thr else 0 for s in scores]
            p, r, f, _ = precision_recall_fscore_support(
                all_labels, preds, labels=[0, 1], average=None,
                zero_division=0)
            f1 = f[1]
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
                best_metrics = {
                    "precision_ai": round(p[1], 4),
                    "recall_ai":    round(r[1], 4),
                    "f1_ai":         round(f1, 4),
                    "precision_human": round(p[0], 4),
                    "recall_human":  round(r[0], 4),
                    "fpr_human":     round(1 - p[0], 4),
                }

        self.threshold = best_thr

        # 打印详细报告
        preds_final = [1 if s < best_thr else 0 for s in scores]
        acc = accuracy_score(all_labels, preds_final)
        print(f"[GPTZeroQwen.calibrate] Best threshold={best_thr:.6f}, "
              f"f1_ai={best_f1:.4f}, acc={acc:.4f}, "
              f"fpr_human={best_metrics['fpr_human']:.4f}")

        return {
            "threshold": round(best_thr, 6),
            "f1_ai":     round(best_f1, 4),
            "accuracy":  round(acc, 4),
            **best_metrics,
        }

    def score_dataset(self, texts: list[str], labels: list[int]) -> dict:
        """
        在已有标签数据集上评估。
        labels: 1=AI, 0=human
        """
        from sklearn.metrics import (accuracy_score,
                                     precision_recall_fscore_support,
                                     roc_auc_score)

        scores = self.compute_score(texts)
        preds  = [1 if s < self.threshold else 0 for s in scores]

        acc = accuracy_score(labels, preds)
        p, r, f, _ = precision_recall_fscore_support(
            labels, preds, labels=[0, 1], average=None, zero_division=0)
        auc = roc_auc_score(labels, [-s for s in scores])

        return {
            "accuracy":      round(acc, 4),
            "precision_ai": round(p[1], 4),
            "recall_ai":    round(r[1], 4),
            "f1_ai":        round(f[1], 4),
            "fpr_human":    round(1 - p[0], 4),
            "auc":          round(auc, 4),
            "threshold":    round(self.threshold, 6),
            "per_sample": [
                {"text": t[:80] + "..." if len(t) > 80 else t,
                 "score": round(s, 4), "label": l, "pred": p}
                for t, s, l, p in zip(texts, scores, labels, preds)
            ]
        }

    # ── 诊断（可选）──────────────────────────────────────────────

    def explain(self, text: str) -> dict:
        """
        返回详细的分解指标（用于分析）。

        Returns:
            dict with:
              - text (截断)
              - sentences (句子列表)
              - sentence_perplexities
              - overall_perplexity
              - burstiness (std of sentence ppls)
              - score (final GPTZero score)
              - prediction
        """
        sents = split_sentences(text)
        sent_ppls = []
        for sent in sents:
            if sent.strip():
                try:
                    sent_ppls.append(self._raw_perplexity(sent))
                except Exception:
                    sent_ppls.append(float('nan'))

        overall_ppl = self._raw_perplexity(text)
        burstiness  = float(np.nanstd(sent_ppls)) if len(sent_ppls) >= 2 else 0.0
        score       = overall_ppl / (1.0 + burstiness) if len(sents) >= 2 else overall_ppl

        return {
            "text":               text[:200],
            "num_sentences":      len(sents),
            "sentences":          sents,
            "sentence_perplexities": [round(p, 3) for p in sent_ppls],
            "overall_perplexity": round(overall_ppl, 3),
            "burstiness":         round(burstiness, 3),
            "score":              round(score, 3),
            "threshold":          round(self.threshold, 6),
            "prediction":         "Most likely AI-generated" if score < self.threshold
                                  else "Most likely human-generated",
        }


# ── 命令行入口 ────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse, json

    parser = argparse.ArgumentParser(
        description="GPTZero-Qwen: perplexity + burstiness detector")
    parser.add_argument("--text", "-t", type=str,
                        help="Single text to score")
    parser.add_argument("--file", "-f", type=str,
                        help="JSON file with {'texts': [], 'labels': []}")
    parser.add_argument("--model", "-m", default="Qwen/Qwen2-0.5B")
    parser.add_argument("--explain", "-e", action="store_true",
                        help="Print detailed breakdown")
    args = parser.parse_args()

    detector = GPTZeroQwen(model_name_or_path=args.model)

    if args.text:
        result = detector.explain(args.text) if args.explain else {}
        score  = detector.compute_score(args.text)
        pred   = detector.predict(args.text)
        print(f"Score: {score:.4f}  |  {pred}")
        if args.explain:
            print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            data = json.load(f)
        texts  = data.get("texts", [])
        labels = data.get("labels", [None] * len(texts))
        scores = detector.compute_score(texts)
        for t, s in zip(texts, scores):
            print(f"{s:.4f}  |  {t[:80]}")

    else:
        # 交互式
        print("Enter text to score (Ctrl+C to quit):")
        while True:
            try:
                text = input("\n> ")
                if not text.strip():
                    continue
                result = detector.explain(text)
                print(f"  Score: {result['score']}  |  {result['prediction']}")
                print(f"  PPL: {result['overall_perplexity']}  |  "
                      f"Burstiness: {result['burstiness']}  |  "
                      f"Sentences: {result['num_sentences']}")
            except (EOFError, KeyboardInterrupt):
                break
