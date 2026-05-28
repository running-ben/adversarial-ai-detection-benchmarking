import os
from typing import Union
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from binoculars.utils import assert_tokenizer_consistency
from binoculars.metrics import perplexity, entropy

torch.set_grad_enabled(False)

huggingface_config = {"TOKEN": os.environ.get("HF_TOKEN", None)}

# ── Qwen-adapted: thresholds must be recalibrated on labeled Chinese data ──
# Falcon-7B  thresholds are NOT valid for Qwen — kept here as placeholders
BINOCULARS_ACCURACY_THRESHOLD = 0.9015310749276843  # placeholder
BINOCULARS_FPR_THRESHOLD      = 0.8536432310785527  # placeholder

# ── Device strategy (Windows/CPU friendly) ────────────────────────────────────
def _get_device_config():
    has_gpu   = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if has_gpu else 0
    if gpu_count >= 2:
        return "cuda:0", "cuda:1"
    elif gpu_count == 1:
        return "cuda:0", "cuda:0"
    else:
        return "cpu", "cpu"


class BinocularsQwen(object):
    """
    Qwen-adapted Binoculars.

    Key differences from original Binoculars:
    - Default models: Qwen-7B (base) + Qwen-7B-Chat (instruct)
    - Single-GPU / CPU compatible device assignment
    - Thresholds are PLACEHOLDERS — must calibrate on Chinese labeled data
    """

    def __init__(self,
                 observer_name_or_path: str = "Qwen/Qwen-7B",
                 performer_name_or_path: str = "Qwen/Qwen-7B-Chat",
                 use_bfloat16: bool = True,
                 max_token_observed: int = 512,
                 mode: str = "low-fpr",
                 ):
        assert_tokenizer_consistency(observer_name_or_path, performer_name_or_path)

        self.change_mode(mode)
        device_1, device_2 = _get_device_config()
        torch_dtype = torch.bfloat16 if use_bfloat16 else torch.float32

        print(f"[BinocularsQwen] Loading observer on {device_1} …")
        self.observer_model = AutoModelForCausalLM.from_pretrained(
            observer_name_or_path,
            device_map=device_1,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            token=huggingface_config["TOKEN"])

        print(f"[BinocularsQwen] Loading performer on {device_2} …")
        self.performer_model = AutoModelForCausalLM.from_pretrained(
            performer_name_or_path,
            device_map=device_2,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            token=huggingface_config["TOKEN"])

        self.observer_model.eval()
        self.performer_model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(observer_name_or_path,
                                                        trust_remote_code=True)
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.device_1 = device_1
        self.device_2 = device_2
        self.max_token_observed = max_token_observed

    def change_mode(self, mode: str) -> None:
        if mode == "low-fpr":
            self.threshold = BINOCULARS_FPR_THRESHOLD
        elif mode == "accuracy":
            self.threshold = BINOCULARS_ACCURACY_THRESHOLD
        elif mode == "placeholder":   # ← Qwen: no calibration yet
            self.threshold = 1.0
        else:
            raise ValueError(f"Invalid mode: {mode}")

    def _tokenize(self, batch: list[str]) -> transformers.BatchEncoding:
        encodings = self.tokenizer(
            batch,
            return_tensors="pt",
            padding="longest" if len(batch) > 1 else False,
            truncation=True,
            max_length=self.max_token_observed,
            return_token_type_ids=False).to(self.device_1)
        return encodings

    @torch.inference_mode()
    def _get_logits(self, encodings: transformers.BatchEncoding):
        obs_logits = self.observer_model(**encodings.to(self.device_1)).logits
        perf_logits = self.performer_model(**encodings.to(self.device_2)).logits
        if self.device_1 != "cpu":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # free memory between batches
        return obs_logits, perf_logits

    def compute_score(self, input_text: Union[list[str], str]) -> Union[float, list[float]]:
        batch = [input_text] if isinstance(input_text, str) else input_text
        encodings = self._tokenize(batch)
        obs_logits, perf_logits = self._get_logits(encodings)

        ppl   = perplexity(encodings, perf_logits)
        x_ppl = entropy(obs_logits.to(self.device_1),
                        perf_logits.to(self.device_1),
                        encodings.to(self.device_1),
                        self.tokenizer.pad_token_id)
        scores = (ppl / x_ppl).tolist()
        return scores[0] if isinstance(input_text, str) else scores

    def predict(self, input_text: Union[list[str], str]) -> Union[list[str], str]:
        scores = np.array(self.compute_score(input_text))
        pred = np.where(scores < self.threshold,
                        "Most likely AI-generated",
                        "Most likely human-generated").tolist()
        return pred

    def calibrate(self,
                  human_texts: list[str],
                  ai_texts: list[str],
                  fpr_target: float = 0.01
                  ) -> dict:
        """
        Calibrate threshold on labeled Chinese data.

        Args:
            human_texts: Ground-truth human-written texts
            ai_texts:    Ground-truth AI-generated texts (same source as defender)
            fpr_target:  Target false-positive rate (FPR = human texts classified as AI)

        Returns:
            dict with best_threshold, f1, precision, recall, fpr, tpr
        """
        from sklearn.metrics import precision_recall_fscore_support

        all_texts  = human_texts + ai_texts
        all_labels = [0] * len(human_texts) + [1] * len(ai_texts)  # 1 = AI
        scores     = self.compute_score(all_texts)

        # Search thresholds across score range
        best_f1, best_thr, best_metrics = 0, 1.0, {}
        for thr in np.linspace(min(scores), max(scores), 200):
            preds = [1 if s < thr else 0 for s in scores]
            p, r, f, _ = precision_recall_fscore_support(
                all_labels, preds, labels=[0, 1], average=None, zero_division=0)
            f1 = f[1]  # f1 for AI class
            if f1 > best_f1:
                best_f1   = f1
                best_thr   = thr
                best_metrics = {"precision_ai": p[1], "recall_ai": r[1], "f1_ai": f1,
                                "precision_human": p[0], "recall_human": r[0],
                                "fpr_human": 1 - p[0]}  # FPR = human→AI misclass rate

        self.threshold = best_thr
        return {"threshold": round(best_thr, 6),
                "f1_ai": round(best_f1, 4),
                "fpr_human_at_best_f1": round(best_metrics["fpr_human"], 4),
                **best_metrics}

    def score_dataset(self, texts: list[str], labels: list[int]) -> dict:
        """
        Evaluate on a labeled dataset (labels: 1=AI, 0=human).
        Returns per-sample scores + aggregated metrics.
        """
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

        scores = self.compute_score(texts)
        preds  = [1 if s < self.threshold else 0 for s in scores]

        acc  = accuracy_score(labels, preds)
        p, r, f, _ = precision_recall_fscore_support(
            labels, preds, labels=[0, 1], average=None, zero_division=0)
        auc  = roc_auc_score(labels, [-s for s in scores])  # lower score = more AI

        return {
            "accuracy": round(acc, 4),
            "precision_ai": round(p[1], 4),
            "recall_ai":    round(r[1], 4),
            "f1_ai":        round(f[1], 4),
            "fpr_human":    round(1 - p[0], 4),
            "auc":          round(auc, 4),
            "threshold":    round(self.threshold, 6),
            "per_sample": [
                {"text": t[:80] + "…" if len(t) > 80 else t,
                 "score": round(s, 6), "label": l, "pred": p}
                for t, s, l, p in zip(texts, scores, labels, preds)
            ]
        }
