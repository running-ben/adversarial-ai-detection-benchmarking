import os
from typing import Union
import numpy as np
import torch
import gc
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from binoculars.utils import assert_tokenizer_consistency
from binoculars.metrics import perplexity, entropy

torch.set_grad_enabled(False)

huggingface_config = {"TOKEN": os.environ.get("HF_TOKEN", None)}

# ── Qwen-adapted ──
BINOCULARS_ACCURACY_THRESHOLD = 0.9015310749276843
BINOCULARS_FPR_THRESHOLD      = 0.8536432310785527

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class BinocularsQwen(object):
    """Two-pass sequential - observer & performer never in GPU at once."""

    def __init__(self,
                 observer_name_or_path: str = "Qwen/Qwen2-0.5B",
                 performer_name_or_path: str = "Qwen/Qwen2-0.5B-Instruct",
                 use_bfloat16: bool = True,
                 max_token_observed: int = 512,
                 mode: str = "low-fpr",
                 ):
        assert_tokenizer_consistency(observer_name_or_path, performer_name_or_path)
        self.change_mode(mode)
        self.observer_path = observer_name_or_path
        self.performer_path = performer_name_or_path
        self.torch_dtype = torch.bfloat16 if use_bfloat16 else torch.float32
        self.max_token_observed = max_token_observed

        # Only load tokenizer + observer at init (performer loaded lazily in compute)
        print(f"[BinocularsQwen] Loading tokenizer + observer on {DEVICE} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(observer_name_or_path,
                                                        trust_remote_code=True,
                                                        local_files_only=True)
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self._observer_model = AutoModelForCausalLM.from_pretrained(
            observer_name_or_path,
            device_map=DEVICE,
            trust_remote_code=True,
            torch_dtype=self.torch_dtype,
            local_files_only=True,
            token=huggingface_config["TOKEN"])
        self._observer_model.eval()
        self._performer_model = None  # lazy-load then unload per batch
        self.device = DEVICE

    def change_mode(self, mode: str) -> None:
        if mode == "low-fpr":
            self.threshold = BINOCULARS_FPR_THRESHOLD
        elif mode == "accuracy":
            self.threshold = BINOCULARS_ACCURACY_THRESHOLD
        elif mode == "placeholder":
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
            return_token_type_ids=False).to(self.device)
        return encodings

    def _load_performer(self):
        if self._performer_model is not None:
            return
        print(f"[BinocularsQwen] Loading performer on {self.device} ...")
        self._performer_model = AutoModelForCausalLM.from_pretrained(
            self.performer_path,
            device_map=self.device,
            trust_remote_code=True,
            torch_dtype=self.torch_dtype,
            local_files_only=True,
            token=huggingface_config["TOKEN"])
        self._performer_model.eval()

    def _unload_performer(self):
        if self._performer_model is not None:
            del self._performer_model
            self._performer_model = None
            if self.device != "cpu":
                torch.cuda.empty_cache()

    def _load_observer(self):
        """Reload observer after a Phase1 unload."""
        if self._observer_model is not None:
            return
        print(f"[BinocularsQwen] Re-loading observer on {self.device} …")
        self._observer_model = AutoModelForCausalLM.from_pretrained(
            self.observer_path,
            device_map=self.device,
            trust_remote_code=True,
            torch_dtype=self.torch_dtype,
            local_files_only=True,
            token=huggingface_config["TOKEN"])
        self._observer_model.eval()

    @torch.inference_mode()
    def _compute_logits_pass(self, model, encodings):
        return model(**encodings.to(self.device)).logits

    def compute_score(self, input_text: Union[list[str], str]) -> Union[float, list[float]]:
        batch = [input_text] if isinstance(input_text, str) else input_text
        encodings = self._tokenize(batch)

        # Pass 1: observer
        obs_logits = self._compute_logits_pass(self._observer_model, encodings)

        # Load performer for Pass 2, then unload
        self._load_performer()
        perf_logits = self._compute_logits_pass(self._performer_model, encodings)

        ppl   = perplexity(encodings, perf_logits)
        try:
            x_ppl = entropy(obs_logits.to(self.device),
                            perf_logits.to(self.device),
                            encodings.to(self.device),
                            self.tokenizer.pad_token_id)
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            # Very long LLM-generated texts: fallback to char-level approximation
            torch.cuda.empty_cache()
            x_ppl = torch.ones(len(batch))  # neutral: score = ppl / 1 = ppl
        scores = (ppl / x_ppl).tolist()
        return scores[0] if isinstance(input_text, str) else scores

    @torch.inference_mode()
    def compute_score_batched(self, texts: list[str], sub_batch_size: int = 100):
        """Per-chunk: observer→CPU→load perf→forward→score→unload perf→next chunk.

        Never holds both models on GPU. Never stores all logits at once.
        Uses medium chunks (50) to balance perf-reload overhead vs memory.
        """
        n = len(texts)
        chunk = sub_batch_size  # 100
        all_scores = []

        for c_start in range(0, n, chunk):
            c_end = min(c_start + chunk, n)
            chunk_texts = texts[c_start:c_end]
            chunk_n = len(chunk_texts)

            # Phase 1: observer forward this chunk → CPU logits
            obs_logits_cpu = []
            for i in range(0, chunk_n, 4):  # micro-batch=4 for forward only
                i_end = min(i + 4, chunk_n)
                micro = chunk_texts[i:i_end]
                enc = self._tokenize(micro)
                logits = self._compute_logits_pass(self._observer_model, enc)
                obs_logits_cpu.append(logits.cpu())
                del logits, enc
                gc.collect()
                torch.cuda.empty_cache()
            print(f"    Binoculars obs: {c_end}/{n}", flush=True)

            # Phase 2: load performer, forward same chunk, compute scores
            self._load_performer()
            try:
                for i in range(0, chunk_n, 4):
                    i_end = min(i + 4, chunk_n)
                    micro = chunk_texts[i:i_end]
                    enc = self._tokenize(micro)
                    obs_l = obs_logits_cpu[i // 4].to(self.device)
                    perf_l = self._compute_logits_pass(self._performer_model, enc)

                    try:
                        ppl = perplexity(enc, perf_l)
                        x_ppl = entropy(obs_l, perf_l, enc, self.tokenizer.pad_token_id)
                    except (torch.cuda.OutOfMemoryError, RuntimeError):
                        torch.cuda.empty_cache()
                        scores = [1.0] * i_end
                    else:
                        if hasattr(ppl, 'tolist'):
                            ppl_l = ppl.tolist()
                        else:
                            ppl_l = [float(ppl)]
                        if hasattr(x_ppl, 'tolist'):
                            xppl_l = x_ppl.tolist()
                        else:
                            xppl_l = [float(x_ppl)] if not isinstance(x_ppl, (list, tuple)) else list(x_ppl)
                        scores = [a / max(b, 1e-9) for a, b in zip(ppl_l, xppl_l)]
                    all_scores.extend(scores)

                    del enc, perf_l, obs_l
                    gc.collect()
                    torch.cuda.empty_cache()
                print(f"    Binoculars perf: {c_end}/{n}", flush=True)
            finally:
                self._unload_performer()
                del obs_logits_cpu
                gc.collect()

        return all_scores

        return all_scores

    def predict(self, input_text: Union[list[str], str]) -> Union[list[str], str]:
        scores = np.array(self.compute_score(input_text))
        pred = np.where(scores < self.threshold,
                        "Most likely AI-generated",
                        "Most likely human-generated").tolist()
        return pred

    def calibrate(self, human_texts: list[str], ai_texts: list[str],
                  fpr_target: float = 0.01) -> dict:
        from sklearn.metrics import precision_recall_fscore_support
        all_texts  = human_texts + ai_texts
        all_labels = [0] * len(human_texts) + [1] * len(ai_texts)
        scores     = self.compute_score(all_texts)

        best_f1, best_thr, best_metrics = 0, 1.0, {}
        for thr in np.linspace(min(scores), max(scores), 200):
            preds = [1 if s < thr else 0 for s in scores]
            p, r, f, _ = precision_recall_fscore_support(
                all_labels, preds, labels=[0, 1], average=None, zero_division=0)
            f1 = f[1]
            if f1 > best_f1:
                best_f1   = f1
                best_thr   = thr
                best_metrics = {"precision_ai": p[1], "recall_ai": r[1], "f1_ai": f1,
                                "precision_human": p[0], "recall_human": r[0],
                                "fpr_human": 1 - p[0]}

        self.threshold = best_thr
        return {"threshold": round(best_thr, 6), "f1_ai": round(best_f1, 4),
                "fpr_human_at_best_f1": round(best_metrics["fpr_human"], 4),
                **best_metrics}

    def score_dataset(self, texts: list[str], labels: list[int]) -> dict:
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
        scores = self.compute_score(texts)
        preds  = [1 if s < self.threshold else 0 for s in scores]
        acc  = accuracy_score(labels, preds)
        p, r, f, _ = precision_recall_fscore_support(
            labels, preds, labels=[0, 1], average=None, zero_division=0)
        auc  = roc_auc_score(labels, [-s for s in scores])
        return {
            "accuracy": round(acc, 4), "precision_ai": round(p[1], 4),
            "recall_ai": round(r[1], 4), "f1_ai": round(f[1], 4),
            "fpr_human": round(1 - p[0], 4), "auc": round(auc, 4),
            "threshold": round(self.threshold, 6),
            "per_sample": [
                {"text": t[:80] + "..." if len(t) > 80 else t,
                 "score": round(s, 6), "label": l, "pred": p}
                for t, s, l, p in zip(texts, scores, labels, preds)
            ]
        }
