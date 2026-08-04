# Benchmarking Adversarial Robustness of AI Text Detection on Chinese

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code release for the paper *"Benchmarking Adversarial Robustness of Machine-Generated Text Detection on Chinese"* (under review, LNCS format).

Three complementary MGT detectors are systematically evaluated against a four-layer adversarial attack framework on a question-aware Chinese text benchmark.

## Detectors

| Detector | Paradigm | Accuracy | AUC |
|----------|----------|:--------:|:---:|
| RoBERTa (`hfl/chinese-roberta-wwm-ext`) | Supervised fine-tuning | 96.40% | 99.81% |
| Qwen-NLL (Qwen2-0.5B-Instruct) | Cross-entropy baseline | 73.77% | 82.00% |
| Binoculars (Qwen2-0.5B pair) | Ratio-based zero-shot | 64.76% | 88.64% |

## Attack Framework

Four layers, three intensity levels each (12 configurations), plus character sub-strategy ablation:

| Layer | Examples |
|-------|----------|
| Character | Punctuation variation, zero-width character injection, homoglyph substitution, traditional conversion |
| Word | BERTScore-guided synonym replacement (Cilin thesaurus) |
| Sentence | 18 LTP-based Chinese syntactic transformations |
| LLM | Humanization, Stylistic Perturbation, Distribution Attack (DeepSeek-Chat, T=0.5) |

## Results Summary

| Attack | RoBERTa | Qwen-NLL | Binoculars |
|--------|:-------:|:--------:|:----------:|
| Character | 0.2–0.3% | 11.3–26.0% | 12.4–22.4% |
| Word | 0.4–1.6% | 7.7–13.8% | 4.0–8.2% |
| Sentence | 1.5–1.9% | 7.3–11.0% | 8.1–9.8% |
| LLM (H / S / D) | 38.2% / 97.0% / 50.1% | 48.4% / 37.8% / 32.3% | 5.0% / 1.9% / 16.4% |

*ASR (Attack Success Rate) shown. LLM attacks: H=Humanization, S=Stylistic Perturbation, D=Distribution Attack.*

### Character Sub-Strategy Ablation

| Strategy | RoBERTa | Qwen-NLL | Binoculars |
|----------|:-------:|:--------:|:----------:|
| Punct | 0.00% | 4.90% | 42.42% |
| ZWC | 0.00% | 7.84% | 60.31% |
| Homoglyph | 0.00% | 4.81% | 50.56% |
| Trad | 0.00% | 6.62% | 9.85% |
| Combined | 0.20% | 13.73% | 71.21% |

## Repository Structure

```
.
├── attacks/                  # Four-layer attack framework
│   ├── attack_engine.py      # Shared perturb() interface & batch orchestration
│   ├── character_attack.py   # Punct / ZWC / homoglyph / trad
│   ├── word_attack.py        # BERTScore + Cilin synonym replacement
│   ├── sentence_attack.py    # 18 LTP syntactic rules
│   ├── llm_attack.py         # H / S / D via DeepSeek-Chat API
│   ├── build_dataset.py      # Question-aware split construction
│   ├── evaluator.py          # Per-config evaluation (OA, ASR, F1, AUC)
│   ├── evaluator_v2.py       # Fast evaluator (models loaded once)
│   ├── cilin.txt             # Chinese synonym thesaurus
│   └── similar_mapping.json  # Homoglyph lookalike-character mapping
├── detectors/                # Three MGT detectors
│   ├── train_roberta_hc3.py  # Fine-tune Chinese RoBERTa on HC3
│   ├── gptzero_qwen.py       # Qwen-NLL cross-entropy detector
│   ├── binoculars_qwen.py    # Binoculars ratio-based detector
│   ├── calibrate_gptzero_fast.py
│   ├── calibrate_qwen_binoculars.py
│   └── binoculars/           # PPL / Cross-PPL utilities
├── README.md
├── .gitignore
└── LICENSE
```

> **Note:** The file `gptzero_qwen.py` implements the **Qwen-NLL** (cross-entropy) detector. The "GPTZero" in the filename is legacy — no GPTZero API or model is used.

## Data

The question-aware dataset is derived from [HC3-Chinese](https://github.com/Hello-Simple-Chat/chatgpt-comparison-detection) (Guo et al., 2023) with strict question-level splits (70/15/15, seed=42) to prevent cross-split leakage. Data preparation scripts are included in `attacks/build_dataset.py`. Full evaluation data (36 report files + 45 ablation reports + calibration thresholds + Cohen's d) are available in the supplementary materials.

## Defenses

Two practical defense strategies were evaluated:

| Strategy | Effect |
|----------|--------|
| ZWC removal | Binoculars ASR −3.7pp (only effective sanitize dimension) |
| Confidence gating (CE) | 75.6% of attacked samples trigger alert under LLM-H |

## Requirements

```
Python 3.10+
PyTorch 2.x (CUDA)
transformers (HuggingFace)
LTP (Harbin IT)
scikit-learn, numpy, tiktoken
```

GPU: 8GB+ VRAM recommended (developed on NVIDIA RTX 4060 Laptop 8GB).

## Usage

```bash
# Build dataset
python attacks/build_dataset.py

# Run attack
python attacks/character_attack.py --level low
python attacks/word_attack.py --level medium
python attacks/sentence_attack.py --level high
python attacks/llm_attack.py --strategy humanization

# Evaluate
python attacks/evaluator_v2.py --detector roberta --config char_low

# Calibrate thresholds
python detectors/calibrate_gptzero_fast.py --limit 2000
python detectors/calibrate_qwen_binoculars.py --limit 2000
```

## License

MIT
