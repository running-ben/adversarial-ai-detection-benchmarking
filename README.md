# Benchmarking Trustworthy AI Detection on Multilingual Text

 Benchmarking adversarial robustness of AI-generated text detectors (RoBERTa, GPTZero, Binoculars) against four-layer attacks (character / word / sentence / LLM paraphrase) on Chinese text.

## Key Findings

| Attack | RoBERTa | GPTZero | Binoculars |
|--------|:-------:|:-------:|:----------:|
| Character | <2% ASR | 19–41% ASR | **47–63% ASR**  |
| Word | <2% ASR | 13–25% ASR | 13–33% ASR |
| Sentence | <2% ASR | 5–10% ASR | 22–30% ASR |
| LLM | **51–100% ASR**  | 53–66% ASR | 16–26% ASR |

- **RoBERTa**: immune to surface attacks but fully collapses under LLM paraphrase
- **Binoculars**: vulnerable to character-level perturbation but relatively robust against LLM rewrites
- **Complementary weaknesses** suggest ensemble detection as a practical defense

## Defenses Explored

| Strategy | Char | Word | Sentence | LLM |
|----------|:----:|:----:|:--------:|:---:|
| Input sanitization (ZWC) | -23% ASR | — | — | — |
| Confidence shift monitor | 75.6% alert | 32.6% | 55.0% | 37.8% |
| SDP semantic consistency | **ASR 0.9%** | **ASR 1.9%** | **ASR 2.7%** | ASR 14.4% |

## Structure

```
attacks/       — 4-layer attack scripts (char/word/sentence/llm) + evaluator
detectors/     — RoBERTa, GPTZero, Binoculars detection modules
paper_figures/ — Visualization plots (ASR heatmap, radar, bar charts)
```

## Papers

- `Benchmarking_Trustworthy_AI_Detection_on_Multilingual_Text.pdf`
- `adversarial_detection_paper_v2.docx` (with confidence shift analysis)
- See `defense_experiments/` for supplementary results

## Citation

```bibtex
@article{zhou2026benchmarking,
  title={Benchmarking Trustworthy AI Detection on Multilingual Text},
  author={Zhou, Zhenglin},
  year={2026}
}
```
