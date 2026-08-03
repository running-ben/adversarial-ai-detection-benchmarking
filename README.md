# Benchmarking Adversarial Robustness of AI Text Detection on Chinese

Code release for the paper *Benchmarking Adversarial Robustness of AI Text Detection on Chinese* (LNCS format).

Three detectors (RoBERTa fine-tuned on HC3-Chinese, Qwen-NLL CE baseline, and Binoculars) are evaluated against four layers of adversarial attacks (character / word / sentence / LLM paraphrasing) on a question-aware Chinese text dataset.

## Key Findings

| Attack Layer | RoBERTa | Qwen-NLL | Binoculars |
|-------------|:-------:|:--------:|:----------:|
| Character   |  0.2–0.3% | 11.3–26.0% | 12.4–22.4% |
| Word        |  0.4–1.6% |  7.7–13.8% |  4.0–8.2%  |
| Sentence    |  1.5–1.9% |  7.3–11.0% |  8.1–9.8%  |
| LLM (H / S / D) | 38.2% / 97.0% / 50.1% | 48.4% / 37.8% / 32.3% | 5.0% / 1.9% / 16.4% |

*ASR (Attack Success Rate) shown. LLM attacks: H = Humanization, S = Stylistic Perturbation, D = Distribution Attack.*

- **RoBERTa**: nearly immune to surface perturbations but collapses under LLM paraphrasing
- **Binoculars**: most vulnerable at character level, but most robust against LLM rewrites
- **Qwen-NLL**: moderately vulnerable across all layers
- **Complementary weaknesses** motivate ensemble detection

For detailed experimental setup, baselines, ablation study, and defenses, see the paper.

## Structure

```
attacks/       — Four-layer attack framework (character / word / sentence / LLM)
detectors/     — Detection modules (RoBERTa, Qwen-NLL, Binoculars)
```

## Data

The question-aware dataset was derived from HC3-Chinese (Guo et al., 2023) with strict question-level splits (70/15/15) to prevent cross-split leakage. Data preparation and evaluation scripts are in `splits/`.

## Citation

```bibtex
@inproceedings{zhou2026benchmarking,
  title={Benchmarking Adversarial Robustness of AI Text Detection on Chinese},
  author={Zhou, Zhenglin},
  booktitle={Proceedings of the ...},
  year={2026}
}
```
