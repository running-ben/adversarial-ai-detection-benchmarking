# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** medium
- **Detector:** GPTZeroQwen
- **Samples:** 1000 (Human: 500, AI: 500)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 76.70% |
| Precision (AI) | 0.7236 |
| Recall (AI) | 0.8640 |
| F1 (AI) | 0.7876 |
| AUC | 0.8240 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 55.80% |
| Precision (AI) | 0.5747 |
| Recall (AI) | 0.4460 |
| F1 (AI) | 0.5023 |
| AUC | 0.5894 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **52.55%** |
| Accuracy Drop | 20.90% |
| F1 Drop | 0.2853 |
| AUC Drop | 0.2346 |

## Threshold
1.9000
