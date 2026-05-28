# Evaluation Report

## Attack Info
- **Type:** word
- **Level:** low
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 520, AI: 480)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 97.80% |
| Precision (AI) | 0.9617 |
| Recall (AI) | 0.9938 |
| F1 (AI) | 0.9775 |
| AUC | 0.9984 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.30% |
| Precision (AI) | 0.9754 |
| Recall (AI) | 0.9896 |
| F1 (AI) | 0.9824 |
| AUC | 0.9981 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **0.42%** |
| Accuracy Drop | -0.50% |
| F1 Drop | -0.0049 |
| AUC Drop | 0.0003 |

## Threshold
0.5000
