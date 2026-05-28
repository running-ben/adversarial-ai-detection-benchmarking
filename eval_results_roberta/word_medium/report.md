# Evaluation Report

## Attack Info
- **Type:** word
- **Level:** medium
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 526, AI: 474)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 97.30% |
| Precision (AI) | 0.9533 |
| Recall (AI) | 0.9916 |
| F1 (AI) | 0.9721 |
| AUC | 0.9986 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.10% |
| Precision (AI) | 0.9830 |
| Recall (AI) | 0.9768 |
| F1 (AI) | 0.9799 |
| AUC | 0.9980 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **1.49%** |
| Accuracy Drop | -0.80% |
| F1 Drop | -0.0078 |
| AUC Drop | 0.0006 |

## Threshold
0.5000
