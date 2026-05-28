# Evaluation Report

## Attack Info
- **Type:** sentence
- **Level:** medium
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 418, AI: 582)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 99.90% |
| Precision (AI) | 1.0000 |
| Recall (AI) | 0.9983 |
| F1 (AI) | 0.9991 |
| AUC | 1.0000 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 99.50% |
| Precision (AI) | 0.9983 |
| Recall (AI) | 0.9931 |
| F1 (AI) | 0.9957 |
| AUC | 0.9999 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **0.52%** |
| Accuracy Drop | 0.40% |
| F1 Drop | 0.0034 |
| AUC Drop | 0.0001 |

## Threshold
0.5000
