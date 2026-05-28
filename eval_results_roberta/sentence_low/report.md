# Evaluation Report

## Attack Info
- **Type:** sentence
- **Level:** low
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 410, AI: 590)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 99.70% |
| Precision (AI) | 0.9966 |
| Recall (AI) | 0.9983 |
| F1 (AI) | 0.9975 |
| AUC | 1.0000 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.90% |
| Precision (AI) | 0.9949 |
| Recall (AI) | 0.9864 |
| F1 (AI) | 0.9906 |
| AUC | 0.9998 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **1.19%** |
| Accuracy Drop | 0.80% |
| F1 Drop | 0.0069 |
| AUC Drop | 0.0002 |

## Threshold
0.5000
