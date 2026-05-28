# Evaluation Report

## Attack Info
- **Type:** sentence
- **Level:** high
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 444, AI: 556)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 99.80% |
| Precision (AI) | 0.9982 |
| Recall (AI) | 0.9982 |
| F1 (AI) | 0.9982 |
| AUC | 1.0000 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.70% |
| Precision (AI) | 0.9963 |
| Recall (AI) | 0.9802 |
| F1 (AI) | 0.9882 |
| AUC | 0.9995 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **1.80%** |
| Accuracy Drop | 1.10% |
| F1 Drop | 0.0100 |
| AUC Drop | 0.0005 |

## Threshold
0.5000
