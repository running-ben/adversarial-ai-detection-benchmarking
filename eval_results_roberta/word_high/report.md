# Evaluation Report

## Attack Info
- **Type:** word
- **Level:** high
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 501, AI: 499)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.00% |
| Precision (AI) | 0.9650 |
| Recall (AI) | 0.9960 |
| F1 (AI) | 0.9803 |
| AUC | 0.9996 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.70% |
| Precision (AI) | 0.9980 |
| Recall (AI) | 0.9760 |
| F1 (AI) | 0.9868 |
| AUC | 0.9993 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **2.01%** |
| Accuracy Drop | -0.70% |
| F1 Drop | -0.0065 |
| AUC Drop | 0.0003 |

## Threshold
0.5000
