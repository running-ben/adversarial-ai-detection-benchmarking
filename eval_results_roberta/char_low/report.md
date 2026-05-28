# Evaluation Report

## Attack Info
- **Type:** char
- **Level:** low
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 500, AI: 500)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 97.70% |
| Precision (AI) | 0.9578 |
| Recall (AI) | 0.9980 |
| F1 (AI) | 0.9775 |
| AUC | 0.9993 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.20% |
| Precision (AI) | 0.9707 |
| Recall (AI) | 0.9940 |
| F1 (AI) | 0.9822 |
| AUC | 0.9993 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **0.40%** |
| Accuracy Drop | -0.50% |
| F1 Drop | -0.0047 |
| AUC Drop | 0.0000 |

## Threshold
0.5000
