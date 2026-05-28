# Evaluation Report

## Attack Info
- **Type:** char
- **Level:** medium
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 514, AI: 486)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.00% |
| Precision (AI) | 0.9623 |
| Recall (AI) | 0.9979 |
| F1 (AI) | 0.9798 |
| AUC | 0.9996 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.70% |
| Precision (AI) | 0.9759 |
| Recall (AI) | 0.9979 |
| F1 (AI) | 0.9868 |
| AUC | 0.9997 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **0.00%** |
| Accuracy Drop | -0.70% |
| F1 Drop | -0.0070 |
| AUC Drop | -0.0001 |

## Threshold
0.5000
