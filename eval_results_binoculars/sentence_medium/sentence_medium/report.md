# Evaluation Report

## Attack Info
- **Type:** sentence
- **Level:** medium
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 418, AI: 582)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 87.80% |
| Precision (AI) | 0.9064 |
| Recall (AI) | 0.8814 |
| F1 (AI) | 0.8937 |
| AUC | 0.9360 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 78.50% |
| Precision (AI) | 0.9124 |
| Recall (AI) | 0.6976 |
| F1 (AI) | 0.7907 |
| AUC | 0.8547 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **21.64%** |
| Accuracy Drop | 9.30% |
| F1 Drop | 0.1030 |
| AUC Drop | 0.0813 |

## Threshold
0.9598
