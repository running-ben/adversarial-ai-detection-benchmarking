# Evaluation Report

## Attack Info
- **Type:** sentence
- **Level:** high
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 444, AI: 556)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 86.20% |
| Precision (AI) | 0.8856 |
| Recall (AI) | 0.8633 |
| F1 (AI) | 0.8743 |
| AUC | 0.9360 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 74.70% |
| Precision (AI) | 0.8976 |
| Recall (AI) | 0.6151 |
| F1 (AI) | 0.7300 |
| AUC | 0.8300 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **30.42%** |
| Accuracy Drop | 11.50% |
| F1 Drop | 0.1443 |
| AUC Drop | 0.1060 |

## Threshold
0.9598
