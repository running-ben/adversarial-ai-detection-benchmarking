# Evaluation Report

## Attack Info
- **Type:** char
- **Level:** medium
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 514, AI: 486)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 82.50% |
| Precision (AI) | 0.7985 |
| Recall (AI) | 0.8560 |
| F1 (AI) | 0.8262 |
| AUC | 0.8852 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 71.20% |
| Precision (AI) | 0.9806 |
| Recall (AI) | 0.4156 |
| F1 (AI) | 0.5838 |
| AUC | 0.8436 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **51.44%** |
| Accuracy Drop | 11.30% |
| F1 Drop | 0.2424 |
| AUC Drop | 0.0416 |

## Threshold
0.9598
