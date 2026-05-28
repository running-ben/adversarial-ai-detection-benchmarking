# Evaluation Report

## Attack Info
- **Type:** word
- **Level:** high
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 501, AI: 499)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 81.80% |
| Precision (AI) | 0.7846 |
| Recall (AI) | 0.8758 |
| F1 (AI) | 0.8277 |
| AUC | 0.9073 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 76.90% |
| Precision (AI) | 0.8988 |
| Recall (AI) | 0.6052 |
| F1 (AI) | 0.7234 |
| AUC | 0.8575 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **33.18%** |
| Accuracy Drop | 4.90% |
| F1 Drop | 0.1043 |
| AUC Drop | 0.0498 |

## Threshold
0.9598
