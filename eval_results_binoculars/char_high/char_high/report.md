# Evaluation Report

## Attack Info
- **Type:** char
- **Level:** high
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 476, AI: 524)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 81.20% |
| Precision (AI) | 0.8000 |
| Recall (AI) | 0.8550 |
| F1 (AI) | 0.8266 |
| AUC | 0.8811 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 64.00% |
| Precision (AI) | 0.9713 |
| Recall (AI) | 0.3225 |
| F1 (AI) | 0.4842 |
| AUC | 0.8395 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **62.72%** |
| Accuracy Drop | 17.20% |
| F1 Drop | 0.3424 |
| AUC Drop | 0.0416 |

## Threshold
0.9598
