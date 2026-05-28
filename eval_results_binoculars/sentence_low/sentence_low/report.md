# Evaluation Report

## Attack Info
- **Type:** sentence
- **Level:** low
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 410, AI: 590)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 86.40% |
| Precision (AI) | 0.8996 |
| Recall (AI) | 0.8661 |
| F1 (AI) | 0.8826 |
| AUC | 0.9352 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 77.00% |
| Precision (AI) | 0.9036 |
| Recall (AI) | 0.6831 |
| F1 (AI) | 0.7780 |
| AUC | 0.8522 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **21.92%** |
| Accuracy Drop | 9.40% |
| F1 Drop | 0.1046 |
| AUC Drop | 0.0830 |

## Threshold
0.9598
