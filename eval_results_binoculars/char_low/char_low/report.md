# Evaluation Report

## Attack Info
- **Type:** char
- **Level:** low
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 500, AI: 500)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 80.40% |
| Precision (AI) | 0.7890 |
| Recall (AI) | 0.8300 |
| F1 (AI) | 0.8090 |
| AUC | 0.8863 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 70.40% |
| Precision (AI) | 0.9286 |
| Recall (AI) | 0.4420 |
| F1 (AI) | 0.5989 |
| AUC | 0.8077 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **46.75%** |
| Accuracy Drop | 10.00% |
| F1 Drop | 0.2101 |
| AUC Drop | 0.0786 |

## Threshold
0.9598
