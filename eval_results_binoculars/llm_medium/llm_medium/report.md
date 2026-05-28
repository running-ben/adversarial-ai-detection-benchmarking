# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** medium
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 500, AI: 500)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 82.40% |
| Precision (AI) | 0.7989 |
| Recall (AI) | 0.8660 |
| F1 (AI) | 0.8311 |
| AUC | 0.8956 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 65.40% |
| Precision (AI) | 0.6146 |
| Recall (AI) | 0.8260 |
| F1 (AI) | 0.7048 |
| AUC | 0.7266 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **15.70%** |
| Accuracy Drop | 17.00% |
| F1 Drop | 0.1263 |
| AUC Drop | 0.1690 |

## Threshold
0.9598
