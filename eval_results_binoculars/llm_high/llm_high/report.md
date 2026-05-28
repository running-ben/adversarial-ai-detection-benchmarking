# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** high
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 504, AI: 496)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 81.30% |
| Precision (AI) | 0.7856 |
| Recall (AI) | 0.8569 |
| F1 (AI) | 0.8197 |
| AUC | 0.8883 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 62.00% |
| Precision (AI) | 0.5903 |
| Recall (AI) | 0.7641 |
| F1 (AI) | 0.6661 |
| AUC | 0.6886 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **20.24%** |
| Accuracy Drop | 19.30% |
| F1 Drop | 0.1536 |
| AUC Drop | 0.1997 |

## Threshold
0.9598
