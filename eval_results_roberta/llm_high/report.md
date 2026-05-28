# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** high
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 504, AI: 496)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.00% |
| Precision (AI) | 0.9704 |
| Recall (AI) | 0.9899 |
| F1 (AI) | 0.9800 |
| AUC | 0.9992 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 50.40% |
| Precision (AI) | 0.0000 |
| Recall (AI) | 0.0000 |
| F1 (AI) | 0.0000 |
| AUC | 0.6258 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **100.00%** |
| Accuracy Drop | 47.60% |
| F1 Drop | 0.9800 |
| AUC Drop | 0.3734 |

## Threshold
0.5000
