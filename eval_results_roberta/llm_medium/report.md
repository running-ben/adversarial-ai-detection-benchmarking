# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** medium
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 500, AI: 500)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.10% |
| Precision (AI) | 0.9706 |
| Recall (AI) | 0.9920 |
| F1 (AI) | 0.9812 |
| AUC | 0.9988 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 50.20% |
| Precision (AI) | 1.0000 |
| Recall (AI) | 0.0040 |
| F1 (AI) | 0.0080 |
| AUC | 0.6390 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **99.60%** |
| Accuracy Drop | 47.90% |
| F1 Drop | 0.9732 |
| AUC Drop | 0.3598 |

## Threshold
0.5000
