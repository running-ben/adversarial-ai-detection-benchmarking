# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** low
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 502, AI: 498)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 97.80% |
| Precision (AI) | 0.9577 |
| Recall (AI) | 1.0000 |
| F1 (AI) | 0.9784 |
| AUC | 0.9997 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 69.00% |
| Precision (AI) | 0.8176 |
| Recall (AI) | 0.4859 |
| F1 (AI) | 0.6096 |
| AUC | 0.7904 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **51.41%** |
| Accuracy Drop | 28.80% |
| F1 Drop | 0.3688 |
| AUC Drop | 0.2093 |

## Threshold
0.5000
