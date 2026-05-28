# Evaluation Report

## Attack Info
- **Type:** char
- **Level:** high
- **Detector:** RoBERTa
- **Samples:** 1000 (Human: 476, AI: 524)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 98.10% |
| Precision (AI) | 0.9702 |
| Recall (AI) | 0.9943 |
| F1 (AI) | 0.9821 |
| AUC | 0.9995 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 99.10% |
| Precision (AI) | 0.9924 |
| Recall (AI) | 0.9905 |
| F1 (AI) | 0.9914 |
| AUC | 0.9995 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **0.38%** |
| Accuracy Drop | -1.00% |
| F1 Drop | -0.0093 |
| AUC Drop | 0.0000 |

## Threshold
0.5000
