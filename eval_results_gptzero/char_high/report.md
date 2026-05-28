# Evaluation Report

## Attack Info
- **Type:** char
- **Level:** high
- **Detector:** GPTZeroQwen
- **Samples:** 1000 (Human: 476, AI: 524)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 77.60% |
| Precision (AI) | 0.7577 |
| Recall (AI) | 0.8416 |
| F1 (AI) | 0.7975 |
| AUC | 0.8286 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 67.00% |
| Precision (AI) | 0.7803 |
| Recall (AI) | 0.5153 |
| F1 (AI) | 0.6207 |
| AUC | 0.7971 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **41.04%** |
| Accuracy Drop | 10.60% |
| F1 Drop | 0.1768 |
| AUC Drop | 0.0315 |

## Threshold
1.9000
