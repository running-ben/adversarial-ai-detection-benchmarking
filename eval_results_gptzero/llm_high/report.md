# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** high
- **Detector:** GPTZeroQwen
- **Samples:** 1000 (Human: 504, AI: 496)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 75.10% |
| Precision (AI) | 0.7140 |
| Recall (AI) | 0.8306 |
| F1 (AI) | 0.7679 |
| AUC | 0.8252 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 53.80% |
| Precision (AI) | 0.5440 |
| Recall (AI) | 0.4234 |
| F1 (AI) | 0.4762 |
| AUC | 0.5777 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **53.88%** |
| Accuracy Drop | 21.30% |
| F1 Drop | 0.2917 |
| AUC Drop | 0.2475 |

## Threshold
1.9000
