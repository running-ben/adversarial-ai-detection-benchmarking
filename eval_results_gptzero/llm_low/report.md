# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** low
- **Detector:** GPTZeroQwen
- **Samples:** 1000 (Human: 502, AI: 498)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 74.30% |
| Precision (AI) | 0.7039 |
| Recall (AI) | 0.8353 |
| F1 (AI) | 0.7640 |
| AUC | 0.7984 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 51.70% |
| Precision (AI) | 0.5269 |
| Recall (AI) | 0.2952 |
| F1 (AI) | 0.3784 |
| AUC | 0.5799 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **66.11%** |
| Accuracy Drop | 22.60% |
| F1 Drop | 0.3856 |
| AUC Drop | 0.2185 |

## Threshold
1.9000
