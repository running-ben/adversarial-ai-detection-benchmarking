# Evaluation Report

## Attack Info
- **Type:** llm
- **Level:** low
- **Detector:** BinocularsQwen
- **Samples:** 1000 (Human: 502, AI: 498)

## Original Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 79.30% |
| Precision (AI) | 0.7730 |
| Recall (AI) | 0.8273 |
| F1 (AI) | 0.7992 |
| AUC | 0.8744 |

## Adversarial Text Performance
| Metric | Value |
|--------|-------|
| Accuracy | 59.50% |
| Precision (AI) | 0.5787 |
| Recall (AI) | 0.6867 |
| F1 (AI) | 0.6281 |
| AUC | 0.6430 |

## Attack Effectiveness
| Metric | Value |
|--------|-------|
| **Escape Rate** | **25.97%** |
| Accuracy Drop | 19.80% |
| F1 Drop | 0.1711 |
| AUC Drop | 0.2314 |

## Threshold
0.9598
