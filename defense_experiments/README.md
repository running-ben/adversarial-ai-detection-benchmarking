# 防御策略实验目录

论文 §6.5 — 简单防御策略的实验代码与结果。

## 脚本说明

| 脚本 | 防御策略 | 说明 |
|------|---------|------|
| `sanitize_verify.py` | 输入清洗（3维） | ZWC + 标点归一化 + 繁简统一；在真实 Binoculars 上验证 |
| `sanitize_complete.py` | 输入清洗（9维） | 新增 spaces/stutter/dashes/invisible/combining；100条样本验证 |
| `sdp_detect.py` | SDP 语义自一致性 | bert-base-chinese 编码句子，计算 avg_sim/adj_sim 等特征 |
| `sdp_calibrate.py` | SDP 阈值校准 | 在 100 条 HC3-Chinese 上搜索最佳阈值（0.82） |
| `conf_alert.py` | 置信度跳变监控 | 模拟置信度分布坍塌检测（gap 翻负触发 H/IGH） |

## 数据路径

- 攻击数据：`D:\zzl\AIdetect project\chinese\attacks\output\`
- HC3 原始数据：`D:\zzl\AIdetect project\chinese\attacks\datasets\HC3-Chinese\`
- 评估结果：`C:\Users\44758\.qclaw\workspace\eval_results\`

## 结果摘要

| 防御策略 | 效果 | 状态 |
|---------|------|------|
| 输入清洗（ZWC+punct+trad） | Binoculars ASR 40.7%→37.0%（−3.7%） | ✅ 已验证 |
| 输入清洗（9维） | 总匹配率≈0%（typo 82% 不可清洗） | ✅ 已验证 |
| SDP 语义自一致性 | 79.9% 平衡准确率（阈值=0.82） | ✅ 已完成 |
| 置信度跳变 | 模拟通过；待真实 Binoculars 验证 | ⚠️ 部分完成 |

## 论文写作

- §6.5 防御策略章节：待撰写
- 图表：`paper_figures/` 中的 fig1~fig6（如有需要可补充防御策略示意图）
