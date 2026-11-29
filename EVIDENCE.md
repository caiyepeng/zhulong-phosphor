# 证据与哈希清单

本文件记录公开仓库中关键制品的来源与核验状态。历史记录、本次复现结果和未测试项目分开标注。

## 本次实际核验

| 项目 | 结果 | 证据 |
|---|---|---|
| 附件 SHA-256 | `3c5a53f7d890231c44296406fd6331199fa62270d2148d37638886c27be0296b` | 用户提供的复核修复 ZIP |
| 系统自检 | 22/22 通过 | `test_system.py` |
| 精确参数量 | 29,413,450 | `Zhulong.count_parameters()` |
| 状态格形状 | `16 × 4 × 8 × 64` | 源码与交接文档一致 |
| 在线外部调用 | 0 | `Controller.oracle_calls` 与系统自检 |
| 完整 Demo 训练 | NOT TESTED（本次未重跑） | 原始日志保留在 `runs/logs/` |

## 关键文件

| 文件 | SHA-256 | 说明 |
|---|---|---|
| `runs/report/metrics.json` | `196b358fea9239c9b4411c059659f1a3c368acee3b590802df661decab467325` | 复核修复后的原始指标 |
| `runs/report/acceptance_report.md` | `8c4d1cabd3e32754218e6c2b994bc68dcbcbfeaac8116608781e7cb6521f72b7` | 验收结论与负结果 |
| `runs/thresholds.json` | 见 `MANIFEST.sha256` | 冻结阈值 |
| `data/manifest.json` | 见 `MANIFEST.sha256` | 数据清单 |
| `data/charset.json` | 见 `MANIFEST.sha256` | 字符表 |
| `paper/Zhulong_Phosphor_1.0.2.md` | 见 `MANIFEST.sha256` | 仅使用交接文档公式的论文 |

## 1.0 复核修复结果

| 门槛 | 结果 |
|---|---|
| P0-1 尺子公平 | 通过 |
| P0-2 收敛收缩 | 未通过 |
| P0-3 评测一致 | 通过 |
| P1-1 记忆生效 | 通过 |
| 正式通关章 | 未授予 |

## 1.0.2 历史记录

以下项目来自研发交接文档，本次未收到对应补丁包，未复现：

- 训练/验证/校准/冻结测试隔离。
- ZhulongBench-OOD-Template-v0 评测。
- Platt 校准的 Brier 与 ECE 历史记录。
- 单样本动力学诊断。
- 教师数据来源审计。
- 历史 42/42 测试与 81/81 构建清单匹配。

## 未证明性质

- 状态更新等价于能量梯度下降。
- 能量单调下降与可靠收敛。
- 收缩映射、不动点存在唯一性。
- 迭代次数或低能量可作为正确概率。
- 开放域能力、移动端常驻和生产可用性。
