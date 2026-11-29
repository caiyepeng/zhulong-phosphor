# 烛龙 Zhulong (Phosphor)

Zhulong 是一个以四维状态格、多轮状态传播和迭代更新为核心的对话控制研究项目。项目不把对话控制实现为逐 token 自回归生成，而是将当前输入与历史工作状态写入固定形状的状态张量，通过迭代更新形成内部表示，再以并行方式产出结构化行动。

> **当前状态：研究原型，不是生产可用模型。** 1.0 原型已通过 22/22 项系统自检，但在项目内部冻结基准上仅 1/6 项核心对比优于公平 R0 基线，收敛收缩门槛未通过，正式通关章未授予。

## 论文与继续训练

- [Zhulong 1.0/1.0.2：四维状态格对话控制架构与证据边界](paper/Zhulong_Phosphor_1.0.2.md)
- [AI 继续训练计划书](TRAINING_PLAN.md)
- [GitHub 开源仓库](https://github.com/caiyepeng/zhulong-phosphor)
- [ModelScope 模型仓库](https://www.modelscope.cn/models/caiyepeng/zhulong-phosphor)

论文只使用《烛龙 Zhulong 1.0.2 研发总行动指南与 AI 交接手册》中实际出现的公式，并明确区分本次复现结果与 1.0.2 历史记录。

## 已实现内容

- 字符级输入与约 8000 字字符表，不使用子词分词器。
- 四维状态格，形状为 `16 × 4 × 8 × 64`。
- 多轮时间右移、局部三维传播、轴上下文调制和迭代状态更新。
- 一次并行读出意图、动作、工具、槽位指针、停止和审核信号。
- L2 情景日志追加写、L3 语义卡片失效不删除、混合检索与记忆整理。
- 在线控制器保持 0 次外部大模型调用。
- 7 工具模拟环境、程序化数据生成、自动判分、R0 内部基线和验收报告。

## 尚未证明的内容

- 当前状态更新等价于能量梯度下降。
- 能量单调下降、可靠收敛、收缩映射或不动点存在唯一性。
- 迭代次数、低能量或状态稳定可以直接作为正确概率。
- 项目内部基准成绩可以外推为开放域能力。
- 29.41M 参数量本身可以证明移动端常驻、低功耗或生产可用。
- 1.0.2 历史 OOD、校准和 42/42 测试记录已由本仓库复现。

## 快速开始

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt

# 形状、接口与工程红线自检
python test_system.py

# 随机权重前向形状自检
python -m zhulong.cli forward --scale demo

# 本机 demo 端到端运行（缩减步数，不是满血训练）
python -m zhulong.cli all --scale demo
```

Demo 端到端训练在原始复核环境中耗时约 9518.1 秒。本次开源整理只复跑了 `test_system.py`，没有重新执行完整训练。

## 权重与制品

GitHub 仓库不包含超过 100 MB 的模型检查点。原始 Demo 权重由 ModelScope 仓库提供：

- `zhulong_1.0.pt`
- `zhulong_after_B.pt`
- `r0_ruler.pt`

本仓库保留字符表、数据清单、训练日志、冻结阈值、验收报告和原始指标。复核修复附件 SHA-256：

```text
3c5a53f7d890231c44296406fd6331199fa62270d2148d37638886c27be0296b
```

## 1.0 Demo 结果

| 指标 | Zhulong 1.0 | R0 内部基线 |
|---|---:|---:|
| 意图准确率 | 64.33% | 100.00% |
| 槽位 F1 | 27.60% | 97.67% |
| 任务成功率 | 47.67% | 99.50% |
| 澄清召回率 | 46.00% | 100.00% |
| 澄清误报率 | 2.00% | 0.00% |
| 500 轮记忆保持 | 100.00% | 0.00% |
| 多轮状态跟踪成功率 | 0.00% | 31.33% |
| 跨会话记忆检索召回 | 100.00% | 0.00% |
| 端到端延迟 | 20.49 ms | 3155.41 ms |
| 在线外部模型调用 | 0 | 0 |

六项核心对比仅 1 项达标。完整结果见 `runs/report/metrics.json` 和 `runs/report/acceptance_report.md`。

## 1.0.2 历史记录

研发交接文档记录了训练/验证/校准/冻结测试隔离、OOD 评测、Platt 校准、动力学诊断和教师数据审计等历史进展。本次未收到 1.0.2.2 补丁包、1.0.1 补丁和对应构建清单，因此这些数字仅作为历史记录保留，不视为本仓库复现结果。

历史 RL 暂定门槛为任务成功率不低于 0.80、澄清召回率不低于 0.80、ECE 不高于 0.10、Brier 不高于 0.20；门槛尚未正式冻结。

## 原创边界与风险

交接文档指出，历史审查发现 `zhulong/model/perceiver.py` 中仍包含两层小规模 Q/K/V softmax 交叉注意力，可能与项目对现成 Attention 的限制存在冲突。本仓库保留现有实现，不擅自删除；后续应形成原创性审计、替代方案和消融对照。

## 证据索引

- [模型卡](MODEL_CARD.md)
- [证据与哈希清单](EVIDENCE.md)
- [验收报告](runs/report/acceptance_report.md)
- [原始指标](runs/report/metrics.json)
- [冻结阈值](runs/thresholds.json)
- [数据清单](data/manifest.json)

## 许可证

代码以 MIT 许可证发布。模型、数据、日志和第三方依赖分别遵循其原有许可与使用条件。
