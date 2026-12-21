# SARA Engine

[English](README.md) · [日本語](README.ja.md) · **简体中文**

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engine 标志">
</p>

SARA Engine 研究运行在普通 CPU 上的系统，如何从稀疏到达的事件和延迟反馈中学习。即使传感器的当前状态相同，近期历史不同也可能导致不同的后续结果。研究人员可以借助 SARA 检验事件时间和局部记忆是否有助于区分这些结果，并与处理相同输入的非脉冲模型进行比较。

SARA 是 **Spiking Architecture for Reasoning and Adaptation** 的缩写。这个研究原型采用稀疏事件处理、有界局部状态与局部更新。运行时学习无需全局梯度反向传播或 GPU，评估条件可记录，实验可确定性重放。

## 项目总体评估

SARA 是一个以 CPU 为主、可复现的研究平台，用于检验延迟反馈下的局部学习。主要问题是，在当前状态和上下文相同、未来结果可能不同的新独立任务中，分支局部记忆能否提高预测表现。

- **实现进展。** 在范围有限的合成对比中，使用相同方程的独立实现与 SARA 的 700 条接收记录和 6,291 次实际局部更新完全一致。SQLite 将九条路径的状态更新与接收 ID 的消费一并提交，重复投递和重启恢复已在隔离环境中验证。Autobot 的四个页面可在重启后自动切换到新指标。与独立发布方的真实 HTTPS 试点仍待进行。 [对比与重放](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) · [持久化处理](doc/SPARSE_ROUTE_DURABLE_COMMIT.md) · [Autobot](bot/ROADMAP.md) · [试点](doc/ROADMAP_NEXT_READINESS.md#independent-https-publisher-pilot)
- **研究结果。** 在合成任务中，引入时间状态使准确率从 70.8% 提升到 90.0%，加入不应期后仍为 90.0%。在独立家庭 HH103 的事件流中，各组均执行 56,028 次实际状态写入，使用联合历史的读出平衡准确率为 59.98%，当前状态对照为 62.54%。Cardington 达到了天数和条数要求，但在相同当前状态下可比较不同历史和结果的样本不足。脉冲机制特有的预测收益和实际节能效果仍待验证。 [合成消融](doc/EVENT_UNIT_CAUSAL_ISOLATION.md#factorial-v2-result--2026-09-16) · [HH103 对比](doc/R2_CASAS_180_DAY_COMPARISON.md) · [Cardington 审计](doc/R2_CARDINGTON_SUPPORT_AUDIT.md)
- **研究优先级。** 首先确认新的独立任务满足条件。核实原截止时刻的值与有效性、首次完整接收、可区分观测缺测和传输中断的记录，以及开发期样本支持。随后在匹配实际更新次数、封存测试时段的条件下，将分支局部延迟信用分配与强当前状态对照、具备充分历史的对照和事件驱动标量对照进行比较。追加资源测量需等待独立任务上的有效性和因果证据。 [路线图](doc/ROADMAP.md) · [研究判定](doc/R2_MECHANISM_DECISION_GATE.md)

**独立任务进展。** 尼泊尔S8618的2021年研究确认了本地记录与中央SeedLink路径。实机UTC时钟、截止有效性及按原始ID关联首次完整接收的台账尚未证实。理想上限为243个拟合日及525,580条开发期记录，若仅从公开FDSN获取结果，上限为零。替代候选HEKY的理想上限为181个拟合日及525,580条，已测量的直连UDP路径仍需证实原截止时刻的记录关联。暂缓获取两者，优先验证180个有效日、70,212条记录、两类结果和对照历史的实际支持。 [S8618后续核查](doc/R2_NSSN_S8618_ORIGINAL_RECEIPT_SCREEN.md#s8618-deployed-clock-and-receipt-follow-up) · [HEKY核查](doc/R2_HEKY_ORIGINAL_RECEIPT_SCREEN.md) · [下一步决策](doc/ROADMAP.md#priorities) · [现场采集设计](doc/R2_INDEPENDENT_FIELD_COLLECTION_DESIGN.md) · [台账预检](doc/R2_PAIRED_LEDGER_PREFLIGHT.md#selecting-consecutive-originals-on-a-fixed-grid)

## 快速开始

集成构建需要 Python 3.10 或以上版本以及 Rust 工具链。以下命令可安装引擎并查看聊天命令行工具的用法。

```sh
git clone https://github.com/matsushibadenki/sara-engine-project.git
cd sara-engine-project
python3 -m pip install -e .
sara-chat --help
```

如需在本地对话，可通过 `sara-chat --model models/my-dialogue.msgpack` 指定已保存的 SARA 记忆模型。使用自己的数据创建模型请参阅[训练手册](doc/SARA-Engine_Training_Manual.md)。

## 文档

- [文档中心](doc/SARA-Engine_Documentation_Hub.md)汇集架构、研究和开发指南。
- [工具与评估命令](doc/TOOLS.md)说明如何运行和复现实验。
- [路线图历史](doc/ROADMAP_HISTORY.md)和[研究概述归档](doc/README_RESEARCH_HISTORY.md)保留以往实验和设计决策。

数据、工作文件和模型的存放位置见[仓库工作规则](AGENTS.md)。

## MIT 许可证

SARA Engine 按照 [MIT 许可证](LICENSE)发布。第三方数据集和资料遵循各自的使用条款。

如果你基于 SARA Engine 创建分支开展研究，请努力让成果对人类和人工智能系统有所帮助。欢迎分享可供他人验证和借鉴的发现，包括负面结果。
