# SARA Engine

[English](README.md) · [日本語](README.ja.md) · **简体中文**

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engine 标志">
</p>

SARA Engine 是一个在 CPU 上从稀疏事件和延迟反馈中学习的研究引擎。它用于检验在传感器当前状态与上下文相同时，局部记忆能否区分不同的未来结果。

SARA 是 **Spiking Architecture for Reasoning and Adaptation** 的缩写。运行时学习采用局部更新，无需 GPU 或全局梯度反向传播。

- **已验证。** 支持有界局部更新、固定样例的确定性重放，以及九条路径原子更新后的中断恢复。在合成对比中，独立标量实现与 SARA 的700条接收记录和6,291次实际更新完全一致。 [重放证据](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) · [持久化处理](doc/SPARSE_ROUTE_DURABLE_COMMIT.md)
- **待验证。** 脉冲机制特有的预测收益和实际节能效果仍待验证。在HH103上，各组实际写入次数相同，历史模型的平衡准确率为59.98%，当前状态对照为62.54%。 [HH103对比](doc/R2_CASAS_180_DAY_COMPARISON.md) · [研究结果与局限](doc/README_RESEARCH_HISTORY.md)
- **下一项研究。** 优先确认独立数据源满足条件，再将分支局部延迟信用分配与强当前状态对照、充分历史标量对照和资格迹消融进行比较，并匹配实际更新次数。 [路线图](doc/ROADMAP.md#priorities)

## 核对已保存的结果

克隆仓库后，在根目录执行以下只读命令。命令只依赖 Python 标准库。

```sh
PYTHONPATH=src:. python3 -B -m scripts.eval.check_roadmap_gates
```

此命令核对四项已保存的判定。离线兼容性检查可使用 Python 3.12 或 3.14。复现已保存检查点的预测仍使用登记的 Python 3.10 环境。 [验证范围与Python版本](doc/TOOLS.md#verify-the-saved-research-gates)

## 快速开始

集成构建还需要 Rust 工具链。创建虚拟环境并安装引擎后，即可查看聊天命令行工具的用法。

```sh
git clone https://github.com/matsushibadenki/sara-engine-project.git
cd sara-engine-project
python3 -m venv workspace/.venv
. workspace/.venv/bin/activate
python -m pip install -e .
sara-chat --help
```

如需在本地对话，可通过 `sara-chat --model models/my-dialogue.msgpack` 指定已保存的 SARA 记忆模型。使用自己的数据创建模型请参阅[训练手册](doc/SARA-Engine_Training_Manual.md)。

## 文档

- [文档中心](doc/SARA-Engine_Documentation_Hub.md)汇集架构、研究和开发指南。
- [工具与评估命令](doc/TOOLS.md)说明如何运行和复现实验。
- [Autobot 运维路线图](bot/ROADMAP.md)记录仪表板验证和试点进展。
- [Engramer 对比](doc/ENGRAMER_COMPARISON.md#简体中文)记录了英日双语检索结果，以及防止记忆误用的后续研究。
- [路线图历史](doc/ROADMAP_HISTORY.md)和[研究概述归档](doc/README_RESEARCH_HISTORY.md)保留以往实验和设计决策。

数据、工作文件和模型的存放位置见[仓库工作规则](AGENTS.md)。

## MIT 许可证

SARA Engine 按照 [MIT 许可证](LICENSE)发布。第三方数据集和资料遵循各自的使用条款。

如果你基于 SARA Engine 创建分支开展研究，请努力让成果对人类和人工智能系统有所帮助。欢迎分享可供他人验证和借鉴的发现，包括负面结果。
