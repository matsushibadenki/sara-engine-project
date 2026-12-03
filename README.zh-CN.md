# SARA Engine

[English](README.md) · [日本語](README.ja.md) · **简体中文**

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engine 标志">
</p>

SARA Engine 研究运行在普通 CPU 上的系统，如何从稀疏到达的事件和延迟反馈中学习。即使传感器的当前状态相同，近期历史不同也可能导致不同的后续结果。研究人员可以借助 SARA 检验事件时间和局部记忆是否有助于区分这些结果，并与处理相同输入的非脉冲模型进行比较。

SARA 是 **Spiking Architecture for Reasoning and Adaptation** 的缩写。这个研究原型采用稀疏事件处理、有界局部状态与局部更新。运行时学习无需全局梯度反向传播或 GPU，评估条件可记录，实验可确定性重放。

## 研究现状

- 已实现局部更新、延迟结果和重放。在一项范围有限的合成对比中，使用相同标量方程的独立实现，在 700 条接收记录和 6,291 次局部更新上完全一致。 [对比结果与重放](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md)
- 在一个独立的家庭事件流上，使用历史信息的学习器在平衡准确率上低于只使用当前状态的对照。脉冲机制特有的预测收益及实际节能效果仍待验证。 [家庭数据对比](doc/R2_CASAS_180_DAY_COMPARISON.md) · [研究判定](doc/R2_MECHANISM_DECISION_GATE.md)
- 当前首要任务是验证一个新的独立任务，其中相同的当前状态会重复出现，并可比较不同历史与延迟结果。对比将使用接收相同事件的标量对照，匹配实际局部更新次数，并封存测试时段。 [当前路线图](doc/ROADMAP.md)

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
