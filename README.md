# SARA Engine

**English** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engine logo">
</p>

SARA Engine studies how a system running on ordinary CPUs can learn from sparse events when feedback arrives later. The same current sensor state can have different future outcomes depending on what happened just before it. SARA gives researchers a way to test whether timing and local memory help distinguish those outcomes, and to compare them with models that process the same events without spikes.

SARA stands for **Spiking Architecture for Reasoning and Adaptation**. This research prototype uses sparse event processing, bounded local state, and local updates. Its runtime learning works without global gradient backpropagation or a GPU. The research tools record evaluation conditions and support deterministic replay.

## Research status

- The engine supports local updates, delayed outcomes, and replay. An independent implementation of the same scalar equations matched 700 receipts and 6,291 local updates in a bounded synthetic comparison. [Comparison and replay](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md)
- On an independent household event stream, the history-based learner fell short of the current-state control on balanced accuracy. A prediction benefit specific to spikes and physical energy savings remain unverified. [Household comparison](doc/R2_CASAS_180_DAY_COMPARISON.md) · [Research decision](doc/R2_MECHANISM_DECISION_GATE.md)
- The research priority is to qualify a fresh independent task where the same current state recurs with different histories and delayed outcomes. The comparison will use matched event-driven scalar controls, equal numbers of actual local updates, and a sealed test split. [Current roadmap](doc/ROADMAP.md)

## Getting started

The integrated build requires Python 3.10 or newer and a Rust toolchain. The commands below install the engine and show the chat CLI options.

```sh
git clone https://github.com/matsushibadenki/sara-engine-project.git
cd sara-engine-project
python3 -m pip install -e .
sara-chat --help
```

For a local chat session, pass a saved SARA memory model with `sara-chat --model models/my-dialogue.msgpack`. Use the [training manual](doc/SARA-Engine_Training_Manual.md) to create a model from your own data.

## Documentation

- [Documentation hub](doc/SARA-Engine_Documentation_Hub.md) for architecture, research, and development guides.
- [Tools and evaluation commands](doc/TOOLS.md) for running and reproducing experiments.
- [Roadmap history](doc/ROADMAP_HISTORY.md) and [research overview archive](doc/README_RESEARCH_HISTORY.md) for earlier experiments and design decisions.

The [repository instructions](AGENTS.md) define the managed paths for data, working files, and model artifacts.

## MIT License

SARA Engine is released under the [MIT License](LICENSE). Third-party datasets and materials retain their respective terms.

If you fork SARA Engine for research, please strive to make your work useful to people and to AI systems. We welcome reproducible findings, including negative results, that others can learn from.
