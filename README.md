# SARA Engine

**English** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engine logo">
</p>

SARA Engine is a CPU-first research engine for learning from sparse events and delayed feedback. It tests whether local memory can distinguish different futures when the current sensor state and context are identical.

SARA stands for **Spiking Architecture for Reasoning and Adaptation**. Runtime learning uses local updates and requires neither a GPU nor global gradient backpropagation.

- **Available today.** Bounded local updates, deterministic fixture replay and crash recovery for atomic nine-route updates. An independent scalar implementation matched 700 receipts and 6,291 changed writes on a synthetic comparison. [Replay evidence](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) · [Durability](doc/SPARSE_ROUTE_DURABLE_COMMIT.md)
- **Open claims.** Spike-specific prediction gains and physical energy savings remain unverified. On HH103, the history model achieved 59.98% balanced accuracy and the current-state control achieved 62.54% at equal changed-write counts. [HH103 comparison](doc/R2_CASAS_180_DAY_COMPARISON.md) · [Research evidence and limitations](doc/README_RESEARCH_HISTORY.md)
- **Next research step.** Qualify an independent source first, then test branch-local delayed credit against strong current-state and sufficient-history scalar controls, with eligibility ablations and matched actual writes. [Roadmap](doc/ROADMAP.md#priorities)

## Verify a saved result

After cloning, run this read-only check from the repository root. It requires Python's standard library.

```sh
PYTHONPATH=src:. python3 -B -m scripts.eval.check_roadmap_gates
```

The check verifies four saved gate decisions. Use Python 3.12 or 3.14 for the offline compatibility checks. Checkpoint prediction replay uses its registered Python 3.10 environment. [Replay scope and Python versions](doc/TOOLS.md#verify-the-saved-research-gates)

## Getting started

The integrated build also needs a Rust toolchain. Create a virtual environment to install the engine and view the chat CLI options.

```sh
git clone https://github.com/matsushibadenki/sara-engine-project.git
cd sara-engine-project
python3 -m venv workspace/.venv
. workspace/.venv/bin/activate
python -m pip install -e .
sara-chat --help
```

For a local chat session, pass a saved SARA memory model with `sara-chat --model models/my-dialogue.msgpack`. Use the [training manual](doc/SARA-Engine_Training_Manual.md) to create a model from your own data.

## Documentation

- [Documentation hub](doc/SARA-Engine_Documentation_Hub.md) for architecture, research, and development guides.
- [Tools and evaluation commands](doc/TOOLS.md) for running and reproducing experiments.
- [Autobot operations roadmap](bot/ROADMAP.md) for dashboard verification and pilot status.
- [Engramer comparison](doc/ENGRAMER_COMPARISON.md) for bilingual retrieval results and future research on guarded recall.
- [Roadmap history](doc/ROADMAP_HISTORY.md) and [research overview archive](doc/README_RESEARCH_HISTORY.md) for earlier experiments and design decisions.

The [repository instructions](AGENTS.md) define the managed paths for data, working files, and model artifacts.

## MIT License

SARA Engine is released under the [MIT License](LICENSE). Third-party datasets and materials retain their respective terms.

If you fork SARA Engine for research, please strive to make your work useful to people and to AI systems. We welcome reproducible findings, including negative results, that others can learn from.
