# SARA Engine

**English** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engine logo">
</p>

SARA Engine studies how a system running on ordinary CPUs can learn from sparse events when feedback arrives later. The same current sensor state can have different future outcomes depending on what happened just before it. SARA gives researchers a way to test whether timing and local memory help distinguish those outcomes, and to compare them with models that process the same events without spikes.

SARA stands for **Spiking Architecture for Reasoning and Adaptation**. This research prototype uses sparse event processing, bounded local state, and local updates. Its runtime learning works without global gradient backpropagation or a GPU. The research tools record evaluation conditions and support deterministic replay.

## Project assessment

SARA is a reproducible CPU-first research platform for local learning with delayed feedback. The main open question is whether branch-local memory improves prediction on a fresh independent task where the same current state and context can lead to different outcomes.

- **Implementation.** In a bounded synthetic comparison, an independent implementation of the same equations matched 700 receipts and 6,291 actual local updates. SQLite commits the nine route updates together with receipt consumption, with duplicate delivery and restart recovery verified in isolation. Autobot's four screens recover when new metrics arrive after restart. The independent HTTPS publisher pilot is pending. [Comparison and replay](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) · [Durable processing](doc/SPARSE_ROUTE_DURABLE_COMMIT.md) · [Autobot](bot/ROADMAP.md) · [Pilot](doc/ROADMAP_NEXT_READINESS.md#independent-https-publisher-pilot)
- **Research evidence.** Adding temporal state raised synthetic accuracy from 70.8% to 90.0%. Adding a refractory mechanism kept it at 90.0%. On the independent HH103 household stream, the joint history readout reached 59.98% balanced accuracy and the current-state control reached 62.54%, with 56,028 changed writes per arm. Cardington met the day and arrival requirements but lacked enough opposing histories and outcomes at the same current state. Spike-specific prediction gains and physical energy savings remain unverified. [Synthetic ablation](doc/EVENT_UNIT_CAUSAL_ISOLATION.md#factorial-v2-result--2026-09-16) · [HH103 comparison](doc/R2_CASAS_180_DAY_COMPARISON.md) · [Cardington audit](doc/R2_CARDINGTON_SUPPORT_AUDIT.md)
- **Priority.** Qualify a fresh independent task first. Require original cutoff-time values and validity, first complete receipt, separate records of observation and transmission gaps, and adequate support in development. Then compare branch-local delayed credit against strong current-state, sufficient-history and event-driven scalar controls with matched actual updates and a sealed test split. Additional resource measurement is pending independent usefulness and causal evidence. [Roadmap](doc/ROADMAP.md) · [Research decision](doc/R2_MECHANISM_DECISION_GATE.md)

**Independent task progress.** We are screening public archives in parallel with the design of an independent ground deployment. NCAR Foothills has selectable UTC development files, with the deployed timestamp writer and original-ID receipt coverage still open. Goddard B33 remains on hold pending its deployed logger and first-receipt evidence. Lutjewad PAR009's current Cloudnet catalogue contains at most 76 fit dates, and the 4TU monthly route remains unverified. The next priority is the unrounded UTC observations and original receipt evidence for DWD Wittenberg's Thies LPM. The field design uses a source-local cutoff check, an independent receiver ledger and separate test custody. Qualification still requires 180 valid fit days, 70,212 development arrivals, both outcome classes and contrasting histories at the same current state and context. Independent usefulness and causal evidence come before full-path speed or energy measurement. [Selection criteria](doc/ROADMAP.md#independent-task-selection) · [Field design](doc/R2_INDEPENDENT_FIELD_COLLECTION_DESIGN.md) · [Latest public archive audit](doc/ROADMAP_NEXT_READINESS.md#lutjewad-par009-deployed-timing-and-current-archive-follow-up)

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
