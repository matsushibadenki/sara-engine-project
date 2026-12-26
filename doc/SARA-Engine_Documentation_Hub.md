# SARA Engine Documentation Hub

This hub is the current entry point for the SARA Engine documents. It separates active operational documents, completed implementation history, future roadmap work, and archived research notes.

## Current Status

SARA Engine is a CPU-first, SNN-based research and runtime project. The active implementation follows these constraints:

- No runtime dependency on global gradient backpropagation; bounded backward information and hierarchical local credit are allowed.
- No dense-matrix-first design.
- No GPU requirement.
- Event-driven, sparse, biologically inspired mechanisms are preferred.
- Generated reports and temporary artifacts stay under managed paths: `workspace/`, `data/`, and `models/`.

The v1.1 release surface is completion-gated. The current gates validate Phase 3/4/5 completion, strict operational readiness, real-data external validity, sparse diffusion block readiness, ANN-efficiency roadmap evidence, and the research-product completion surface.

## Active Documents

- [Policy](policy.md): design and output-location rules that new implementation should follow.
- [Roadmap](ROADMAP.md): post-v1.1 development direction and next research/product phases.
- [Next-Level Roadmap](ROADMAP_NEXT_LEVEL.md): Phase 21-28 goals for structural cognition, continual horizons, multimodal world modeling, and verifiable agency.
- [Implemented Features](IMPLEMENTED_FEATURES.md): completed v1.1 feature inventory and gate status.
- [Architecture Review](ARCHITECTURE_REVIEW.md): design-health review, architecture spine, research adoption rules, and risk controls.
- [Release Checklist](RELEASE_CHECKLIST.md): commands and review steps for release, operational readiness, and v1.1 gates.
- [Release Notes](RELEASE_NOTES.md): current release-candidate summary.
- [Tools](TOOLS.md): active CLI, evaluation, release, and maintenance command map.
- [Training Manual](SARA-Engine_Training_Manual.md): data import, training, inference, memory inspection, and cleanup guide.
- [Competitive Analysis](COMPETITIVE_ANALYSIS.md): comparison against existing SNN libraries and remaining strategic gaps.
- [Storage Format Strategy](STORAGE_FORMAT_STRATEGY.md): long-term division between append-only records, canonical manifests, and compact runtime payloads.

## Research And Idea Archive

Exploratory papers, older tool lists, diagrams, and research notes live under [doc/idea](idea) or [doc/old](old). These files are useful as design input, but they are not the canonical implementation or release procedure.

Use the archive for:

- Research intake and future architecture ideas.
- Legacy tool descriptions that no longer match the active script surface.
- External papers, PDFs, diagrams, and notes that have not been promoted to active acceptance criteria.

## Implementation and current priority

| Area | Entry point | What it covers |
| --- | --- | --- |
| Runtime | [Python package](../src/sara_engine/) · [Rust extension](../src/sara_engine/lib.rs) | Sparse event processing, local learning, memory and inference |
| Research and evaluation | [Evaluation code](../src/sara_engine/evaluation/) · [Offline CLIs](TOOLS.md#independent-source-screening) · [Research roadmap](ROADMAP.md) | Independent-source qualification, frozen comparisons and saved evidence |
| Operations | [Autobot roadmap](../bot/ROADMAP.md) · [Publisher pilot](ROADMAP_NEXT_READINESS.md#live-pilot-acceptance-procedure) | Operator dashboards, publisher acceptance and operational checks |

🟠 [Next] Verify one independent delayed-outcome task. Start with the original-ID join for cutoff validity and first complete receipt. After qualification, compare local temporal memory with the matched event-driven scalar and the strong non-spiking controls. The physical energy protocol depends on the independent result, causal evidence and a resource question that could change the decision. See the [current priorities](ROADMAP.md#priorities), [resource decision](R2_MECHANISM_DECISION_GATE.md) and [release verification](RELEASE_CHECKLIST.md).

日本語　PythonとRustの実行系、独立課題・対照実験を扱う評価系、Autobotと配信者パイロットの運用系がある。研究では、締切時の有効性と初回完全受信を原記録IDで照合し、独立課題の成立を最優先する。物理エネルギーの計測は、独立課題での有用性と機構の因果的な寄与を確認し、計測結果が次の判断を変え得る場合に検討する。

简体中文　项目包含Python与Rust运行时、负责独立任务和对照实验的评估工具，以及Autobot和发布方试点等运维模块。研究优先通过原始记录ID关联截止时的有效性与首次完整接收，确认独立任务。独立任务的效用与机制的因果贡献得到验证，且测量可能改变后续决策时，再考虑测量实际能耗。

## Recommended Review Flow

1. Read [policy.md](policy.md) before implementation.
2. Check [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md) when deciding whether a new feature belongs in active implementation.
3. Check [IMPLEMENTED_FEATURES.md](IMPLEMENTED_FEATURES.md) before assuming a feature is missing.
4. Check [ROADMAP.md](ROADMAP.md) for the current post-v1.1 phase target.
5. Use [TOOLS.md](TOOLS.md) to find the correct command.
6. Run the relevant gate from [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).
7. Update [RELEASE_NOTES.md](RELEASE_NOTES.md) when behavior, release gates, or operational procedures change.
