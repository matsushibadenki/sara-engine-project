# SARA Engine Tools

This document lists the active command surface. Older broad tool descriptions have been moved to `doc/idea/old/legacy_bout-Tools-*.md` as reference material.

Run commands from the repository root unless a script says otherwise.

## Verify the saved research gates

Check the documented gate states against four retained evidence records from a fresh checkout. The command uses Python's standard library and reads only the bounded gate manifest, its evidence and the linked roadmap files. It can run before building the Rust extension or installing the package.

```sh
PYTHONPATH=src:. python3 -B -m scripts.eval.check_roadmap_gates
```

Expected output is `Four selected roadmap gates consistent; runtime authorization remains false`. The [offline research CI](../.github/workflows/research-checks.yml) runs source, arithmetic and decision fixtures on a Python 3.10.22 baseline and on maintained Python 3.12 and 3.14. For v1 checkpoint prediction reproduction, use the checkpoint's registered Python 3.10 boundary and the original version pins where specified. Earlier testing with Python 3.14.7 changed both prediction digests. [Pinned environment history](README_RESEARCH_HISTORY.md#installation) · [Checkpoint evidence](EVENT_STREAM_ENGINE.md) · [CPython support status](https://devguide.python.org/versions/)

During matrix verification, all 997 offline tests and the gate check passed locally on Python 3.10.22, 3.12.16 and 3.14.10.

日本語　上のコマンドは保存済みの判定を読み取り専用で照合する。CIではPython 3.10.22・3.12・3.14で同じ既存フィクスチャを検査する。保存済みv1の予測再現には登録済みの3.10環境を使う。

简体中文　上述命令以只读方式核对已保存的判定。CI在Python 3.10.22、3.12和3.14上运行同一批现有测试样例。复现已保存的v1预测仍使用已登记的3.10环境。

## Independent source screening

Use the offline manifest CLI to test the calendar capacity of a single series. This synthetic example grants 180 fit days, 90 confirmation days and immediate receipt on an exact five-minute grid. Times are integer UTC seconds in half-open ranges. The sealed interval starts exactly at the end of confirmation.

```sh
PYTHONPATH=src python3.10 -B -m scripts.eval.manifest_capacity_screen <<'JSON'
{
  "development": [{"entry_id":"example","deployment_id":"A","channel_id":"x","utc_span":[0,23328000]}],
  "sealed": [{"entry_id":"test","deployment_id":"A","channel_id":null,"utc_span":[23328000,23414400]}],
  "historical": [],
  "fit_span": [0,15552000],
  "confirmation_span": [15552000,23328000],
  "catalogue_scope": [[0,23328000]],
  "cutoff_grid": [0,300]
}
JSON
```

The expected ceiling is 77,756 cutoffs. `not_ruled_out` leaves observed support and timely delivery open. `excluded` identifies an impossible numeric requirement. A null capacity means the supplied lineage needs review. Process exit 0 means the CLI produced a report. Consult the [selection procedure](ROADMAP.md#independent-task-selection) before further work.

Add `--history-credit-timing` before the input redirection to report each distinct native period under the assumption of uninterrupted fresh observations. The example above spans 2,100 seconds, has an exact +300 s outcome and returns `credit_positions` of `[6, 7]` (oldest is 0) with `direct_all_eight` false. The capacity fields stay unchanged. Missing grid evidence yields `unknown` and unresolved lineage yields `lineage_hold`. Use the [explicit window check](R2_HISTORY_CREDIT_TIMING.md) for irregular observations, transitions between periods, receipts and split boundaries.

Add `--require-full-history` to count cutoffs for direct credit to all eight observations on one fixed native grid. Supply `cutoff_grid` or dated `observation_grids` that cover both development splits. Adjacent spans with the same period and phase share one epoch. A window must have all eight consecutive tags and its exact +300 s outcome within the same epoch and split. Catalogue gaps remove windows only when they rule out a required tag. The report adds the `full_history_` prefix to the capacity key. The five-minute example yields zero in this mode.

Add `history_receipt_bounds` only in this mode. Use the same half-open observation spans and `available_not_before` and `minimum_delay` fields as the current and outcome bounds. A bound must cover every eligible complete copy for history access. The seven earlier observations each have until the current cutoff to become available. For example, with a 30-second grid, `{"utc_span":[180,181],"minimum_delay":31}` blocks cutoff 210 because its history includes tag 180. A delay of 30 allows equality. Tags outside covered spans keep optimistic availability. The current observation uses its own deadline and the exact +300 s outcome keeps the +600 s expiry. This input gives `full_history_receipt_bounded_capacity` for an ordinary manifest. Use the paired-ledger CLI to verify receipt and validity of individual originals.

日本語　`--require-full-history` は同一の固定格子で連続8件と正確に5分後の観測が揃い、全8件を直接更新できる窓の上限を返す。`history_receipt_bounds` を指定すると、過去7件それぞれの完全受信が予測締切に間に合い得るか判定する。根拠のない区間は即時受信を仮定し、実際の受信・有効性は個別の台帳で確認する。

简体中文　`--require-full-history` 给出同一固定网格内满足八条连续观测、恰好五分钟后的观测及八条直接更新条件的窗口上限。提供 `history_receipt_bounds` 后，逐条判断前七次观测能否在预测截止前完整接收。未覆盖的区间沿用即时接收假设，实际接收和有效性仍需用台账核实。

For a selected window with separate metadata ledgers, call `screen_paired_ledgers` from `sara_engine.evaluation.paired_ledger_preflight`. Pass the eight ordered history IDs, outcome ID, source rows and scoped receiver ledgers. Use the same tick unit throughout. Inspect `missing_source_ids`, `receipt_only_ids`, `unresolved_utc_ids`, `invalid_source_ids` and the timing and first-copy results in `window`. The caller supplies the evidenced scope and original-ID mapping. [Paired ledger contract and example](R2_PAIRED_LEDGER_PREFLIGHT.md)

For a documented native grid with one original per tag, use `screen_regular_ledger_window` to derive the nine required tags from the cutoff before joining the ledgers. An absent tag is reported as missing only within an independently verified source journal coverage span. See the example for a missing history epoch and its coverage boundary. [Fixed-grid window example](R2_PAIRED_LEDGER_PREFLIGHT.md#selecting-consecutive-originals-on-a-fixed-grid)

For independent-source review of a fixed-grid witness, pass its metadata JSON on standard input to `PYTHONPATH=src:. python3.10 -B -m scripts.eval.paired_ledger_screen`. Inspect `timing_status`, `first_receipt_status`, `slots`, and `unattributed_receipt_ids`. A timely copy can leave the strict first-receipt verdict unknown. The CLI uses the stated split and evidence for one window. [Input example and verdicts](R2_PAIRED_LEDGER_PREFLIGHT.md#source-review-with-first-complete-receipt)

A copy with a value or validity availability bound provably before its original observation is invalid. The CLI rejects a same-ID contradiction even when the original's UTC slot is unresolved or outside the requested window. It reports the receiver, original and copy on standard error and exits 2. [Receipt clock consistency check](R2_PAIRED_LEDGER_PREFLIGHT.md#compare-receipt-bounds-without-a-resolved-slot)

Add `--explain-receivers` for each listed path's deadline verdict, first-receipt UTC bounds and local first copy under `receiver_evidence.by_original`. The report also includes the input's receiver-roster declaration. [Detailed report](R2_PAIRED_LEDGER_PREFLIGHT.md#explain-each-listed-receiver)

When the native cadence varies, replace `cutoff_grid` with dated `observation_grids`. Each entry has a half-open `utc_span`, an integer `anchor` on the grid and a positive `period` in the manifest's ticks. Spans must be disjoint and within development. For example, `[{"utc_span":[0,650],"anchor":0,"period":300},{"utc_span":[650,1800],"anchor":0,"period":900}]` allows the current observation at 600 to pair with the outcome at 900. Each tag must satisfy the grid at its own time. Unspecified spans retain all possible ticks. Use a dated grid only when the documentation bounds every possible observation tag for that series over the span. An export that may fall back to a coarser cadence does not establish its dates of use. [Verification and source review](ROADMAP_NEXT_READINESS.md#dated-observation-grids-and-mccandless-follow-up)

Use `catalogue_scope` only where the inventory is exhaustive. Unlisted times elsewhere remain possible. Entry overlaps with seals appear in the lineage report. Even if the entries are disjoint, a development window that includes sealed time on the same deployment is invalid and the CLI exits 2. A seal may occupy a gap between the two windows. [Manifest contract](ROADMAP_NEXT_READINESS.md#exact-capacity-screening-from-a-development-manifest)

Add `current_receipt_bounds` or `outcome_receipt_bounds` to apply timing evidence. Each array entry takes a half-open `utc_span` of original observation tags, an optional absolute `available_not_before` and an optional relative `minimum_delay`. For example, a bound of `{"utc_span": [300, 360], "available_not_before": 660, "minimum_delay": 0}` allows tags in that interval to complete no earlier than tick 660. The later of the absolute and tag-relative times applies. Apply a bound only where evidence covers every eligible copy for that role, including local copies. Bounds can span adjacent splits and must be disjoint within each role. Unspecified times keep optimistic immediate availability. With either array present, the CLI reports `receipt_bounded_capacity`. The original input continues to report `immediate_receipt_capacity`. [Receipt timing contract](ROADMAP_NEXT_READINESS.md#receipt-timing-bounds-in-the-development-manifest)

Use `outcome_batch_schedules` for a periodic snapshot path with known phase. To apply the hypothetical 20-minute batch to the example above, add this field.

```json
"outcome_batch_schedules": [
  {"utc_span": [0, 23328000], "phase": 0, "period": 1200, "minimum_completion_delay": 1}
]
```

All timing fields use the manifest's integer UTC ticks. The schedule covers original outcome tags in `utc_span`. Snapshots occur at `phase + k × period`, include only tags no later than the snapshot, and take at least `minimum_completion_delay` ticks to finish. Supply this schedule only if it gives a valid earliest-receipt bound for every eligible outcome copy in that span. Use disjoint spans within development for different schedules. Outside those spans the existing receipt rules apply. Both the schedule and any manual outcome bounds constrain covered tags. This example gives 19,438 possible cutoffs in `receipt_bounded_capacity`. [Periodic batch verification](ROADMAP_NEXT_READINESS.md#periodic-outcome-batches-in-the-development-manifest)

Use `current_batch_schedules` with the same fields when current records also depend on periodic receipt. Current records have to be available at their own UTC tag, so a covered tag is possible only at an aligned snapshot with zero minimum completion delay. A positive delay removes every covered current tag. The usual `current_receipt_bounds` can further restrict those tags. A current-only schedule uses the `receipt_bounded_capacity` output. [Current-record verification](ROADMAP_NEXT_READINESS.md#periodic-current-record-batches-in-the-development-manifest)

Set `minimum_source_delay` on a `current_batch_schedules` or `outcome_batch_schedules` entry when a record cannot be complete and valid until that many ticks after its original tag. A snapshot at tick `s` can then carry at most the tags through `s − minimum_source_delay`. `minimum_completion_delay` still starts at snapshot time. Both bounds must apply to every eligible copy for the specified role and span. Omit `minimum_source_delay` for the existing zero lower bound. A zero bound leaves actual source readiness unverified. [Source readiness verification](ROADMAP_NEXT_READINESS.md#source-readiness-before-periodic-receipt-and-mannerheimintie-follow-up)

Set `"phase": null` in either array when the UTC alignment is unknown. In this mode, `period` is a documented minimum spacing between distinct snapshots across all eligible paths for the covered tags in that role. The CLI reports an upper bound across possible phases and includes snapshots that can complete after the last covered tag. Known phases and manual receipt bounds still constrain the same manifest. Evaluate nominal poll intervals as sensitivity cases until retries and any faster parallel paths are accounted for. [Verification with an unknown phase](ROADMAP_NEXT_READINESS.md#periodic-receipt-bounds-with-an-unknown-phase)

Use `shared_receipt_batch_schedules` with the same fields when both roles in the specified span rely on the **same** batch stream. It cannot overlap a role-specific schedule. With `"phase": null`, a minimum separation above 600 seconds rules out pairs for which both native tags lie in one shared span. The current snapshot must occur at the cutoff to deliver the current tag, and an outcome at `t+300 s` needs a later snapshot by `t+600 s`. Exactly 600 seconds still permits a boundary case. Tags outside shared coverage retain their existing bounds. Apply this declaration only when all eligible copies for both roles are covered. [Verification and Barbados case](ROADMAP_NEXT_READINESS.md#barbados-451995-native-receipt-follow-up-and-munich-parsivel-screen)

For a known sensor relocation, add `placement_change_bounds` with an inclusive `[earliest_tick, latest_tick]` pair on the same clock. Use equal endpoints for an exact move. The `single_placement_capacity` result reports `before` and `after` against the original fit and confirmation splits. The earlier placement admits source tags strictly before the latest possible move, and the later placement admits source tags at or after the earliest possible move. Each cutoff and its exact outcome must come from the same placement. Receipt bounds still apply to the original tags, and outcome delivery may occur after the move within the original deadline. Use each ceiling independently since both can include uncertain ticks. `excluded` means both placements fail a numeric gate. `not_ruled_out` means at least one placement has numerical headroom. A lineage hold leaves both capacities null. [Verification](ROADMAP_NEXT_READINESS.md#single-placement-capacity-in-the-source-manifest)

Use `outcome_snapshot_budget` when the maximum number of fixed payloads is known for **both development splits together** across every eligible outcome path.

```json
"outcome_snapshot_budget": {"maximum_snapshots": 180, "minimum_completion_delay": 1}
```

Each payload includes tags no later than its snapshot tick. Give the minimum wait to complete it in integer UTC ticks, using zero if only nonnegative delay is evidenced. Omit the field if a path or part of development is unaccounted for. The example allows at most 180 outcomes on an exact five-minute grid. Each split reports its own optimistic ceiling. Use the `development_arrivals` check for the combined ceiling, since both splits share the same snapshots. This field combines with the calendar and receipt constraints and uses `receipt_bounded_capacity` when there is no placement change. [Worked proof and verification](ROADMAP_NEXT_READINESS.md#shared-outcome-snapshot-budget-and-automatic-receiver-screen)

Use `outcome_snapshots` for an exhaustive list of possible fixed snapshots across all eligible outcome delivery paths in development.

```json
"outcome_snapshots": [
  {"snapshot_tick": 600, "minimum_completion_delay": 300},
  {"snapshot_tick": 600, "minimum_completion_delay": 301}
]
```

Each entry uses integer UTC ticks and a nonnegative minimum delay. The snapshot tick is the payload's latest possible observation tag and the reference time for the completion delay. For a retransmission of a fixed payload, preserve its original snapshot tick. The earlier copy in the example can deliver tag 600 by its deadline and the later copy adds no eligible tag. The CLI merges outcome tag windows before pairing them with current observations. An empty list requires evidence that no snapshot can supply an outcome. Omit the field if coverage is unknown. Additional periodic schedules or delay bounds apply only when they bound all eligible copies in their specified roles and spans. [Verification](ROADMAP_NEXT_READINESS.md#outcome-snapshot-union-and-clarksville-source-screen)

Use the offline field bench cases to exercise source readiness, complete receipt and first-copy identity before commissioning. The verifier accepts hand-defined native snapshots and receiver coverage as typed Python inputs. [Protocol and fixture command](R2_FIELD_RECEIPT_BENCH_CONTRACT.md#verification)

When screening records with rounded or uncertain source timestamps, pass independently supported inclusive observation bounds as `current_utc` and `outcome_utc` to `bounded_exact_pair_receipt_timing` in `sara_engine.evaluation.receipt_deadline`. Use a `None` endpoint for an unknown bound. If a 300-second gap is still possible, clock status remains `unknown` until both original UTC ticks are resolved. If the gap is impossible, the checker returns `incompatible`. Either status leaves receipt timing unclassified. A resolved pair proceeds through the original capture, validity, receipt and split checks. [Native clock verification](ROADMAP_NEXT_READINESS.md#native-utc-precision-in-exact-outcome-verification)

For LoggerNet transaction evidence, use `loggernet_cache_receipt_copies` in `sara_engine.evaluation.loggernet_receipt` with the selected receiver's text lines, a unique log ID, the verified device/table generation and the scoped original record ID and number. Pass the returned copies to `first_complete_receipt_timing` or the multi-receiver checker with separately evidenced clock bounds and coverage. By default, a code 41 event supplies the latest cache availability time for the value. A lower bound needs a verified maximum event lag, and applying the bound to validity requires a verdict carried in the original record. The caller verifies that the cache is the decision consumer's access path. [Ames review and fixture verification](ROADMAP_NEXT_READINESS.md#ames-loggernet-cache-receipt-evidence)

## Core CLI

- `python scripts/sara_cli.py db-import <file>`: import text or chat JSONL into `data/sara_corpus.db`.
- `python scripts/sara_cli.py db-status --format json`: inspect corpus counts, categories, and review metadata.
- `python scripts/sara_cli.py db-list`: preview candidate training materials.
- `python scripts/sara_cli.py db-export`: export active material to managed training data.
- `python scripts/sara_cli.py db-activate` / `db-deactivate`: manage training-material inclusion.
- `python scripts/sara_cli.py train-self-org`: run the preferred SNN self-organized learning path.
- `python scripts/sara_cli.py train-curriculum --stage <small|medium|large>`: run staged real-data curriculum (export -> training -> gates).
- `python scripts/sara_cli.py train-distill`: legacy conversational-memory path.
- `python scripts/sara_cli.py chat-self-org`: chat with the self-organized model.
- `python scripts/sara_cli.py chat-distill`: chat with the legacy distilled agent state.
- `python scripts/sara_cli.py inspect-memory`: inspect saved SNN memory and retrieval diagnostics.
- `python scripts/sara_cli.py upgrade-memory`: rewrite older memory artifacts into the current managed format.
- `python scripts/sara_cli.py fix-memory`: remove or decay one direct-memory association and write a managed repair report.
- `python scripts/sara_cli.py build-replay-data`: generate replay token JSONL from chat JSONL.
- `python scripts/sara_cli.py build-autobot-dataset`: transform accepted autobot records into source-aware learning materials and a curriculum manifest.
- `python scripts/sara_cli.py build-own-latent-manifest`: convert accepted autobot learning materials into source-backed sparse own-latent manifests.
- `python scripts/sara_cli.py eval-external-validity`: compare sparse SARA retrieval with an ANN-style dense-scan proxy on real-data tasks.
  - supports `--history-path`, `--regression-tolerance`, and `--no-history-update` for managed trend checks.
- `python scripts/sara_cli.py eval-rust-core-readiness --run-cargo-test`: record Rust sparse-runtime source readiness and Cargo test evidence.
- `python scripts/sara_cli.py eval-rust-core-benchmark --iterations 50`: run the managed Rust sparse-runtime benchmark report.
- `python scripts/sara_cli.py eval-research-benchmark-suite`: run the compact reproducible research benchmark suite and write a manifest.
- `python scripts/sara_cli.py eval-research-fixture-readiness`: validate repository-safe benchmark fixtures.
- `python scripts/sara_cli.py eval-neuromorphic-capability-matrix`: generate a backend capability matrix for sparse-event hardware profiles.
- `python scripts/sara_cli.py eval-operator-dashboard`: generate the compact operator dashboard with artifact states, next actions, proven/not-proven claims, and standard commands.
- `python scripts/sara_cli.py eval-phase12-completion`: validate the Phase 12 dashboard and `doc/OPERATOR_GUIDE.md`.
- `python scripts/sara_cli.py eval-phase13-completion`: aggregate and validate Phase 13 sparse capability-expansion evidence.
  - The same Phase 13 aggregation is included in `eval-research-benchmark-suite` as the `phase13_capability_expansion` managed command.
- `python scripts/sara_cli.py eval-phase14-completion`: validate observed-only sparse own-latent benchmark, manifest, fixture, and bounded-state evidence.
  - The same Phase 14 gate is included in `eval-research-benchmark-suite` as the `phase14_completion` managed command.
- `python scripts/sara_cli.py eval-phase15-completion`: validate observed-only sparse dendritic robustness, traceability, fallback, event cost, and state budget evidence.
  - The same Phase 15 gate is included in `eval-research-benchmark-suite` as the `phase15_completion` managed command.
- `python scripts/sara_cli.py eval-phase16-completion`: validate observed-only equal-modality multimodal binding, missing-modality abstention, separable bundles, route traces, and bounded budgets.
  - The same Phase 16 gate is included in `eval-research-benchmark-suite` as the `phase16_completion` managed command.
- `python scripts/sara_cli.py eval-phase17-completion`: validate observed-only verified resonance decisions, freeze reasons, harmful-update suppression, source-backed integration, and bounded budgets.
  - The same Phase 17 gate is included in `eval-research-benchmark-suite` as the `phase17_completion` managed command.
- `python scripts/sara_cli.py eval-phase18-completion`: validate observed-only hierarchical recall, bounded state growth, source-aware admission, persistence, corruption rejection, and abstention integrity.
  - The same Phase 18 gate is included in `eval-research-benchmark-suite` as the `phase18_completion` managed command.
- `python scripts/sara_cli.py eval-phase19-completion`: validate observed-only liquid time-constant improvement, bounded execution, deterministic replay, and preserved fixed-SNN control.
  - The same Phase 19 benchmark and gate are included in `eval-research-benchmark-suite` as `phase19_liquid_time_constant` and `phase19_completion`.
- `python scripts/sara_cli.py eval-own-latent-learning`: run the observed-only sparse own-latent sample-efficiency benchmark.
- `python scripts/sara_cli.py eval-dendritic-feedback-gate`: run the observed-only sparse dendritic feedback gate robustness benchmark.
- `python scripts/sara_cli.py eval-sparse-plan-trace-verifier`: verify sparse STRIPS-like plan traces and emit managed repair materials.
- `python scripts/sara_cli.py eval-persistent-self-state`: run the observed-only bounded persistent self-state benchmark.
- `python scripts/sara_cli.py eval-idle-replay`: run the observed-only bounded idle replay benchmark.
- `python scripts/sara_cli.py eval-internal-maintenance-efficiency`: run the observed-only bounded internal maintenance-efficiency benchmark.
- `python scripts/sara_cli.py eval-operator-llm-assistant-readiness`: validate the optional local LLM operator-assistant proposal gate without calling an LLM runtime.
- `python scripts/sara_cli.py build-phase34-transcribed-excerpt-review-request`: rebuild the immutable hash-bound request for the six historical excerpt reviews without approving them.
- `python scripts/sara_cli.py review-phase34-transcribed-excerpts`: inspect the Phase 34 human-review gate, or record one explicitly attested human source-alignment decision with `--record-id`, authoritative locator/hash, alignment/distortion result, reviewer, and timezone-aware review time.
  - Decisions are stored separately from the request and historical evidence. Existing non-identical decisions require `--replace-existing`; six aligned, no-distortion decisions authorize only semantic delayed-recall preregistration and never production promotion.
- `python scripts/sara_cli.py register-phase34-review-support`: register the fixed CPython/RFC source set that supports the six Phase 34 human comparisons; run this before collection.
- `python scripts/sara_cli.py collect-phase34-review-support`: collect only the preregistered official sources and build a read-only comparison packet containing source hashes and top paragraph candidates without making an alignment decision.
- `python scripts/sara_cli.py build-phase34-semantic-delayed-recall-preregistration-draft`: deterministically build the 270-case multilingual semantic delayed-recall fixture and draft after validating the six-decision human-review gate and completed exact-identity parent evidence.
- `python scripts/sara_cli.py register-phase34-semantic-delayed-recall-preregistration --draft-path workspace/evaluation/phase34_semantic_delayed_recall_preregistration_draft.json`: immutably register the default-off semantic workload. Re-registration must be byte-equivalent at the canonical protocol level; changes require a new experiment identity.
- `python scripts/sara_cli.py eval-phase34-semantic-delayed-recall`: execute all 6,750 registered semantic conditions with evaluator-label isolation, query-blind retention, unchanged five-arm budgets, deterministic replay, and non-promoting output at `workspace/evaluation/phase34_semantic_delayed_recall_benchmark.json`.
- `python scripts/sara_cli.py prune`: prune low-value memory weights.
- `python scripts/sara_cli.py clean`: clean interim and processed data outputs.

## Evaluation Gates

- `python scripts/eval/phase3_accuracy_suite.py`: aggregate Phase 3 accuracy, readiness, and Stage B-E metrics.
  - `--regression-tolerance` can be used to tune trend-regression sensitivity when repeated runs produce small nondeterministic drift.
  - summary reports both `regression_count` for observed diagnostics and `gate_regression_count` for release-blocking quality regressions.
  - Includes `nested_memory_readiness` as an observed-only focus for Nested Learning-inspired memory scheduling.
- `python scripts/eval/phase3_completion_gate.py`: validate Phase 3 completion from the managed Phase 3 report.
- `python scripts/eval/phase4_scale_continual_benchmark.py`: run Phase 4 scale-out and continual-learning checks.
- `python scripts/eval/phase4_completion_gate.py`: validate Phase 4 completion, including quality metrics.
- `python scripts/eval/phase5_predictive_coding_benchmark.py`: run the Phase 5 Spiking H-JEPA predictive-coding entry benchmark.
- `python scripts/eval/phase5_entry_gate.py`: validate the Phase 5 predictive-coding entry benchmark report.
- `python scripts/eval/phase5_completion_gate.py`: validate Phase 5 completion from Phase 4 benchmark, Phase 5 benchmark, Phase 5 entry gate, and sparse diffusion block readiness artifacts; summary output includes macro/subgoal and micro-ES detail values for release review.
- `python scripts/eval/research_product_completion_gate.py`: validate the research-product completion surface across policy, ROADMAP closure, Phase 3/4/5, strict operational readiness, ANN-efficiency roadmap, energy measurement session plan, Rust core readiness, Phase 7 autobot gap-loop readiness, memory repair operations, managed output policy, and neuromorphic HAL smoke behavior.
- `python scripts/eval/release_soak.py --profile release --include-accuracy`: routine release soak with embedded accuracy summary.
- `python scripts/eval/release_soak.py --profile extended --include-accuracy`: final shipping-profile soak.
- `python scripts/eval/release_gate.py`: validate release soak, Phase 3 readiness, and Phase 5 completion gate readiness.
  - also validates `workspace/evaluation/phase5_completion_gate_report.json` unless `--skip-phase5-completion-gate` is provided.
  - also validates `workspace/evaluation/real_data_external_validity.json` unless `--skip-external-validity-gate` is provided.
- `python scripts/eval/operational_readiness.py --refresh-artifacts --soak-profile extended --include-accuracy --strict-production`: refresh all major artifacts, including Phase 5 entry gate artifacts, and validate operational readiness against them.
  - refresh sequence now includes `phase5_completion_gate.py`, so Phase 5 completion artifact is regenerated and validated in the same strict cycle.
  - operational summary includes Phase 5 completion macro/subgoal and micro-ES detail values when the completion gate artifact is present.
  - refresh sequence also includes `real_data_external_validity.py`, so real-data QA, summary, continual-memory, and ANN-cost advantage evidence is regenerated before release soak.
  - `--phase3-regression-tolerance 0.05` can be used to pass a less-sensitive trend threshold to `phase3_accuracy_suite.py` during refresh.
  - `--v1-actions-path workspace/release/v1_release_gate_actions.json` can be used to merge v1 recovery actions into the operational runbook action manifest.
  - `--v1-actions-max-age-seconds 86400` can be used to accept only fresh v1 recovery actions and skip stale or missing-timestamp entries.
  - `--ann-efficiency-roadmap-report-path workspace/evaluation/ann_efficiency_roadmap_gate.json` can be used to merge ANN-efficiency `next_evidence_actions` into the operational runbook action manifest.
  - `--runbook-max-per-source 1` can be used to cap action concentration from a single source (`iterative_next_action`, `retry_queue`, `fallback_action`, `v1_recovery_action`).
  - `--runbook-max-actions 25` can be used to cap total runbook action count.
  - `--runbook-drop-rate-threshold 0.8` can be used to tune checklist sensitivity for manifest drop pressure.
  - operational summary now includes `runbook_action_total` and `runbook_action_source_count:*` for manifest distribution visibility.
  - operational summary also includes build-time skip counters (`runbook_action_skipped_*`) to show dropped candidates caused by duplicate/source-cap/max-actions filtering.
  - `runbook_action_skipped_source_cap_by_source:*` shows which source bucket was capped most.
  - `runbook_action_skipped_max_actions_by_source:*` shows which source lost candidates due to total manifest cap.
  - `runbook_action_skipped_duplicate_by_source:*` shows where dedup suppression is concentrated.
  - `runbook_action_skipped_empty_command_by_source:*` shows where invalid/empty action candidates are entering.
  - `runbook_action_*_drop_rate` fields provide normalized manifest drop pressure for quick comparison across runs.
  - checklist now includes `runbook_drop_rate_ok` (warns when manifest drop rate is unusually high).
  - when `runbook_drop_rate_ok=false`, runbook action manifest adds a medium-priority recovery command that relaxes runbook caps and re-runs operational readiness.
  - runbook markdown `Execution Manifest` now includes `Considered candidates` and skip reasons so operators can audit candidate drops without opening JSON artifacts.
  - runbook markdown `Execution Manifest` also shows configured `max actions` / `max per source` values used for that run.
  - if stale/missing-timestamp v1 actions are rejected, runbook actions will include `python scripts/eval/v1_release_gate.py` as a high-priority hygiene recovery command.
- `python scripts/eval/phase4_operational_cycle.py --dry-run`: validate planned release/extended operational cycle commands.
- `python scripts/eval/phase4_operational_cycle.py`: run the full release/extended operational cycle.
  - `--runbook-max-actions`, `--runbook-max-per-source`, `--runbook-drop-rate-threshold`, `--v1-actions-max-age-seconds` can be used to keep Phase4 periodic cycle behavior aligned with operational runbook policy.
  - `.github/workflows/phase4-operational-cycle.yml` `workflow_dispatch` exposes the same runbook controls for manual CI runs.
  - CI test dependencies for this workflow are centralized in `requirements-ci-phase4.txt` to avoid import-chain drift between local and GitHub Actions runs.
- `python scripts/eval/v1_release_gate.py`: validate final v1.1 promotion prerequisites.
  - defaults to `--target-version 1.1.0`, so matching Python/Rust package versions below v1.1 cannot pass promotion.
  - v1 gate now requires `workspace/evaluation/phase5_completion_gate_report.json` in addition to Phase 5 entry snapshots.
  - v1 summary includes Phase 5 completion macro/subgoal and micro-ES detail values for final promotion review.
  - v1/release gates require sparse diffusion block completion checks through the Phase 5 completion artifact.
  - v1 gate also requires `workspace/evaluation/research_product_completion_gate_report.json`, including the energy measurement session plan and Rust core readiness checks.
  - v1 gate also validates `workspace/evaluation/real_data_external_validity.json` so external validity and ANN-cost advantage regressions block promotion.
  - Also writes `workspace/release/v1_release_gate_actions.json` (priority-sorted recovery action manifest for failed categories).
- `.github/workflows/release.yml`: tag release workflow now validates release/operational contract tests before `maturin publish`.
  - CI dependencies are centralized in `requirements-ci-release.txt` (which currently references `requirements-ci-phase4.txt`).

## Focused Benchmarks

- `python scripts/eval/agent_dialogue_benchmark.py`: dialogue quality and retrieval behavior.
- `python scripts/eval/inference_accuracy_benchmark.py`: `SaraInference` sequence and retrieval accuracy.
- `python scripts/eval/spiking_llm_accuracy_benchmark.py`: `SpikingLLM` memory and streaming behavior.
- `python scripts/eval/task_switch_adaptation_benchmark.py`: task-switch and adaptation readiness.
- `python scripts/eval/future_state_consistency_benchmark.py`: world-model and predictive-runtime consistency.
  - includes a lightweight room-geometry fixture that reconstructs a top-down room hypothesis from sparse 2D wall/door/occlusion events without 3DGS or GPU reconstruction.
  - reports `future_state_spatial_projection_integrity`, `future_state_spatial_topology_consistency`, and `future_state_spatial_occlusion_reasoning`.
  - also ranks counterfactual room hypotheses and reports `future_state_spatial_counterfactual_selection`.
  - includes a connected two-room topology fixture and reports `future_state_spatial_adjacency_consistency`, `future_state_spatial_door_connectivity_integrity`, and `future_state_spatial_multi_room_counterfactual_selection`.
  - also evaluates topology-guided route planning with `future_state_spatial_route_planning_integrity`, `future_state_spatial_affordance_action_selection`, and `future_state_spatial_energy_aware_route_selection`.
  - executes the selected route and reports `future_state_spatial_route_state_update_integrity`, `future_state_spatial_invalid_action_rejection`, `future_state_spatial_route_rollback_observability`, and `future_state_spatial_route_execution_cost_bound`.
- `python scripts/eval/energy_efficiency_benchmark.py`: performance-per-energy, ANN-cost advantage proxy, sparse event cost, and low-precision readout signals.
- `python scripts/eval/continual_consolidation_benchmark.py`: replay, consolidation, and memory-health readiness.
- `python scripts/eval/persistent_self_state_benchmark.py`: observed-only bounded spontaneous activity, Event Memory reactivation, and internal next-state prediction under idle input.
  - writes `workspace/evaluation/persistent_self_state_benchmark.json` and `workspace/evaluation/persistent_self_state_benchmark_summary.txt`.
  - verifies that sparse recurrent continuity and internal prediction can keep a bounded self-state alive without turning recurrent activity into the durable store.
- `python scripts/eval/idle_replay_benchmark.py`: observed-only bounded idle replay ranking over verified Event Memory.
  - writes `workspace/evaluation/idle_replay_benchmark.json` and `workspace/evaluation/idle_replay_benchmark_summary.txt`.
  - verifies self-state-aligned replay selection, explicit event-budget compliance, reactivation-hint use, and astro-style replay modulation.
- `python scripts/eval/internal_maintenance_efficiency_benchmark.py`: observed-only bounded internal maintenance-efficiency surface for persistent self-state plus idle consolidation.
  - writes `workspace/evaluation/internal_maintenance_efficiency_benchmark.json` and `workspace/evaluation/internal_maintenance_efficiency_benchmark_summary.txt`.
  - reports fixed-loop `maintenance_selected_count`, `maintenance_refresh_count`, `maintenance_event_cost`, and normalized `maintenance_event_cost_per_selected` so Phase 6 maintenance-side energy instrumentation has a stable pre-physical reference.
- `python scripts/eval/nested_memory_readiness_benchmark.py`: Nested Learning-inspired multi-rate continuum memory controller readiness.
- `python scripts/eval/cognitive_runtime_benchmark.py`: Stage E modular cognitive runtime readiness.
- `python scripts/eval/phase5_predictive_coding_benchmark.py`: latent transition, prediction-error, correction-event, anti-collapse, and counterfactual separation readiness.
- `python scripts/eval/real_data_external_validity.py`: real-corpus retrieval, extractive summary, and continual-memory benchmark with ANN-style dense-scan cost comparison.
  - writes `workspace/evaluation/real_data_external_validity_history.json` by default and fails `trend.no_regressions` when external-validity quality or ANN-cost advantage regresses beyond tolerance.
  - stores corpus/task fingerprints in `benchmark_context`; trend comparison is skipped when the benchmark context changes.
  - report includes `thresholds` and `check_details` so each gate decision can be audited from the JSON artifact alone.
  - report includes `per_task_external_validity_summary`, separating per-case quality, cost, abstention, and failure type.
  - SARA retrieval uses metabolic sparse routing: rare-token-first search, confidence-based early stop, and verified fallback for hard high-candidate cases.
  - report includes metabolic diagnostics such as `sara_metabolic_cost_reduction_proxy`, `sara_metabolic_early_stop_rate`, and processed-token counts.
  - also includes absent-query negative controls (`negative_control_abstention_integrity`, `negative_control_cost_advantage_proxy`) so sparse routing must reject no-hit prompts instead of selecting a dense-scan fallback answer.
  - partial-evidence controls (`partial_evidence_abstention_integrity`, `partial_evidence_cost_advantage_proxy`) verify that common-token overlap alone is not enough to force an answer.
  - contrastive near-miss controls (`contrastive_control_accuracy`, `contrastive_control_cost_advantage_proxy`) verify that rare discriminative tokens win over common overlap in similar documents.
  - dense embedding baseline controls (`dense_embedding_ann_proxy_qa_accuracy`, `dense_embedding_ann_cost_advantage_proxy`) compare sparse routing against an offline hashed-vector ANN-style baseline without making dense vectors part of the runtime path.
  - BM25 offline proxy metrics (`bm25_offline_proxy_qa_accuracy`, `bm25_offline_cost_advantage_proxy`) provide a stronger lexical reference baseline outside the production runtime path.
  - optional local reference baselines can be enabled with `--pretrained-embedding-model <dir>` and `--cross-encoder-model <dir>`.
  - the report now includes `reference_readiness`, which distinguishes `not_configured`, `missing_directory`, and dependency/runtime failures for those optional Phase 8 references.
  - real-data sparse diffusion block controls (`sparse_diffusion_real_data_denoise_accuracy`, `sparse_diffusion_real_data_event_cost_advantage`, `sparse_diffusion_real_data_partition_integrity`, `sparse_diffusion_real_data_single_pass_integrity`) verify that uncertainty-partitioned sparse denoising holds on real-corpus tasks.
  - repository fixture probe metrics (`repository_fixture_retrieval_accuracy`, `repository_fixture_abstention_integrity`) run the compact QA, abstention, noisy, adversarial, and delayed-recall fixtures through sparse retrieval.
- `python scripts/eval/real_data_external_validity_ladder.py`: runs the small/medium/large external-validity scale ladder and aggregates minimum QA, ANN-cost advantage, performance-energy ratio, and sparse diffusion block scores across profiles.
  - writes `workspace/evaluation/real_data_external_validity_ladder.json` and `workspace/evaluation/real_data_external_validity_ladder_summary.txt`.
  - aggregates minimum absent-query, partial-evidence, contrastive near-miss, dense embedding baseline, and real-data sparse diffusion block results across profiles.
  - operational readiness refresh now runs this after the single-profile external-validity benchmark and before release soak.
- `python scripts/eval/ann_efficiency_roadmap_gate.py`: aggregates the ANN-style accuracy-per-energy roadmap into staged checks.
  - validates sparse proxy instrumentation, limited real-data advantage, scale-ladder advantage, strict operational regression blocking, and neuromorphic transfer readiness.
  - Stage 2/3 require absent-query negative controls and real-data sparse diffusion block controls to pass before ANN-efficiency evidence is accepted.
  - Stage 6 validates `energy_measurement_readiness.py`, separating proxy-only evidence from real joule-per-success evidence.
  - Stage 6 also imports the observed-only internal maintenance-efficiency surface so `maintenance_event_cost_per_selected`, replay refresh counts, and self-state continuity remain visible before physical maintenance joules are available.
  - Stage 6 now also imports the Event Memory compression-versus-maintenance coupling reference, so missing or weak compression-maintenance tradeoffs become first-class follow-up actions in the same evidence loop.
  - `next_evidence_actions` now includes both Phase 6 physical-measurement follow-up and Phase 8 reference-readiness follow-up, so missing local embedding/cross-encoder baselines can propagate into the operational runbook.
  - `next_evidence_actions` also carries missing or weak internal-maintenance reference follow-up, so self-state maintenance quality is repaired through the same roadmap loop instead of living only in standalone benchmark reports.
  - `next_evidence_actions` now also lifts orphan physical-session pairs and invalid measurement rows into managed repair work, so Phase 6 data-hygiene problems propagate into the operational runbook instead of remaining buried in session-progress artifacts.
  - propagates `measurement_session_plan.planned_runs` into top-level `next_evidence_actions` and the roadmap summary when available, falling back to `measurement_plan.pending_pairs` and `measurement_plan.weak_pairs`.
  - operational readiness imports these `next_evidence_actions` into `workspace/release/operational_readiness_runbook_actions.json` as `ann_efficiency_next_evidence` actions when the roadmap artifact is present.
  - writes `workspace/evaluation/ann_efficiency_roadmap_gate.json` and `workspace/evaluation/ann_efficiency_roadmap_gate_summary.txt`.
  - use `--refresh-artifacts` to regenerate the energy, external-validity, and ladder evidence before evaluating the roadmap.
- `python scripts/sara_cli.py eval-sara-ann-comparison`: builds a research-facing comparison surface across proxy baselines, offline lexical/dense references, and physical energy evidence.
  - writes `workspace/evaluation/sara_ann_comparison_report.json` and `workspace/evaluation/sara_ann_comparison_report.txt`.
  - keeps `proxy`, `offline_reference`, and `physical` evidence tiers separate so Phase 8 baseline strength and Phase 6 physical proof are not conflated.
  - highlights the strongest currently available offline reference, the current physical joule evidence state, the physical-versus-reference maintenance alignment surface, the Event Memory compression surface, the Event Memory compression-versus-maintenance coupling surface, and the next missing comparison actions.
- `python scripts/sara_cli.py eval-event-memory-ingest-pipeline`: exercises the bounded Event Memory ingest path from change detection to verified relations.
  - writes `workspace/evaluation/event_memory_ingest_pipeline.json` and `workspace/evaluation/event_memory_ingest_pipeline_summary.txt`.
  - reports `eventization_emission_ratio`, `candidate_event_acceptance_rate`, `episode_compression_ratio`, `relation_verification_yield`, `lineage_coverage_ratio`, and self-state continuity so compression and concept-admission changes can be compared against Phase 6/8 evidence instead of judged only qualitatively.
  - this surface is now imported by `eval-sara-ann-comparison`, the research benchmark suite, and operational runbook action generation, so weak compression quality can trigger managed follow-up instead of staying isolated in a standalone report.
- `python scripts/sara_cli.py eval-event-memory-maintenance-coupling`: compares Event Memory compression profiles against bounded self-state maintenance load and continuity.
  - writes `workspace/evaluation/event_memory_maintenance_coupling_benchmark.json` and `workspace/evaluation/event_memory_maintenance_coupling_benchmark_summary.txt`.
  - reports `compression_to_maintenance_correlation`, best-profile compression efficiency per maintenance load, and best-profile self-state continuity so concept-compression changes can be judged against internal maintenance pressure rather than in isolation.
- `python scripts/eval/energy_measurement_readiness.py`: validates the real-energy measurement schema and optional paired SARA/ANN joule evidence.
  - writes `workspace/evaluation/energy_measurement_readiness.json` and `workspace/evaluation/energy_measurement_readiness_summary.txt`.
  - also writes the standalone lab plan artifacts `workspace/evaluation/energy_measurement_session_plan.json` and `workspace/evaluation/energy_measurement_session_plan.txt`.
  - also writes `workspace/evaluation/physical_energy_session_progress.json` and `workspace/evaluation/physical_energy_session_progress.txt` from the current session plan plus recorded rows, so incomplete or invalid session coverage is visible without rebuilding the separate batch tool output.
  - can optionally read the observed-only internal maintenance reference report and surface `maintenance_event_cost_per_selected` plus self-state continuity beside the physical-energy readiness summary, so pre-physical maintenance efficiency and post-physical maintenance joules can be read together.
  - can also read the Event Memory compression-versus-maintenance coupling report, so Phase 6 summaries keep best-profile compression efficiency and continuity visible beside physical maintenance traces.
  - now also computes a physical-versus-reference maintenance alignment surface, exposing SARA physical `maintenance_event_cost_per_selected` against the observed-only internal benchmark so self-state drift can be judged at the aggregated Phase 6 level.
  - weak paired tasks are now annotated with severity (`moderate` / `high` / `critical`), relative shortfall, and ratio gap so remeasurement priority can be carried into the roadmap gate and operational runbook.
  - invalid paired rows now feed `invalid_pairs` repair planning, so fairness-field mismatches and run-order conflicts are preserved as managed Phase 6 repair work instead of disappearing from the nested session-progress surface.
  - fairness schema v2 requires paired environment, fixture, criterion, measurement-boundary, tool, CPU, thread, affinity, power-mode, warm-up, repetition, trial-count, and run-order metadata.
  - rejects quality-mismatched or condition-mismatched pairs and reports per-task median `joule_per_success`, MAD, and run-order balance.
- `python scripts/sara_cli.py run-physical-energy-session-batch`: expands the standalone measurement session plan into concrete pair-level frozen runs.
  - writes `workspace/evaluation/physical_energy_session_batch.json` and `workspace/evaluation/physical_energy_session_batch.txt`.
  - preserves pair command templates that pin the Event Memory compression-versus-maintenance coupling reference used during each physical pair run.
  - can optionally append `--execute-dry-run-pairs` to smoke-test every planned frozen command.
- `python scripts/sara_cli.py eval-physical-energy-session-progress`: compares the batch plan against recorded measurement rows.
  - writes `workspace/evaluation/physical_energy_session_progress.json` and `workspace/evaluation/physical_energy_session_progress.txt`.
  - labels each planned pair as complete, partial, invalid, or missing, and also reports orphan measurement pairs that do not belong to the current session batch.
  - can also include the observed-only internal maintenance reference summary so laboratory progress and pre-physical maintenance efficiency are visible in one session-progress artifact.
  - can also include the Event Memory compression-versus-maintenance coupling reference, so in-flight session reviews keep the active compression profile, efficiency, and continuity target visible beside missing or partial physical pairs.
  - protocol: `doc/ENERGY_MEASUREMENT_PROTOCOL.md`.
- `python scripts/eval/physical_energy_pair_runner.py`: freezes and executes one same-task SARA/BM25 retrieval pair.
  - alternates run order by replicate and fixes corpus/task hash, exact-match success criterion, CPU identity, thread environment, warm-up count, and repetitions.
  - writes the pair manifest and workload trace under `workspace/evaluation/`.
  - appends validated raw measurement rows only when positive SARA and ANN joules are supplied for the executed pair.
  - can optionally read the observed-only internal maintenance benchmark and add a pair-local maintenance alignment surface, so physical SARA runs can be compared against the pre-physical self-state/event-cost reference without leaving the pair report.
  - can also read the Event Memory compression-versus-maintenance coupling report, so each pair summary keeps the active compression-maintenance profile visible next to physical maintenance traces.
  - use `python scripts/sara_cli.py run-physical-energy-pair` from the unified CLI.
  - use `--append-measurement --run-id <id> --system sara|ann --task <name> --success-count <n> --joules <J>` to append a validated measurement row before regenerating the readiness report.
  - alternatively pass `--average-watts <W> --duration-seconds <s>` with `--joules 0` or omitted; the tool records `joules = average_watts * duration_seconds` and keeps the derivation in the measurement row.
  - real joule evidence is accepted only when each measured `task` has both SARA and ANN rows and the minimum per-task ANN/SARA joule-per-success ratio passes the configured threshold.
  - the report includes `measurement_plan.pending_pairs` with command templates for missing SARA/ANN task rows and `measurement_plan.weak_pairs` for paired tasks that need repeat measurement or trace inspection.
  - the report also includes `measurement_session_plan.planned_runs` with stable run-id templates and `real_energy_session` command templates for the next paired measurement session.
- `python scripts/eval/sparse_diffusion_block_readiness.py`: evaluates the SARA-compatible sparse diffusion block research gate.
  - validates equal-mass uncertainty partitioning, independent sparse-event blocks, local denoising accuracy, event-cost advantage, block-count ablation, recurrent single-pass compression, and policy compatibility.
  - writes `workspace/evaluation/sparse_diffusion_block_readiness.json` and `workspace/evaluation/sparse_diffusion_block_readiness_summary.txt`.
  - use `python scripts/sara_cli.py eval-sparse-diffusion-block-readiness` to run the same gate from the unified CLI.
- `python scripts/eval/rust_core_readiness.py --run-cargo-test`: records Rust sparse-runtime source readiness, Cargo test status, PyO3 export registration, and optional built-extension import smoke evidence.
  - writes `workspace/evaluation/rust_core_readiness.json` and `workspace/evaluation/rust_core_readiness_summary.txt`.
  - reports `needs_build_or_review` when the source checks pass but `sara_engine.sara_rust_core` has not been built into the active Python environment.
  - use `python scripts/sara_cli.py eval-rust-core-readiness --run-cargo-test` to run the same readiness report from the unified CLI.
- `python scripts/eval/rust_core_benchmark.py --iterations 50`: compares Rust sparse-runtime exports with Python reference paths when the extension is available.
  - writes `workspace/evaluation/rust_core_benchmark.json` and `workspace/evaluation/rust_core_benchmark_summary.txt`.
  - records output equivalence and speedup separately for sparse propagation, SDR overlap, direct synapse construction, and batch token-to-SDR conversion.
  - use `python scripts/sara_cli.py eval-rust-core-benchmark --iterations 50` to run the same benchmark report from the unified CLI.
- `python scripts/eval/research_benchmark_suite.py`: runs the compact research benchmark protocol from `doc/BENCHMARK_PROTOCOL.md`.
  - writes `workspace/evaluation/research_benchmark_manifest.json` and `workspace/evaluation/research_benchmark_summary.txt`.
  - includes the neuromorphic capability matrix so hardware-portability profile coverage is reproducible with the rest of the research surface.
  - includes bounded persistent self-state and idle replay maintenance evidence so internal activity continuity is visible alongside retrieval, consolidation, and ANN-comparison evidence.
  - includes bounded internal maintenance-efficiency evidence so self-state continuity and replay quality are paired with an auditable maintenance event-cost surface before physical joule measurements are available.
  - includes the Event Memory compression-versus-maintenance coupling surface so changes in concept compression can be read beside self-state continuity and maintenance load.
  - includes the managed SARA-versus-ANN comparison report so Phase 8 baseline strength is visible in the compact suite, not only in standalone comparison runs.
  - includes own-latent learning as observed-only sample-efficiency evidence.
  - includes source-backed own-latent manifest generation from autobot learning materials.
  - includes dendritic feedback gate behavior as observed-only robustness evidence.
  - use `python scripts/sara_cli.py eval-research-benchmark-suite --dry-run` to inspect the command manifest without executing the suite.
- `python scripts/eval/research_fixture_readiness.py`: validates repository-safe external-validity benchmark fixtures.
  - reads `data/processed/benchmark_fixtures/external_validity_cases.jsonl`.
  - writes `workspace/evaluation/research_fixture_readiness.json` and `workspace/evaluation/research_fixture_readiness_summary.txt`.
- `python scripts/eval/neuromorphic_capability_matrix.py`: generates a backend capability matrix for Lava, SpiNNaker, and Akida-style profiles from the chip-neutral sparse event IR.
  - writes `workspace/evaluation/neuromorphic_capability_matrix.json` and `workspace/evaluation/neuromorphic_capability_matrix_summary.txt`.
  - records event budget headroom, state budget, routing hints, online update policy, adapter policy, and unsupported operations per backend profile.
  - use `python scripts/sara_cli.py eval-neuromorphic-capability-matrix` to run the same report from the unified CLI.
- `python scripts/eval/own_latent_learning_benchmark.py`: evaluates sparse own-latent prediction against a token-overlap baseline on a deterministic RHM-style fixture.
  - writes `workspace/evaluation/own_latent_learning_benchmark.json` and `workspace/evaluation/own_latent_learning_benchmark_summary.txt`.
  - writes optional trend history to `workspace/evaluation/own_latent_learning_history.json` unless `--no-history-update` is passed.
  - creates `data/processed/benchmark_fixtures/own_latent_rhm_cases.jsonl` if the fixture is missing.
  - use `python scripts/sara_cli.py eval-own-latent-learning --no-history-update` to run it from the unified CLI.
- `python scripts/eval/own_latent_manifest_builder.py`: converts accepted autobot learning materials into source-backed sparse latent manifest rows.
  - reads `data/processed/autobot/learning_materials.jsonl` by default.
  - writes `data/processed/autobot/latent_manifest.jsonl`.
  - writes `workspace/evaluation/own_latent_manifest_builder.json` and `workspace/evaluation/own_latent_manifest_builder_summary.txt`.
  - preserves material hash, source URL/path, language, quality score, license hint, and compliance level.
  - use `python scripts/sara_cli.py build-own-latent-manifest` to run it from the unified CLI.
- `python scripts/eval/dendritic_feedback_gate_benchmark.py`: evaluates a bounded sparse dendritic feedback gate on noisy, adversarial, contrastive, and conflicting-material cases.
  - writes `workspace/evaluation/dendritic_feedback_gate_benchmark.json` and `workspace/evaluation/dendritic_feedback_gate_benchmark_summary.txt`.
  - reports robustness delta, event cost, state budget, fallback rate, convergence steps, and trace samples.
  - remains observed-only and does not alter default production inference.
  - use `python scripts/sara_cli.py eval-dendritic-feedback-gate` to run it from the unified CLI.
- `python scripts/eval/sparse_plan_trace_verifier.py`: verifies sparse STRIPS-like plan traces with deterministic precondition, effect, invariant, frame-persistence, and goal checks.
  - writes `data/processed/benchmark_fixtures/sparse_plan_trace_cases.jsonl` when the fixture is missing.
  - writes repair materials to `data/processed/autobot/plan_trace_repair_materials.jsonl`.
  - writes `workspace/evaluation/sparse_plan_trace_verifier.json` and `workspace/evaluation/sparse_plan_trace_verifier_summary.txt`.
  - remains observed-only and does not depend on LLM chain-of-thought.
  - use `python scripts/sara_cli.py eval-sparse-plan-trace-verifier` to run it from the unified CLI.
- `python scripts/eval/sparse_reasoning_prior_benchmark.py`: evaluates source-backed sparse reasoning controls for future-state direction, magnitude, route selection, and abstention.
  - writes a repository-safe fixture, per-case traces, a managed JSON report, and a compact summary.
  - reports logic-to-state consistency, event relevance, source-backed integrity, external-event-missing abstention, event cost, and state budget.
  - remains observed-only and does not alter production forecasting.
  - use `python scripts/sara_cli.py eval-sparse-reasoning-prior` to run it from the unified CLI.
- `python scripts/eval/resonance_credit_benchmark.py`: evaluates SARA's verified sparse resonance gate for local plasticity.
  - coordinates local coincidence, prediction consistency, verifier confidence, cross-modal agreement, reward, novelty, source backing, and metabolic headroom.
  - compares its harmful-update suppression with a reward-only policy on contradiction, abstention, low-budget, and weak-resonance cases.
  - writes managed fixture, trace, state, report, and summary artifacts.
  - use `python scripts/sara_cli.py eval-resonance-credit` to run it from the unified CLI.
- `python scripts/eval/resonance_credit_integration_benchmark.py`: derives resonance signals from managed SARA evaluator reports.
  - bridges sparse reasoning-prior, plan-verifier, multimodal, dendritic, own-latent, and structural-metabolic evidence.
  - rejects missing or failed reports and tests contradiction, abstention, and metabolic-pressure isolation.
  - use `python scripts/sara_cli.py eval-resonance-credit-integration` to run it from the unified CLI.
- `python scripts/eval/event_state_cache_benchmark.py`: compares verified sparse event-state caching across no-cache, fixed, linear, and logarithmic retention profiles.
  - admits only observed, source-backed, verified, sufficiently resonant states with metabolic headroom.
  - reports delayed recall, negative-query abstention, blocked-decision integrity, event cost, eviction count, and bounded state growth.
  - writes managed fixture, candidate, manifest, trace, state, report, and summary artifacts.
  - remains observed-only and does not alter production memory.
  - use `python scripts/sara_cli.py eval-event-state-cache` to run it from the unified CLI.
- `python scripts/eval/event_state_cache_integration_benchmark.py`: connects managed Phase 17 evidence and source-aware autobot latent materials to cache promotion.
  - preserves source reference and material hash as the cache source revision.
  - validates read-only reactivation hints, strict persistence round trips, corrupted-state rejection, and missing-report freeze behavior.
  - compares source-aware delayed recall under fixed and logarithmic retention.
  - use `python scripts/sara_cli.py eval-event-state-cache-integration` to run it from the unified CLI.
- `python scripts/eval/synesthetic_multimodal_binding_benchmark.py`: evaluates equal-modality sparse temporal binding, bounded cross-modal links, plug-swapping, thalamic routing, and missing-modality prediction.
  - writes managed fixture, candidate-link, accepted-manifest, trace, plug-swap, report, and summary artifacts.
  - compares 25 ms, 32 ms, and 40 ms temporal windows and reports the selected alignment/cost profile.
  - optionally reads `data/processed/autobot/latent_manifest.jsonl` and records source-backed own-latent integration.
  - reports adapter IR integrity, dendritic route-hint integrity, temporal alignment, cross-modal precision, abstention, non-language route usefulness, route traceability, event cost, and state budget.
  - remains observed-only and does not alter default production inference.
  - use `python scripts/sara_cli.py eval-synesthetic-multimodal-binding` to run it from the unified CLI.
- `python scripts/eval/operator_llm_assistant_readiness.py`: validates the optional local LLM operator-assistant proposal gate without executing proposals or requiring an LLM runtime.
  - writes `workspace/evaluation/operator_llm_assistant_readiness.json` and `workspace/evaluation/operator_llm_assistant_readiness_summary.txt`.
  - rejects invalid JSON, unsupported proposal/action types, missing source references, unmanaged output paths, secret-like text, and direct file/data/model/release mutation attempts.
  - reports disabled-by-default status, zero-runtime token/latency fields, acceptance rate, rejection counts, and fallback behavior.
  - use `python scripts/sara_cli.py eval-operator-llm-assistant-readiness` to run it from the unified CLI.

## Real-Data Curriculum

- `python scripts/train/run_real_data_curriculum.py --stage small --dry-run`: inspect the small-stage command plan without executing it.
- `python scripts/train/run_real_data_curriculum.py --stage small --preflight-only`: write only the data readiness report without executing training commands.
- `python scripts/train/run_real_data_curriculum.py --stage small`: run the verified pilot path against `data/processed/corpus.txt`, then Phase 3 and Phase 5 gates.
- `python scripts/train/run_real_data_curriculum.py --stage medium`: run medium-scale curriculum with Phase 3/4/5 gates.
- `python scripts/train/run_real_data_curriculum.py --stage large`: run large-scale curriculum with strict operational readiness appended.
- `python scripts/train/run_real_data_curriculum.py --stage large --skip-gates`: run training-only path (export + self-org + SNN-LM) for rapid iteration.
- Phase 5 gate path now appends `real_data_external_validity.py` to record real-data QA accuracy, summary coverage, continual-memory hit rate, `performance_energy_ratio_proxy`, and `ann_cost_advantage_proxy`.
  - curriculum runs use stage-specific external-validity history files (`real_data_external_validity_<stage>_history.json`) so small/medium/large trend checks do not cross-contaminate.
- Use `python scripts/sara_cli.py eval-external-validity-ladder` to run the same scale ladder through the unified CLI.
- Use `python scripts/sara_cli.py eval-ann-efficiency-roadmap --refresh-artifacts` to refresh the ANN-efficiency evidence path and evaluate the staged research roadmap.
- Use `python scripts/sara_cli.py record-energy-measurement --run-id <id> --system sara|ann --task <name> --success-count <n> --joules <J>` to append managed real-energy evidence through the unified CLI.
- If the meter or `powermetrics` output is averaged power, use `python scripts/sara_cli.py record-energy-measurement --run-id <id> --system sara|ann --task <name> --success-count <n> --average-watts <W> --duration-seconds <s>` and the CLI will derive joules before regenerating the readiness report.
- Managed report output: `workspace/reports/real_data_curriculum_small.json`
- Managed report output: `workspace/reports/real_data_curriculum_medium.json`
- Managed report output: `workspace/reports/real_data_curriculum_large.json`

## Autobot Dataset Preparation

- `python scripts/sara_cli.py build-autobot-dataset`: builds deterministic learning materials from `data/processed/autobot/multimodal_records.jsonl`.
  - Candidate materials are written to `data/interim/autobot/candidate_learning_materials.jsonl`.
  - Rejected materials are written to `data/interim/autobot/rejected_learning_materials.jsonl`.
  - Accepted materials are written to `data/processed/autobot/learning_materials.jsonl`.
  - Type-specific outputs include `qa_pairs.jsonl`, `contrastive_pairs.jsonl`, `negative_queries.jsonl`, `summaries.jsonl`, `definition_cards.jsonl`, `procedural_steps.jsonl`, and `source_claims.jsonl` under `data/processed/autobot/`.
  - Curriculum output is `data/processed/autobot/curriculum_manifest.jsonl`.
  - Operator report output is `workspace/autobot/dataset_builder_report.json`.
  - Operator summary output is `workspace/autobot/dataset_builder_summary.txt`.
  - Use `--evaluation-gap negative_control`, `--evaluation-gap contrastive_control`, `--evaluation-gap summary_coverage`, or `--evaluation-gap retrieval_grounding` to prioritize repair materials.
  - Empty input records produce a managed FAIL report instead of silently creating training data.
- Source-aware collector plugins:
  - `bot/collectors_plugins/official_docs_collector.py` reads opt-in HTTPS documentation URLs from `workspace/autobot/official_docs_urls.txt`.
  - `bot/collectors_plugins/arxiv_abstract_collector.py` reads opt-in arXiv topic queries from `workspace/autobot/arxiv_queries.txt`.
  - Both are network plugins and are skipped automatically when `offline_mode=true`.
  - The arXiv collector ingests metadata and abstracts only, not full paper text.

## Managed Outputs

- Evaluation reports: `workspace/evaluation/`
  - Phase 5 entry gate report: `workspace/evaluation/phase5_entry_gate_report.json`
  - Phase 5 entry gate summary: `workspace/evaluation/phase5_entry_gate_summary.txt`
  - Phase 5 completion gate report: `workspace/evaluation/phase5_completion_gate_report.json`
  - Phase 5 completion gate summary: `workspace/evaluation/phase5_completion_gate_summary.txt`
  - Nested memory readiness report: `workspace/evaluation/nested_memory_readiness_benchmark.json`
  - Nested memory readiness summary: `workspace/evaluation/nested_memory_readiness_summary.txt`
  - Real-data external validity report: `workspace/evaluation/real_data_external_validity.json`
  - Real-data external validity summary: `workspace/evaluation/real_data_external_validity_summary.txt`
  - Real-data external validity history: `workspace/evaluation/real_data_external_validity_history.json`
  - Real-data external validity ladder report: `workspace/evaluation/real_data_external_validity_ladder.json`
  - Real-data external validity ladder summary: `workspace/evaluation/real_data_external_validity_ladder_summary.txt`
  - Rust core readiness report: `workspace/evaluation/rust_core_readiness.json`
  - Rust core readiness summary: `workspace/evaluation/rust_core_readiness_summary.txt`
  - Rust core benchmark report: `workspace/evaluation/rust_core_benchmark.json`
  - Rust core benchmark summary: `workspace/evaluation/rust_core_benchmark_summary.txt`
  - Research benchmark manifest: `workspace/evaluation/research_benchmark_manifest.json`
  - Research benchmark summary: `workspace/evaluation/research_benchmark_summary.txt`
  - Research fixture readiness report: `workspace/evaluation/research_fixture_readiness.json`
  - Research fixture readiness summary: `workspace/evaluation/research_fixture_readiness_summary.txt`
  - Neuromorphic capability matrix report: `workspace/evaluation/neuromorphic_capability_matrix.json`
  - Neuromorphic capability matrix summary: `workspace/evaluation/neuromorphic_capability_matrix_summary.txt`
  - Own-latent learning benchmark report: `workspace/evaluation/own_latent_learning_benchmark.json`
  - Own-latent learning benchmark summary: `workspace/evaluation/own_latent_learning_benchmark_summary.txt`
  - Own-latent learning benchmark history: `workspace/evaluation/own_latent_learning_history.json`
  - Synesthetic multimodal binding report: `workspace/evaluation/synesthetic_multimodal_binding_benchmark.json`
  - Synesthetic multimodal binding summary: `workspace/evaluation/synesthetic_multimodal_binding_benchmark_summary.txt`
  - Synesthetic multimodal traces: `workspace/evaluation/synesthetic_multimodal_binding_traces.jsonl`
  - Sparse cortical plug-swap report: `workspace/evaluation/sparse_cortical_column_plug_swap_report.json`
  - Sparse reasoning prior report: `workspace/evaluation/sparse_reasoning_prior_benchmark.json`
  - Sparse reasoning prior summary: `workspace/evaluation/sparse_reasoning_prior_benchmark_summary.txt`
  - Sparse reasoning prior traces: `workspace/evaluation/sparse_reasoning_prior_traces.jsonl`
  - Resonance credit report: `workspace/evaluation/resonance_credit_benchmark.json`
  - Resonance credit summary: `workspace/evaluation/resonance_credit_benchmark_summary.txt`
  - Resonance credit traces: `workspace/evaluation/resonance_credit_traces.jsonl`
  - Resonance credit observed state: `workspace/evaluation/resonance_credit_state.json`
  - Resonance integration report: `workspace/evaluation/resonance_credit_integration_benchmark.json`
  - Resonance integration summary: `workspace/evaluation/resonance_credit_integration_benchmark_summary.txt`
  - Resonance integration traces: `workspace/evaluation/resonance_credit_integration_traces.jsonl`
  - Event-state cache report: `workspace/evaluation/event_state_cache_benchmark.json`
  - Event-state cache summary: `workspace/evaluation/event_state_cache_benchmark_summary.txt`
  - Event-state cache traces: `workspace/evaluation/event_state_cache_traces.jsonl`
  - Event-state cache observed state: `workspace/evaluation/event_state_cache_state.json`
  - Event-state cache integration report: `workspace/evaluation/event_state_cache_integration_benchmark.json`
  - Event-state cache integration summary: `workspace/evaluation/event_state_cache_integration_benchmark_summary.txt`
  - Event-state cache integration traces: `workspace/evaluation/event_state_cache_integration_traces.jsonl`
  - Event-state cache round-trip state: `workspace/evaluation/event_state_cache_round_trip_state.json`
- Release and operational reports: `workspace/release/`
- Interim preprocessing outputs: `data/interim/`
  - Autobot candidate learning materials: `data/interim/autobot/candidate_learning_materials.jsonl`
  - Autobot rejected learning materials: `data/interim/autobot/rejected_learning_materials.jsonl`
  - Candidate synesthetic cross-links: `data/interim/autobot/synesthetic_cross_links.jsonl`
  - Event-state cache candidates: `data/interim/event_state_cache/candidates.jsonl`
- Processed training data: `data/processed/`
  - Autobot accepted learning materials: `data/processed/autobot/learning_materials.jsonl`
  - Autobot QA pairs: `data/processed/autobot/qa_pairs.jsonl`
  - Autobot contrastive pairs: `data/processed/autobot/contrastive_pairs.jsonl`
  - Autobot negative queries: `data/processed/autobot/negative_queries.jsonl`
  - Autobot curriculum manifest: `data/processed/autobot/curriculum_manifest.jsonl`
  - Synesthetic binding manifest: `data/processed/autobot/synesthetic_binding_manifest.jsonl`
  - Verified event-state cache manifest: `data/processed/event_state_cache/manifest.jsonl`
- Raw imported/exported data: `data/raw/`
- Final model artifacts: `models/`

Do not add generated outputs to the repository root.
## Phase 20

- `python scripts/sara_cli.py eval-semantic-echo-field` runs the observed-only sparse temporal language benchmark.
- `python scripts/sara_cli.py eval-phase20-completion` validates bounded echoes, local role binding, abstention, and preserved fixed controls.
- The research suite includes `phase20_semantic_echo_field` and `phase20_completion`.
