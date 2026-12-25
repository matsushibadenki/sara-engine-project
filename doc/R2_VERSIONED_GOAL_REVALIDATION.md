# Versioned goal revalidation on synthetic proposals

## Preregistration v1

This development-only replay compares plan verification policies on one hand-authored history. All arms read the same immutable evidence, proposals and accepted goal changes. Each arm keeps only its own ephemeral diagnostic state. Its verdicts authorize no action and do not feed back into the history. There is no learner, live integration, source acquisition, resource measurement or sealed-data access. Independent-task qualification and the original causal comparison retain priority.

### Input and oracle

Use goal revision 1 with limits of six slots for A and B together and four slots for C. A and C initially request four and two slots respectively. B is absent. Each proposal binds the goal revision and the version of its one required evidence record. All three evidence records start at revision 1, with a fourth unrelated record also at revision 1. A proposal is locally valid if its one-step reserve action has a ready precondition and requests one through four slots. Reuse the existing sparse plan trace verifier for the precondition and goal checks.

The complete rule rejects an invalid local plan or a stale goal revision, abstains on unavailable required evidence, and rejects a mismatch with a known evidence revision, in that order. Only proposals that pass these checks enter the shared sum. If the sum exceeds its limit, reject every eligible proposal in that pool. An absent proposal has no verdict to act on. Simultaneous acceptance is evaluated separately for each pool. The fixture's authorized revision advances the goal by one version and changes the A/B limit to eight. An unaccepted revision has no effect. Use an independent scalar reference that checks the literal precondition and recomputes both pool sums on each event without using the plan verifier or incremental logic. The required full and differential outputs at the primary budget are fixed below.

| Step | Event | A / B / C |
| ---: | --- | --- |
| 0 | Initial snapshot | accept / absent / accept |
| 1 | Add B, four slots at the current versions | reject / reject / accept |
| 2 | Revise unrelated evidence to 2 | reject / reject / accept |
| 3 | Propose goal revision 2 without authorization | reject / reject / accept |
| 4 | Remove B | accept / absent / accept |
| 5 | Accept goal revision 2 with A and C still queued at revision 1 | reject / absent / reject |
| 6 | Refresh A to goal revision 2 | accept / absent / reject |
| 7 | Refresh C to goal revision 2 | accept / absent / accept |
| 8 | Add B at goal revision 2, evidence revision 1, four slots | accept / accept / accept |
| 9 | Withhold B's evidence | accept / abstain / accept |
| 10 | Supply B's evidence at revision 2 | accept / reject / accept |
| 11 | Refresh B to evidence revision 2 | accept / accept / accept |
| 12 | Withhold C's evidence while dependency coverage is unknown | accept / accept / abstain |
| 13 | Supply C's evidence at revision 2 | accept / accept / reject |
| 14 | Refresh C's proposal to evidence revision 2 with its precondition false | accept / accept / reject |
| 15 | Reduce B's request to three slots | accept / accept / reject |

### Comparison and acceptance

- **Local only** runs the plan and per-proposal slot checks for every slot, with no goal, evidence or aggregate check. **Full** checks every slot and pool on every event. **Differential** checks the pool of a changed proposal or evidence dependency, both pools at startup or an authorized goal revision, and neither pool on unrelated evidence or unaccepted changes. An affected pool is always checked as a unit. Unknown dependency coverage invalidates both cached pools and requires a complete check. If a check cannot fit, replace every affected verdict with abstention for present proposals and retain only unaffected verified verdicts. A pending pool can be rechecked by a subsequent event affecting it. Use the same complete rule and input cutoffs in both verified arms.
- Fix two per-event work ceilings of **6** (primary) and **4** (budget exhaustion). Each arm pays one dispatch unit per event, one unit per inspected proposal slot including an empty slot, and one per shared pool check. The proposal unit covers the fixed-size local check and any goal and evidence comparisons. Reserve the selected scope before performing validation. The separate equally available workspace bounds are three proposal slots, four evidence slots, two limits and at most three cached verdicts per arm. Indexing uses the fixed slot mapping. Units model verification work for this fixture. They are not CPU time, byte counts or energy.
- At budget 6, full and differential must reproduce all 48 literal statuses and agree with the independent scalar on reasons. Both must have zero false accepts. Local-only must demonstrate a false accept under a shared breach and under an old goal revision. Full must inspect 48 slots and spend 96 units. Differential must inspect 28 slots and spend 61 units, including the complete fallback at step 12 and no proposal checks at steps 2–3.
- At budget 4, full scope cannot fit on any event. At step 12 the differential arm must invalidate both cached pools and abstain for all three proposals, then restore only the affected pool on steps 13 and 15. Every non-abstaining verified result must agree with the reference. Count required and excess abstentions against the reference separately, along with false accepts by reason, rechecked slots, pool checks, full fallback attempts and charged work. Retain the literal history, version and budgets on failure. This scope supplies no evidence for promotion, autonomous goal revision or a cost advantage on real workloads.

## Execution result

🟢 [Done] The replay followed the protocol fixed in `fc33bcaaa9342bb05bea76bd2fc301ff3dfa3a10`. Full and differential verification matched all 48 registered slot outcomes and the scalar reference's reasons. At the primary budget the differential policy skipped proposal checks for the unrelated evidence revision and unaccepted goal revision. It performed the full fallback for unknown coverage and retained the required abstention for C. At the tight budget the fallback invalidated all three cached acceptances, and subsequent events recovered only the rechecked pools.

| Per-event limit | Arm | False accepts | Required / excess abstentions | Proposal / pool checks | Full fallback attempts | Charged work |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 6 | Local | 13 | 0 / 0 | 48 / 0 | 0 | 64 |
| 6 | Full | 0 | 2 / 0 | 48 / 32 | 0 | 96 |
| 6 | Differential | 0 | 2 / 0 | 28 / 17 | 1 | 61 |
| 4 | Local | 13 | 0 / 0 | 48 / 0 | 0 | 64 |
| 4 | Full | 0 | 2 / 41 | 0 / 0 | 0 | 16 |
| 4 | Differential | 0 | 2 / 15 | 19 / 11 | 1 | 46 |

The false accepts are slot decisions. The local arm accepted six affected proposals across three shared-limit breach events and three stale-goal decisions. The other four were two missing-evidence and two stale-evidence decisions. The verified arms have no non-abstaining reference mismatches at either budget. The two required abstentions per verified arm are counted by status. At limit 4, the full arm reaches those statuses by budget exhaustion. For the differential arm, one required abstention comes from missing evidence and the other from the exhausted fallback. The scalar implementation computes the complete offline reference for each snapshot. The three replay arms neither read its answers nor charge its audit work.

The CLI prints both traces and totals to standard output. The registered work units count inspections of fixed-size logical records. They do not measure runtime overhead, memory consumption or SNN effects. The report buffers are audit outputs. Only the previous three differential decisions are reused as verification state. [Replay and accounting](../src/sara_engine/evaluation/versioned_goal_revalidation.py) · [Literal cases and fresh-process verification](../tests/test_versioned_goal_revalidation.py)

```sh
PYTHONPATH=src:. python -B -m sara_engine.evaluation.versioned_goal_revalidation
```

日本語　16イベント48枠で、全件検証と差分検証が固定した判定とスカラー参照に一致した。局所検証の誤確定13件には共有上限超過6件と旧目的版3件を含む。予算6で全件96単位・差分61単位、誤確定は両方ゼロ。予算4で依存範囲が不明になった際は差分検証も古い判定を使わず保留した。件数は合成履歴の論理的な処理量。独立課題の優先度、既存の負の結果とテスト封印を維持する。

简体中文　在16个事件的48个位置上，全量与差分核验均符合预设结果和标量参考。仅局部核验误接受13次，其中6次涉及共享上限、3次涉及旧目标版本。预算6时全量与差分分别使用96和61个工作单位，误接受均为零。预算4时依赖范围不明，差分核验会使旧判定失效并暂缓。工作量是合成历史的逻辑计数。维持独立任务优先级、既有阴性结果与测试封存。
