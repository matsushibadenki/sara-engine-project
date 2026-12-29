# SARA Engine Roadmap

This page tracks current progress, priorities and the conditions for advancing. See the [source screening history](ROADMAP_SOURCE_HISTORY.md) for individual candidates and the [roadmap history](ROADMAP_HISTORY.md) for earlier experiments and phase plans.

## Priorities

The next milestone is one fresh independent delayed-outcome task with verified timing and enough contrasting histories. Track progress by the first unresolved condition in the [selection procedure](#independent-task-selection). Record the evidence that changed a decision and the exact missing item for any hold.

1. 🟠 [Next] **Find a continuously recorded series with cutoff-ready original values and covered receipt evidence.** Check that the device UTC tag refers to completion and the record uses only observations through that tag. Favor streams spanning at least 270 UTC dates that retain fresh unchanged values, cutoff validity and first complete receipt under the same original ID. Require a development-only export before acquisition. [Selection procedure](#independent-task-selection)
2. 🟢 [Done] **Trace Block Island's local UDP path and screen Warsaw Halo.** Block Island's 8,388 text entries are background records, and the dated unit assignments apply to the separate profiler. WDH's listed outcome route caps at 158 cutoffs with none in confirmation. Warsaw's 16,133 matched hourly labels yield an optimistic 328 fit days and 967,885 development cutoffs. Cloudnet's pre-upload registration bound yields zero in both splits. Hold both acquisitions for cutoff-valid original IDs, a covered local receipt ledger and a joint UTC development export. [BLOC and Warsaw audit](R2_BLOC_UDP_AND_WARSAW_HALO_RECEIPT_FOLLOWUP.md) · [R02 and BLOC audit](R2_LEUVEN_R02_AND_BLOC_STARE_RECEIPT_FOLLOWUP.md)
3. ⭕️ [Pending] **Qualify development support.** Once provenance, timing, lineage and an isolated export are documented, preregister the acquisition budget, exact labels, context and history mapping. Evaluate both splits before learning. Stop on any unmet support gate. Preserve earlier negatives, failed reproductions and every test seal, including 2026 onward. [Support requirements](#independent-task-selection)
4. ⭕️ [Pending] **Test one mechanism.** After qualification, preregister the six-arm branch-local credit comparison with matched actual changed writes and state budgets. Require independent usefulness and a causal effect before considering a separate resource protocol. [Evidence and controls](#research-direction-review)
5. ⭕️ [Pending] **Independent publisher pilot.** Resume on the operations track when an independent operator, endpoint, scope, trust material and revision schedule are confirmed. [Acceptance procedure](ROADMAP_NEXT_READINESS.md#live-pilot-acceptance-procedure)

日本語　独立課題の成立確認を最優先とする。Block Islandの現地UDP台帳と原記録IDの対応は未確認。WDHの結果受信上限は158件で、確認側は0件。ワルシャワのHalo 0821-213は時別目録から適合328日・開発967,885件まで見込めるが、Cloudnet公開経路は期限内0件。原記録ID・UTC時計・締切時の有効性・初回完全受信が結べる開発限定の台帳を優先し、履歴8件・正確に5分後・180有効日・70,212件・両クラス・対照履歴、負の結果とテスト封印を維持する。

简体中文　优先确认独立任务。Block Island现场UDP台账与原始记录ID的对应关系仍待核实。WDH路径的上限为158条，确认期为零。华沙Halo 0821-213在小时目录下的拟合上限为328天、开发上限为967,885条，Cloudnet公开路径的按时接收上限为零。优先寻找可限定开发期并核对原始ID、UTC时钟、截止时有效性及首次完整接收的台账，保留8条历史、精确5分钟、180个有效日、70,212条、两类及对照历史、既有阴性结果和测试封存。

## Current progress

| Status | Area | Evidence and remaining work |
| --- | --- | --- |
| 🟢 [Done] | Local route learning and capture | Actual local updates, delayed outcomes, retained-key probabilities and receipt acknowledgements verified in bounded synthetic runs. [Factorization evidence](SPARSE_PREDICTIVE_FACTORIZATION.md) |
| 🟢 [Done] | Independent scalar comparison | 700 receipts and 6,291 local updates matched through two reactivation cycles and their cooldowns. [Comparison](SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) |
| 🟢 [Done] | Durable receipt processing | Nine-route updates and receipt consumption commit together. Sequential processing, duplicate refusal and recovery were verified with local SQLite. [Durability](SPARSE_ROUTE_DURABLE_COMMIT.md) |
| 🟢 [Done] | Authenticated delivery | Separate test producers send authenticated JSON to the stdin CLI. Key rotation, tamper rejection and idempotent replay across restarts pass. [Ingress](SPARSE_ROUTE_DURABLE_COMMIT.md#separate-process-delivery-ingress) |
| 🟢 [Done] | Pilot observation summary | Client reports aggregate refresh acceptance, answer rates, measured request/body-byte totals and maximum refresh latency. Independent acceptance remains pending. [Measurement scope](ROADMAP_NEXT_READINESS.md#pilot-observation-summary) |
| 🟢 [Done] | Knowledge-server compatibility | An offline checker matches the producer's answer guard and reports the source and Record version pins for the decision. [Cross-project evidence](ROADMAP_NEXT_READINESS.md#related-project-evidence-and-retrieval-compatibility) |
| ⭕️ [Pending] | Independent task and SNN effect | Verify device-specific UTC coverage and original receipt provenance for an independent source, then test the causal contribution of the SNN mechanism against matched event-driven scalar controls. [Source decisions](#parallel-paths-to-an-independent-task) · [Field path review](R2_FIELD_ACQUISITION_PATH_REVIEW.md) · [Decision gate](R2_MECHANISM_DECISION_GATE.md) |
| ⭕️ [Pending] | Operational deployment | Independent producers, reviewed key distribution and broader writer coverage are still required. Candidate V2 launch remains disabled. [Capture candidate](SPARSE_ROUTE_CAPTURE_CANDIDATE_V2.md) |

## Research direction review

Continue CPU-first local temporal learning. The highest-value research question is whether branch-local memory of past activity helps assign a delayed outcome on a fresh independent task. The existing results support retaining the local learner and its independent scalar reference.

| Evidence reviewed | Implication for the next decision |
| --- | --- |
| On synthetic development cases, explicit temporal state raised accuracy from 0.708 to 0.900. Adding refractory dynamics gave 0.900 again. The multicycle scalar reference matched on 700 receipts, 699 outcome deliveries and 6,291 route updates. [Temporal-state ablation](EVENT_UNIT_CAUSAL_ISOLATION.md#factorial-v2-result--2026-09-16) · [Scalar comparison](SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) | Keep explicit temporal state as a strong non-spiking control. Matching the same equations establishes implementation fidelity. |
| HH103 met its source gates with 73 supported history contrasts. With 56,028 changed writes per arm, joint balanced accuracy was 59.9764% versus 62.5424% for current state. Its daily Brier was 0.069395 versus 0.069184 for the transition control (lower is better). [Independent comparison](R2_CASAS_180_DAY_COMPARISON.md) | A qualified source can yield a negative learner result. Both current-state prediction and a sufficient-history readout belong in the comparison. |
| On ten changed synthetic cases, discounted counts with time-weighted error retained the final dependencies in all ten. Recovery took 320 ticks against the 256-tick limit. Route allocations had already diverged in nine of ten pairs by boundary 512. [Factorial result](SPARSE_ROUTE_MEMORY_FACTORIAL_V4.md) · [Saved allocation audit](SPARSE_ROUTE_FACTORIAL_AUDIT.md) | Preserve the recovery failure. The final gain includes feedback from route selection, so total write parity alone cannot isolate a local probability effect. |
| Cardington supplied 341 eligible fit dates and 1,012,568 development arrivals. In both splits, zero exact keys met the four-per-cell opposing-history requirement. [Support audit](R2_CARDINGTON_SUPPORT_AUDIT.md#v2-execution-result) | Screen for repeated native values with the same cutoff-known context and contrasting histories. Aggregate class counts alone cannot establish this support. |
| Saint Eynard's CampusIoT stream caps at 59,494 messages. LoED preserves gateway copies but lacks a verified link to cutoff-valid source observations. [Ground receiver audit](ROADMAP_NEXT_READINESS.md#saint-eynard-and-london-loed-ground-receiver-screen) | Check the recording and receipt contracts before enumerating files. Count each source record once across all paths. |

| Research question | Evidence required for the next decision |
| --- | --- |
| Can local learning assign delayed credit reliably? | On a qualifying independent task, compare intact, disabled and permuted branch eligibility at matched actual changed writes, routing, histories and state budgets. Report task quality, retained dependencies and recovery under the registered limits. [Local credit contract](R2_LOCAL_CREDIT_CONTRACT.md) |
| Can ANN-free inference stay within its latency budget? | Keep native event processing. BPI 2012 recorded 0.187 ms p99 on one workload and Beijing missed its registered maximum. After the research gates pass, compare the complete CPU path at matched quality and workload, including observation, history lookup, queues, delayed delivery and expiry. Report tail and maximum latency under sparse and bursty arrivals. [BPI 2012](R2_BPI2012_HYBRID_FINAL.md) · [Beijing](R2_BEIJING_DEVELOPMENT.md) |
| When does temporal state improve representation? | Verify supported contrasts within the exact same current state and cutoff-known context. Compare current-only, sufficient-history and branch-local readouts. Include timed history and the same representation budget for the event-driven scalar. [History comparison](#history-beyond-shared-context) |
| When does it save energy at matched quality? | After independent usefulness, causal benefit and a decision-changing cost question are established, preregister physical joule measurements against the scalar on the same CPU and input stream. Include idle and active time, the shared observer, queues, delayed updates and expiry as applicable. Report energy per eligible prediction and coverage at the matched quality. [Resource decision](R2_MECHANISM_DECISION_GATE.md) |

### Decision for the next independent comparison

⭕️ [Pending] Qualify one independent task first. Test the single hypothesis that intact branch-local delayed eligibility improves prediction over the strong current-state and sufficient-history non-spiking controls on repeated exact states and contexts. Require the registered gain to weaken when eligibility is disabled or permuted within the approved causal scope. Use the six roles already frozen in the local-credit contract. Require the equation-matched event-driven scalar to agree for correctness. Keep observation inputs, routing, delivery and expiry, state limits, and positive actual changed writes matched across the applicable arms. [Six-arm contract](R2_LOCAL_CREDIT_CONTRACT.md#implemented-boundary)

Before acquisition, document native label and revision lineage, device and session boundaries, and how the journals establish input availability at the cutoff. During development qualification, join audit keys by original ID to detect a future result, later revision or a copy of either entering the predictors. Require a development-only export and all fixed timing and support gates. Before any separately authorized held-out evaluation, freeze the primary metric and margins, ablations, delay and retention checks, and a single chronological scoring pass. Keep the mechanism on hold if it misses the margin against either strong control, if ordered eligibility gives no advantage over its ablations, if the registered delay or retention gate fails, or if provenance or write/state parity fails. Preserve failed decisions and the test seals. [Source gates](#independent-task-selection) · [Mechanism decision](R2_MECHANISM_DECISION_GATE.md)

Keep one reproduction manifest for that comparison. Record the source catalogue and split, collection and preprocessing rules, causal inputs and label mapping, arm settings, seeds, code and runtime versions, replay command, checkpoint and report references, and each failed or unknown gate. Link the required artifacts from the manifest and retain the original runtime pins for replay. The offline gate check and Python compatibility matrix exercise existing fixtures while task qualification is pending. [Read-only check](TOOLS.md#verify-the-saved-research-gates)

🔴 [Later] After task qualification and the causal decision, consider a bounded CPU sensor-stream demo that shows the events used for a prediction, the pending or delivered result and why the predictor abstained. After the existing resource gate passes, compare the complete path at matched quality and workload. Report p50/p95 and tail latency, peak memory, retained state and event work through validation, updates and persistence. Use a separately registered physical measurement for energy claims. [Resource decision](R2_MECHANISM_DECISION_GATE.md#decision-and-verification)

日本語　独立課題の成立を最優先とし、既存の6群契約で枝局所の遅延適格性を検証する。現在状態・十分な履歴の強い対照に届かない場合、無効化・置換でも効果が維持される場合、遅延・保持・実更新の条件を満たさない場合は昇格を保留する。取得前に原記録IDと受信時刻の記録仕様を確認し、開発期間の成立確認で結果漏洩を点検する。条件・環境・証跡・失敗を1つの再現用マニフェストから追えるようにし、デモと全経路の追加計測は既存ゲート通過後に検討する。

简体中文　优先确认独立任务，并沿用现有六组契约检验分支局部延迟资格迹。若未超过强当前状态或充分历史对照、优势在禁用或置换后仍保持，或延迟、保持、实际写入条件失败，则暂缓晋级。采集前核对原始ID和接收时间的记录规范，在开发期资格审查中检查结果泄漏。用一份复现清单记录条件、环境、证据和失败，通过原有门槛后再考虑有限演示与全链路测量。

### Parallel paths to an independent task

**Public sources.** Check completion at the original UTC tag before counting catalogue entries as possible timely inputs. The Astroni ZIP index gives device-specific day labels and reveals labels before the reported recording start. The Zenodo release is too late for every development deadline. Conrad has a dated instrument start and a UTC monthly format, with a conditional ceiling of 17 windows when the earlier seven are available only at month end. Its concrete monthly inventory and cutoff-ready local receipt remain unresolved. Fredericksburg and Ottawa retain their conditional zeroes under the published centered filters. DEDDIAG and UK-DALE remain held for original measurement and receipt evidence. [Astroni and Conrad](R2_ASTRONI_AND_CONRAD_ORIGINAL_RECEIPT_SCREEN.md) · [Fredericksburg and Ottawa](R2_FRD_AND_OTTAWA_ORIGINAL_RECEIPT_SCREEN.md) · [DEDDIAG and UK-DALE](R2_DEDDIAG_AND_UKDALE_ORIGINAL_RECEIPT_SCREEN.md) · [Source history](ROADMAP_SOURCE_HISTORY.md)

The public WFIP2 guest inventory establishes 30-minute original-tier labels before July 10, 2016. The 259-date metadata ceiling leaves 180 eligible fit dates unresolved. The documented serial-to-radio path lacks a dated deployment, UTC sample phase, cutoff validity and receiver crosswalk. Hohes Holz's 24 monthly labels and 20 Hz nominal grid leave room in the ideal calendar. The calendar-day descriptions, sample-to-output timing and local complete receipt evidence still need verification. [WFIP2 and Hohes Holz audit](R2_WFIP2_Z10_AND_HOHES_HOLZ_RECEIPT_FOLLOWUP.md)

NEON HARV has 24 released development-month labels for its separate 20 Hz tower sonic candidate. The network specification describes receiver-side serial decoding and diagnostics. Site-specific device continuity, cutoff validity and a covered same-ID journal remain open. The monthly release path misses the fixed delivery deadline. [Sonic receipt audit](R2_SONIC_SOURCE_RECEIPT_DECISION.md#fixed-screening-result)

Mycklemossen's replacement date, deployed CR6 clock and covered same-ID receive evidence remain open. Its UTC whole-object ceiling under immediate receipt is 1,046,865, with zero on the portal outcome path. [Mycklemossen follow-up](R2_MYCKLEMOSSEN_AND_WFIP2_Z10_RECEIPT_FOLLOWUP.md#mycklemossen-20242025)

Davos's F05 catalogue spans 715 day labels. Its single-HS50 fit span under the binary mapping reaches at most 65 dates. Graciosa's one-second candidate still needs a native-integer source and its serial receipt evidence. [Davos deployment follow-up](R2_DAVOS_HS50_AND_MYCKLEMOSSEN_RECEIPT_FOLLOWUP.md) · [Graciosa audit](R2_DAVOS_AND_ENA_CPC_ORIGINAL_RECEIPT_SCREEN.md#graciosa-ena-c1-one-tsi-3772-particle-counter)

ESK's response provides a positive time correction and the BGS catalogue identifies Edinburgh's daily archive. BFO's exact STS-6 epoch, Q330-HR clock channels, merged archive and real-time ingest polls are documented. Each corrected current path caps at zero wherever its published correction applies. Both candidates remain held for dated same-ID validity and first-receipt evidence. Z55A's corrected BHZ path, ANP's public outcome path and Brno's cadence still fail their documented fixed conditions. HEKY, S8618, WEL and PASC remain held. [ESK follow-up and BFO screen](R2_BGS_ESK_AND_BFO_ORIGINAL_RECEIPT_FOLLOWUP.md) · [Z55A bounds](R2_USARRAY_Z55A_AND_BGS_ESK_RECEIPT_SCREEN.md#fixed-upper-bounds-and-support) · [HEKY follow-up](R2_HEKY_ORIGINAL_RECEIPT_SCREEN.md#heky-local-recorder-and-kgs-ledger-follow-up) · [ANP screen](R2_CWA_ANP_ORIGINAL_RECEIPT_SCREEN.md)

OGS identifies the historical single-base name `OGS_ZOUF`. Its candidate 30-second grid has an ideal ceiling of 350 fit days and 1,019,438 cutoffs under conservative GPS-day selection. The target-period RTCM mapping, cutoff validity, receipt coverage and UTC-only paired export remain unresolved. [ZOUF follow-up](R2_ZOUF_ORIGINAL_RECEIPT_SCREEN.md#deployed-configuration-and-single-station-follow-up)

Potsdam's 30-second catalogue admits the exact history and outcome timing under ideal receipt. The site log and file metadata identify the equipment and nominal dates. The deployed per-epoch clock, native validity and complete-receipt logs still require evidence. [Potsdam follow-up](R2_POTS_ORIGINAL_RECEIPT_SCREEN.md#deployed-configuration-and-paired-ledger-follow-up)

The 19 commits after `43075fb` through `17abe61` updated only the roadmap and its evidence log. They narrowed the timing and provenance questions without producing a qualified task. For example, Ås documents server timestamps and minute counts, but its study covers at most 154 UTC fit dates. Bilje's ideal minute calendar permits 366 fit dates and 611,975 arrivals. The two named ZIP releases supply zero timely outcomes. Their publication dates leave earlier local paths unresolved. [Ås and Bilje review](ROADMAP_NEXT_READINESS.md#nmbu-ås-lpm_17852-original-receipt-follow-up-and-arso-bilje-screen) · [Screening history](ROADMAP_SOURCE_HISTORY.md#ground-deployments-and-receipt-checks-through-ås)

**Field collection.** Tsukuba remains the first site considered and Tottori the reserve. All three reviewed hardware placements need work after the observation deadline. Reopen bench commissioning only with a distinct consumer path that preserves the full window and demonstrates availability of the count, validity and ID at the original tag, plus site approval, independent timing and separate test custody. [Site review](R2_FIELD_SITE_AND_LOGGER_SCREEN.md) · [Timing counterexample](R2_FIELD_ACQUISITION_PATH_REVIEW.md) · [Field bench](R2_FIELD_RECEIPT_BENCH_CONTRACT.md)

### History and credit timing

🟢 [Done] Validate clock declarations in the paired-ledger CLI. Synthetic witnesses showed that a bare `null` could certify the first receipt by silently assuming zero offset. Omitted UTC offsets and explicit `[0, 0]` now have verified parity. Unknown offsets use `[null, null]`. Malformed declarations fail before producing a verdict. Rzecin still needs its on-site evidence and development support verification. The test splits stay sealed. [Clock input verification](R2_PAIRED_LEDGER_PREFLIGHT.md#validate-clock-declarations-at-the-cli-boundary)

日本語　受信台帳CLIで、時計のずれが不明な入力をUTCと誤認して初回完全受信を確定する問題を修正した。Rzecinの現地証拠と開発期間の支持は引き続き未確認で、テスト封印を維持する。

简体中文　修复接收台账CLI将未知时钟偏移视为UTC并误判首次完整接收的问题。Rzecin现场证据和开发期支持仍待核实，维持测试封存。

🟢 [Done] Derive the eight consecutive history tags and the exact outcome tag from a documented native grid. A regression showed that hand-picked IDs could skip an invalid epoch. The fixed-grid preflight kept that epoch in its position and rejected the window. A missing required tag is excluded when the source journal certifies coverage and stays unknown when coverage is unresolved. [Fixed-grid check](R2_PAIRED_LEDGER_PREFLIGHT.md#selecting-consecutive-originals-on-a-fixed-grid)

🟢 [Done] Join separate source and receiver metadata for a selected eight-event window and its outcome by original record ID within one series generation. The adapter reports receipt-only IDs and unresolved source clocks. It reuses pre-merge receipt coverage, expiry and history checks. Synthetic ledger tests pass. Potsdam still requires the dated field mapping and covered UTC export. [Paired ledger preflight](R2_PAIRED_LEDGER_PREFLIGHT.md)

🟢 [Done] The [offline screen](R2_HISTORY_CREDIT_TIMING.md#verification-after-registration-5056f20) matched 4,800 event-age checks and tested 64 irregular patterns. On Bilje's ideal minute grid, requiring all eight observer inputs within each split leaves at most 611,961 pairs. None permits direct credit to all eight. The observed number of valid histories remains unknown. [Conditional capacity](R2_HISTORY_CREDIT_TIMING.md#conditional-capacity)

🟢 [Done] Checked a possible interface mismatch using the existing symbolic proposal. The HH103 support rule bounds each **adjacent gap** at 300 seconds. The six-arm validator bounds the **age of every event submitted for credit** at 300 seconds. Cardington used eight consecutive minute observations including the current one. Its oldest event is 420 seconds old. This matters if all eight raw IDs are submitted directly for credit. The support audit and its negative result stand. [Household timing](R2_CASAS_180_DAY_COMPARISON.md) · [Minute window](../src/sara_engine/evaluation/cardington_support_audit.py#L63) · [Validator](../src/sara_engine/evaluation/local_credit_contract.py#L38)

For a regular native period of `p` seconds, eight consecutive records ending at the cutoff span `7p`. Direct submission of all eight requires `7p ≤ 300`. The exact outcome also requires `300 / p` to be an integer on that grid. Prediction cutoffs remain at least 60 seconds apart even when observations are more frequent.

| Native period | Span of eight records | Exact +300 s observation | All eight within credit window |
| --- | ---: | --- | --- |
| 30 s | 210 s | Yes | Yes |
| 40 s | 280 s | No | Yes |
| 60 s | 420 s | Yes | No |
| 300 s | 2,100 s | Yes | No |

With the existing two-route witness, set creation to 3,000 s, outcome to 3,300 s and delivery and expiry to 3,600 s. Place eight distinct event IDs at `3000 − span + floor(i × span / 7)` for `i = 0…7`, with the original route events at the two ends. The validator accepted spans of 210, 280 and 300 seconds and rejected 301, 420 and 2,100 seconds. The accepted proposals applied zero writes. This check covers history age only. The 40-second case shows why the exact outcome needs its own check. For direct credit to all eight events, the longest compatible regular whole-second period is 30 seconds. A faster transmission rate only helps when each record contains a fresh observation.

The proposed comparison must specify which raw events support the history contrast, which the readouts see and which can receive credit. A one-minute series can still support a history audit. If the mechanism needs all eight raw IDs for credit, that mapping fails. Preserve event times, the full support window, equal observation access for comparable arms and the original credit limit. Reject mappings that silently truncate history, retime records or count duplicate transmissions as events.

日本語　履歴対照の隣接間隔と、局所更新に指定できる各イベントの経過時間は別の条件。1分間隔の8件は420秒にわたり、全件を直近300秒の更新対象にはできない。履歴の支持判定は維持し、更新対象との対応を取得前に検証する。

简体中文　历史对照限制相邻事件的间隔，局部更新限制每个事件距截止时的时长。间隔一分钟的八条记录跨越420秒，无法全部直接纳入300秒的更新窗口。保留原有历史支持条件，采集前先核验更新对象与历史记录的对应关系。

### Independent task selection

For the current exact five-minute task, trace each candidate from its original observation tag at `t` to local value and validity readiness, then to the first complete receipt available to the decision process. Use the deployed configuration and original record ID at each step. If every eligible path completes strictly after `t`, the current-record ceiling is zero regardless of archive size. A source-local path can qualify only when access to the complete valid record is documented at that cutoff. Apply the timing and exact-cadence checks before detailed file inventory. Keep clock uncertainty explicit. [Receipt rules](ROADMAP_NEXT_READINESS.md#exact-same-series-observation-and-receipt-verification)

Verify the native series' first date against the fit boundary and check that the export preserves the outcome at the exact required tag. An event export that can map valid dry and wet outcomes to the same record leaves class support unresolved even with a separate outage summary. [Worked example](ROADMAP_NEXT_READINESS.md#brændekilde-km2-identifiability-and-montpellier-mse-screen)

For a receiver that snapshots one batch at time `s` and completes it at `r`, bound eligible five-minute outcome tags by `[r − 300 s, s]` before enumerating files. When `r > s` is established and the snapshot contains observations through `s` at most, each such batch can contribute at most one tag. Require dated route and coverage evidence before treating this conditional cap as a property of a station. [Worked bound and boundary check](ROADMAP_NEXT_READINESS.md#portland-hydra-1-receiver-follow-up-and-petticoat-works-yard-screen)

When a release is assembled from finitely many fixed downloads, apply one shared outcome budget to both splits before inspecting the archive. Preserve distinct original observations across overlapping snapshots. Treat each snapshot as carrying at most two tags on a five-minute grid if instantaneous completion is still possible. A download marker left after consolidation leaves the first complete receipt and ledger coverage unresolved. [CLI usage](TOOLS.md#independent-source-screening) · [Worked download-count bound](ROADMAP_NEXT_READINESS.md#kenya-rainfall-receipt-and-refugio-rg202-screen)

When all possible snapshot timings are available, merge eligible outcome tag windows across routes before counting. A mirror or retry can improve availability for a tag once. It cannot add a second arrival for the same original outcome. An incomplete route inventory leaves other outcome tags possible. [Finite snapshot verification](ROADMAP_NEXT_READINESS.md#outcome-snapshot-union-and-clarksville-source-screen)

| Decision | Evidence needed to advance | When evidence falls short |
| --- | --- | --- |
| Can the decision use the record? | One native series, original UTC tags, validity at cutoff, a sample ID stable across retries, dated source and pre-merge receiver logs, clock correlation and path coverage. Separate observation loss from transfer interruption. | Exclude a provably late path. Hold unknown cases and record what would resolve them. Reopen an earlier candidate only on new evidence. |
| Can development alone support the task? | Separate export, independent lineage, 270 outer UTC dates, 180 valid fit dates and 70,212 development arrivals. Require exact `t+300s` observation, complete valid receipt by `t+600s`, expiry inside the split and 60-second spacing. | Apply documented upper bounds as soon as available. Stop on an impossible gate. An optimistic ceiling leaves support unverified. [Fixed gates](ROADMAP_NEXT_READINESS.md#applying-the-fixed-numeric-gates-to-development-capacity) |
| Can history distinguish outcomes? | Preregister a bounded development-only support audit. Require each class on ≥500 cases over ≥20 fit dates and ≥200 cases over ≥10 confirmation dates, plus all registered exact-state, context and opposing eight-event history checks. | Stop on inadequate support. Keep test periods sealed, earlier negative results and the failed reproduction on record. [Source and cue controls](ROADMAP_NEXT_READINESS.md#universal-brain-model-source-and-control-review) |

🟢 [Done] The [offline manifest CLI](TOOLS.md#independent-source-screening) checks lineage, split boundaries, cadence, receipt bounds, snapshots, batches and placement changes. An excluded path rules out that route under the supplied assumptions. A missing bound or a surviving ceiling still requires direct evidence. [Verification history](ROADMAP_SOURCE_HISTORY.md#development-capacity-tools-and-worked-decisions)

🟢 [Done] The manifest CLI counts full eight-record histories with `--require-full-history`. The upper bound uses one fixed cadence and phase throughout the required tags, excludes certified native-tag gaps and applies receipt bounds to the current and outcome tags. The saved Austin 35 and Plegma scenarios reproduce 525,580 and 525,578 cutoffs. Bilje's one-minute grid yields zero for credit to all eight. [CLI usage](TOOLS.md#independent-source-screening)

日本語　固定格子と目録から、履歴8件すべてを直接更新できる開発期間の上限をCLIで計算できるようにした。既存のAustin 35とPlegmaの仮定付き上限を再現した。実際の受信・有効性・両クラス・対照履歴は引き続き確認が必要で、負の結果とテスト封印を維持する。

简体中文　CLI现可用固定网格和目录计算八条历史均可直接更新的开发期上限。已重现Austin 35和Plegma在既有假设下的上限。实际接收、有效性、两类及对照历史仍需验证，保留阴性结果和测试封存。

🟢 [Done] Apply optional receipt bounds to the earlier seven tags in the full-history manifest. Catalogue availability alone can admit a window after a transfer interruption even if one of its history records is still in backfill. Each bound is compared with the prediction cutoff. Equality is eligible and unknown spans remain optimistic. A synthetic backfill reduces the fit ceiling from seven cutoffs to four. Direct enumeration matched 2,304 split and placement comparisons, and eight saved metadata-only reports matched exactly. Use the paired-ledger witness for actual complete receipt and validity. Independent task qualification, the earlier negative results and test seals retain their existing decisions. [CLI contract](TOOLS.md#independent-source-screening)

日本語　履歴8件の上限計算に過去7件の完全受信時刻の下限を追加した。中断後の遅延分を想定した合成例では、締切に間に合い得る窓が7件から4件になった。締切ちょうどは含め、根拠がない区間は上限計算上で即時受信を仮定する。独立課題の成立確認、既存の負の結果とテスト封印を維持する。

简体中文　八条历史的上限计算支持前七条记录的完整接收时间下界。模拟传输中断后补传时，仍可能按时接收的窗口由七个降至四个。恰好在截止时间可用的记录仍计入，缺少证据的区间沿用即时接收假设。保留独立任务的资格要求、既有阴性结果与测试封存。

🟢 [Done] The fixed-grid paired-ledger CLI reports deadline compatibility and first-complete-receipt attribution separately. A covered timely copy may coexist with an unresolved first path or a tie. The report lists missing source tags and unattributed original IDs. Use it on a development-only metadata witness once a candidate has a documented original-ID crosswalk and receiver coverage. A passing witness checks one window. Independent task qualification still needs duration, volume, class and opposing-history support. [First-receipt review](R2_PAIRED_LEDGER_PREFLIGHT.md#source-review-with-first-complete-receipt)

🟢 [Done] The same CLI now evaluates resolved originals even when another source slot is unknown. A documented late or missing transfer remains visible and makes the window incompatible. The partial witness leaves unjoined slots unknown and preserves the receipt deadlines by role. The DARW witness still has nine unknown slots. [Partial-ledger regression](R2_PAIRED_LEDGER_PREFLIGHT.md#partial-ledger-evidence)

🟢 [Done] Validate receiver metadata and original-ID consistency before trusting a partially joined window. A certified capture gap paired with a receiver copy now rejects the witness even if the UTC slot is unresolved. A valid witness with incomplete evidence still reports unknown. [Consistency regression](R2_PAIRED_LEDGER_PREFLIGHT.md#consistency-before-assigning-utc-slots)

🟢 [Done] Reject same-ID copies whose bounds place value or validity entirely before the earliest possible observation, even for unresolved or unselected source tags. Check each component using the receipt clock bounds. Confirmed six synthetic contradictions and CLI refusal, with equality or unknown endpoints remaining unresolved. This strengthens source screening while preserving the independent-task, support and test gates. [Clock-bound regression](R2_PAIRED_LEDGER_PREFLIGHT.md#compare-receipt-bounds-without-a-resolved-slot)

🟢 [Done] The paired-ledger CLI can explain each listed receiver's deadline check, first-receipt bounds and local first copy by original ID. Use `--explain-receivers` to locate late, missing or unverified paths and see whether the input declares a complete roster. The aggregate verdicts and default report schema are preserved. Apply the detailed report to a PTBB development witness once source and receiver records can be joined. [Receiver evidence and regression](R2_PAIRED_LEDGER_PREFLIGHT.md#explain-each-listed-receiver)

⭕️ [Pending] After qualification, preregister a single branch-local delayed eligibility comparison. Fix routing, shared input, delivery and state budgets. Compare intact, disabled and permuted eligibility with strong current-state and sufficient-history controls, matching positive actual changed writes. Require agreement with the equation-matched event-driven scalar for correctness. Keep new resource work on hold until independent usefulness, causal benefit and a decision-changing cost question are established. [Control contract](R2_LOCAL_CREDIT_CONTRACT.md) · [Resource decision](R2_MECHANISM_DECISION_GATE.md)

Autobot dashboard verification and the publisher pilot have their own operational milestones. Their results cover monitoring and delivery reliability. [Autobot roadmap](../bot/ROADMAP.md) · [Pilot readiness](ROADMAP_NEXT_READINESS.md#live-pilot-acceptance-procedure)

🔴 [Later] Use the RISA and knowledge-server cache experiments to define the exact-reuse comparison after an independent task qualifies. Compare uncached, second-use admission and a higher threshold before eviction under identical requests and state. Include cold recovery, invalidation on changed dependencies and measured full-path cost. [Cache evidence and adoption conditions](ROADMAP_NEXT_READINESS.md#exact-reuse-evidence)

日本語　ファイル目録を精査する前に、実機の元時刻、締切までに利用できる値と有効性、経路別の初回完全受信を同じ原記録IDで照合する。台帳検査は一部の原記録が未確定でも、照合済みの記録で確定した期限超過や転送欠落を報告する。UTC時刻が未確定でも、同じ原記録IDで取得なしと受信コピーが矛盾すれば入力を拒否する。独立課題を優先し、開発期間だけで同じ現在状態と文脈でも履歴により未来を識別できるかを確かめる。成立後に枝ごとの遅延適格性を対照群と比較する。SNN固有の予測効果と省エネルギー性は未確認。

简体中文　在详细列举文件前，按同一原始记录标识核实现场设备原始时间、截止时可用的值与有效性，以及各路径首次完整接收。部分原始记录未知时，台账核验仍报告已关联记录中确认的逾期或传输缺失。即使UTC时刻未确认，若同一原始记录ID的未采集证据与接收副本矛盾，也拒绝输入。优先验证独立任务，并在开发期检查当前状态及上下文相同时，不同历史能否区分未来结果。随后比较分支局部延迟资格迹及其对照。SNN特有的预测收益和节能效果仍待验证。

## Later research

1. 🔴 [Later] Compare bounded local representations at equal total byte budgets, including indexes, decoding, residuals and rare-route retention. [Lossless local count storage](#lossless-local-count-storage) · [Early route selection](#early-route-selection) · [LittleBit design reference](SPARSE_PREDICTIVE_FACTORIZATION.md#littlebit-design-reference)
2. 🔴 [Later] Evaluate exact reuse of local readouts when their dependencies are unchanged, after the independent-task and causal gates pass. [Evaluation contract](#local-readout-reuse)
3. 🔴 [Later] Evaluate bounded inference escalation and event-triggered revalidation after the independent-task and causal gates pass. [Escalation contract](#bounded-inference-escalation) · [Revalidation comparison](#event-triggered-revalidation) · [Shared constraints and goal revisions](#verify-local-proposals-against-versioned-goals)
4. 🔴 [Later] Evaluate local repair with explicit constraints and a bounded stopping rule. [Evaluation design](#local-constraint-repair)
5. 🔴 [Later] Compare targeted local-state edits on isolated copies. [Evaluation design](#local-state-edit-evaluation)
6. 🔴 [Later] Test whether recall survives clearing transient state and subsequent interference. [Paired recall diagnostic](#recall-after-clearing-short-term-state)
7. 🔴 [Later] Test fixed sparse recurrent dynamics with a local readout, then evaluate relative phase as a separate branch-local learning signal if the recurrent comparison warrants it. [Evaluation design](#fixed-recurrent-dynamics-with-a-local-readout)
8. 🔴 [Later] Test whether local factors learned on known event rules generalize to withheld combinations of those rules. [Evaluation design](#generalization-to-new-combinations-of-event-rules)
9. 🔴 [Later] Test whether a fixed local rule set can compose answers from changing external facts within a bounded evidence budget. [Evaluation design](#compose-answers-from-verified-external-facts)
10. 🔴 [Later] Test cutoff-aware retrieval from summarized histories and whether learned regularities survive removing selected episodes from active memory. [History retrieval](#recover-original-evidence-from-history-summaries) · [Episode retention](#test-learned-regularities-after-episode-eviction)

### Timing and delayed branch credit

Independent delayed-outcome task qualification comes first. Prefer public source metadata that documents both event timing and coverage of the outcome window. The archived BPI 2012 result shows why irregular timing alone is insufficient evidence for an SNN effect. Timing helped that task and the event-driven scalar reproduced the neuron results exactly. SHD and SSC provide spikes encoded from audio and utterance labels. Keep them as separate timing-classification benchmarks with their published splits. [BPI 2012 final gate](R2_BPI2012_HYBRID_FINAL.md) · [SHD and SSC producer documentation](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/)

🔴 [Later] For the already selected branch-local delayed eligibility candidate, consider a bounded tag generated from a fixed local coincidence window before the outcome is known. Bind the tag to the branch and receipt, and fix its expiry. The existing delivery path can use a matching live tag to assign a local update when the outcome arrives. Preregister the window, capacity, expiry and overflow behavior. Compare intact, disabled and permuted tags under fixed routing. Include a strong current-state control, a non-spiking sufficient-history control with access to the same precise timing, and an event-driven scalar emulator of the same rule for deterministic parity. Match actual changed writes and account for pending tags, idle periods, delivery and expiry. Judge whether the tag helps where order or spacing differs at the same current state. [Local credit contract](R2_LOCAL_CREDIT_CONTRACT.md) · [Resource decision](R2_MECHANISM_DECISION_GATE.md)

Phase 33 already exercised local coincidence and structured branches on designed fixtures. Consider learned delays or prediction-error-based tag selection as separate interventions after a fixed-window comparison on a qualifying task. Preserve the recorded negative results and sealed periods. Treat bit packing and contiguous queues as shared CPU implementation options subject to the existing resource gate. [Phase 33 results](ROADMAP_NEXT_LEVEL_HISTORY.md#phase-33-structured-edge-microcircuits)

日本語　元時刻と稼働記録がそろい、無イベントと欠測を判別できる非同期系列を優先する。独立課題の成立後、固定時間窓の枝局所タグが遅延結果の信用割り当てに寄与するか、同じ時間情報を使うスカラー対照と検証する。

简体中文　优先筛查保留原始事件时间和运行记录、可区分静默与缺测的异步序列。独立任务成立后，再用拥有相同时间信息的标量对照，检验固定时间窗的分支局部标签能否改善延迟信用分配。

#### Fixed recurrent dynamics with a local readout

🔴 [Later] Use the reservoir principle of fixed recurrent dynamics and a trainable readout as a design reference. After independent-task qualification and the registered delayed credit comparison, preregister a CPU-only sparse circuit with fixed recurrent weights and the existing branch-local count readout. Separate transient recurrent state from learned readout state. Freeze topology, seed, state budget, and reset and gap handling. Compare recurrence enabled and disabled with the same input projection, and include the strong current-state and bounded sufficient-history controls. Run same-role event-driven scalar counterparts with the same inputs, timing, resource limits and delayed-outcome rules. [Maass, Natschläger and Markram, 2002](https://pubmed.ncbi.nlm.nih.gov/12433288/) · [Local credit contract](R2_LOCAL_CREDIT_CONTRACT.md)

Compare histories with different futures at the same exact current state and observable context. Report both-class support, delayed prediction error and history retention. Use independently implemented event-driven scalar counterparts for the enabled and disabled roles, with the same inputs, topology for that role, event ordering, resets, arithmetic order and causal visibility. Compare receipt-time predictions and committed readout states within each equivalent role before interpreting differences across roles. A gain reproduced by the scalar counterpart supports the shared dynamics. [Independent scalar evidence](SPARSE_ROUTE_MULTICYCLE_COMPARISON.md)

Freeze the eligible receipt IDs, delivery order, number and roles of allocated update slots, and common readout rule before scoring. Give each arm the same observer fields, history availability, delayed outcomes, expiry and state budget. On each eligible delivery, use the prediction captured at receipt. Derive actual changed learning fields from the committed before/after values and log the original receipt ID, slot role and field. Require the same positive number of actual route updates and changed learning fields for each matched delivery, with identical counts for paired streams at every checkpoint. Counts of eligible proposals, repeated delivery, no-ops, aborted writes and transient recurrent changes are separate diagnostics. If saturation, missing state or differing writes break parity, record the mismatch and keep that registered comparison unresolved. No outcome-based rescheduling or padding is permitted. Keep recurrent weights fixed and separately account for fan-out, transient state, shared observation, pending receipts and expiry. On frozen evaluation streams, require zero learning writes in every arm. Preserve the existing thresholds, negative results and test seals. [Fixed-allocation precedent](SPARSE_ROUTE_FIXED_ALLOCATION_CONTRACT.md)

If the comparison supports a contribution from recurrent state, preregister a separate test of an event-triggered relative-phase eligibility tag. Hold the readout and delivery rules fixed. Compare it with the fixed coincidence tag and a within-context phase permutation that preserves event timestamps and marginal phase frequencies. Keep phase state and decay bounded, count the cost of maintaining them, and report results for irregular timing separately when the development data support it. Delayed local error remains available under the branch-local contract.

日本語　独立課題の成立確認と既定の遅延信用割り当て比較を優先する。その後、固定重みの疎な再帰回路と枝局所カウント読み出しを、再帰無効・現在状態のみ・十分な履歴を使う対照と比較する。再帰の有効・無効それぞれに独立実装のイベント駆動スカラー対照を置き、同じ受信情報・処理順・遅延結果・期限を適用する。配送ごとに確定した経路更新数と変更フィールド数を照合し、差異があれば未判定とする。評価区間は全方式で学習更新をゼロとする。再帰状態が寄与した場合に限り相対位相のタグを別途検証する。既存の閾値・負の結果・テスト封印を維持する。

简体中文　优先确认独立任务成立并完成已登记的延迟信用分配比较。随后比较固定权重的稀疏循环回路与分支局部计数读出，并加入禁用循环、仅用当前状态和使用充分历史的对照。循环开启和关闭各配一个独立实现的事件驱动标量对照，统一接收信息、处理顺序、延迟结果与到期规则。按每次投递核对已提交的路径更新数与变化字段数，出现差异时保留未判定状态。冻结评估阶段各组学习更新为零。只有循环状态显示贡献后，才另行检验相对相位标签。保留现有阈值、负面结果和测试封存。

### History beyond shared context

🔴 [Later] Adopt the same-system control from *Platonic Reasoning* as a design reference for the next separately registered delayed-outcome comparison. The paper fits a map from a frozen encoder using a small number of pairs. In its 10-pair comparison, random descriptions of the correct system scored 77.3 versus 66.2 for the mapped reader on the overall simulation questions. On the subset asking what happens next in a single run, where the map correctly identified the system, the mapped reader scored 26.3 versus 21.8. These are language-answer scores. They motivate testing within a shared context before attributing an aggregate gain to an individual history. [Balestriero and LeCun, §4.3 and Table 9](https://arxiv.org/html/2611.41696v1)

- Freeze the input representation on development data. Group eligible comparisons by the unchanged exact current state and any preregistered context already observable at the cutoff, such as time of day or a documented operating mode. Use only context with a defensible role independent of the history under test. For registered contrasting histories, report how often the frozen representation preserves a distinction. Identical complete inputs to a frozen deterministic readout give identical predictions. Distinct representations establish only that the readout could distinguish the inputs.
- Use the strongest current-state control with access to the same context. On the subset with a valid match, compare each readout on its original history and a history swapped within the same group. Freeze the matching rule on development data and select swaps without outcome access. Use donor histories already available by the recipient's cutoff and from the same split. Feed relative timing to the frozen diagnostic while preserving the recipient's current state, receipt identity, cutoff, outcome and expiry. Record the eligible and matched denominators, both-class support and missing matches, alongside the full comparison. If little evidence survives matching, keep the history contribution unresolved.
- Apply the same diagnostic to the bounded non-spiking history control and the event-driven scalar emulator. Treat swaps as read-only probes of frozen inputs and state. Keep them out of training and actual changed-write totals. A swap sensitivity result concerns the information the readout uses. The existing intact, disabled and permuted eligibility comparison still tests delayed credit assignment. Qualifying a fresh independent task remains the first priority. Preserve the existing budgets, thresholds, negative results and test seals. [Local credit contract](R2_LOCAL_CREDIT_CONTRACT.md) · [Existing bounded temporal references](../src/sara_engine/evaluation/temporal_capability_boundary.py)

日本語　論文の同一システム対照を採用し、同じ現在状態と観測時点で既知の文脈の中で、履歴が固定表現に残るか、履歴の交換が予測に影響するかを検証候補にする。組み合わせは開発データで規則を固定し、結果を参照せず選ぶ。スカラー対照にも適用し、独立課題の成立確認を優先する。既存の判定条件・負の結果・テスト封印を維持する。

简体中文　采用论文中的同系统对照作为设计参考，在当前状态和观测时已知的上下文相同的情况下，检查冻结表示是否保留历史差异，以及交换历史是否影响预测。在开发数据上固定匹配规则，选择匹配时不访问结果。标量对照采用同一诊断，优先确认独立任务成立，保留现有判定条件、负面结果和测试封存。

#### Which observations support the same cross-modal relation?

Balestriero and LeCun show how two transformations of one observation can preserve incidental details that a second observation of the same scene would vary. Their representation result assumes a shared positive-pair distribution and uniqueness up to rotation in an idealized setting. SARA takes the pairing question as a design reference. The paper's alignment scores do not establish a gain in delayed prediction or energy efficiency. [Paper, §§2–3 and limitations](https://arxiv.org/pdf/2610.39302)

**Offline check fixed before implementation.** Use only hand-written evidence and the existing Phase 23 fixtures. In the bounded hypothesis ledger, require at least two observed, labelled modalities supporting the claim. Reject a source reference shared across modalities, even if another reference is unique. A revision reusing any verified reference must add no support or consume another slot. Test with the observation threshold above the source threshold. Keep the duplicate and relabelled-source checks, allow disjoint observations, and preserve contradiction freezes. Check only the references and labels bound to the receipt. Distinct references alone cannot establish independent acquisition.

🟢 [Done] The [hypothesis ledger](../src/sara_engine/multimodal/relation_hypothesis.py) now rejects reused references within a pair and across positive observations of the same claim. Two disjoint observations in one session count as two observations from one source. Contradictions still freeze the hypothesis. All 17 [ledger tests](../tests/test_cross_modal_relation_hypothesis.py) pass and run in research CI. Callers must give derivatives the original reference. Aliases with different IDs remain unresolved. This check grants no durable write or runtime authorization.

🔴 [Later] After independent task qualification, preregister a two-stream comparison. Pair separate observations of the same event using cutoff-known provenance. Compare against two transformations of one observation and the best individual stream on the same eligible events. Keep different histories with identical current state and context as contrasts. Never select pairs using delayed outcomes. Match actual local writes, delays and inputs across spiking and event-driven scalar arms. [Source and cue controls](ROADMAP_NEXT_READINESS.md#universal-brain-model-source-and-control-review)

日本語　同じ原記録の変換や改訂で仮説の支持が増えないよう、複数入力の台帳で参照の重複を検査する。異なるIDを持つ同一記録の検出には別途由来の確認が必要。独立課題の成立を優先し、将来は同一事象の別観測、単一観測の2変換、最良の単独入力を同じ事例で比較する。実更新回数と遅延をスカラー対照と揃え、既存の負の結果とテスト封印を維持する。

简体中文　核查跨模态假设台账中的重复引用，防止同一原始记录的变换或修订增加支持次数。同一记录使用不同标识时仍需核查来源。优先确认独立任务成立，后续在相同事件上比较同一事件的不同观测、单次观测的两种变换和最佳单一输入。与事件驱动标量对照匹配实际更新次数及延迟，保留既有负面结果和测试封存。

#### Outcome-preserving changes to incidental cues

🔴 [Later] StepJEPA's audit found that moving irrelevant branches in an earlier synthetic deduction generator sharply reduced several baselines' accuracy even though the correct answers stayed the same. Add this check to a future preregistered development-only synthetic control for the existing history comparison. Change one incidental cue, such as the position of an irrelevant event within the history, while keeping the exact current state, cutoff-known context, relevant history and delayed outcome fixed. Verify outcome invariance independently of the learner using the generator's rule. Balance the cue assignments across both classes and preserve the registered timing, history length and support requirements. [StepJEPA v3, Appendix F](https://arxiv.org/html/2611.40377v3)

Compare frozen predictions and abstentions on each original and modified pair, then report these alongside the existing matched-history swaps that test sensitivity to relevant history. Give the event-driven scalar control the same inputs and conditions, and match actual local writes in the parent learning comparison. Use the diagnostic to flag possible cue dependence before interpreting synthetic gains. Qualifying the independent delayed-outcome task remains first. Preserve earlier negative results and all test seals.

日本語　結果を変えない無関係な手掛かりだけを変え、予測や保留が動くかを開発用の合成対照で調べる。結果が変わらないことは生成規則で独立に確認し、両クラスで手掛かりを均衡させる。関係する履歴の交換とは別に報告し、イベント駆動スカラー対照にも同じ条件を適用する。独立課題を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文　在开发期的合成对照中，只改变不影响结果的无关线索，检查预测或暂不作答是否变化。用生成规则独立确认结果不变，并在两个类别中平衡线索分配。与交换相关历史的结果分别报告，事件驱动标量对照采用相同条件。优先确认独立任务成立，保留既有负面结果与测试封存。

#### Hand-built reference for branch-local interventions

🔴 [Later] Adopt traceable, hand-specified circuits and activation replacement as design references from Vals AI's *A Language Model Built by Hand*. The author reports that replacing all intermediate channels except channel 28 preserved next-byte predictions on two passages. The architecture still executes all 1,024 layers for each token, and designers received repeated aggregate feedback from the same hidden tests. Use the intervention idea to test a specific dependency under a frozen contract. Treat the reported passage result as local to its two probes and keep any final checks sealed through design. [Vals AI report, probing and channel replacement](https://www.vals.ai/research/hand-built-language-model#what-this-is-not)

After the independent-task gate, preregister a small deterministic synthetic reference circuit for one named branch eligibility rule. Freeze an integer state-transition specification, an independently derived expected trace and a bounded set of fresh cue and history variations. At one named boundary, change only the branch eligibility in an isolated read-only copy, and check the resulting local update proposal at delayed delivery. Include the unchanged reference, a replacement of unrelated state with an unchanged expected proposal, and a replacement of the relevant eligibility state with a specified changed proposal. Compare exact changed fields and unaffected routes with an event-driven scalar implementation under the same observer, timing and state budgets. Keep these probes out of live state and write totals, and preserve matched actual updates in the parent learning comparison. Use mismatches to locate the failing boundary. Independent task qualification, prior negative results and test seals remain binding. [Branch-local credit contract](R2_LOCAL_CREDIT_CONTRACT.md)

日本語　手作業で定義した小さな参照回路を将来の検証対象にする。独立課題の成立後、整数状態の遷移規則と期待トレースを事前に固定する。読み取り専用の複製で、枝の適格性または無関係な状態を一つだけ置き換え、遅延結果の配送時に提案される更新と影響を受けない経路をイベント駆動スカラー対照と照合する。既存の負の結果・テスト封印・実更新数の条件を維持する。

简体中文　将手工定义的小型参考电路列为后续验证对象。独立任务通过后，预先固定整数状态转换规则和预期轨迹。在只读副本中单独替换分支资格状态或无关状态，与事件驱动标量对照核对延迟结果到达时的更新提案及未受影响的路径。保留既有负面结果、测试封存及实际更新次数要求。

#### Order-sensitive state tracking

Peng et al. compare cumulative multiplication in order-sensitive and commutative groups. Their RWKV-7 results motivate a test for state tracking under reordered events. The paper evaluates a matrix-valued recurrence with trained parameters, while the SARA diagnostic uses integer event symbols and ordered scalar transitions. The paper's performance figures apply to its own models and hardware. [RWKV-7, §§4.1, 7.6 and 8](https://arxiv.org/html/2503.14456v2#S7.SS6)

🟢 [Done] Verified a two-history synthetic witness with the existing temporal information observer. `ABABBA` and `ABBABA` end at the same query with the same event counts, adjacent-pair counts and two-event suffix. They produce identical TI1 bytes and identical readout values. Starting at point 0, the ordered composition of a swap `A` and a three-cycle `B` reaches points 0 and 2 respectively, giving opposite labels for “ends at 2.” Under the commutative control on integers modulo six, add 3 for `A` and 2 for `B`. Both histories then end at 3. The witness checks representation and oracle behavior directly. [Regression test](../tests/test_temporal_information.py) · [Earlier order-shuffle failure](EVENT_UNIT_CAUSAL_ISOLATION.md#beyond-pair-development-result--2026-09-16)

🔴 [Later] Use this contrast when designing a separately registered synthetic order diagnostic. Match the current observable input, context, event counts, adjacent-pair counts, suffix and event-time slots before testing order. Require both classes for the matched noncommutative histories and a commutative control with the same event vocabulary and group size. Include a current-state control, a bounded ordered scalar transition reference and the existing same-rule event-driven scalar control. Keep the oracle state outside learner inputs. For learned comparisons, freeze allocation and match actual local writes, delayed delivery and state budgets. Give the scalar control the same observations. Treat representation collisions, failure to learn an available distinction and causal effects of spikes as separate outcomes. Independent task qualification remains first. Keep earlier negative results, fixed thresholds and test seals.

日本語　RWKV-7の順序で結果が変わる状態追跡を検証設計に採用した。件数・隣接ペア・末尾が一致する2履歴で、既存の時間表現と読み出しが一致し、整数で順に状態を更新する参照計算では結果が分かれることを確認した。独立課題を最優先とし、将来は同じ入力・実更新回数・遅延条件のスカラー対照と比較する。既存の負の結果とテスト封印を維持する。

简体中文　将 RWKV-7 的顺序敏感状态跟踪用作评估设计参考。两条历史的事件计数、相邻事件对计数和后缀均相同，现有时间表示及读出也一致，但按顺序更新整数状态的参考计算得到不同结果。独立任务资格仍优先，后续比较使用相同输入、实际更新次数及延迟条件的标量对照。保留既有负面结果与测试封存。

#### Generalization to new combinations of event rules

TensorAxiom varies its governing equations separately from geometry and dynamics during pretraining, then fine-tunes the shared model separately for each task with a selected equation token. For SARA, use the separation of these axes to design a test of whether a local factor can be reused when familiar event rules occur together in a new way. [TensorWorld, sections 3.2–3.3](https://research.tensorworld.com/blog/tensoraxiom)

🔴 [Later] After independent-task qualification and the registered causal comparison, preregister a small CPU-only development benchmark. Use a fixed set of local event-transition rules and freeze the generator, independent reference calculation, and split by whole ordered rule combinations. Give training support to each constituent rule in the positions it will occupy. Withhold every instance of the selected combinations, including repetitions under other seeds or start states. Compare seen combinations under new observation conditions with withheld combinations under matched conditions. Check both classes and pair histories with different futures at the same exact current state and cutoff-known context. Keep rule identities and combination IDs with the evaluator. Deliver outcomes only through the delayed feedback channel. Record the number of distinct combinations and contrasting histories separately from the number of draws. [Existing factorization results and design](SPARSE_PREDICTIVE_FACTORIZATION.md#remaining-anonymous-factor-study-before-integration)

Compare the factorized readout with a capacity-matched single-factor predictor, a sufficient-history non-spiking control and a same-rule event-driven scalar counterpart. Preregister a factor reset or permutation control to check whether learned local state contributed to any gain. Match observable inputs, state budgets, delayed delivery and actual changed local writes in training. Freeze all readouts during evaluation. Report delayed prediction error per combination, including failures and abstention. Use any result to assess this synthetic transfer hypothesis. Independent usefulness and spike-specific effects retain their existing gates, and previous negative results and test seals stay in force.

日本語　TensorAxiomを参考に、観測条件の変化とイベント規則の組み合わせの変化を分けて検証する。独立課題の成立と既定の因果比較の後、各規則を訓練で提示し、選んだ組み合わせは順序ごと訓練から除外する。同じ現在状態・文脈で異なる未来を持つ履歴を揃え、単一因子・十分な履歴・同じ規則のイベント駆動スカラーと比較する。状態量・遅延配送・実更新回数を揃え、評価時は学習を止める。組み合わせ別の誤差・失敗・保留を報告し、既存の負の結果とテスト封印を維持する。

简体中文　参考 TensorAxiom，将观测条件的变化与事件规则组合的变化分开检验。独立任务成立并完成既定因果对照后，训练中覆盖每条规则，完整留出选定的有序组合。在相同当前状态和上下文下配对未来不同的历史，并与单因子、充分历史及同规则的事件驱动标量对照比较。统一状态预算、延迟投递和实际更新次数，评估时冻结学习。按组合报告误差、失败和拒答，保留既有阴性结果和测试封存。

#### Where a history distinction disappears

Sun et al. measure sample variation in a JEPA encoder and its association with the projected output separately. Their collapse mechanism depends on batch normalization and their transmission measure captures second-order association. SARA adopts the diagnostic question for a discrete observer. The paper's gradient loss, whitening and robot-control results stay specific to its setting. [SADL v1, §§3–5](https://arxiv.org/html/2611.21596v1#S3)

**Offline protocol v1, fixed before implementation.** Use only the existing first-cue fixtures and the [ordered transition rule above](#order-sensitive-state-tracking). Compare exact paired signatures at the input, the TI1 packet and the projected channels. Count separately where the packet collides, where distinct packets give equal channels, and where the distinction survives both stages. Equal packets producing different channels invalidate this diagnostic. Report the distinct channel signatures across the whole population alongside the paired counts. Keep a zero denominator explicit.

- Retain all 102 original first-cue pairs as interface controls. The full projection must preserve each difference. Suppressing the first-position channels must lose each difference after the packet.
- Enumerate all 256 eight-symbol binary histories with a common terminal query (route 2), first gap zero and remaining gaps one. Match by symbol counts, directed adjacent-pair counts and the last two history symbols. Form all unordered pairs within each group before checking the outcome. Use the swap and cycle starting at point zero, with the label “ends at 2” computed outside the observers. Report all matched pairs and the subset with opposite labels. The additive modulo-six control must agree within every group. Compare the bounded order-and-gap reference, TI1 and its full and first-position-masked channels. The mask removes channels with index divisible by three as in the [existing ablation](../src/sara_engine/evaluation/shared_observer_learning.py). Keep all counts descriptive since pairs reuse histories.

Keep this check outside learning, prediction scoring and runtime. The observer is shared by the event-driven scalar and spiking arms. Any future learned comparison requires the same inputs, frozen matching, actual changed writes, routing, delay and state budgets across arms. Independent task qualification stays first. Preserve the original negative results, failed reproduction and sealed periods.

🟢 [Done] The 256 histories produced 256 distinct order-and-gap records, 168 TI1 packets, 168 full channel signatures and 58 masked signatures. Matching yielded 88 groups and 404 pairs. The additive control agreed within every group. A separate enumeration based on first and last string positions reproduced the loss counts. [Offline audit](../scripts/eval/temporal_distinction_audit.py) · [Regression tests](../tests/test_temporal_distinction_audit.py)

| Paired histories | Pairs | Lost in TI1 | Additional loss at full projection | Preserved in full | Additional loss with first position hidden | Preserved with mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First-cue controls | 102 | 0 | 0 | 102 | 102 | 0 |
| All matched eight-event pairs | 404 | 82 | 0 | 322 | 186 | 136 |
| Subset with opposite outcomes | 188 | 45 | 0 | 143 | 82 | 61 |

The two projection columns describe alternative paths from the same packets. In the first-cue control, the masked output had 102 distinct signatures across the population while every matched pair collided. For the 45 opposing pairs already identical at TI1, a deterministic readout with only those channels cannot recover the order. For the other 143 pairs the learner's ability to use the difference is open. These counts characterize this finite interface only. Reproduce with `PYTHONPATH=src:. python -B -m scripts.eval.temporal_distinction_audit`.

🔴 [Later] In a separately registered comparison, check which opposing histories a bounded ordered reference can distinguish before changing the local readout. Retain first-position information as a control and include the cost of any extra state in both arms. Keep conditional repair and resource comparisons behind the existing gates.

日本語　SADLを参考に、同じ現在状態で履歴の違いが要約に残るか、読み出しまで届くかを段階別に検証する。既存102組と8イベントの合成履歴全256通りに限定し、結果は観測器に渡さない。独立課題を優先し、イベント駆動スカラー対照にも同じ条件を適用する。

結果が異なる188組のうち45組は要約で同一になり、残る143組の違いは通常の読み出し入力まで届いた。初出位置を隠すとさらに82組の違いが消えた。既存102組では初出位置を隠した後も全体で102種類の出力がある一方、各組の区別はすべて失われた。学習精度やスパイク固有の効果は未検証。

简体中文　借鉴SADL的分阶段诊断，在相同当前状态下检查历史差异能否保留在摘要中并传到读出端。仅使用已有102对样例和全部256种八事件合成历史，观测器不接收结果。优先确认独立任务，事件驱动标量对照采用相同条件。

在结果相反的188对中，45对在摘要阶段变得相同，其余143对的差异全部保留到完整读出输入。隐藏首次出现位置后又有82对失去区别。在已有102对样例中，隐藏首次出现位置后总体仍有102种输出，但每对内部的差异全部消失。学习精度与脉冲特有的增益仍待验证。

### Lossless local count storage

🔴 [Later] Mazumder et al. bound operand and accumulator ranges before selecting lower-precision operations that can reconstruct an integer product exactly. Use that range-first principle to design reversible CPU storage for SARA's local counts. The paper's GPU throughput applies to its dense matrix benchmarks. [Mazumder et al., §§III-C, VI and VIII-C](https://arxiv.org/html/2609.37693v1)

Verify the valid count range for each affected route and the intermediate values of its updates before choosing a storage width. The v2 arithmetic audit's maximum of 6,717,440 fits in 23 unsigned bits and applies to that audit. For valid counts beyond the compact range, use the full-width representation. Preserve the allocation flag so that an unallocated key and a key with two zero counts remain distinct. Decode counts exactly before applying the existing binary64 arithmetic and rounding order. Require bitwise parity with full-width storage for receipt-time probabilities and delayed error increments, and exact agreement for decoded state and actual changed writes. Cover width transitions, delayed deliveries and restart recovery. [Local arithmetic specification v2](LOCAL_ARITHMETIC_RECONSTRUCTION.md#local-arithmetic-specification-v2)

Apply the same encoding, range checks and fallback to the event-driven scalar control. Use the same receipts, delayed outcomes and actual changed writes. Include encoding, decoding, range checks, metadata, temporary buffers and fallback in total CPU work and memory. Qualifying the independent delayed-outcome task remains the highest research priority. Evaluate storage costs after the existing causal and resource gates pass. Preserve historical negative results and test seals. [Decision gate](R2_MECHANISM_DECISION_GATE.md) · [Work accounting](R2_EVENT_WORK_ACCOUNTING.md)

日本語　局所カウントと更新途中の値の範囲を確認し、可逆に格納する。復号後は既存のbinary64演算を使い、受信時確率と遅延誤差増分のビット一致を検証する。イベント駆動スカラー対照にも同じ格納方式を適用する。独立課題の成立確認を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文　确认局部计数及更新中间值的范围，再采用可逆存储。解码后沿用现有binary64运算，逐位核对接收时概率和延迟误差增量。事件驱动标量对照采用相同存储方式。优先确认独立任务成立，并保留既有负面结果和测试封存。

### Early route selection

The Lottery Ticket Hypothesis motivates controlling separately for the retained structure and its initial state. In SARA, test whether a bounded early development prefix can identify local routes worth retaining, using only evidence available at the checkpoint. Take the checkpoint after pending outcomes have settled within the registered horizon. Preserve rare routes with insufficient support and evaluate masking before committing any structural deletion. [Frankle and Carbin](https://arxiv.org/abs/1803.03635)

At the same retained byte budget, compare selected routes with retained local state, the same selection with reset local state, a seeded random selection at the same checkpoint, and a sparse-from-start arm. Keep the unpruned run as a quality reference. Use identical follow-up receipts and delayed outcomes. Fix the update allocation in advance and verify actual local writes for the mechanism comparison. If workloads differ in an end-to-end saving comparison, report the write difference separately. Give the event-driven scalar control the same selection opportunity. Measure immediate loss separately from recovery and dependency retention, including rare histories and regime shifts. Include selection, temporary branches, indexes and fallback in total cost.

日本語：初期の開発データだけで残す経路を選び、経路選択と局所状態の保持の効果を分けて比較する将来候補を追加。

简体中文：新增后续候选，仅在开发期早段选择保留路径，分别检验路径选择与局部状态保留的效果。

### Local readout reuse

The referenced computation-reduction proposal motivates reusing a derived local readout while its key, contributing state versions and time-dependent inputs remain equal. Start with a bounded per-route cache for a read-only probability. Recompute on a missing entry, dependency change or uncertain validity. An unchanged input can still coincide with trace decay, a delayed result, expiry or a restored state, so these transitions must be covered by the reuse check. Capture the probability at receipt time and preserve it through delivery.

Require exact output and state parity with the uncached implementation, including delayed results, expiry, recovery and rare-route cases. Apply the same reuse opportunity to the event-driven scalar control and match actual local writes. Account for dependency checks, cache memory, invalidation, fallback and shared event processing using the existing [work accounting contract](R2_EVENT_WORK_ACCOUNTING.md). Attribute a benefit to SNN dynamics only if an advantage survives the matched scalar comparison and the existing causal gate.

Treat error-based omission of local writes as a separate learning intervention. Small errors alone provide insufficient evidence to skip updates that may preserve rare dependencies or aid recovery. Semantic planning and text rendering separation remains outside this route-level comparison.

日本語：依存状態が一致する局所読み出しの再利用を将来候補に追加。遅延結果・期限切れ・復旧を含む完全一致と、同じ再利用を備えたスカラー対照を条件とする。

简体中文：将依赖状态一致时复用局部读出列为后续候选，要求在延迟结果、过期和恢复时完全一致，并采用具备相同复用机制的标量对照。

#### Share immutable observations across local routes

🔴 [Later] WhiteMatter separates shared storage for past representations from the layer-specific information each consumer uses. Its ablation found that one common mixture with 16 projections performed worse than four distinct mixtures. In the 1.3B GPU experiment, decoding used 39.4% less peak device memory and prefill throughput was 31% of the standard Transformer baseline. Use this as a design reference for preserving specialized readouts and accounting for the work of maintaining shared data. [Zhang and Ren, §§3.1, 4.4 and 5](https://arxiv.org/html/2608.18486v2)

- First trace the existing shared observer and route consumers for duplicated immutable observation fields within a single deployed arm. If there is a duplicate, compare the existing path with one shared snapshot of those fields and bounded references from the routes that use it. Require the same receipt cutoff, observation identity, schema and source versions. Keep each route's key, local counts, eligibility and receipt-time probability independently bound. Preregister reference capacity, lifetime and fallback to the existing path when identity, validity or availability is uncertain. [Shared observer accounting](R2_EVENT_WORK_ACCOUNTING.md#fair-accounting-and-limits) · [Delayed credit contract](R2_LOCAL_CREDIT_CONTRACT.md)
- Require bitwise parity for receipt-time probabilities and delayed error increments, and exact agreement on changed writes and terminal receipt states. Cover snapshots with equal values from different receipts, distinct route histories, expiry in one route while another still needs the snapshot, and restart. Apply the same sharing rules and budgets to the event-driven scalar control, with the same inputs, actual local writes and delayed delivery. Account for snapshot creation, lookup, references, retained data, reclamation, recovery and fallback. Charge each arm its full deployed cost. Independent-task qualification comes first. Keep the existing causal and resource gates, negative results and test seals.

日本語　WhiteMatterを参考に、単一の実行内で複数の経路が同じ観測データを重複保持している箇所を確認し、該当箇所だけ読み取り専用の共有候補とする。受信締切・観測ID・版を照合し、経路ごとの局所状態と受信時確率は個別に保持する。期限切れと復旧を含めて確率・誤差増分のビット一致と実更新回数の一致を検証し、イベント駆動スカラー対照にも同じ条件を適用する。独立課題の成立確認を最優先とし、既存の判定条件・負の結果・テスト封印を維持する。

简体中文　参考 WhiteMatter，先确认单次运行中不同路径是否重复保留同一观测，仅将有重复的观测列为只读共享候选。核对接收截止时间、观测标识和版本，分别保留各路径的局部状态与接收时概率。在过期与恢复等情形下，逐位核对概率和误差增量并验证实际更新次数一致，事件驱动标量对照采用同样条件。优先确认独立任务成立，保留现有判定条件、负面结果和测试封存。

### Bounded inference escalation

🔴 [Later] Jelinčič et al. use successive sparse, locally connected stages for denoising. Use staged local processing as a design reference for SARA's conditional readout. The paper's energy estimate is for specialized hardware on binarized Fashion-MNIST. [Jelinčič et al.](https://www.nature.com/articles/s44335-026-00075-3)

Chen et al.'s *Training-Free Looped Transformers* provides a second design reference. The authors refine inference with bounded, damped iterations on a frozen checkpoint. Undamped repetition can degrade quality, and looping at every decode step raised elapsed time by 21.6% in the reported GSM8K timing run. For SARA, the transferable idea is a bounded extra readout on the same observation, using a fixed state and only information available at the cutoff. [Chen et al., §2 and Appendices G and I](https://arxiv.org/html/2605.23872v1)

Independent-task qualification remains the highest research priority. Evaluate escalation only after the independent-task and causal gates pass. Preserve the recorded negative results and test seals.

Preregister three readout policies on the same eligible receipts and delayed outcomes.

1. **Current state only.** Read the current state without consulting history.
2. **Always consult history.** Use the bounded temporal readout for every eligible receipt.
3. **Consult history only when support is insufficient.** Start with the current-state readout. Consult the same bounded history as policy 2 if the current key is unknown or fails the fixed support rule. Set the rule and quality margins using development data before evaluation.

Apply all three policies to the event-driven scalar control with the same current context, available history, support rule, readout budget, and outcome delivery and expiry conditions. Hold the learning update schedule and receipt lifecycle fixed across policies. Verify equal counts of actual local state changes during learning across compared arms. Evaluate on frozen state with zero learning writes in every policy. Keep the chosen receipt-time prediction fixed through delayed delivery.

Report aggregate quality, performance on receipts that stayed on the current-only path, and performance on rare histories and delayed outcomes. Use the existing work-accounting contract to charge the support check, both reads on fallback, shared event processing and memory. Report fallback frequency and tail latency alongside total work. Evaluate this policy separately from exact reuse before testing their combination. [Work accounting](R2_EVENT_WORK_ACCOUNTING.md)

日本語：Chenらの推論時の限定的な追加計算を設計参考に、現在状態のみ・常に履歴を参照・支持不足時のみ履歴を参照の3方式を比較する。学習時の実際の局所変更回数を揃え、読み出しは状態を固定して検証する。イベント駆動スカラー対照にも同じ入力・判定・予算・配送条件を適用する。独立課題の成立確認を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文：参考 Chen 等人的设计，比较仅读取当前状态、总是读取历史、仅在支持不足时读取历史三种方式。各组训练期间实际改变局部状态的次数相同，读出验证使用冻结状态。事件驱动标量对照使用同样的输入、判定规则、预算、延迟交付和到期条件。优先确认独立任务成立，保留负面结果和测试封存。

#### Select history windows using event counts

🔴 [Later] PHOTON groups adjacent tokens into coarse representations and limits detailed decoding to local windows. Adapt that separation to SARA's CPU event stream after the existing independent-task and causal gates pass. Use counts by event type in bounded, fixed-duration windows to prioritize which original events to read when the current-state support rule calls for history. The paper's GPU benchmarks concern language-model generation. [Ichikawa et al., ACL 2026, §2.1](https://aclanthology.org/2026.acl-long.1778/) · [AgentsPulse overview](https://agentspulse.github.io/tutorials/fujitsu-kozuchi-photon/)

- Preregister the window boundaries, retained history, selection rule and read budget. Use only events and validity information available at the receipt cutoff within the same split. Keep original timestamps and order in the bounded buffer. Treat the counts as a guide to where to read, and preserve the original support and coverage rules. If the selected windows leave the evidence ambiguous, read the remaining history within the registered budget. Abstain if the evidence remains insufficient or unavailable.
- Compare against the same support-gated readout that reads the entire registered history window. Include matched histories with the same current state, context and count summaries but different event order and delayed outcomes. Use the same selection rule, observations, budgets, delivery and expiry conditions in the event-driven scalar control. Match actual local changes during learning and freeze state for the readout comparison. Report skipped reads that change predictions, errors and abstentions by outcome class, and coverage across all eligible receipts. Count summary maintenance, selection, fallback reads and original-event storage in the total cost. Savings shared by the scalar control measure the benefit of selecting history windows.

日本語　PHOTONの粗い表現と詳細処理の分離を参考に、現在状態の支持が足りないとき、固定時間窓ごとのイベント種別カウントで元の履歴の参照先を絞る。元時刻と順序を保持し、判定に必要な証拠が足りなければ予算内で残りの履歴を読み、なお不足する場合は保留する。同じ集計でも順序と遅延結果が異なるケースを含め、全履歴を読む支持不足時の方式と、同じ条件のイベント駆動スカラー対照で比較する。実際の局所変更回数を揃え、見落とし・誤り・保留と、集計維持や元履歴の保持を含む総費用を記録する。独立課題の成立確認を最優先とし、既存の因果判定条件・負の結果・テスト封印を維持する。

简体中文　参考 PHOTON 将粗粒度表示与细节处理分开。当当前状态的支持不足时，用固定时间窗内各类事件的计数确定优先读取的原始历史。保留原始时间戳和顺序，证据不足时在预算内读取剩余历史，仍不足则暂不作答。纳入计数相同但顺序和延迟结果不同的样例，与支持不足时读取完整历史的方式比较，事件驱动标量对照采用相同条件。匹配实际局部状态更改次数，记录漏读、错误、暂不作答，以及维护摘要和保留原始历史的总成本。优先确认独立任务成立，保留现有因果判定条件、负面结果和测试封存。

### Event-triggered revalidation

🔴 [Later] Keep a bounded record of a local decision after returning it, so that a later event can trigger a new decision when the evidence changes. Keep the dependency IDs and versions, the original cutoff and result, and either the unresolved condition or the reason for stopping, such as sufficient support, insufficient support or exhausted budget. Preserve the original receipt-time prediction for delayed evaluation. A new decision has its own input cutoff and receipt ID. Coconut illustrates a separate design choice in which a language model feeds hidden states back through its inference loop. SARA's candidate uses bounded local state and discrete events on the CPU. [Hao et al., Coconut v4](https://arxiv.org/abs/2412.06769v4) · [Existing receipt persistence and replay](SPARSE_ROUTE_DURABLE_COMMIT.md)

- In a small deterministic replay, let two decisions share an event stream and depend on different evidence. Use the existing provenance rules for accepted versions, invalidation, duplicate delivery and expiry. A relevant accepted change may schedule one bounded local recheck. An invalid dependency must immediately suspend use of the old decision. If the recheck cannot finish within its preregistered work and state budgets, record an explicit abstention. Check unchanged dependencies, duplicate deliveries, invalidation without a replacement, and restart with a pending recheck.
- Compare dependency-triggered rechecks with rechecking all live decisions on the same accepted event stream. Use the same readout, cutoff-known information, routing, expiry and work and state budgets, and apply both policies to the event-driven scalar control. Require the same answer or abstention whenever the full recheck fits the budget. After duplicate delivery or restart, verify that the final decisions, consumed IDs and state match the uninterrupted run. Freeze learning for the comparison and count dependency lookup, recheck work, pending state and recovery. Report stale answers, unnecessary rechecks and end-to-end cost. Treat any savings reproduced by the scalar control as a scheduling result.
- Keep independent-task qualification first and register this comparison only after the independent-task and causal gates pass. Preserve prior negative results, test seals and the receipt-time and delayed-outcome contracts.

日本語　回答時の根拠と判断を保持し、依存する証拠に有効な改訂・撤回が届いたときだけ、予算内で再検証する候補を追加した。元の受信時予測は固定し、新しい判断には別の受信IDと締切を使う。全件再検証とイベント駆動スカラー対照で、古い回答、重複・復旧、総処理量を比較する。独立課題の成立確認を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文　保留回答时的依据与决策，在依赖证据收到有效修订或撤回时才进行预算内的复核。原接收时的预测保持固定，新决策使用独立的接收 ID 和截止时间。与全量复核及事件驱动标量对照比较过时回答、重复投递、恢复与总处理量。优先确认独立任务成立，保留既有负面结果和测试封存。

#### Verify local proposals against versioned goals

🟢 [Done] The preregistered CPU-only, read-only replay compared three policies on 16 manually defined events. At the shared six-unit ceiling, full and differential verification matched the 48 literal outcomes and the independent scalar reference with zero false accepts. Local checks alone yielded 13 false accepts, including six shared-limit and three stale-goal decisions. Full and differential checked 48 and 28 slots and spent 96 and 61 logical work units respectively. At the four-unit ceiling, an unaffordable full fallback invalidated previously accepted decisions. Differential produced 15 excess abstentions versus 41 for full verification, with zero false accepts. [Protocol and results](R2_VERSIONED_GOAL_REVALIDATION.md)

🔴 [Later] Extend the fixture contract to plans with shared constraints after independent-task qualification and the registered causal comparison. Retain a bounded, versioned record of the goal, required conditions, shared limits and dependencies. Local processors can propose at each event and bind each proposal to the goal revision and evidence IDs and versions. Change the goal or constraints on an authorized revision. Verify the current goal, evidence and resulting constraints before acceptance. If dependency coverage is uncertain, use a full check within budget or abstain. Reuse the existing plan evaluation and trace verifier for relevant preconditions and final goal checks. [Bounded plan evaluation](../src/sara_engine/agent/bounded_agent_loop.py) · [Plan trace verifier](../src/sara_engine/reasoning/sparse_plan_trace.py)

Keep the local-only and full-verification controls, same-role event-driven scalar and independently specified reference. Preregister the same proposals, cutoff-known evidence and workspace and work limits across comparable arms. Require differential agreement with full verification whenever complete verification fits. Keep the existing negative results and test seals. Full-path resource measurement remains subject to the existing resource gate.

日本語　目的の版と根拠を照合する16イベントの合成履歴を事前登録し、予算6で全件・差分とも48枠でスカラー参照に一致した。局所検証は誤確定13件で、全件・差分はゼロ。全件96単位・差分61単位だった。予算4で依存範囲が不明な場合は旧判定を失効させ、保留した。独立課題の成立を最優先とし、既存の因果判定条件・負の結果・テスト封印を維持する。

简体中文　预注册16个事件的合成历史，核对目标版本和证据。预算6时全量及差分核验在48个位置上均与标量参考一致。仅局部核验误接受13次，全量与差分均为零。全量使用96个工作单位，差分使用61个。预算4且依赖范围不明时使旧判定失效并暂缓。优先确认独立任务成立，保留现有因果判定门槛、负面结果和测试封存。

### Compose answers from verified external facts

Cohen et al.'s KLLM preprint anonymizes named entities during pretraining. At matched model sizes it reports lower closed-book recall and gains on several evidence-conditioned tasks, including less unsupported answering in its fixed search setup. Treat compactness as a separate empirical question. SARA can test the narrower hypothesis that fixed local rules can compose answers from changing facts supplied by a verified registry. Its existing structured question path already checks per-topic evidence and abstains on missing or conflicting support. [KLLM preprint, §§4.2–4.5 and Appendix A](https://arxiv.org/html/2607.12831v1#S4.SS2) · [Existing verified-answer evidence](ROADMAP_HISTORY.md#existing-research-queue)

🔴 [Later] After independent-task qualification and the registered causal comparison, preregister a CPU-only, read-only benchmark with synthetic registries of typed facts and fresh entity IDs. Start with one fixed two-record rule. For example, one fact assigns a device to a site and another gives that site's operating state. Use the same query and core for paired snapshots that replace just one dependency through an accepted revision and reverse the expected answer. Include entity renaming with relations preserved, irrelevant revisions, missing, conflicting, expired and withdrawn records, and an intentionally incomplete retrieval. Freeze expected answers, abstentions and supporting evidence IDs and versions before the comparison. Require both valid dependencies to support each composed answer within the same accepted snapshot.

First supply the same evidence fixtures to the shared verifier to isolate composition. Then reuse the existing bounded retrieval and verification path under the same scope, budgets and expiry rules for each arm. Compare direct verified lookup with bounded composition, and check the composition against an independently implemented event-driven scalar using the same input, rule and workspace limits. Hold all learning writes at zero. Report correct answers, unsupported or stale answers, required abstentions and false abstentions per condition in English, Japanese and Simplified Chinese. Count retrieval misses separately from composition errors. Preregister a fixed search and rule-step budget, with abstention if required support remains unavailable.

Vary external registry size at a fixed core and bounded working set. Apply the existing resource gate before measuring full-path CPU time and total memory at matched answer quality and coverage. Count the registry, index, fetching, verification and temporary work as well as the core. Keep the independent publisher pilot on its own acceptance path, and preserve the existing negative results and test seals.

日本語　変更される事実は版付きの外部知識に保持し、固定した局所ルールで二つの検証済み事実を組み合わせて回答できるかを研究する。同じ質問で根拠を一つだけ改訂して答えが変わるケースと、根拠の不足・矛盾・失効・撤回で保留するケースを用意する。直接検索とイベント駆動スカラー対照を使い、検索の取りこぼしと推論の誤りを分けて集計する。コアを固定して外部知識量を変え、既存の資源判定を通過した後に検索・検証も含む総費用を比較する。独立課題の成立と既定の因果比較を優先し、負の結果とテスト封印を維持する。

简体中文　把会变化的事实保存在外部版本化知识库中，研究固定的局部规则能否组合两条已验证的事实来回答。用相同问题检验单条证据修订是否改变答案，以及证据缺失、冲突、过期或撤回时是否暂不作答。与直接查找和事件驱动标量对照比较，分别统计检索遗漏和推理错误。固定核心并改变外部知识库规模，通过现有资源门槛后再比较包含检索及验证的总成本。优先确认独立任务并完成既定因果对照，保留负面结果和测试封存。

#### Cross-language evidence retrieval for Japanese questions

🔴 [Later] After independent-task qualification and the registered causal comparison, preregister a read-only study of whether cross-language retrieval improves Japanese answers when some evidence is available only in English. Compare three strategies on the same Japanese questions, versioned corpus, access scope and snapshot.

1. Search Japanese sources with the original question.
2. Translate the question into English and search English sources.
3. Preserve the original question and its conditions. Use reviewed concept IDs to search Japanese sources first. Search English or Simplified Chinese only when the Japanese search leaves required evidence missing and budget remains.

Use the same total work and retrieval limits, including query translation, concept mapping, fallback calls and evidence reads. Apply the same verification and Japanese answer rules to all three arms. Preserve negation, units, versions and time constraints. Check each citation against the original source, applicable revision and passage. Count translations of one original as one source of support. Abstain on unresolved meaning, insufficient or conflicting evidence, or exhausted budget when required support is still missing. [Existing response guard](ROADMAP_NEXT_READINESS.md#knowledge-server-response-guard)

Preregister paraphrases and matched questions with Japanese evidence, English-only evidence, and absent, conflicting or withdrawn evidence. Freeze expected answers, citations and abstentions before comparison. Report answer correctness, citation correctness, required and unnecessary abstentions, and distinguish errors in interpreting the question from retrieval misses. Independent-task qualification remains the first research priority. Preserve existing negative results and test seals.

日本語　独立課題の成立確認と既定の因果比較の後、日本語だけの検索、質問を英訳して英語で検索、概念IDで日本語を先に探し根拠不足時だけ英語・簡体字中国語へ広げる方式を比較する。同じ日本語の質問、資料と版、閲覧範囲、回答規則、総予算を使い、翻訳・概念の照合・追加検索も予算に含める。英語にしか根拠がない事例や根拠の不足・矛盾・撤回事例で、正答・原典の引用・必要な保留と誤保留を検証し、質問の解釈違いと検索漏れを分けて集計する。独立課題の成立確認を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文　在独立任务成立并完成既定因果对照后，比较只检索日语、将问题译成英语后检索，以及使用概念ID先检索日语并仅在证据不足时扩展到英语或简体中文这三种方法。统一日语问题、资料及版本、访问范围、作答规则和总预算，并将翻译、概念匹配和追加检索计入预算。使用仅有英语证据及证据缺失、冲突或撤回的案例，核验答案、原始出处引用、必要暂缓和不必要暂缓，分别统计问题理解偏差与检索遗漏。优先确认独立任务，保留既有负面结果和测试封存。

#### Recover original evidence from history summaries

🔴 [Later] Use MemAgent's separation of a bounded working memory from the full input and LongMemEval's tests of revisions, time and abstention as design references. After the independent task and causal comparison, preregister a read-only CPU replay of synthetic multi-session decision histories using the existing evidence and revision records. Use a bounded summary and dependency index to choose original records for verification. Each answer must bind to the original evidence ID and applicable version. Resolve both what was known at a past cutoff and what is currently accepted. Keep each record's effective time distinct from its acceptance time. Derive each summary view from records available at its cutoff. [MemAgent, §3.1](https://arxiv.org/html/2507.02259v1#S3.SS1) · [LongMemEval, §3](https://arxiv.org/html/2410.10813v2#S3) · [Existing revision and provenance design](ROADMAP_NEXT_LEVEL_HISTORY.md#phase-43-canonical-one-step-state-learning-and-rollout-drift-recovery)

Replay the same queries against a flat original-record index and the summary-guided path with equal workspace, index-byte and original-record read budgets. Use exact chronological resolution as an offline reference and apply the same rules to an event-driven scalar counterpart. Freeze learning. Include a proposed change that was never accepted, a delayed correction whose effective date precedes its acceptance, a withdrawn decision and a rare exception missing from the summary. Record missed evidence, wrong-version answers, unverifiable answers and abstentions separately. If the original evidence cannot be verified within budget, abstain. Evaluate full-path costs only under the existing resource gate.

日本語　複数セッションの判断履歴を対象に、要約で参照先を絞り、回答は元記録のIDと版で検証する。効力発生と受理を分け、過去の締切で知り得た判断と現時点の判断をそれぞれ照合する。同じ予算の元記録の直接検索と比較し、取りこぼし・版の誤り・保留を集計する。

简体中文　用摘要为多会话决策历史定位证据，以原始记录ID和版本验证回答。区分生效和受理时间，分别核对历史截止时已知的决定与当前决定。与同预算的原始记录直接索引比较，统计证据遗漏、版本错误及暂不作答。

### Local constraint repair

CRAM motivates updating one variable at a time, scoring a change from its incident constraints, and checking whether further search is needed. Explore this on a small CPU-only constraint task with fixed observations. Maintain an index from variables to constraints and update only affected scores. Learn any weights from local training evidence without differentiating through the search. Compare learned weights with hand-set weights and a direct constraint solver. [Hoover, Blayney and Whittington, arXiv v1](https://arxiv.org/html/2611.17309v1)

Accept early only when an independent verifier confirms the required constraints. For tasks with soft constraints, register the quality requirement separately. Keep a fixed step budget and record exhaustion or stalled search. Compare against fixed-budget search and give the event-driven scalar control the same stopping rule. Count score updates, queue operations and verification work at matched solution quality. The paper's GPU timings and puzzle results apply to its own benchmarks. Use the existing promotion gates before new resource comparisons or claims of SNN-specific benefit.

日本語：局所的な制約修復と検証付き早期停止を将来候補に追加。手設計と直接ソルバーも対照に含める。

简体中文：将局部约束修复和经验证的提前停止列为后续候选，并与手工设置及直接求解器比较。

### Local-state edit evaluation

Adapt Fan et al.'s paired edit evaluation to a bounded copy of SARA's local route state. Use development diagnostics to select a fixed set of fields, apply the proposed edit to a copy, and validate the exact write set and resulting numerical deltas. Keep the original snapshot available for recovery. Treat recovery from injected damage and improvement of intact state as separate hypotheses. [Fan et al., arXiv v1](https://arxiv.org/html/2611.21885v1)

Compare targeted edits with a no-edit reference and a seeded control that changes the same number of local fields by comparable magnitudes. Fix the evaluation protocol before proposing edits and use paired inputs and delayed outcomes. Check target recovery and unrelated-route retention, including rare histories. Record withdrawals and regressions. Candidate selection uses development evidence, with sealed evaluation subject to the existing gates.

🔴 [Later] Use evolution strategies as a design reference for a seed-reproducible, CPU-only search over a fixed set of branch-local fields on isolated snapshots. Register the allowed write set, seed and generator version, candidate count, perturbation scale, delayed-outcome horizon and stop rule before evaluation. Replay the same development receipts and settled outcomes from the same snapshot for each candidate. Restore from the original snapshot between trials and verify the restored state, since applying inverse floating-point edits is insufficient for exact recovery. Compare with the unchanged snapshot, a budget-matched control that evaluates the same proposals and selects one at random and an event-driven scalar with the same search opportunity. Keep actual changed local writes matched in comparisons that allow learning. Record candidate replay, temporary state, writes and delayed delivery work separately. [Qiu et al., arXiv v3, §3.2 and Appendix A.8](https://arxiv.org/html/2509.24372v3)

The paper evaluates population search with global response-level rewards on GPU-based LLMs. SARA's end-to-end cost and spike-specific effect require separate evidence. This candidate evaluates offline local edits and preserves the existing online credit assignment, independent-task and causal gates, negative findings and test seals. Any experiment requires separate preregistration after those gates.

日本語：局所状態の複製に対する編集を対応比較し、故障からの回復と正常状態の改善を別々に検証する。固定した枝の局所状態を対象に、乱数シードで再現できるオフライン探索を将来候補に追加する。

简体中文：在局部状态副本上配对比较编辑效果，分别验证故障恢复与完好状态的改进。将可用随机种子重现的分支局部状态离线搜索列为后续候选。

#### Fixed and recent references for local-update evaluation

🔴 [Later] Maeda's MeJA preprint uses an initial reference for behavior it aims to preserve and a moving reference for decisions it allows to adapt. Use this distinction in a future preregistered, read-only evaluation of local updates. Freeze supported, unchanged dependencies and their pre-change reference before replay. At fixed checkpoints, report per-dependency probability error and retention against that reference, including rare supported histories. On changed dependencies, report delayed-outcome error and recovery against the existing outcome and time criteria. Also report changes since the previous scheduled checkpoint on matched examples. Small changes between adjacent checkpoints can accumulate, so keep the original reference visible throughout. [MeJA preprint, §§2.2, 3.4 and 5](https://github.com/AwakeningOS/meja/blob/main/paper/paper_en.md) · [Existing recovery and retention evidence](SPARSE_ROUTE_MEMORY_FACTORIAL_V4.md)

Give the event-driven scalar control the same cases, delayed outcomes, checkpoints and actual local-write budget. Keep the diagnostic separate from candidate selection and scoring during learning. The preprint reports GPU-based Transformer post-training, with single-seed long runs and an official Instruct comparison trained on a different corpus. Use the evaluation idea within SARA's existing CPU-local design. Qualify the independent task first and preserve the causal gates, historical failures, negative results and test seals.

日本語　MeJAの固定基準と移動基準を参考に、変化していない依存関係は更新前からの累積劣化を、変化した依存関係は遅延結果に対する回復を調べる。直前のチェックポイントとの差も記録し、小さな変化の積み重ねを見逃さない。診断は学習時の選択から分離し、イベント駆動スカラー対照にも同じ入力・遅延結果・実更新回数を適用する。独立課題の成立確認を最優先とし、既存の因果判定条件・失敗・負の結果・テスト封印を維持する。

简体中文　参考 MeJA 的固定与滚动基准。对未变化的依赖检查相对于更新前的累积退化，对发生变化的依赖按延迟结果检查恢复。另行记录与上一个检查点的差异，以发现逐步累积的变化。诊断独立于学习时的候选选择，事件驱动标量对照使用相同输入、延迟结果和实际更新次数。优先确认独立任务成立，保留现有因果判定门槛、失败、负面结果及测试封存。

#### Recall after clearing short-term state

Behrouz et al. transfer fast memory to a slower store and reset the fast additions. Their sequential language task probes forgetting. Their math ablations also show that extra capacity can improve scores, and Appendix B.5 reports different efficiency rankings at fixed steps and fixed performance. For SARA, use the reset to test what survives replay at fixed capacity. The paper's LLM results leave the effects of local spiking updates and energy use open. [Language Models Need Sleep, §§3.3, 4.1, Table 1 and Appendix B.5](https://arxiv.org/html/2606.03979v2)

**Diagnostic contract before implementation.** Use hand-defined events only. Compare two recall outcomes for the same memory and probe, clearing the same transient state on isolated copies before and after consolidation. Count retained, lost, gained and missed probes separately. Mark an absent pair unavailable, reject partial or malformed pairs and prevent duplicate counting within a report. A positive replay score may coexist with lost recall. The diagnostic reads supplied outcomes and has no authority to update state, validate a source or change a gate. [Existing idle replay estimates](../src/sara_engine/memory/idle_consolidation_loop.py) · [Phase 31 controls](ROADMAP_NEXT_LEVEL_HISTORY.md#phase-31-repetition-dependent-memory-consolidation)

🟢 [Done] The [sleep consolidation report](../src/sara_engine/learning/sleep_consolidation.py) accepts an optional `reset_recall` on an event with an explicit memory ID. For example, `{"probe_id": "rare", "before": true, "after": false}` records a loss. In the [handwritten checks](../tests/test_sleep_consolidation.py), replay estimates improved for all four probes. The paired outcomes revealed one loss, one gain, one retained recall and one persistent miss. The report exposes these counts separately and marks absent pairs as unavailable. The idle loop supplies estimates only. The caller must verify snapshot isolation, matching probes and the reset itself. Actual retention remains untested.

🔴 [Later] After independent-task qualification and the causal comparison, preregister a bounded development experiment. Freeze the probes, including rare unchanged dependencies and changed ones. Replay only training receipts with settled delayed outcomes. On isolated copies, evaluate the same probes before replay, after replay and after an interfering block, with transient state both present and cleared at each checkpoint. Protect source verification and pending deliveries. Charge repeated replay as additional work with the original evidence ID.

Compare targeted and seeded random replay with equal storage, replay budgets and actual local writes. Use a no-replay copy as a zero-extra-write reference. Give the event-driven scalar the same policies, inputs, delayed outcomes and budgets. Report losses separately from new gains and recovery time. Preserve earlier failures, negative findings and test seals.

日本語　短期状態を消した複製で同じ項目を再生前後に照合し、保持・喪失・新規想起・両時点で失敗・未観測を分けて集計できるようにした。手書き例では推定保持率が上がっても1件の喪失を検出した。実モデルの保持効果は未確認。独立課題の成立と因果比較を優先し、その後に確定済みの訓練結果だけで再生と干渉後の保持を検証する。イベント駆動スカラー対照にも同じ条件を適用し、既存の失敗・負の結果・テスト封印を維持する。

简体中文　对清除短期状态的副本，可按同一记忆和探测项汇总回放前后的保持、遗忘、新增回忆、两次均失败及未观测。手工样例中，即使估计保持率上升，也能识别一项遗忘。实际模型的保持效果仍待确认。优先确认独立任务并完成因果对照，随后仅使用结果已确定的训练记录检验回放及干扰后的保持。事件驱动标量对照采用相同条件，保留既有失败、负面结果和测试封存。

#### Test learned regularities after episode eviction

🔴 [Later] The infant studies probe statistical sequence learning and individual memory formation. They leave open whether forgetting improves generalization. Cale's grading offers a separate design reference for distinguishing unsupported factual output from appropriate abstention. For SARA, preregister a bounded local comparison after the independent-task and causal gates. Use settled training episodes to build a shared local readout. On isolated copies of one checkpoint, remove selected example-specific entries from active memory after consolidation. Protect original evidence in the archive, rare exceptions, unresolved contradictions and pending deliveries. [Ellis et al., sequence learning](https://pubmed.ncbi.nlm.nih.gov/34022155/) · [Yates et al., individual memory encoding](https://pubmed.ncbi.nlm.nih.gov/40112047/) · [Cale grading code](https://github.com/ParkingSoman/Cale_Experimentation/blob/d1573b24dc0de5130dd8ef52d84902088f975621/labs/unified_smooth_lab/qwen4_protocol_and_graders.py#L640)

Compare targeted eviction against seeded random eviction from the same eligible pool, with the same number of entries removed and retained bytes. Keep the intact checkpoint as a quality reference. Evaluate generalization on fresh instances of the same rules with external episode reads disabled. In a separate pass, allow the same bounded archival lookup in every arm and test exact episodic recall and provenance. Score generalization, episode recall, rare exceptions and required abstentions separately. For queries that require evidence, distinguish an exact answer without support from an incorrect assertion and from abstention. Match actual learning writes and delayed deliveries up to the checkpoint, then freeze learning. Record eviction work separately and give the event-driven scalar counterpart the same controls. If this comparison is informative, preregister a distinct follow-up comparing archival storage from the start with eviction after consolidation, matched for exposure, actual updates and final active-state budget. Preserve prior negative results and test seals.

日本語　決着した訓練エピソードから局所読み出しを作った後、個別の記録の一部を作業領域から外す。元記録と稀な例外は保持する。同じ容量の無作為除外と元の状態を対照に、外部参照なしでの新しい事例への汎化と、外部参照ありでの個別記録の想起を別々に検証する。実更新回数を揃えたスカラー対照を使い、結果に根拠があれば、最初から外部に置く方式との比較を別途事前登録する。独立課題を最優先とし、負の結果とテスト封印を維持する。

简体中文　以结果已确定的训练事件形成局部读出后，将部分具体事件移出活跃记忆，保留原始记录和罕见例外。与同容量的随机移除及原始状态对照，分别检验不查外部档案时对新实例的泛化，以及允许查档时对具体事件的记忆。标量对照匹配实际更新次数。有研究依据后，再单独预注册与从一开始就外部存储的比较。优先确认独立任务，保留负面结果和测试封存。

### Read-only comparison of local route state

🔴 [Later] Theta's model comparisons motivate separating similarity in stored state from agreement in behavior. Use a separately registered, read-only audit of saved development snapshots to check whether a comparison based on local counts can miss consequential differences. Keep the values typed and bound to the route role, schema, and receipt boundary. Compare a counts-only summary with the exact recorded fields, including allocation and any recorded history or eligibility. Preserve the distinction between an unallocated key and allocated zero counts. [Theta, §§5.1–5.3](https://weightspacelabs.ai/theta/#results) · [Existing snapshot contract](../src/sara_engine/evaluation/route_snapshot_contract.py)

Compare pairs with the same current state, context and counts. Report summaries that agree while the saved receipt-time probabilities, delayed error increments or actual changed writes differ. Use only paired evidence available for the same inputs and receipt conditions, with the same comparison applied to the event-driven scalar control. Record missing fields as unavailable. Preserve the exact state and its digest for verification. Keep independent-task qualification first and retain the existing causal gates, negative findings and sealed tests.

日本語　独立課題の成立確認を優先する。将来は保存済み開発スナップショットを読み取り専用で比較し、現在状態・文脈・局所カウントが同じでも、割り当て、履歴、適格性の違いに伴って受信時確率・遅延誤差増分・実変更数が異なる例を調べる。同じ条件をイベント駆動スカラー対照にも適用し、既存の負の結果とテスト封印を維持する。

简体中文　优先确认独立任务成立。将来可对已保存的开发期快照进行只读比较，检查当前状态、上下文和局部计数相同时，分配状态、历史或资格迹的差异是否伴随接收时概率、延迟误差增量或实际写入次数的变化。对事件驱动标量对照采用相同条件，保留既有负面结果及测试封存。

### Initialize local readouts from a separate development source

🔴 [Later] After independent-task qualification and the original causal comparison, preregister a CPU-only transfer experiment. Test whether a bounded set of local counts from a separate development source can improve a fresh recipient's initial predictions or reduce the number of actual local updates needed to reach a fixed quality target. Transfer only typed counts with settled outcomes and an explicit, frozen mapping of route roles, keys and outcome semantics. Keep an unallocated key distinct from an allocated key with zero counts. Leave pending receipts, eligibility traces, transient history and the source's delivery ledger outside the transferred state. Verify source and recipient lineage and record the source checkpoint and cutoff. Count recipient support from eligible recipient records alone.

Compare neutral initialization, aligned source counts and a seeded permutation of the same source counts among compatible recipient keys. Match count mass and occupied slots between the aligned and permuted arms. Freeze the recipient observer, routing, available inputs, delayed deliveries and state budget. Apply all three conditions to the event-driven scalar control. Measure predictions before the first recipient update, then compare quality and retained dependencies at matched actual local-write budgets. Record failures to reach the frozen quality target, recovery after a documented change and effects on untouched routes. Charge source training, state mapping and initialization separately from recipient updates. Use isolated development copies and retain existing negative results and test seals. [Local credit contract](R2_LOCAL_CREDIT_CONTRACT.md) · [Local arithmetic specification](LOCAL_ARITHMETIC_RECONSTRUCTION.md#local-arithmetic-specification-v2)

日本語　独立課題の成立と元の因果比較の後、別の開発データで得た局所カウントを、経路・キー・結果の意味が対応する読み出しの初期値として移せるか検証する。中立初期値、対応づけたカウント、同じカウントを対応可能なキー間で入れ替えた対照を比較する。イベント駆動スカラー対照にも同じ条件を適用し、更新前と実更新回数を揃えた時点で精度・保持・回復・無関係な経路への影響を測る。移植元の学習費用は別途計上し、移したカウントは移植先の成立条件の支持件数に含めない。既存の負の結果とテスト封印を維持する。

简体中文　独立任务和原有因果对比完成后，验证能否将另一开发数据源的局部计数作为接收方读出的初始状态，预先固定路径、键和结果含义的映射。比较中性初始化、对齐计数和在兼容键之间置换同一批计数的对照。事件驱动标量对照采用同样条件，在首次更新前及实际写入次数相同时分别评估预测质量、保持、恢复及对无关路径的影响。单独核算来源侧训练成本，迁移计数不计入接收方的支持样本数。保留既有阴性结果和测试封存。

### Reconstruct local arithmetic from a written specification

Adopt the iWSP reconstruction audit as a research and implementation target for SARA's local readout. The paper tests whether a fresh session can rebuild a model from a short description. SARA can apply a stricter, numerical check to its deterministic local arithmetic. [Mehta et al., arXiv v1](https://arxiv.org/html/2611.18114v1)

The specification defines allocation, prior mass, probability and the receipt-time error increment. Give only the specification and input interface to an independent implementer. Freeze the reconstructed implementation before comparing it against the existing eleven literal records. Require exact agreement for probability and error increment, including the distinction between an unallocated key and allocated zero counts. Add separately registered boundary cases to distinguish rules that happen to agree on the existing examples. Keep the original expected values and test seals intact. A pass would establish reproducibility of the documented rules on those cases. [Existing independent arithmetic test](../tests/test_route_independent_scalar_preflight.py)

🟢 [Done] The written rules and boundary expectations were registered in commit `e714ec3`. The standalone implementation was committed as `0f1d8be` before running the comparison. All eleven literal records and four registered boundary cases matched exactly for both outputs. This was a separate implementation with no imports from the existing arithmetic, developed in the same session as the specification. [Registered specification](LOCAL_ARITHMETIC_RECONSTRUCTION.md)

🟢 [Done] A separate agent received only the registered calculation rules and interface, with no inherited conversation or tool use. Its implementation was frozen in `00c46bf` before comparison. Probability and receipt-time error increment matched exactly on all 11 literal records and four registered boundaries. The unallocated and allocated-zero cases retained distinct probabilities of null and 0.5 with equal error increments. The comparison used only registered hand records.

🟢 [Done] The registered rounding audit found zero probability mismatches and eight increment mismatches across 8,192 cases. Multiplication matched the rational oracle in those eight cases. Specify the squaring operator explicitly in any future bitwise contract. [Audit and first counterexample](LOCAL_ARITHMETIC_RECONSTRUCTION.md#rounding-audit-results)

🟢 [Done] Specification v2 fixes the square to binary64 multiplication and defines the rounding order. The versioned implementation matched the rational reference for both outputs on all 8,207 cases. The eleven literal records and four boundary cases also retained exact agreement with their registered expectations. [Specification v2](LOCAL_ARITHMETIC_RECONSTRUCTION.md#local-arithmetic-specification-v2)

🟢 [Done] A separate agent received only the v2 calculation rules and interface, without inherited context, repository access or expected values. Its code was frozen in `bb8df9b` before testing. The blind reconstruction matched both rational-reference outputs on all 8,207 cases, including the unallocated and allocated-zero boundaries. The audit used the existing 11 literal records, four boundaries and 8,192 generated cases.

🟢 [Done] The v2 transition and count-limit audit was registered in `3c3fa46`. Both frozen v2 implementations matched the rational reference for both outputs on all 4,352 cases per implementation. Coverage included every tick scale transition, maximum and near-maximum masses, and all history, weighting and outcome combinations. The audit used generated inputs and kept the historical evidence and test seals intact. [Registered cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-limit-and-transition-audit-preregistration)

🟢 [Done] Both frozen v2 implementations rejected all 18 registered invalid inputs with `ValueError`. The cases covered out-of-range ticks and counts, booleans in integer fields, unknown rules and outcomes, and nonzero masses on unallocated keys. Both zero-mass controls still matched the rational reference. [Registered invalid input cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-invalid-input-audit-preregistration)

🟢 [Done] Each frozen v2 implementation rejected all 32 registered invalid types with `ValueError`. The audit covered floats, numeric strings and nonfinite numbers in integer fields, non-booleans in allocation, and non-strings in history, weighting and outcome. [Registered type cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-invalid-type-audit-preregistration)

🟢 [Done] Both frozen v2 implementations rejected all 13 registered subclass and conversion-probe cases with `ValueError`. No instrumented conversion or comparison method ran. [Registered audit](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-subclass-and-coercion-audit-preregistration)

🟢 [Done] Both frozen v2 implementations matched the rational reference for both outputs on 32,768 generated cases each. The audit covered every tick, asymmetric small and maximum counts, and all history, weighting and outcome combinations for those count pairs. [Registered cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-all-tick-audit-preregistration)

日本語　短い仕様だけから局所計算を再実装し、固定記録で数値と欠損の意味を照合する。

简体中文　仅依据简短规格重建局部计算，并用固定记录核对数值与缺失状态。

## Guarded recall of registered knowledge

🟢 [Done] Compared SARA's closed-grammar router, a sparse lexical control and Engramer v0.03 on 640 synthetic English and Japanese queries. At the same 112/384 false accepts, the calibrated Engramer route found 144/256 correct records and the sparse control found 96/256. The continuation experiment also found 35/64 complete three-token labels with prefix checks versus 0/64 when correction was limited to the first token. [Comparison and limitations](ENGRAMER_COMPARISON.md)

🔴 [Later] Evaluate a bounded CPU-only scope gate that proposes one registered topic or abstains. Compare the current closed grammar, positive-only sparse matching and sparse matching with near-negative examples and entity, attribute and version checks. Keep the existing verified evidence check after topic selection. Preregister per-language recall and false-accept targets on fresh English, Japanese and Simplified Chinese wording families and registries, including cases without numeric keys. Hold the information and state budgets fixed across comparable arms.

🔴 [Later] After the scope comparison, test prefix-guarded continuation using the same registered answer, router and readout budget in each applicable arm. Compare direct verified answer return, first-token-only support and bounded continuation. Check exact answer match, wrong-prefix stops and output changes on unrelated questions. Include a read-only replay around record revision or expiry. Measure end-to-end CPU time and retained state at matched quality. [Evaluation design](ENGRAMER_COMPARISON.md#research-design)

日本語　英日640問で検索の再現率と誤受理の差を確認した。後続研究では、類似する対象外の質問を使った疎な範囲判定と、登録回答の接頭辞が一致する間だけ継続する補正を検証する。英語・日本語・簡体字中国語を対象とし、独立遅延課題の成立確認を引き続き最優先とする。

简体中文　在英日双语的 640 条问题上比较了检索召回率和误接收率。后续研究将验证使用相似负例的稀疏范围判定，并测试仅在匹配已登记答案前缀时进行续写补正。覆盖英语、日语和简体中文，仍优先确认独立延迟反馈任务。

## Reproducibility for independent review

🟢 [Done] The [research workflow](../.github/workflows/research-checks.yml) checks source bounds, cross-modal support, receipt timing, registered arithmetic, roadmap decisions and runtime version alignment on pull requests and pushes to main. Its tests use local fixtures. For a quick check of the arithmetic and roadmap gates, run this command from the repository root.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python -m pytest -q -p no:cacheprovider tests/test_route_arithmetic_reconstruction.py tests/test_roadmap_gate_check.py
```

This verifies the frozen arithmetic against the existing fixtures and reference and checks roadmap gate status. Full experiment replay and promotion require their own registered evidence. [Arithmetic specification](LOCAL_ARITHMETIC_RECONSTRUCTION.md) · [Roadmap gate checker](ROADMAP_GATE_CHECK.md)

⭕️ [Pending] For the next authorized experiment, start with one machine-readable receipt using the existing runner and artifact layout. Record the effective configuration, seeds, source commit and dirty-tree status, protocol identifier and digest, input split and fixture digests, and runtime versions. Link the receipt to the result and recorded gate verdict. Extend the research workflow with receipt replay against a permitted fixture once the format is stable. State the replay scope explicitly and require bitwise agreement only where the numerical contract guarantees it. Use the existing evidence gates for promotion.

🔴 [Later] Add benchmark stages when a task isolates a specific claim. Static or event-based image benchmarks can assess sparse representation separately from delayed credit assignment. A tiny synthetic traffic fixture can exercise order sensitivity and the reporting path if an independent task needs it. The completed negative CartPole V2 and Backblaze results remain historical evidence. [CartPole gate](#selected-execution-gates) · [Backblaze cross-year result](R2_BACKBLAZE_2014_CROSS_YEAR.md)

日本語　既存の固定記録とゲートの確認を1コマンド化し、次の承認済み実験で実行条件と判定を機械可読に記録する。

简体中文　用一条命令检查既有固定记录和门槛，并在下一项获准实验中以机器可读形式记录运行条件和判定。

## Selected execution gates

- 🟢 [Done] Fixed CartPole comparison completed with a negative V2 gate; no retry. <!-- gate:cartpole-fixed-comparison -->
- ⭕️ [Pending] New task/hypothesis and fresh development identities before another local-credit trial. <!-- gate:cartpole-fresh-task -->
- ⭕️ [Pending] Trusted owner/revision/pause and outcome-free access before actual receipt capture. <!-- gate:authoritative-receipt-capture -->
- ⭕️ [Pending] SNN-specific causal benefit over matched event-driven scalar controls. <!-- gate:snn-specific-advantage -->

## Evidence and phase plans

- [Roadmap history through the delivery ingress milestone](ROADMAP_HISTORY.md) preserves the previous roadmap, including negative and failed attempts, execution decisions and Phases 6–20.
- [Implemented features](IMPLEMENTED_FEATURES.md) lists completed capabilities. [Pre-v1.1 archive](old/ROADMAP_v1_1_completion_archive.md) records the release baseline.
- [Next-level roadmap](ROADMAP_NEXT_LEVEL.md) tracks promotion conditions and links to the detailed plans for Phases 21–46.
- Consumed experiments and sealed splits retain their recorded status. The selected execution gates are checked by the [roadmap gate checker](ROADMAP_GATE_CHECK.md).

日本語：合成入力での局所学習、独立スカラーとの照合、復旧可能な永続化、認証付き受信まで完了。次は独立課題の受信証跡と履歴の時間条件を確認する。SNN固有の効果と資源上の優位性は検証待ち。

简体中文：已完成合成输入下的局部学习、独立标量对照、可恢复持久化与认证接收。下一步核验独立任务的接收证据及历史时间条件。SNN 特有的因果效果和资源优势仍待验证。

## Release baseline audit

* **ROADMAP closure audit:**
  - DONE: release-critical path is complete for the v1.1 baseline.
  - DONE: observed-only evidence remains labeled until stronger external or physical measurements pass.
  - DONE: long-term research backlog is separated into Phase 6 and later roadmap work.
  - DONE: roadmap completion audit is present for the current baseline.
  - DONE: research product completion gate is part of the active release evidence surface.
