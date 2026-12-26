# Paired observation and receipt ledger preflight

## Contract

The Potsdam review identified a practical gap between the published operating workflow and the window checker. The checker takes records whose observation and receipt evidence has already been joined. Provide an offline adapter for one history window of eight named originals and a ninth named outcome. Accept ledger metadata only. Verify the adapter with synthetic copies and compare its timing results with the existing checker supplied with the equivalent records by hand. [Potsdam review](R2_POTS_ORIGINAL_RECEIPT_SCREEN.md) · [Window contract](R2_HISTORY_CREDIT_TIMING.md)

- Bind source rows and receiver exports to one evidenced series and continuity generation. Match by the original record ID. Reject duplicate selected IDs, conflicting source rows, duplicate copies on one path for one original, and mixed generations. Allow retries with distinct copy IDs.
- Require independent source capture and native validity evidence. Only an exact UTC bound can supply a native observation tick. Record missing source rows, receipt-only originals and unresolved UTC bounds separately. Send unresolved slots to the existing timing checker as unknown. Check receipt and ledger clock bounds in their own domains. Incomplete receiver evidence leaves absence unknown.
- Reuse the window checker for the 300-second credit age, +300-second outcome, inclusive +600-second expiry, cutoff spacing and split boundaries. Preserve the attribution of the first complete copy separately from deadline availability. A value and a validity verdict must be complete on the same copy. An explicit source capture gap cannot have a receiver copy.
- A caller must independently document the original-ID mapping, clock scale, full sequence of preceding originals and interval coverage before using a real export. The adapter supplies no data collection or acquisition authorization. Keep the 180-day, 70,212-arrival, class and opposing-history gates, earlier negative results, reproduction failures and test seals.

日本語　原記録IDで観測と受信の台帳を結合する。UTC時刻や受信経路の根拠が不足する場合は保留とし、履歴8件・正確に5分後の結果と局所更新の既存判定に接続する。検証は合成メタデータで行う。

简体中文　用原始记录ID连接观测与接收台账。UTC时刻或接收路径证据不足时保留未知状态，并调用现有检查核验八条历史、恰好五分钟后的结果和局部更新。验证使用合成元数据。

## Example with separate metadata

Run the Python API with eight synthetic observations and a delayed result. The example uses whole seconds. Each source row records an exact original UTC tag and independent capture and native validity verdicts. Each receiver row carries bounds for both components of one copy.

```python
from sara_engine.evaluation.paired_ledger_preflight import ReceiverLedger, SourceEpoch, screen_paired_ledgers
from sara_engine.evaluation.receipt_deadline import ReceiptCopyEvidence, ReceiverReceiptEvidence

series = "synthetic-sensor/generation-1"
history_ids = tuple(f"epoch-{i}" for i in range(8))
outcome_id = "outcome"
cutoff = 600
tags = (*range(390, 601, 30), 900)
ids = (*history_ids, outcome_id)
source = tuple(SourceEpoch(series, key, (tag, tag), True, True) for key, tag in zip(ids, tags))
arrivals = (*tags[:-1], 1_200)
copies = tuple(
    ReceiptCopyEvidence(key, "copy-1", (arrival, arrival), (arrival, arrival))
    for key, arrival in zip(ids, arrivals)
)
local = ReceiverLedger(series, ReceiverReceiptEvidence("local", copies, ((0, 1_201),)))
report = screen_paired_ledgers(
    series, history_ids, outcome_id, source=source, receivers=(local,),
    receiver_roster_complete=True, cutoff=cutoff, split_start=0, split_stop=1_201,
)
assert report.status == "compatible"
assert report.window.credit_ids_by_age == history_ids
assert report.window.receipts[outcome_id].first_copy == ("local", "copy-1")
```

Use the documented full original IDs for the series generation and the actual receipt and coverage bounds in a provider export. State whether the receiver roster is exhaustive. Even a compatible result can have unknown first-copy attribution. Check the receipt result for each original when the source decision requires attribution.

## Verification

🟢 [Done] Equivalent hand-joined and independently supplied synthetic records gave equal window results for an interleaved receipt ledger whose clock was seven ticks behind UTC. Further checks exercised source absence with a receiver-only row, certified capture gaps, a missing copy under complete and incomplete coverage, unresolved source clocks, live delivery with later backfill, split and expiry boundaries, and a receiver clock interval spanning expiry. Copies with only a value or only a validity verdict could not combine across receivers. Mixed generations and conflicting IDs were refused. The documentation example and 998 related tests passed. [Adapter](../src/sara_engine/evaluation/paired_ledger_preflight.py) · [Regression cases](../tests/test_paired_ledger_preflight.py)

⭕️ [Pending] Potsdam's original-epoch field mapping, cutoff validity, covered first complete receipt and UTC development-only export remain open. All validation used hand-defined metadata. The support and learning decisions are still gated on real source evidence.

日本語　合成台帳で、原記録IDによる照合、再送と後日の補完、片側にしかない記録、網羅範囲の不明な受信経路、UTC時計のずれを検証した。Potsdamの実台帳を用いた独立課題の成立確認は保留。

简体中文　使用合成台账核验了原始ID关联、重传与补传、仅在一侧出现的记录、覆盖范围未知的接收路径以及UTC时钟偏差。Potsdam真实台账和独立任务的成立仍待核实。

## Selecting consecutive originals on a fixed grid

🟢 [Done] For a series with a documented native cadence and one original per tag, use `screen_regular_ledger_window`. It derives the eight consecutive tags ending at the cutoff and the outcome tag at exactly +300 seconds. It checks the grid span, phase, direct-credit age, 60-second cutoff spacing and split bounds before reading either ledger. When the originals resolve, it calls the same paired-ledger receipt checker. The explicit-ID API remains available for irregular series with an independently established history sequence.

The caller supplies exact UTC grid coordinates and independently evidenced half-open coverage of the **source journal export**. A missing tag inside that coverage is incompatible. A missing tag outside that coverage or a tag with unresolved clock bounds stays unknown. Multiple possible originals at a tag leave attribution ambiguous. Duplicate exact tags and exact tags outside the declared grid and development split raise an error. Coverage of receipt logs remains a separate input. A catalogue with a file name for a date cannot certify source journal coverage.

Using the synthetic variables from the previous example, derive original IDs without supplying them to the checker. The snapshot contains all required originals. An invalid selected epoch stays in its position and prevents qualification.

```python
from sara_engine.evaluation.calendar_slot_ceiling import ObservationGrid
from sara_engine.evaluation.paired_ledger_preflight import screen_regular_ledger_window

grid = ObservationGrid(0, 1_201, 0, 30)
options = dict(receivers=(local,), receiver_roster_complete=True,
               cutoff=cutoff, split_start=0, split_stop=1_201)
derived = screen_regular_ledger_window(series, grid, source=source, **options)
assert derived.status == "compatible"
assert tuple(item.record_id for item in derived.slots) == ids
assert derived.paired == report

incomplete = screen_regular_ledger_window(series, grid, source=source[1:], **options)
assert incomplete.status == "unknown"
assert incomplete.slots[0].status == "unknown"

missing = screen_regular_ledger_window(
    series, grid, source=source[1:], source_journal_coverage=((390, 391),), **options,
)
assert missing.status == "incompatible"
assert missing.slots[0].status == "missing"
```

A synthetic counterexample supplied eight individually timely IDs to the explicit adapter while omitting an invalid epoch in the middle and including an older valid record. The explicit adapter accepted those inputs under its assumption of a caller-verified sequence. The new grid check selected the actual eight positions and rejected the invalid record. Tests also cover an absent slot at each of the nine positions, an observation at +330 seconds, a shifted UTC phase, ambiguous bounds, duplicate exact tags and split and expiry boundaries. The related suite passed 1,087 tests and both documentation examples ran successfully.

Potsdam's 30-second archive cadence still needs a deployed native grid and covered source journal to use this check with real records. The 180-day and 70,212-arrival thresholds, class and contrasting history requirements, earlier negative results and test seals remain in force. The checks use synthetic metadata only.

日本語　実機の固定観測間隔が文書で確認できる系列では、履歴8件と正確に5分後の結果の時刻を先に確定し、各時刻の原記録IDを照合する。欠測・無効な記録は前後の観測で補わない。観測台帳の網羅範囲外や時計の対応が曖昧な場合は保留する。

简体中文　对已证实原生固定间隔的序列，先计算八条连续历史及恰好五分钟后的结果所需时刻，再匹配原始记录ID。缺失或无效的记录保持在原位置。观测台账覆盖范围或时钟映射不明确时，保留未知状态。

## Source review with first complete receipt

The source review requires attribution of the first complete receipt for each of the nine originals. A later complete copy can establish deadline availability while an uncovered path or tied receipt still leaves attribution unknown. Keep the existing timing verdict for callers. Report a separate source-review verdict that requires a compatible window and an unambiguous `(receiver_id, copy_id)` for every original. Clock bounds may span multiple ticks when precedence and the deadline hold throughout the bounds.

The offline CLI takes a single metadata-only fixed-grid witness from standard input. The caller supplies the independently reviewed grid, split, original IDs, clocks and coverage. The CLI shows the required slots, timing verdict, source-review verdict, and IDs for which a receipt was evaluated but the first copy could not be attributed. An impossible window stays incompatible. Unresolved source slots remain visible by UTC tag. Covered receipt intervals, incomplete path rosters, a tied arrival and a late result are tested on hand-defined metadata. The CLI only screens the declared witness. The 180 fit dates, 70,212 arrivals, class and opposing-history requirements and all test seals still apply.

Generate a JSON witness from the synthetic variables above and pipe it to `PYTHONPATH=src:. python3.10 -B -m scripts.eval.paired_ledger_screen`. The optional `source_journal_coverage` is separate from the receiver's coverage. Omit a clock offset only if those timestamps are already in UTC. An explicit `[0, 0]` is equivalent. Use `[null, null]` for an evidenced clock domain with an unresolved UTC offset. A clock offset provided as bare `null` is invalid. Bounds for individual times are inclusive and coverage spans are half-open.

```python
import json

print(json.dumps({
    "series_id": series,
    "grid": grid._asdict(),
    "cutoff": cutoff,
    "split_span": [0, 1_201],
    "receiver_roster_complete": True,
    "source_journal_coverage": [[0, 1_201]],
    "source": [epoch._asdict() for epoch in source],
    "receivers": [{
        "series_id": series,
        "receiver_id": "local",
        "ledger_coverage_spans": [[0, 1_201]],
        "copies": [attempt._asdict() for attempt in copies],
    }],
}))
```

Both verdicts are `compatible` for this example. With an uncovered alternative receiver, `timing_status` stays `compatible` and `first_receipt_status` becomes `unknown`. Process exit 0 means the CLI returned a report. Check the verdicts before advancing the witness. Invalid JSON or a rejected schema exits 2.

### Validate clock declarations at the CLI boundary

🟢 [Done] A bare `null` in either `ledger_clock_offset` or `receipt_clock_offset` previously took the default zero offset and gave both verdicts as `compatible` on a synthetic witness. The CLI now rejects both inputs, names the field, and exits 2 without a verdict. Tests confirm that omission and `[0, 0]` give identical reports. With `[null, null]` for the ledger clock, the timely copy is still visible and first-receipt attribution is unknown. With `[null, null]` for the receipt clock, both verdicts are unknown. The JSON reader rejects `NaN`, `Infinity` and `-Infinity`, including for cutoffs that skip ledger timing checks.

All 1,017 offline research checks passed. The 12 saved Jülich and Rzecin catalogue windows still report unknown timing and first-receipt verdicts with all nine slots unresolved in each window. [Catalogue window definitions](R2_JUELICH_AND_RZECIN_RECEIPT_FOLLOWUP.md#fixed-cli-checks)

日本語　時計の項目を省略できるのは時刻が既にUTCの場合で、`[0, 0]` と同じ扱い。UTCとのずれが不明なら `[null, null]` を使う。`null` 単独や非標準のJSON数値は判定を返さず拒否する。台帳時計のずれが不明な場合は初回完全受信の特定が保留となり、受信時計のずれが不明な場合は締切判定も保留となる。

简体中文　时间戳已经采用UTC时可省略时钟偏移字段，效果等同于 `[0, 0]`。UTC偏移未知时使用 `[null, null]`。单独的 `null` 和非标准JSON数值会被拒绝，且不会输出判定。台账时钟偏移未知时保留首次完整接收归属，接收时钟偏移未知时同时保留截止判定。

### Partial ledger evidence

🟢 [Done] In a partially joined window, the CLI preserves every required slot and reports receipt evidence for resolved originals. Each history entry keeps the cutoff deadline, and the outcome keeps its expiry deadline. A known late receipt or a missing transfer established by covered receiver ledgers makes the window incompatible even when another original is unknown. A timely identified subset leaves unresolved slots open. A copy whose source tag is unresolved cannot establish a receipt for that slot. With no resolved source slot, the receipt report is empty.

The regression witness omits the oldest source entry and records validity for the identified outcome one tick past expiry. Both verdicts are `incompatible` while the oldest entry remains `unknown`. The complementary case omits the outcome source entry and keeps the late copy. The CLI reports the known history receipts and leaves the outcome and both verdicts `unknown`. Replaying DARW's metadata-only witness still gives nine unknown slots. [DARW witness](R2_DARW_ORIGINAL_RECEIPT_SCREEN.md#cli-results-and-fixed-ceilings)

日本語　締切内に受信できたかと、各原記録の初回完全受信を特定できたかを別々に報告する。一部の原記録が不明でも、照合済みの記録で期限超過や転送欠落が確定した場合は窓を不適合とする。未照合の記録は元の位置で未確定のまま表示する。開発期間の支持条件とテスト封印は維持する。

简体中文　分别报告是否按期收到完整记录，以及是否能识别每条原始记录的首次完整接收。部分原始记录未知时，已关联记录若证实逾期或传输缺失，窗口仍判为不符合。未关联记录在原位置保留未知状态。维持开发期支持条件与测试封存。

### Consistency before assigning UTC slots

🟢 [Done] A paired ledger can establish an identity contradiction before it can establish an original observation's UTC tag. On a compatible grid, validate the supplied receiver IDs, copy IDs, clock bounds and coverage spans even when every required source slot is unresolved. If a source row certifies `captured=false` and the receiver lists a copy of that same original ID within the series and generation, reject the input. The CLI exits 2, names the original and receiver in the error, and emits no verdict.

The regression used a synthetic original with a certified capture gap and an uncertain UTC tag. The old CLI returned `unknown` for that contradictory input and also accepted duplicate receiver IDs when the source list was empty. The corrected check rejects both. An original with unknown capture and a copy remains unresolved until its UTC tag is established. A valid empty witness still reports nine unknown slots. The geometry check still stops incompatible windows before evaluating the ledgers. Original timing, development support gates, earlier negative results and test seals are preserved.

日本語　UTC時刻を確定できない場合でも、同じ原記録IDで観測側が取得なしと記録し、受信側にコピーがある場合は入力を拒否する。照合できた原記録がゼロでも、受信ID・コピーID・時計の境界・網羅区間を検証する。証拠が不足するだけの場合は未確定のまま扱う。

简体中文　即使UTC时刻未确定，当观测台账确认未采集而接收台账存在同一原始记录ID的副本时，也拒绝输入。即使没有匹配到任何原始记录，也检查接收端标识、副本标识、时钟界限和覆盖区间。证据不足时保留未知判定。

#### Compare receipt bounds without a resolved slot

🟢 [Done] Reject a same-ID copy if the latest possible UTC availability of either its value or its validity is strictly earlier than the source's earliest possible observation. Convert the component upper bound with the receiver's maximum **receipt** clock offset. The ledger offset applies only to coverage. Apply this check to all copies with a supplied source row, including unresolved tags and originals outside the selected window. The CLI identifies the component, receiver, original and copy, exits 2 and emits no verdict.

The six synthetic library cases previously returned unknown and now reject. They cover both components on a bounded tag, an unselected exact tag and an unselected one-sided tag. Equality at the clock boundary and unknown endpoints keep an unresolved tag unknown. A CLI regression uses different receipt and ledger offsets and checks both rejection and boundary behavior. The check supplies no observation tag, path coverage or first-copy attribution. The timing and support gates, historical negative results and sealed periods stay in force.

日本語　同じ原記録IDで、値または有効性の最遅UTC受信が最早観測時刻より前と証明できる場合、必要枠を確定できていなくても拒否する。受信時計の境界を使い、境界の一致や不足している時刻は未確定として扱う。

简体中文　同一原始记录ID的值或有效性最晚UTC接收时间若早于最早观测时间，即使所需位置未知也拒绝输入。使用接收时钟的界限，边界相等或时刻证据不足时保留未知。

### Explain each listed receiver

🟢 [Done] Add `--explain-receivers` to include `receiver_evidence` in the JSON report. Its `roster_complete` field records the witness declaration. `by_original` maps each evaluated original ID to the listed receiver IDs and their `deadline_status`, UTC `first_bounds` and receiver-local `first_copy_id`. The report reuses the path checks from the aggregate verdict. History paths use the cutoff, and outcome paths use the expiry. A null upper bound leaves receipt existence unconfirmed. A null local copy ID leaves the path's first copy unresolved. An original without a resolved source slot has no path entry.

In a synthetic 30-second witness, the local copy completes on time, a covered ledger has no copy, another path has unresolved coverage, and a relay's copy completes one tick late after clock alignment. The detailed report exposes all four statuses for the current original and the outcome. The aggregate timing passes and first-copy attribution remains unknown. A second witness shows that a known local first copy with an incomplete roster does not establish the first path across receivers. With no resolved slots the path map is empty. The default JSON, timing rules, development support requirements, historical negative results and test seals are preserved.

The eight recorded CEBR and PTBB metadata windows produce the same unknown verdicts and nine unresolved slots in both report modes. Their receiver detail maps are empty because no original was joined. [Recorded window definitions](R2_CEBR_AND_PTBB_RECEIPT_FOLLOWUP.md)

日本語　`--explain-receivers` で、照合済みの原記録IDごとに各経路の締切判定、初回完全受信のUTC境界、経路内の初回コピーを確認できる。期限内・期限超過・欠落・未確定を合成台帳で検証した。入力が申告する経路一覧の完全性も示し、全経路での初回特定は従来の基準で判定する。

简体中文　`--explain-receivers` 按已关联的原始记录ID显示各接收路径的截止判定、首次完整接收的UTC界限和该路径的首个副本。使用合成台账验证了按期、逾期、缺失和未知四种状态。报告同时显示输入声明的路径清单完整性，跨路径的首次接收仍按原有标准判定。
