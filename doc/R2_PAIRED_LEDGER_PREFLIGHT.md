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
