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
