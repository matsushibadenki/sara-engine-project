# Offline field receipt bench protocol

Registered before implementation for the field site's cutoff and pre-merge receiver check. Run on hand-defined metadata only. Each case uses two original records, at most two receiver paths per record, and at most three attempts per path. The check uses exact integer UTC milliseconds and performs no capture, timestamp sampling, hardware I/O, data access, persistence, training or scoring. [Field site and equipment](R2_FIELD_SITE_AND_LOGGER_SCREEN.md)

## Inputs and decisions

1. Provide the deployment, instrument, logger, channel and continuity generation of one series. Within that identity, join a nonnegative native record number to the source snapshot. The exact one-minute window ends at the native tag. The snapshot contains the integer count or its absence and a tri-state validity verdict. Keep capture evidence independent of the count and receipt evidence. An operational zero is valid when supported. A zero with unknown native validity is unresolved.
2. Supply separate UTC bounds for the atomic source snapshot's readiness, and for complete consumer-visible receipt on each path. Source readiness and receipt are distinct evidence. A completed attempt must carry the same typed source key, window, count and verdict. A partial attempt supplies neither a complete snapshot nor a completion bound. Never combine partials. Reject a conflicting snapshot, duplicate attempt identity or certain receipt before source readiness. A retransmission can preserve source identity while having its own attempt identity and times. An unknown bound remains unknown. The verifier takes UTC bounds and coverage from the caller and cannot attest how they were derived.
3. Reuse the existing timing checker for coverage, first-copy ordering and pair deadlines. Compare the current snapshot against its original tag and the outcome at exactly +300 seconds against +600 seconds from the current tag, inclusive. Keep expiry strictly inside the supplied split. Report source readiness, timely receipt, and first-copy identity separately. In this bench protocol the pair passes only with positive independent capture, a valid native verdict, source readiness by each deadline, and complete consumer receipt by each deadline. A certified coverage gap or an ambiguous first copy does not erase a known timely receipt. A missing receipt with complete coverage stays distinct from unknown coverage and a certified observation gap.

## Fixed cases

Exercise exact readiness and receipt at both deadlines, 1 ms lateness for each role, clock bounds straddling the cutoff, a source lower bound that excludes an earlier consumer receipt, and a source bound with no verified upper endpoint. Exercise native valid zero, unknown validity, observation loss and confirmed capture with complete or incomplete receiver coverage. Exercise same-record retries presented out of arrival order, an incomplete early attempt, incomplete alternative paths, simultaneous complete copies, conflicting digest inputs (changed count, verdict, window or source identity), duplicate attempt IDs and a reset that changes the continuity generation. Check the exact +300-second timestamp and expiry at the split stop. Exercise malformed integer and Boolean representations. The test oracle uses fixed expected classifications from these rules.

No aggregation or support audit is in scope. Keep 270 outer UTC dates, 180 valid fit dates, 70,212 development arrivals, both-class and opposing-history requirements, existing negative results, failed reproductions and test seals.

日本語　手書き記録だけで、1分窓の元記録、有効性、観測の確定、経路別の完全受信を照合する。境界と1 ms遅延、欠測と転送中断、再送と部分受信を検証する。現場機器と時計の証明は別に必要。

简体中文　仅用手写记录核对一分钟窗口的原始记录、有效性、观测完成和各路径完整接收。检验截止边界、一毫秒延迟、观测缺失、传输中断、重发及不完整副本。实际设备和时钟证明留待后续验证。

## Verification

🟢 [Done] The [offline verifier](../src/sara_engine/evaluation/field_receipt_bench.py) joins the typed source snapshot and each whole copy before passing UTC bounds and coverage to the existing receipt checker. It returns deadline status and first-copy evidence per receiver and across receivers. A proven source lower bound constrains every complete receipt. The independent source-readiness verdict remains required for a bench pass even when an on-time arrival is recorded.

The 28 fixed cases include a valid zero and deadline equality, source or consumer lateness by 1 ms, and an overlapping UTC bound. A covered receiver without a complete copy produces `missing`; an uncovered receiver leaves receipt unresolved. Capture loss is retained separately. An on-time copy remains evidence of timeliness when another path leaves first-copy identity ambiguous. Conflicting copies and malformed values are rejected before timing is evaluated.

```sh
PYTHONPATH=src:. python3.10 -B -m pytest -q -p no:cacheprovider tests/test_field_receipt_bench.py
```

**888 related tests passed**, including the earlier receipt, capacity and roadmap checks. CI now includes the fixed bench fixtures. No observation data, equipment, learner or sealed period was accessed.

🟠 [Next] Specify the physical witness. An independent trace of UTC PPS, the window latch, and when a consumer can read the complete count, ID and verdict is a candidate. The trace needs a measured error bound and a way to join restart or coverage gaps to the receiver journal. Prove those inputs on an isolated bench before relying on the verifier for actual source qualification.

日本語　28件の手書きケースと関連888テストが通過した。締切内の受信と初回コピーの特定は別判定とし、台帳に空白があっても確認済みの受信は保持する。次はUTC境界と完全な記録を読めた瞬間の差を独立に記録する方式を定める。

简体中文　28个手写用例及888项相关测试通过。分别判定按时完整接收与首次副本身份，台账存在空档时仍保留已确认的及时接收。下一步明确如何独立记录UTC边界与完整记录可读取时刻的差值。
