# Hardware timing witness for the original UTC cutoff

Design and finite offline verification protocol. This work reviews a possible bench setup for Tsukuba or the reserve site and assumes a separate commissioning namespace. No hardware run, observation acquisition, operator contact, learning or scoring is part of this protocol. [Field equipment review](R2_FIELD_SITE_AND_LOGGER_SCREEN.md) · [Offline receipt verifier](R2_FIELD_RECEIPT_BENCH_CONTRACT.md)

## What the bench must observe

| Signal or record | Required evidence |
| --- | --- |
| UTC reference and observation window | Use a separately calibrated timing chain and single time-interval recorder with enough input channels. Log PPS, second labels, native gate start/end and power/clock state. Pin antenna, receiver, cable delays, time scale, leap handling and clock epoch. The NI PXI-6683H is a candidate witness because it can time-stamp input edges. Its nominal timebase resolution establishes only the resolution of the recorder. Treat any reference accuracy as an uncertainty bound supported by the deployed calibration and validated operating state. [NI timing module](https://www.ni.com/en/shop/hardware/system-timing/model-pxi-6683h) · [NIST time traceability](https://www.nist.gov/publications/metrological-and-legal-traceability-time-signals) · [NIST GNSS transfer](https://www.nist.gov/pml/time-and-frequency-division/time-services/one-way-gnss-time-transfer) |
| Native count and validity | Feed a controlled pulse source into a characterized input stage. Capture the input and window gate independently. Observe a single atomic publication of the count, native validity and original ID through a latch or fixed-width register. An FPGA and compatible digital I/O are candidates for the timing path after pulse conditioning. Include propagation and channel skew in the uncertainty budget. A health verdict covers the observation window and becomes unknown on a disabled or unresolved input, counter overflow, a stalled sensor, or lost clock evidence. Confirm pulse conservation and known valid zero with injected pulses and fault cases. [NI digital I/O specifications](https://www.ni.com/docs/en-US/bundle/ni-9401-specs/page/specs.html) |
| Decision consumer visibility | Observe the actual read/accept boundary on the declared local decision path. On that boundary the complete payload and digest must match the latched native ID, window, count and verdict. Timestamp a data-valid/read-complete strobe tied to the same retained payload evidence. Pin the qualifying consumer location. A source-ready strobe only attests that source boundary. A GPIO marker emitted later by software needs its own delay bound. TCP reception, broker acceptance and file commit are distinct boundaries. |
| Receiver journal continuity | On each eligible receiver, bind full native ID, digest, attempt, pre-dedup completion and UTC bounds to a boot/clock epoch and a durable sequence. Inject a partial frame, retry, receiver crash before journaling, clock step and replay after restart. A restart permits a new covered segment after synchronization and journal continuity checks. The unproven interval stays uncovered until independent evidence accounts for all eligible receipts within it. Keep a known timely copy separate from the identity of the first complete copy. [Existing receipt checker](../src/sara_engine/evaluation/receipt_deadline.py) |

Record pulse-edge sweeps just before, across and after the registered boundary, including an ambiguous setup/hold region. If that aperture can change the count or the timely validity verdict for an interval, leave the record unresolved. Use only one study instrument series in later qualification. A separate recorder witnesses the acquisition and consumer edges. The CR1000X may serve as recorder or forwarder for a future design if its role is documented. Its ordinary scan-start-tagged publication remains ineligible for current receipt.

## Timing feasibility and fixed counterexamples

Let `A` be the UTC interval enclosing the earliest and latest plausible time that the declared consumer has the entire valid record. Let `D` enclose the relevant deadline. Verify on time when `A.upper <= D.lower`, late when `A.lower > D.upper`, and unknown otherwise. If witnessed duration uses a shared counter, cancel only a proved common offset in the difference and retain differential channel delay, drift, phase and quantization. Comparing with the physical PPS edge alone establishes ordering relative to that edge. Add its residual UTC error when evaluating the original UTC deadline. With separate clocks use each independently evidenced UTC bound.

If the full native window closes at `t` and publication **requires a strictly positive delay after that close**, the current path cannot satisfy readiness by `t`. The condition is causal. A finer recorder or a timestamp for the window close cannot fix it. A local latched boundary merits further review only if an independent trace can prove consumer visibility by the same native tag and retain the registered window and validity. Exclude architectures shown to depend on post-boundary processing for the current record. Do not shift the observed window, redefine the native tag or round a late edge into equality to admit a record. For the outcome at exactly `t+300s`, evidence must show complete valid receipt by `t+600s`, inclusive.

For the finite screen, use exact integer nanoseconds relative to the given deadline. Compare eight fixed cases through the existing bounded deadline function and an independent endpoint check. Then convert the three specified receipts to the millisecond bench domain by rounding lower endpoints down and upper endpoints up. Sub-millisecond late evidence that becomes ambiguous under this outward conversion stays ineligible in the millisecond verifier. Keep the original nanosecond evidence for exclusion.

| Case | Availability interval | Deadline interval | Expected |
| --- | --- | --- | --- |
| Earlier | −1100 to −101 ns | 0 to 0 ns | On time |
| Equality | 0 to 0 ns | 0 to 0 ns | On time |
| Post-close propagation | 1 to 100 ns | 0 to 0 ns | Late |
| Uncertain ordering | −100 to 100 ns | 0 to 0 ns | Unknown |
| PPS appears early, residual UTC uncertainty crosses boundary | −70 to 30 ns | 0 to 0 ns | Unknown |
| Separate deadline clock uncertainty | −70 to −30 ns | −50 to 50 ns | Unknown |
| Receiver lost before coverage could resume | Unknown | 0 to 0 ns | Unknown |
| Future receipt exactly at expiry | 0 to 0 ns, relative to expiry | 0 to 0 ns | On time |

Millisecond conversions for the Earlier, Post-close propagation and Uncertain ordering cases must give respectively `[-1, 0]`, `[0, 1]` and `[-1, 1]` ms. The first stays on time and the other two are unknown at that resolution. The finite test stops after these eleven comparisons. This review supplies implementation requirements for a later isolated bench.

## Commissioning decision

Sequence the work around the most consequential unknown. Draw and review the actual local timing path first, from the final possible pulse through the decision consumer. Reject a demonstrably post-close path before wiring a field installation. If the proposed hardware path survives, preregister an isolated pulse sweep and power/clock recovery test for the named equipment and declared measurement-uncertainty budget. Stop on any impossible deadline, unresolved publication/identity evidence, or receiver coverage that cannot be recovered or marked as unknown. Only an independent site/operator, verified development-only export and test custody, and observed development support can qualify the task. The fixed 270 outer UTC dates, 180 valid fit dates, 70,212 eligible development arrivals, both-class and contrasting-history requirements remain in force.

🟢 [Done] All eleven predefined cases agreed between the bounded receipt checker and the independent endpoint check. A delay as small as 1 ns failed with a stated positive lower bound in the nanosecond review. Its outward-rounded millisecond interval stayed unknown. An early measured edge alone was insufficient when the residual UTC offset could place it after the deadline. The related suite passed all 888 tests and the selected roadmap gates remain consistent. ⭕️ [Pending] The actual input gate, local consumer, UTC error budget and receiver journal have no hardware measurements. Preserve all existing negative results, failed reproductions and test seals.

## 日本語

独立した時刻記録器にUTCのPPS、観測窓の終端、値・有効性・元IDの一括確定、意思決定側の読出し完了を記録させる。観測窓を閉じた後に必ず正の遅延を経て公開する構成は、元の締切に間に合わない。PPSとUTCの誤差、経路差、再起動の台帳空白を残し、締切をまたぐ不確実性は未確定とする。

## 简体中文

由独立计时设备记录 UTC 的 PPS、观测窗口终点、数值/有效性/原始标识的原子发布及决策端完整读取。若完整窗口关闭后仍有严格为正的发布延迟，则无法满足原始截止。保留 PPS 与 UTC 的残余误差、路径差和重启造成的台账空档。跨越截止边界的证据判为未知。
