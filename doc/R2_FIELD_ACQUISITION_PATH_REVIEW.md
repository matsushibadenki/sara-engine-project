# Acquisition paths at the native observation cutoff

Finite review registered before its synthetic checks. Compare exactly three candidate local acquisition paths against the existing one-minute pulse-count task. Keep the physical measurement window `[t−60s, t)`, original UTC end tag `t`, native count, original ID and validity semantics fixed. The current record has to be available to the declared consumer by `t`. The outcome remains the same-series value at exactly `t+300s`, completely received with validity by `t+600s`. [Timing witness](R2_FIELD_HARDWARE_TIMING_WITNESS.md) · [Field protocol](R2_FIELD_RECEIPT_BENCH_CONTRACT.md)

## Candidate paths and stopping rule

| Candidate | Proposed sequence | Evidence needed to survive the static review |
| --- | --- | --- |
| 03101 and CR1000X, local table consumer | Source pulse accumulation, native scan tag, program/table result, local reader | A complete current result and its validity must be available to the consumer by the scan-start tag. The normal scan-start-tagged configuration generates its result within the scan. [Logger timekeeping](https://help.campbellsci.com/CR1000X/Content/shared/Maintain/Troubleshooting/Time_Keeping.htm) |
| STM32-style timer capture with CPU consumer | Conditioned pulse count, boundary capture of the timer counter, DMA transfer, assembly of the verdict and payload, CPU read | The captured counter and validity must reach the CPU's declared input by the same boundary that triggers capture. Hardware capture and DMA are available primitives. A timer capture event can trigger DMA, with downstream availability following the transfer. [Timer capture example](https://www.st.com/resource/en/application_note/an4776-using-the-stm32-dma-controller-stmicroelectronics.pdf#page=27) · [DMA request semantics](https://www.st.com/content/st_com/en/technical-documents/an5593-how-to-use-the-gpdma-for-stm32-mcus-stmicroelectronics_asset/chunk-005-topic-an5593-gpdma-config-timers.html) |
| FPGA counter with a synchronous local consumer | Input conditioner and synchronized count, native boundary launches a new snapshot, consumer accepts it | For a consumer sampling a register at the same boundary that launches a new snapshot, demonstrate correct value at the consuming register's setup and hold aperture. The input registers and output path have timing constraints. Omitting a synchronizer stage does not supply evidence of a valid read for transitions in that aperture. [NI digital I/O delays](https://knowledge.ni.com/KnowledgeArticleDetails?id=kA00Z0000019RHuSAM&l=en-US) · [AMD setup/hold constraints](https://docs.amd.com/r/2025.2-English/ug903-vivado-using-constraints/Output-Delays) |

Compare the specific placements of the consumer in this table. A different placement or an instrument-defined pre-existing record would need separately verified identical task semantics. A configured early latch, suppressed final input, widened observation window or revised UTC tag cannot make a current record eligible. Physical exclusion of pulses before the native end would need evidence from the instrument protocol that applies to the complete window and preserves its semantics. A retrospective pulse trace can diagnose correctness but cannot supply an online validity verdict at the cutoff.

## Fixed offline check

Use seven hand-defined timing scenarios and one pair of pulse traces. Use exact nanoseconds relative to the original deadline, taken as zero. The numbers exercise operation order and inclusion of equality. They are synthetic offsets. For each timing scenario, take the maximum lower and upper endpoints of the completed count, native validity and ID bounds at the declared consumer. Check timeliness with the existing receipt deadline predicate and independently by enumerating combinations of the given endpoints. Represent overlap as unknown.

| Case | Count bounds | Native validity bounds | ID bounds | Expected |
| --- | --- | --- | --- | --- |
| Within deadline | −5 to −3 | −3 to −2 | −4 to −1 | On time |
| Same-edge logical equality | 0 to 0 | 0 to 0 | 0 to 0 | On time |
| Table read after scan tag | 1 to 4 | 2 to 5 | 1 to 3 | Late |
| CPU read after timer-triggered DMA | 1 to 2 | 3 to 4 | −3 to −2 | Late |
| Consumer sees newly launched FPGA register after its clock edge | 1 to 2 | −3 to −2 | −4 to −3 | Late |
| Count ready, validity late | −2 to −1 | 1 to 1 | −2 to −1 | Late |
| Consumer timing straddles cutoff | −1 to 1 | −2 to −1 | −2 to −1 | Unknown |

For the pulse-trace counterexample, assume an early freeze at `t−2ns`. Use an otherwise empty window and another window with one pulse at `t−1ns`. The early-freeze prefixes are identical. Counts through the native end differ by one. A deterministic read of the same frozen prefix cannot be correct for both. This rejects a generic earlier-snapshot workaround on this roster, while leaving logical equality available as a control for evidence of an actual atomic consumer boundary.

Retain all original time and support gates, including the 270-date outer envelope, 180 eligible fit dates, 70,212 development arrivals, both classes, and opposing histories within matching current state and context. Verify without acquiring any observations, purchasing hardware, running learners, or accessing sealed periods.

日本語　CR1000Xの表を読む経路、タイマー捕捉後にDMAを通してCPUで読む経路、FPGAの境界で新しい記録を作り同期回路で読む経路を比較する。窓の最後のパルス・有効性・元IDが意思決定側に揃う時刻を固定条件で判定し、早い時刻で記録を固定する方法は窓終端直前のパルスを失い得ることを反例で調べる。

简体中文　比较CR1000X表读取、计时器捕获并在DMA后由CPU读取、以及在边界发布新FPGA记录后由同步逻辑读取三条路径。按固定条件核验决策端何时同时获得窗口的最后脉冲结果、有效性与原始ID。用反例检查提前冻结的记录可能丢失窗口结束前最后一个脉冲。

## Result and priority

🟢 [Done] The existing comparator and independent endpoint enumeration agreed on all seven timing cases. Exact equality was accepted. A delayed count or validity field made the record late, and straddling evidence remained unknown. The early-freeze counterexample produced the same empty prefix for both traces and native counts of zero and one. All 888 related tests passed and the selected roadmap gates remain consistent.

All three placements under review depend on an operation after the native cutoff to provide the new current snapshot. The CR1000X's scan-start tag precedes its table result. The timer-triggered DMA path gives the CPU the captured data after the triggering edge. The synchronous FPGA path can place the count, verdict and ID in a register on the boundary, but a downstream register clocked at the same edge cannot validate the newly launched value during its setup aperture. Moving the sampling edge later would move consumer availability past the deadline. The synthetic equality control represents what would qualify if independently evidenced. It does not identify such a path on the screened hardware. No path advances to a physical pulse sweep on the evidence recorded here.

Prioritize an existing independent public or operator-maintained deployment whose authoritative current record and validity are already accessible at its native decision tag, with independently logged future receipts. Start with documentation of that event boundary and a dated receiver-coverage ledger. Resume the pulse hardware branch if a different acquisition path can be evidenced against the same original observation window and deadline. Retain negative results, failed reproductions, and test seals.

日本語　7つの時刻条件と早期固定の反例を検証した。比較した3経路は、いずれも元の締切後の処理が現在値の読出しに必要だったため、隔離実機試験は保留した。元の時刻で値と有効性を利用でき、遅延結果の受信も照合できる既存観測を優先する。

简体中文　核验了7个时序用例及提前冻结反例。三条受审路径均需要在原截止之后执行操作才能读取新的当前记录，因此暂缓隔离硬件试验。优先查找原时标已有有效当前记录、并可核对延迟结果完整接收的既有观测来源。
