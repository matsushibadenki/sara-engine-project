# Independent field collection design

Design review completed 2026-12-14 JST. Site, operator, instrumentation, dates and permissions are unconfirmed. The plan is for a separate ground deployment with one original series and independent custody. Public metadata screening continues in parallel. [Roadmap](ROADMAP.md#parallel-paths-to-an-independent-task)

## Select the deployment and series

Prefer an existing independently operated outdoor monitoring site that can expose its original instrument record and host an audited receiver. Where the existing instrumentation cannot expose those boundaries, consider a dedicated pulse-count logger at a partner weather station or campus field site. Confirm that the operator can keep a stable installation through development and the sealed test, document equipment changes and clock maintenance, and act as test custodian. Check lineage against prior deployments before registration. Multiple receivers or formats for one instrument remain one series.

One candidate is the **native integer pulse count** of a single cup anemometer recorded in a fixed one-minute window. A pulse-input sensor such as the 03101 illustrates the acquisition interface. The site, sensor and original time-tag convention still require verification on the actual deployment. Retain raw counts, the logger's window boundaries and sampling configuration. A valid zero requires evidence that the counter and input were operational throughout the window. Check the installation for sensor stalls, disconnected or intermittent wiring, overflow and disabled input. Where the logger cannot distinguish an invalid interval from calm, mark it unknown. [Manufacturer pulse-input specification](https://www.campbellsci.com/products/03101-sentry-anemometer)

A preregistration candidate is whether the valid count from the same series at exactly `t+300s` exceeds the count at `t`. An observed increase is positive and valid equality or a decrease is negative. Missing, invalid, uncertain or late observations supply no label. Use the exact native count and the existing cutoff-known calendar/context controls. Preserve the eight-event history and 300-second maximum gap, the four-per-opposing-cell support requirement and the other registered support/effect gates. A finite integer range makes exact repeats plausible. Dependence within matching states and context, especially on calm versus variable-wind days, requires observed development evidence. Fix the field, label rule, context and representation before inspecting study outcomes. [Support contract](R2_CARDINGTON_SUPPORT_AUDIT.md) · [Exact timing verification](ROADMAP_NEXT_READINESS.md#exact-same-series-observation-and-receipt-verification)

## Connect the source and receivers through the original ID

| Boundary | Retain and check |
| --- | --- |
| Native capture journal | Allocate a scheduled-slot record in the source journal, with a persistent sequence namespace scoped to deployment, instrument/channel and continuity epoch. Retain the original record ID, expected slot, original UTC tag, actual window endpoints, count, validity verdict and reason, completion and availability evidence, configuration revision and payload digest. An invalid observation or documented missed slot retains a source-side status. Serial changes, resets, corrections and wraparound have explicit boundaries. Retransmission preserves the original ID and native bytes. |
| Decision-time receiver | Give the decision path direct access to a complete, validity-bearing source record in the logger's clock domain. Require an auditable latch or equivalent atomic publication, with evidence that both value and verdict were available at the original tag. Check hardware capture and read ordering on the actual unit. A software timestamp assigned after the deadline, an instrument-only timestamp without decision-path access, or a record validated after the tag fails the current-record requirement. Keep a separate durable journal of the evidence. |
| Independent receiver | Record each arrival at the application boundary before duplicate suppression and downstream merge. Include original ID, path and attempt ID, digest, complete-read and validation times, and clock evidence. Complete receipt requires the entire matching record including its native verdict, readable by the declared consumer. Save first receipt per path and retain retries and failures. Record reception time, acknowledgement time and durable commit time separately. A crash with a coverage gap leaves first receipt unresolved. Conflicting bytes for the same ID require isolation and an audit event. |
| Coverage and clocks | Log capture, transmission, and receiving coverage independently over UTC intervals. Include maintenance, clock steps, unsynchronized intervals, reboot or queue rollover and log continuity. Use a common monotonic timebase to establish local ordering and date it against an independently checked UTC reference. Keep receiver clock error bounds, steps and holdover. For separate clocks, accept timely delivery only when the conservative availability bound is by the deadline. Report overlapped receipt-time intervals as ambiguous ordering. [Clock error model](https://chrony-project.org/doc/latest/chronyc.html) |
| Custody and export | Commit a dated manifest, logger configuration, source identity and digest-linked journal segments under operator custody. Give analysts only a development export with fit/confirmation partitions already fixed. Keep test segments and their access keys with the custodian. Hashes and inventory can verify integrity without exposing test outcomes. Audit queries and output for cross-split results and seal overlap. |

Derive absence only from covered intervals. A source-side missed or invalid slot identifies a capture problem. A confirmed, complete valid record with a complete receiver ledger showing no eligible receipt distinguishes a delivery gap. A missing source or receiver coverage interval remains unknown. A known timely copy can prove delivery even when another path's first-receipt evidence is incomplete. Neither incomplete copies across paths nor multiple retries create another usable observation. Apply those rules identically to each comparison arm.

## Capacity, commissioning and stop conditions

Use three chronologically ordered, disjoint windows fixed before collection and analysis. For planning, allow 240 fit dates and 120 confirmation dates plus a separate 90-date sealed test. These are scheduling allowances. The fixed gates still require at least 270 outer UTC dates, 180 eligible fit dates and 70,212 development arrivals. Require each class to have at least 500 cases on 20 fit dates and 200 on 10 confirmation dates, plus the registered exact-state, context and contrasting-history support. Keep 60-second minimum cutoff spacing and expiry strictly inside the split. A valid outcome at exactly `t+300s` must be completely received by `t+600s` inclusive. [Fixed numeric gates](ROADMAP_NEXT_READINESS.md#applying-the-fixed-numeric-gates-to-development-capacity)

| Hypothetical availability on the 360-date development envelope | Fit dates / pairs | Confirmation dates / pairs | Total pair ceiling |
| --- | ---: | ---: | ---: |
| Native minute grid, immediate valid availability | 240 / 345,590 | 120 / 172,790 | 518,380 |
| Native five-minute grid, immediate valid availability | 240 / 69,118 | 120 / 34,558 | 103,676 |
| Minute grid, local current ready, future received 300 seconds after its tag | 240 / 345,590 | 120 / 172,790 | 518,380 |
| Every current copy completes one second after its native tag, or every outcome copy completes 301 seconds after its tag | 0 / 0 | 0 / 0 | 0 |
| Minute grid, local current ready, future can only be read in a complete daily noon UTC batch | 240 / 1,440 | 120 / 720 | 2,160 |

These are optimistic ceilings. The manifest screen and direct UTC tick enumeration agreed for all six scenarios, including the two zero cases separately. The inputs used a midnight UTC anchor, disjoint 240/120-day spans and an adjacent 90-day seal. For the batch case, availability is noon for tags through noon and next noon for later tags. Class counts and eligible dates remain unobserved. Even the five-minute plan loses the numerical case after more than 33,464 eligible pairs disappear from its ideal ceiling. At one record per minute, 450 dates imply 648,000 nominal slots before retries and diagnostics. Size the journals and outage backlog from measured row sizes and the planned retry/retention limits before commissioning.

1. Confirm a named site/operator, sensor and clock path. Record the publication boundary and admissible receivers for each role. Demonstrate cutoff readiness before committing to a long deployment. Keep the site under normal operation so outcomes are independent of the learner.
2. Preregister a bounded commissioning run on an isolated bench or commissioning namespace excluded from the study. Inject boundary equality and one-tick lateness, partial messages, reordered retries, conflicting duplicates, capture gaps, network loss, clock steps, buffer exhaustion and receiver restart. Verify independently that source/receiver coverage, exact ID joins, validity, original first-receipt evidence and split-only export survive these cases. Stop if cutoff readiness, journal recovery or test isolation cannot be established.
3. Freeze deployment identity, dates, field, label and access before the study. After the period, run the development-only feasibility audit ahead of any learning. Stop on missing provenance, insufficient capacity, either class or paired-history support, or seal contamination. Any alternative configuration requires its own registered review. Existing thresholds, failed reproductions, negative results and test seals stay in force.

🟢 [Done] Specified a candidate design and verified its timing ceilings using the existing offline screen. ⭕️ [Pending] Site agreement, hardware proof, commissioning, collection and observed support. No site was contacted and no live deployment, data acquisition, learning or test access took place.

## 日本語

独立した地上観測の運用者に、単一機器の観測窓・整数の元記録・締切時点の有効性を記録してもらう設計を検討した。元の記録IDで、同一時計内の締切時の読出しと、経路ごとの重複排除前の初回完全受信を照合する。観測欠測、転送中断、台帳や時計の証拠不足を区別する。候補は風速計の1分パルス数で、5分ちょうど後の増加を遅延結果とする。クラスと対照履歴の支持は未確認。

計画上の訓練240日・確認120日では、1分系列の即時利用を仮定した上限は518,380件。全経路で現在値が元時刻より1秒遅い場合は0件で、結果が毎日正午の一括受信だけなら2,160件。訓練180有効日、開発70,212件、外枠270日、訓練各クラス500件・20日と確認各200件・10日、同一現在状態・文脈での対照履歴の条件を維持する。別管理のテストを確保し、サイト・機器確認と隔離試験の後に収集判断を行う。既存の負の結果とテスト封印を維持した。

## 简体中文

拟由独立地面观测运营方记录单台设备的测量窗口、原始整数记录和截止时的有效性。按原始记录 ID 核对同一时钟域内的截止可用性，以及各路径在去重前的首次完整接收。区分观测缺失、传输中断、台账覆盖不足和时钟不确定。候选为风速计的一分钟脉冲数，以恰好五分钟后计数是否增加作为延迟结果。两类和对照历史的支持仍待验证。

拟定240个拟合日和120个确认日。一分钟系列若即时可用，上限为518,380条。所有当前值路径若均晚于原时标一秒，上限为零。结果若只能通过每天正午的批次接收，上限为2,160条。保留开发期外围270日、拟合180个有效日、开发70,212条、拟合每类500条且覆盖20日、确认每类200条且覆盖10日，以及相同当前状态和上下文中的对照历史条件。测试交由独立方保管，现场和设备验证及隔离试验通过后再决定采集。既有负面结果和测试封存保持有效。
