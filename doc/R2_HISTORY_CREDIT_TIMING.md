# History and credit timing preflight V1

## Registration before implementation

Freeze a metadata-only screen for the [two next roadmap items](ROADMAP.md#priorities) at baseline `8aac8ed`. Review one remaining station, ARSO Bilje M402, using public documents and code only. Seek the deployed 2024–2025 SM05 UTC window, original ID, cutoff validity, complete local and onward receipt before deduplication, route coverage across gaps and restarts and development-only export. If unresolved, hold the source and stop sequential ZIP reviews. Use the 60-second catalogue cadence only as a conditional grid.

### Independent outputs

1. For a single uninterrupted regular grid with period p, report the span of eight consecutive **fresh** native observations ending at t, whether adjacent gaps are at most 300 s, whether a tag exists at exactly t+300 s, and the positions whose ages are in [0,300] s at t. Add this as an opt-in diagnostic to the existing manifest CLI. Each period applies only within one homogeneous run. Keep the manifest's split, lineage, receipt and cadence-change calculations authoritative for capacity. No grid evidence means unknown. A grid alone proves neither actual timeliness nor usable history.
2. For an explicit same-series window, require eight ordered distinct originals including the current record, a separate same-series outcome and one half-open development split. Use exact integer ticks with a declared scale. A missing observation time may be represented by an unknown slot. Reject malformed metadata, conflicting IDs or attempts and mixed series. Require nondecreasing times, adjacent gaps of at most 300 s, history inside the split, at least 60 s since any previous cutoff, outcome at exactly +300 s, and expiry at +600 s strictly before split end. Use the existing receipt checks for capture, native validity, complete value and verdict by t for inputs and by inclusive t+600 s for the outcome. Keep first-copy identity separate from proven timely delivery. Count each original once across retries. No merging partials or replacing absent results with a class.
3. Report time-eligible original IDs at creation, independently of receipt order, and evaluate the requested direct credit mapping (default all eight). A separately specified nonempty subset can be checked without removing any history from the support check. Never choose a subset automatically. Preserve the [frozen six-arm proposal validator](R2_LOCAL_CREDIT_CONTRACT.md) and compare its age decisions on synthetic IDs. A proven violation excludes the corresponding mapping. Unresolved evidence stays unknown unless another condition rules it out. A compatible timing result only concerns the supplied metadata. No training, actual writes, scoring, retrospective retiming or source authorization.

### Verification and decision

Use fabricated times and records only. Enumerate regular integer periods 1–600 s and cross-check against explicit tags and the existing local-credit validator. Report 30, 40, 60 and 300 s separately. Check irregular gaps, total ages and adjacency at 300 and 301 s, equality and one-tick offsets for cutoff spacing, exact outcome, value and verdict receipt and split boundaries. Include reordered retries, duplicate originals, incomplete coverage, ambiguous first receipt, invalid or unknown evidence, malformed types, foreign series and a requested subset that cannot rescue a broken history. Check that the optional CLI field leaves old output intact, including lineage holds. Stop on inconsistent reference decisions.

Keep 270 outer dates, 180 valid fit dates, 70,212 development arrivals, both classes (500 on 20 fit dates and 200 on 10 confirmation dates each), exact current state and context, opposing history support and all effect and actual-write gates. Preserve prior negatives, failed reproductions and every test seal including 2026 onward. No observations, live feeds, archive members, hardware, learning or resource measurements.

日本語　実装前に、8件の履歴、正確に5分後の同一系列の観測、10分以内の完全受信、局所更新の対象IDを個別に判定する。規則的な1〜600秒間隔と不規則な合成時刻、再送、分割境界を照合する。Biljeは公開資料だけで確認し、証拠不足なら保留する。

简体中文　实现前固定八条历史、恰好五分钟后的同系列观测、十分钟内完整接收和可更新ID的独立检查。用1至600秒规则间隔、不规则合成时间、重发和分割边界验证。仅核查Bilje公开资料，证据不足则暂缓。

## Verification after registration 5056f20

🟢 [Done] The [preflight](../src/sara_engine/evaluation/history_credit_timing.py) checks grid geometry and explicit windows separately. The [CLI](TOOLS.md#independent-source-screening) reports one conditional diagnostic per distinct cadence. Actual gaps, changes of cadence, provenance, validity and receipt still need individual evidence. Supply the last eight originals to `screen_history_credit` in time order. The caller must establish completeness of that sequence. The result separates timing from the identity of the first complete copy. A timely copy can establish availability even when the earliest receiver remains unknown.

The [synthetic tests](../tests/test_history_credit_timing.py) matched all 4,800 age decisions across 600 integer-second grids against the existing validator. Exact future tags were checked separately by enumeration. The compatible whole-second periods for direct credit to all eight are 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 25 and 30 seconds. Cutoffs remain at least 60 seconds apart.

| Period | History span | Exact +300 s | Positions within 300 s of creation, oldest indexed 0 | All eight and exact tag |
| ---: | ---: | --- | --- | --- |
| 30 s | 210 s | Yes | 0–7 | Yes |
| 40 s | 280 s | No | 0–7 | No |
| 60 s | 420 s | Yes | 2–7 | No |
| 300 s | 2,100 s | Yes | 6–7 | No |

For 64 irregular patterns we varied three adjacent gaps independently over 0, 1, 300 and 301 s, with four other gaps zero. All eight can receive direct credit only when their total span is at most 300 s. A request for just the current ID still failed whenever any gap exceeded 300 s. Missing times, late verdicts, retries, ambiguous receipts, conflicting IDs and split boundaries were exercised separately. A subset is an explicit design choice. The screen never drops older observer inputs or proposes a change to the registered learner.

## Bilje local receiver decision

⭕️ [Pending] ARSO's [Bilje station history](https://meteo.arso.gov.si/uploads/probase/www/climate/text/sl/stations/Bilje.pdf#page=3) describes five-minute precipitation reporting. Its [network overview](https://meteo.arso.gov.si/met/sl/climate/automatic_stations/description/) mentions telecom or GSM to a collection centre and separate local storage on some devices. The [national inventory](https://podatki.gov.si/dataset/podatki-o-meritvah-na-samodejnih-meteoroloskih-postajah) and [archive guide](https://meteo.arso.gov.si/met/sl/archive/) describe station products. None establishes the local or upstream receipt time of each one-minute SM05 particle count. The five-minute rainfall schedule cannot be assigned to that stream.

The [station entry](https://github.com/ltelab/DISDRODB-METADATA/blob/32ab64e60d2c9e5036f76505823ba081cf9a3d92/DISDRODB/METADATA/SLOVENIA/ARSO/metadata/Bilje.yml) gives M402, a 60 s cadence and a blank serial. The [reader](https://github.com/ltelab/disdrodb/blob/ccca01c72afc0ec074180ebe1e57c83bd29e1682/disdrodb/l0/readers/LPM/SLOVENIA/ARSO.py) parses a prefix without a UTC offset and removes device and clock fields. The [issue template](https://github.com/ltelab/DISDRODB-METADATA/blob/32ab64e60d2c9e5036f76505823ba081cf9a3d92/DISDRODB/METADATA/SLOVENIA/ARSO/issue/Bilje.yml) supplies no outage intervals. We could not verify the deployed logger, UTC measurement boundaries or a common original ID linking cutoff-ready values and verdicts to first complete receipt across routes before deduplication. Ledger coverage across restarts, capture loss and transfer gaps remains unknown.

The [release inventory](https://zenodo.org/api/records/17257452/versions) lists a station ZIP published on 2025-10-10. It spans earlier years and provides no verified development-only raw export. Even granting access at midnight UTC that day, every outcome in the nominal interval is late on this route. Earlier local receipt remains unknown. No ZIP, member or observation was fetched.

### Conditional capacity

Reused the [original screen](ROADMAP_NEXT_READINESS.md#arso-bilje-m402-alternative) with UTC calendar years 2024 for fit and 2025 for confirmation. Assume an uninterrupted minute grid from 2024-01-01 00:00 through 2025-02-28 23:49 inclusive and immediate valid delivery. For each split, enumerate minute cutoffs t with t+300 on the grid and t+600 strictly before split end. Then require t−420 at or after that split's start. This removes seven initial cutoffs per split. The last recorded tag constrains the observation, while the split end constrains expiry.

| Condition | Fit days / cutoffs | Confirmation days / cutoffs | Development |
| --- | ---: | ---: | ---: |
| Pair ceiling | 366 / 527,030 | 59 / 84,945 | 611,975 |
| Also require eight originals inside each split | 366 / 527,023 | 59 / 84,938 | 611,961 |
| Also require direct credit to all eight | 0 / 0 | 0 / 0 | 0 |
| Public ZIP as sole outcome route, even without direct credit | 0 / 0 | 0 / 0 | 0 |

The calendar could fit the day and volume thresholds. Actual valid dates, both classes and contrasting histories at matched state and context remain unknown. Hold acquisition. End sequential station ZIP reviews. Reopen on dated source and receiver evidence with the same original ID or new evidence resolving a recorded gap. All negative results, the failed reproduction and test seals including 2026 onward stand.

日本語　1〜600秒間隔で4,800件の更新対象判定が既存検証器と一致した。Biljeの公称1分間隔なら、各期間内で履歴8件と正確に5分後の観測が揃う上限は611,961件。更新時の年齢条件を満たすのは直近6件で、8件全てを直接更新できる窓はゼロ。現地の初回完全受信・締切時の有効性・原記録IDの対応と開発限定取得は未確認。両クラス・対照履歴の支持も未確認のため取得を保留し、同種のZIP調査を終了した。観測本体には触れず、負の結果とテスト封印を維持した。

简体中文　1至600秒间隔下的4,800次更新资格判断与原验证器一致。按Bilje标称一分钟间隔，各期内具备八条历史且恰好五分钟后有观测的上限为611,961条。只有最近六条满足时间限制，八条全部直接更新的窗口为零。尚未核实原始ID与现场首次完整接收、截止时有效性的对应关系及仅限开发期的获取方式。两类和对照历史支持仍未知。暂缓获取，结束同类ZIP逐站调查。未获取观测本体，保留负面结果和测试封存。
