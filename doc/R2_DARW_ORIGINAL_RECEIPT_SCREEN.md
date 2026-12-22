# DARW00AUS development metadata and first complete receipt

🟢 [Done] Screened Geoscience Australia's Darwin AU014 GNSS receiver as a separate field deployment. Used public station and format specifications, the production RINEX object-name catalogue and the paired-ledger and capacity CLIs. No RINEX, SBF, RTCM, observation or receipt-journal body was retrieved.

## Source, clock and receipt evidence

Use UTC 2023 for fit and UTC 2024 for confirmation. Keep 2025 onward sealed for this candidate. The International GNSS Service site log identifies DARW00AUS (`50134M001`) as a Geoscience Australia ARGN station. Section 3.26 lists a single Septentrio PolaRx5 serial `3070967` with firmware `5.5.0` from 2022-10-31 03:31 UTC to 2025-12-01 03:49 UTC. This is a dated equipment interval. It leaves actual uptime, boot generations, configuration continuity and outages within development unresolved. [IGS site log, §3.26](https://network.igs.org/api/public/download/DARW00AUS.log?lower_case=1) · [Operator installation announcement](https://lists.igs.org/pipermail/igsstation/2021/007357.html)

| Evidence | What remains necessary |
| --- | --- |
| The Septentrio format defines receiver-clock week `WNc` and time-of-week `TOW`, fields for receiver clock bias and jumps, and an `EndOfMeas` block that marks completion of output for a measurement epoch. `MeasEpoch.N1` is the native integer number of primary measurement sub-blocks, a candidate for naturally recurring current values. | Verify that the deployed logger captured these blocks and preserve a source serial, boot or continuity generation, epoch coordinates, and an original sequence or other unique key that survives retries. Verify the deployed clock configuration and UTC conversion, contemporaneous validity and when the complete measurement was available relative to the original tag. An epoch label on an end marker does not timestamp completion on the consumer clock. A RINEX value or archive timestamp cannot substitute for the native field and validity evidence. [Receiver clock](https://www.gnss-imu.com/down/upload/20220923/1663940448.pdf#page=58) · [Native count field](https://www.gnss-imu.com/down/upload/20220923/1663940448.pdf#page=292) · [Epoch end marker](https://www.gnss-imu.com/down/upload/20220923/1663940448.pdf#page=303) |
| NASA's CDDIS caster table names the GA stream `DARW00AUS0`. GA offers RTCM3 at 1 Hz, with best-effort latency and completeness. Its archive documentation separates 1 Hz quarter-hour products generated from the real-time streams from 30-second daily files. | Verify the dated station-to-caster route and any local SBF consumer, their separate UTC receive clocks, the first complete value plus validity for each original ID, and the pre-deduplication covered intervals. A stream mountpoint or typical latency supplies neither an exhaustive roster nor a per-original bound. Separate source acquisition gaps from transfer failures using independently covered source and receiver journals. [CDDIS caster table](https://cddis.nasa.gov/Data_and_Derived_Products/Data_caster_streams.html) · [GA timing and access](https://www.ga.gov.au/scientific-topics/positioning-navigation/positioning-australia/geodesy/gnss-networks/data-and-site-logs) · [GA high-rate transition](https://lists.igs.org/pipermail/igsmail/2020/007948.html) |

## Development-only catalogue

The public S3 `ListObjectsV2` queries used `public/highrate/<year>/<day-of-year>/00/DARW00AUS` and `public/daily/<year>/<day-of-year>/DARW00AUS` on the four development boundary dates below. No result was truncated. The date-scoped RINEX Query API probe for 2023-01-01 redirected and then returned HTTP 404. The production bucket confirmed date-selectable archive names independently. The native and receiver journal export remains unverified. [Public S3 access](https://data.gnss.ga.gov.au/docs/rinex-file-s3/v1.0/s3-access.html) · [Directory layout](https://data.gnss.ga.gov.au/docs/sftp/v1.0/sftp-access-combined.html) · [RINEX Query API](https://data.gnss.ga.gov.au/docs/rinex-file-query/v2.0/web-api-access.html)

| Development date | 1 s `S_…_15M_01S_MO` names in catalogue hour 00 | Listed `LastModified` for 00:00 object, UTC | 30 s `R_…_01D_30S_MO` object |
| --- | ---: | --- | --- |
| 2023-01-01 | 0 | — | 1 |
| 2023-12-31 | 4 | 2023-12-31 00:17:04 | 1 |
| 2024-01-01 | 4 | 2024-01-01 00:16:59 | 1 |
| 2024-12-31 | 4 | 2024-12-31 00:17:22 | 1 |

The January 1, 2023 high-rate prefix had no matching names, alongside one receiver-derived daily observation object. This establishes a catalogue difference within the queried prefixes. The listed object modification times do not show when the first version or an individual streamed epoch arrived. RINEX `S` denotes a stream-derived file and `R` a receiver-derived file. The format's time system is identified by the observation file metadata, independently of the operator's stated UTC packaging schedule. A filename alone cannot align native receiver ticks or certify its complete contents. [Fit metadata listing](https://ga-gnss-data-rinex-v1.s3.ap-southeast-2.amazonaws.com/?list-type=2&prefix=public%2Fhighrate%2F2023%2F365%2F00%2FDARW00AUS) · [Confirmation metadata listing](https://ga-gnss-data-rinex-v1.s3.ap-southeast-2.amazonaws.com/?list-type=2&prefix=public%2Fhighrate%2F2024%2F001%2F00%2FDARW00AUS) · [RINEX 3.04, Appendix A](https://files.igs.org/pub/data/format/rinex304.pdf#page=57)

## CLI results and fixed ceilings

Run `PYTHONPATH=src:. python3.10 -B -m scripts.eval.paired_ledger_screen` on a declared 1 s grid at 00:05:00 UTC on each of the four dates. The eight required tags span 00:04:53–00:05:00. The exact delayed result is at 00:10:00 and receipt expiry is at 00:15:00, inside its development split. For each window, the CLI accepted the nominal geometry and returned `unknown` for both deadline timing and first complete receipt, with all nine source slots unknown. The input below shows the December 31 fit window. The site configuration and catalogue supply no native source row or covered receiver copy to enter. The held cases therefore evaluate admission with incomplete metadata. An empty receipt report means no original reached the join. [Paired-ledger CLI contract](R2_PAIRED_LEDGER_PREFLIGHT.md#source-review-with-first-complete-receipt)

```json
{
  "series_id": "DARW00AUS/3070967/fw5.5.0",
  "grid": {"start": 1672531200, "stop": 1704067200, "anchor": 1672531200, "period": 1},
  "cutoff": 1703981100,
  "split_span": [1672531200, 1704067200],
  "source": [],
  "source_journal_coverage": [],
  "receivers": [{"series_id": "DARW00AUS/3070967/fw5.5.0", "receiver_id": "GA-NTRIP", "copies": [], "ledger_coverage_spans": [], "receipt_clock_offset": [null, null]}],
  "receiver_roster_complete": false
}
```

The manifest CLI used nominal continuous calendars and no exhaustive native catalogue scope. Each cutoff keeps its consecutive history, exact +300-second result, inclusive +600-second receipt limit, strict split expiry and minimum 60-second spacing. An independent integer count over `range(start + 7, stop - 600, 60)` agreed with the ideal split totals. [Manifest CLI](TOOLS.md#independent-source-screening)

| Scenario | Potential fit dates / cutoffs | Potential confirmation dates / cutoffs | Development ceiling |
| --- | ---: | ---: | ---: |
| Uninterrupted 1 s grid with ideal immediate valid receipt | 365 / 525,590 | 366 / 527,030 | 1,052,620 |
| Only complete 15-minute snapshots for both current and outcome, granting instantaneous delivery at the boundary | 0 / 0 | 0 / 0 | 0 |
| All eligible current routes complete strictly after each original tag | 0 / 0 | 0 / 0 | 0 |

In the snapshot scenario the next batch is 900 seconds away. Any new result needs a batch by 600 seconds after cutoff. This is conditional on both roles using that batch route. GA's typical RTCM latency does not establish the all-routes case, since an earlier local consumer has yet to be verified. A whole-calendar ceiling leaves room for 180 valid fit dates and 70,212 arrivals and establishes no observed support. A discrete native count can repeat, but the metadata supply no class-by-date counts, exact-state repeats at the same cutoff-known context, or opposing-history counts. Outcome mapping and the full exact-state checks still require a separate development protocol. Retain at least 500 cases on 20 fit dates and at least 200 on 10 confirmation dates per class, with registered contrasting histories for both splits.

⭕️ [Pending] Hold DARW acquisition. Reopen with the deployed clock and SBF configuration, an independently covered native source-and-receiver witness joined by original ID, and a development-only export of those journals. Preserve all existing conditions, prior negatives, failed reproductions and test seals. Use the first-receipt CLI on a real joined witness when these metadata exist.

日本語　DARW00AUSの実機3070967・ファームウェア5.5.0が2023〜2024年の開発期間を覆うことを確認した。4日の公開目録から1秒値の15分ファイル名12件を照合し、両開発区間の台帳CLIでは履歴8件と正確に5分後の結果の全9枠が原記録未確認となった。即時受信の理想上限は訓練365日・開発1,052,620件で、15分一括のみの経路では0件。締切時の有効性、初回完全受信、実際の有効日・件数、両クラスと対照履歴は未確認。観測本体を取得せず、負の結果とテスト封印を維持した。

简体中文　DARW00AUS的3070967号设备及5.5.0固件覆盖2023至2024年开发期。公开目录的四个日期匹配到12个每秒观测的15分钟文件名。台账CLI在两个开发分段中均无法识别八条历史和正好五分钟后的结果所需的九个原始记录。立即接收的理想上限是365个拟合日及1,052,620条开发记录，仅依赖15分钟批次时上限为零。截止时有效性、首次完整接收、实际有效日数和条数、两类及对照历史仍待验证。未获取观测本体，保留既有阴性结果与测试封存。
