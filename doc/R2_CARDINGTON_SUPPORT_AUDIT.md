# Cardington development format and support audit V1

## Preregistered contract

Use the Met Office Cardington unfilled one-minute core product, ground-level 2 m Campbell CS125 only. Fit is 2022 and confirmation is 2023 (365 daily files each), using the [fixed directory and filename pattern](ROADMAP_NEXT_READINESS.md#cardington-one-minute-visibility-metadata-audit). Use only CEDA HTTPS OPeNDAP DAP2 binary projections of `time,time_bnds,visibility_cs125_2m,qc_flag_visibility_cs125_2m` for these dates. No full files, redirects or retries. At most 730 GETs, eight concurrent requests, 40,960 response body bytes per request (29,900,800 total), 30-second socket timeout and 45-minute run ceiling. Use identity encoding. Keep responses in memory and retain only aggregate evidence. Process dates in chronological order, stop scheduling on failure, drain already submitted requests and withhold combined support findings on any transport or structural failure. No request for 2024 or any earlier sealed test payload. Use at most 525,600 exact current keys per split, derived from the per-year minute ceiling.

Decode all four declared arrays with exact shapes, scalar types and 1,440 rows. Accept start, midpoint and end only within 0.001 seconds of the expected UTC grid at daily midnight plus minute offsets (midpoint +30 seconds, right bound +60 seconds), using Gregorian hours since the documented epoch. The tolerance addresses binary serialization only. Reject incompatible layouts or invalid time boundaries. Count each quality flag; reject unknown codes. Eligible readings require flag 1 and finite visibility in [0,75] km. Report missing flag 7, the fill sentinel 1e10, suspect flags 2–6, bad flag 8, unused flag 0 and invalid good-flag values separately. Neither fill values nor flags other than 1 count as observations. Maintain continuity across daily files but reset at the year boundary or any unavailable minute.

For a separate weather hypothesis, at cutoff t use eight contiguous eligible minutes ending at t, the current interval's right UTC bound. Key by exact stored CS125 value, UTC weekday, hour and quarter-hour, without rounding or sensor substitution. Compare signs of current minus oldest visibility and count flat histories separately. Outcome is positive when the one-minute mean ending at t+5 minutes is <=1 km, otherwise negative. That interval begins at t+4 minutes. Require all intervals through delivery to be eligible, and count dates by cutoff. Report measured and eligible dates, arrivals, per-class counts and distinct dates, repeated keys, both-class keys, rising/falling keys and exact keys where rising and falling histories have opposite outcomes.

Require >=180 eligible fit dates, >=70,212 eligible arrivals across development, >=500 per class on >=20 dates in fit and >=200 per class on >=10 dates in confirmation. In each split require >=10 exact keys with >=4 observations in each of two opposing direction/class cells. Report >=80 observations per direction among opposing-outcome keys separately. Preserve the original Kitchen ON contract, evidence/effect thresholds, matched local writes, strongest current-state and event-driven scalar controls. This screen establishes structural support only. No training, model scoring, resource measurement or condition tuning. Preserve the Hartheim stop, previous negative results and all test seals.

## V1 execution stop

The first chronological response reached 40,960 bytes. Zero files passed validation. At most eight initial requests and 327,680 body bytes were permitted before the batch drained. No combined support report was issued. The four projected arrays alone require 41,760 bytes (1,440 records × 29 bytes), before the XDR counts and DDS header. The preregistered transport cap was too small.

## Preregistered transport correction V2

Run once with the same dates, projection, scientific contract, concurrency, timeout and deadline. Set the daily body cap to 49,152 bytes and the V2 total cap to 35,880,960 bytes. Across the stopped V1 batch and V2, allow at most 738 requests and 36,208,640 body bytes. No retries within V2. The only change to eligibility for execution is the corrected transport budget. Preserve the V1 stop and all test seals.

## V2 execution result

🟢 [Done] The V1 contract (`b1bcbd1`) and V2 transport correction (`f7149a9`) were committed before their respective observation requests. V2 validated all 730 daily projections, 1,051,200 UTC minute slots and their QC codes. It consumed 30,762,930 body bytes within the 35,880,960-byte V2 budget. SHA-256 of the concatenated binary per-response SHA-256 digests, in date order, is `50f33430513ecaf3ab003b1e75bff630e0fd21d13c97c6ad87ac45bf67383636`. Responses were held in memory. The 2024 payload remained sealed.

| Measure | 2022 fit | 2023 confirmation |
| --- | ---: | ---: |
| Minute slots | 525,600 | 525,600 |
| QC 1 | 487,444 | 525,272 |
| QC 7 | 38,156 | 328 |
| Fill sentinel / invalid QC 1 values | 0 / 2 | 0 / 2 |
| Accepted measured minutes | 487,442 | 525,270 |
| Measured dates | 341 | 365 |
| Eligible cutoff dates | 341 | 365 |
| Eligible arrivals | 487,346 | 525,222 |
| Positive arrivals / dates | 13,584 / 119 | 13,530 / 135 |
| Negative arrivals / dates | 473,762 / 341 | 511,692 / 365 |
| Exact current keys | 478,901 | 514,123 |
| Repeated exact keys | 3,306 | 3,685 |
| Keys with both classes | 36 | 41 |
| Keys with rising and falling histories | 1,186 | 1,333 |
| Keys with opposing direction/class cells | 16 | 11 |
| Keys with at least four per opposing cell | 0 | 0 |
| Opposing-outcome keys with at least 80 per direction | 0 | 0 |
| Arrivals with flat histories | 4,381 | 6,758 |

The coverage and both-class gates pass, including 341 eligible fit dates and 1,012,568 eligible development arrivals. The opposing-history gate fails in both splits. Exact current states recur, but the registered direction/class cells lack support. The audit establishes a support shortfall for this task and leaves predictive or causal effects undetermined. Stop before comparison and prioritize an independent task whose native current values can recur with adequate opposing outcomes. All prior conditions, failures and seals remain in force. Twenty-three targeted regression and roadmap tests passed.

日本語　UTC区間と品質フラグは730日分で検証済み。適合341日と開発1,012,568件、両クラスの条件は通過したが、反対方向の履歴と異なる結果が各4件以上ある現在状態キーは両年とも0件。比較を保留し、2024年を封印した。

简体中文　已核查730天的UTC区间和质量标志。拟合期341个有效日、开发期1,012,568个有效样本和双类别门槛均通过，但两个阶段均无满足每个相反方向与类别单元至少四例的当前状态键。暂停比较，2024年继续封存。
