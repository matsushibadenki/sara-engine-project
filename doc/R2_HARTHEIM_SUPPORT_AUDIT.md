# Hartheim development format and support audit V1

## Preregistered contract

Use only the two individually selected Zenodo HTTPS content endpoints, in this order. One request per file, no redirects or retries, identity encoding, 30-second socket timeout and 120-second acquisition deadline. Check exact published byte count and MD5, report SHA-256, and parse each file before requesting the next. Keep payloads in memory. Total payload cap 7,710,525 bytes. Stop without a combined support finding on any transport, identity or structural failure.

| UTC year | Record | File | Bytes | Published MD5 |
| --- | --- | --- | ---: | --- |
| 2023 | 18474615 | HARTHM_2023_Visibility_10min_UTC.csv | 3851745 | d0e0d52660f39e40c4cd89a7e46be9c4 |
| 2024 | 18474650 | HARTHM_2024_Visibility_10min_UTC.csv | 3858780 | 20c4230096fa9ea255244d37295820e7 |

Require UTF-8 CSV with comma separator, the three documented visibility fields and explicit From/To endpoints (optional UTC labels). Accept ISO dates and times separated by T or space with UTC suffix Z, +00:00 or implicit UTC per the product. Require each interval to be exactly ten minutes, UTC-grid aligned, strictly ordered and wholly in its registered year. Count absent rows separately. Only accept finite visibility in [0, 75] km and finite percentages in [0,100] both exactly zero. Classify sentinel, malformed or out-of-range fields as unavailable and report positive fill and missing flags separately. Keep exact published decimal values including the reported 75 km ceiling without inferring latent visibility.

This separate weather hypothesis uses eight contiguous eligible intervals through prediction cutoff t (the current interval's right endpoint). Contrast rising and falling signs of current minus oldest visibility while separately counting flat histories. Key is exact current visibility with UTC weekday, hour and quarter-hour. The result is positive if the immediately following ten-minute interval has mean visibility <=1 km (a published reporting threshold), otherwise negative. The result is available only at t+10 minutes. Missing or nonmeasured intervals break continuity. No window spans the 2023 fit and 2024 confirmation boundary. Assign dates by prediction cutoff, which must be inside the corresponding year. Count measured dates and eligible outcome dates separately. Require 180 eligible dates in fit and at least 180 over development, and at least 70,212 eligible arrivals over development. Report class counts and distinct dates (fit >=500/class on >=20 dates, confirmation >=200/class on >=10 dates), repeated keys, keys with both classes and keys with rising and falling histories. Require at least ten exact keys per split with >=4 observations for each of two opposing direction/class cells. Also report >=80 observations per direction among opposing-outcome keys as a stricter descriptive count. Publish only aggregate counts and receipts.

A pass only addresses these format and structural support gates. The original Kitchen ON hypothesis, current-state definition, evidence/effect thresholds, strongest current-state and event-driven scalar controls, matched actual local updates, and previous negative results remain unchanged. No learners, model scores or resource measurements. All previous seals and the entire 2025 Hartheim payload stay sealed. If evidence is insufficient, hold Hartheim comparison and prioritize independent metadata candidates without retuning this contract.

[2023 deposit](https://zenodo.org/records/18474615) · [2024 deposit](https://zenodo.org/records/18474650)

## Execution result

🟢 [Done] Registered in commit `1e36e0a` before any CSV request. The registered 2023 body passed the byte-count and MD5 checks (3,851,745 bytes, SHA-256 `0415802be776b6198586685a5eebd1130196530328d2d37084da2d39b1b44168`). Header and endpoint syntax reached the structural check, which rejected an out-of-year, overlapping, off-grid or non-ten-minute UTC interval. This receipt identifies the file and the failing check. The audit did not retain row-level detail, so the exact cause remains unresolved. Both publishers' revision notes identify From/To as aggregation endpoints. The notes do not settle the precise interval discrepancy. [2023 revision metadata](https://zenodo.org/api/records/18474615) · [2024 revision notes](https://zenodo.org/records/18474650)

The stop occurred before requesting 2024. No payload was saved. Zero-fill and zero-missing coverage, 180 eligible days, 70,212 usable arrivals, exact-current recurrence, contrasting histories and both-class support remain inconclusive. Seventeen targeted and roadmap tests passed, including opposite outcomes at one exact current key, missing-row and quality breaks, split boundaries, off-grid and overlapping intervals, and support thresholds. Keep Hartheim comparison on hold. Prioritize an independent candidate with explicit timestamp semantics and separately retrievable development files. Prior negative results and all seals, including Hartheim 2025, are preserved.

日本語　2023年のCSVは公表サイズとMD5に一致したが、UTC区間の検査で停止した。2024年は取得せず、全支持条件は未判定。2025年のテスト封印を維持した。

简体中文　2023年CSV的大小和MD5与目录一致，但UTC区间结构检查停止。未获取2024年文件，支持条件尚未判定，2025年测试集保持封存。
