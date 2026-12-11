# SARA Engine Roadmap

This page tracks current progress, priorities and the conditions for advancing. The historical roadmap contains the full experiment records, earlier decisions and detailed phase plans. [Roadmap history](ROADMAP_HISTORY.md)

## Current progress

| Status | Area | Evidence and remaining work |
| --- | --- | --- |
| 🟢 [Done] | Local route learning and capture | Actual local updates, delayed outcomes, retained-key probabilities and receipt acknowledgements verified in bounded synthetic runs. [Factorization evidence](SPARSE_PREDICTIVE_FACTORIZATION.md) |
| 🟢 [Done] | Independent scalar comparison | 700 receipts and 6,291 local updates matched through two reactivation cycles and their cooldowns. [Comparison](SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) |
| 🟢 [Done] | Durable receipt processing | Nine-route updates and receipt consumption commit together. Sequential processing, duplicate refusal and recovery were verified with local SQLite. [Durability](SPARSE_ROUTE_DURABLE_COMMIT.md) |
| 🟢 [Done] | Authenticated delivery | Separate test producers send authenticated JSON to the stdin CLI. Key rotation, tamper rejection and idempotent replay across restarts pass. [Ingress](SPARSE_ROUTE_DURABLE_COMMIT.md#separate-process-delivery-ingress) |
| 🟢 [Done] | Pilot observation summary | Client reports aggregate refresh acceptance, answer rates, measured request/body-byte totals and maximum refresh latency. Missing measurements remain explicit; independent acceptance remains pending. [Measurement scope](ROADMAP_NEXT_READINESS.md#pilot-observation-summary) |
| 🟢 [Done] | Knowledge-server compatibility | An offline checker matches the producer's answer guard and reports the source and Record version pins for the decision. [Cross-project evidence](ROADMAP_NEXT_READINESS.md#related-project-evidence-and-retrieval-compatibility) |
| ⭕️ [Pending] | Independent task and SNN effect | Verify device-specific UTC coverage and original receipt provenance for an independent source, then test the causal contribution of the SNN mechanism against matched event-driven scalar controls. [Saint Eynard and LoED ground receiver screen](ROADMAP_NEXT_READINESS.md#saint-eynard-and-london-loed-ground-receiver-screen) · [Decision gate](R2_MECHANISM_DECISION_GATE.md) |
| ⭕️ [Pending] | Operational deployment | Independent producers, reviewed key distribution and broader writer coverage are still required. Candidate V2 launch remains disabled. [Capture candidate](SPARSE_ROUTE_CAPTURE_CANDIDATE_V2.md) |

## Research direction review — 2026-11-27

Continue CPU-first local temporal learning. The highest-value research question is whether branch-local memory of past activity helps assign a delayed outcome on a fresh independent task. The existing results support retaining the local learner and its independent scalar reference.

| Evidence reviewed | Implication for the next decision |
| --- | --- |
| On synthetic development cases, explicit temporal state raised accuracy from 0.708 to 0.900. Adding refractory dynamics gave 0.900 again. The multicycle scalar reference matched on 700 receipts, 699 outcome deliveries and 6,291 route updates. [Temporal-state ablation](EVENT_UNIT_CAUSAL_ISOLATION.md#factorial-v2-result--2026-09-16) · [Scalar comparison](SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) | Keep explicit temporal state as a strong non-spiking control. Matching the same equations establishes implementation fidelity. |
| HH103 met its source gates with 73 supported history contrasts. With 56,028 changed writes per arm, joint balanced accuracy was 59.9764% versus 62.5424% for current state. Its daily Brier was 0.069395 versus 0.069184 for the transition control (lower is better). [Independent comparison](R2_CASAS_180_DAY_COMPARISON.md) | A qualified source can yield a negative learner result. Both current-state prediction and a sufficient-history readout belong in the comparison. |
| On ten changed synthetic cases, discounted counts with time-weighted error retained the final dependencies in all ten. Recovery took 320 ticks against the 256-tick limit. Route allocations had already diverged in nine of ten pairs by boundary 512. [Factorial result](SPARSE_ROUTE_MEMORY_FACTORIAL_V4.md) · [Saved allocation audit](SPARSE_ROUTE_FACTORIAL_AUDIT.md) | Preserve the recovery failure. The final gain includes feedback from route selection, so total write parity alone cannot isolate a local probability effect. |

🟢 [Done] Screened MIDAS Open at Camborne using public documentation. At one eligible cutoff per hour, 180 calendar days allow at most 4,320 arrivals and a 365-day development year allows at most 8,760. Both fall short of the fixed 70,212-arrival planning target. The station-specific visibility window, measurement provenance and effective coverage remain unresolved. Acquisition stays on hold. [Camborne metadata audit](ROADMAP_NEXT_READINESS.md#camborne-hourly-visibility-metadata-audit)

🟢 [Done] Screened DWD CDC hourly visibility. The historical inventory permits the arrival target in principle. Development-only retrieval and visibility provenance remain unresolved. [DWD metadata screen](ROADMAP_NEXT_READINESS.md#dwd-cdc-hourly-visibility-screen)

🟢 [Done] Reviewed station-specific FMI metadata for Helsinki-Vantaa. A 214-day extraction and a one-minute visibility mean are documented. Effective coverage, cadence, timing and provenance remain unresolved. [FMI station follow-up](ROADMAP_NEXT_READINESS.md#helsinki-vantaa-station-evidence-and-arm-priority)

🟢 [Done] Audited ARM Barrow visibility metadata. Daily UTC file selection and the sample header's end-of-window timestamps are documented. Visibility-specific coverage and the provenance of replacement values remain unresolved. [Barrow audit](ROADMAP_NEXT_READINESS.md#arm-barrow-visibility-audit-and-graciosa-priority)

🟢 [Done] Audited ARM Graciosa's one-minute visibility metadata. Stream completeness permits the target in principle. The daily roster, valid visibility coverage, window alignment and provenance remain unresolved. [Graciosa audit](ROADMAP_NEXT_READINESS.md#graciosa-visibility-metadata-audit)

🟢 [Done] Screened HKO Chek Lap Kok and implemented a reusable calendar slot ceiling. The measurement window is documented. Historical archive coverage and neighboring-meter provenance remain unresolved. [HKO audit](ROADMAP_NEXT_READINESS.md#chek-lap-kok-historical-archive-screen)

🟢 [Done] Screened three SMHI minute-visibility station inventories. Their disclosed periods cover only the latest hour or day. [SMHI metadata audit](ROADMAP_NEXT_READINESS.md#smhi-minute-visibility-period-inventory)

🟢 [Done] Screened JMA aeronautical reports and CARATS. The two evaluated CARATS releases offer at most 168 dates before any split. [JMA audit](ROADMAP_NEXT_READINESS.md#jma-aeronautical-visibility-and-carats-screen)

🟢 [Done] Screened IEM Kansai METAR. Date filtering is documented, with up to 14 scheduled instrument observations per day under the published partial-automation schedule. Historical instrument-only coverage remains unresolved. [IEM audit](ROADMAP_NEXT_READINESS.md#iem-kansai-metar-archive-screen)

🟢 [Done] Screened JMA ground-station hourly visibility. Tateno's documented instrument transition allows an illustrative nine-year window with up to 78,888 hourly cutoffs. Station-specific coverage, measurement timing and value provenance remain unresolved. [JMA ground-station audit](ROADMAP_NEXT_READINESS.md#jma-ground-station-hourly-visibility-audit)

🟢 [Done] Checked Tateno's station-specific element inventory and observatory history. The inventory ends in 1990 and the history confirms the April 2016 automation transition. Continuous post-transition coverage and value provenance remain unresolved. [Tateno follow-up](ROADMAP_NEXT_READINESS.md#tateno-station-inventory-follow-up)

🟢 [Done] Screened Cabauw validated surface visibility. The published schema identifies the sensor variable, UTC interval bounds and missing marker. The dated file roster and edit provenance remain unresolved. [Cabauw audit](ROADMAP_NEXT_READINESS.md#cabauw-validated-surface-visibility-audit)

🟢 [Done] Checked Cabauw's public file-list route and surface visibility schema. The target 36 monthly files, exact averaging-window alignment and direct/corrected/substituted value provenance remain unresolved. [Cabauw follow-up](ROADMAP_NEXT_READINESS.md#cabauw-monthly-inventory-and-validation-follow-up)

⭕️ [Pending] Cabauw's alternate public index gives a monthly product count, with the 36 target months, timestamp alignment and surface visibility edit provenance still unresolved. [Alternate index audit](ROADMAP_NEXT_READINESS.md#cabauw-alternate-index-and-sgp-e13-priority)

🟢 [Done] Screened ARM SGP E13. The published site header documents the one-minute window end and visibility missing marker. Stream completeness permits the target in principle, with visibility-specific coverage unresolved. [E13 audit](ROADMAP_NEXT_READINESS.md#arm-sgp-e13-visibility-audit)

🟢 [Done] Queried E13's dated quality reports. The three returned reports concern wind or rainfall. Exact daily filenames and visibility-specific provenance remain unresolved. [Dated E13 follow-up](ROADMAP_NEXT_READINESS.md#e13-dated-inventory-and-visibility-dqr-follow-up)

⭕️ [Pending] E13's alternate references give filenames outside the fixed splits. The target-period roster and visibility provenance remain unresolved. [E13 alternate review](ROADMAP_NEXT_READINESS.md#e13-alternate-inventory-and-meteo-france-priority)

🟢 [Done] Selected Météo-France Roissy (95527001) for metadata screening. The hourly dictionary lists visibility and the API supports development-only dates. The station's visibility coverage, measurement window and provenance remain unresolved. [Roissy audit](ROADMAP_NEXT_READINESS.md#météo-france-roissy-hourly-visibility-screen)

⭕️ [Pending] Roissy's station chart covers the illustrative years. Hourly visibility availability, instrument provenance and window alignment remain unresolved. [Roissy follow-up](ROADMAP_NEXT_READINESS.md#roissy-station-inventory-follow-up-and-sirta-priority)

⭕️ [Pending] SIRTA's PWD22 deployment and nominal one-minute cadence are documented. The dated observation roster and measurement provenance remain unresolved. [SIRTA audit](ROADMAP_NEXT_READINESS.md#sirta-pwd22-archive-screen-and-hartheim-priority)

🟢 [Done] Verified Hartheim's 2023–2024 development files and separate 2025 holdout listing. Companion metadata defines interval fill and missing fractions. [Hartheim metadata audit](ROADMAP_NEXT_READINESS.md#hartheim-annual-split-and-visibility-provenance)

🟢 [Done] Preregistered and implemented the Hartheim development format and support audit. The verified 2023 CSV hit the UTC interval stop before the 2024 request. Coverage and support remain inconclusive. The 2025 holdout remains sealed. [Hartheim audit and receipt](R2_HARTHEIM_SUPPORT_AUDIT.md#execution-result)

🟢 [Done] Screened Cardington's independent one-minute CS125 visibility product. Daily listings cover 730 development dates and 366 candidate holdout dates. The unfilled core product has explicit UTC interval bounds and visibility QC in the sampled development schemas. The calendar ceiling allows 180 eligible days and 70,212 arrivals in principle. [Cardington audit](ROADMAP_NEXT_READINESS.md#cardington-one-minute-visibility-metadata-audit)

🟢 [Done] The preregistered Cardington development audit validated 730 files after a separately registered transfer-budget correction. Coverage passed (341 eligible fit days and 1,012,568 development arrivals), and both classes had sufficient overall support. Neither split had an exact current key with four observations per opposing direction/class cell. Preserve the negative support result and keep 2024 sealed. [Cardington execution result](R2_CARDINGTON_SUPPORT_AUDIT.md#v2-execution-result)

🟢 [Done] Screened MnDOT Mayfly single-detector vehicle counts and Caltrans PeMS using public specifications. Prioritize MnDOT because the native integer count can recur and the API selects a detector and day. The illustrative development grid accommodates both capacity gates. Public inventory requests reset, leaving detector coverage and count provenance unresolved. [MnDOT screen](ROADMAP_NEXT_READINESS.md#mndot-native-detector-count-screen)

🟢 [Done] Reviewed Mayfly source and alternate public documentation. Missing counts serialize as null, but the response has no native-bin provenance and historical clock/DST handling and a 2022–2023 count-specific detector roster remain unresolved. Keep acquisition on hold. [Mayfly follow-up](ROADMAP_NEXT_READINESS.md#mndot-mayfly-detector-provenance-and-clock-follow-up)

🟢 [Done] Screened NOAA Seattle verified six-minute water levels. The station inventory spans the proposed years, the API supports a development-only GMT split, and the published measurement resolution and inferred-value flag support a measured-only feasibility screen. The 730-day grid allows up to 175,200 arrivals. [Seattle screen](ROADMAP_NEXT_READINESS.md#noaa-seattle-verified-six-minute-water-level-screen)

🟢 [Done] Reviewed Seattle historical sensor evidence and NOAA window and verification rules. Public documentation establishes centered averaging and a separate inference flag. The applicable 2022–2023 window, primary/backup switches and present-missing height encoding remain unresolved. Hold acquisition and keep 2024 sealed. [Seattle follow-up](ROADMAP_NEXT_READINESS.md#seattle-historical-sensor-and-provenance-follow-up)

🟢 [Done] Screened JMA Kakioka definitive minute geomagnetic H. The published 0.1 nT resolution, documented averaging window, IAGA missing codes and month-bounded request form support a separate feasibility screen. The 730-day grid allows up to 1,051,200 arrivals. [Kakioka screen](ROADMAP_NEXT_READINESS.md#kakioka-definitive-minute-geomagnetic-screen)

🟢 [Done] Verified Kakioka’s documented minute averaging and found that the definitive distribution can fill gaps. Partial-window acceptance and per-minute fill provenance remain unresolved. Hold acquisition. [Kakioka follow-up](ROADMAP_NEXT_READINESS.md#kakioka-partial-window-follow-up-and-uscrn-tucson-priority)

🟢 [Done] Reviewed Tucson 11 W station metadata and five-minute wind specifications. The UTC window end and QC meanings are documented. Dated wind instrument continuity, exact export precision, and partial-window and replacement provenance remain unresolved. Hold acquisition. [Tucson follow-up](ROADMAP_NEXT_READINESS.md#tucson-wind-provenance-follow-up-and-arm-tower-priority)

🟢 [Done] Reviewed the ARM SGP C1 TOWERMET schema and development-period completeness. The published schema does not list wind and the reports give stream-level totals. Close this wind candidate. [TOWERMET audit](ROADMAP_NEXT_READINESS.md#arm-sgp-towermet-wind-channel-audit)

🟢 [Done] Screened ARM C1 CO2FLXWIND at 60 m. The half-hour scalar series caps at 8,736 development arrivals. The separate nominal 10 Hz stream has a documented outage and unresolved dated inventory and measurement provenance. Hold acquisition. [CO2FLXWIND audit](ROADMAP_NEXT_READINESS.md#arm-c1-60-m-co2flxwind-timing-and-coverage-audit)

🟢 [Done] Reviewed alternate ARM 60 m inventory routes. The dated a1 roster and UTC, missingness and replacement contract remain unresolved. The known outage leaves at most 181 candidate dates. Hold acquisition. [ARM follow-up](ROADMAP_NEXT_READINESS.md#arm-10-hz-alternate-inventory-and-kloten-priority)

🟢 [Done] Reviewed Kloten wind provenance. The UTC window end and missing-field encoding are documented, with instrument continuity and correction or substitution provenance unresolved. Hold acquisition. [Kloten follow-up](ROADMAP_NEXT_READINESS.md#kloten-provenance-follow-up-and-falkenberg-priority)

🟢 [Done] Reviewed Falkenberg 10 m selection and development endpoint schemas. UTC window alignment and interpolation flags are documented. Dated sensor continuity, boom-level provenance, native precision and partial-window acceptance remain unresolved. Hold acquisition and keep 2017 sealed. [Falkenberg follow-up](ROADMAP_NEXT_READINESS.md#falkenberg-10-m-provenance-follow-up-and-hamburg-priority)

🟢 [Done] Screened Hamburg Weather Mast minute wind using public documentation. Confirmed the nominal UTC window and missing-value format. Hold acquisition because the public route does not provide dated single-instrument coverage or per-window provenance. [Hamburg follow-up](ROADMAP_NEXT_READINESS.md#hamburg-weather-mast-minute-wind-provenance)

🟢 [Done] Screened NOAA SURFRAD Table Mountain wind and BSRN NASA Langley shortwave irradiance as independent alternatives. Langley has a verified 12-month development catalogue and published serial numbers in sampled months. Acquisition remains on hold pending UTC window and per-minute provenance evidence. [Candidate screening](ROADMAP_NEXT_READINESS.md#surfrad-and-bsrn-alternatives-to-hamburg)

🟢 [Done] Audited NASA Langley BSRN 2019 SWD public metadata. Five months independently identify CM22 serial 040100. Exact window alignment, deployment continuity and per-minute sample provenance remain unresolved. Hold acquisition and preserve the 2020 seal. [Langley follow-up](ROADMAP_NEXT_READINESS.md#langley-2019-swd-follow-up-and-neon-priority)

🟢 [Done] Audited NEON Harvard Forest Level 1 primary-pyranometer metadata. The product API lists all 12 proposed 2022 development months and the specification defines UTC minute windows. Release-specific file metadata and dated device history remain unresolved. [NEON HARV audit](ROADMAP_NEXT_READINESS.md#neon-harv-primary-pyranometer-metadata)

🟢 [Done] Confirmed all 12 HARV 2022 months in the RELEASE-2026 product catalogue. File-level inventory, the released minute-count definition and serial-specific deployment history remain unresolved. [Release follow-up](ROADMAP_NEXT_READINESS.md#harv-release-2026-catalogue-and-count-follow-up)

⭕️ [Pending] Hold HARV acquisition pending a release-specific file manifest and data dictionary plus dated serial-number provenance. Preserve all gates, negative results and seals.

🟢 [Done] Screened Montréal permanent bicycle counters as an independent candidate. The annual catalogue permits development-only selection and the nominal 15-minute grid can meet both capacity gates over three years. [Montréal metadata screen](ROADMAP_NEXT_READINESS.md#montreal-permanent-bicycle-counter-screen)

🟢 [Done] Reviewed Montréal's data dictionary and annual schema listings. Counter identifiers and processing-related gaps are documented. Direction continuity, timestamp alignment and complete-window evidence remain unresolved. Acquisition stays on hold. [Montréal follow-up](ROADMAP_NEXT_READINESS.md#montreal-counter-schema-follow-up)

🟢 [Done] Verified the Caltrans PeMS field-reported 30-second count schema and diagnostic limits. Historical raw files are documented, with no dated public raw inventory or verified lane continuity for a development split. [PeMS audit](ROADMAP_NEXT_READINESS.md#pems-raw-lane-count-audit)

🟢 [Done] Screened Oregon PORTAL and Victoria TIRTL for an independent integer-count task. PORTAL documents date-bounded 20-second lane exports and date-filtered detector metadata. [Traffic archive screen](ROADMAP_NEXT_READINESS.md#portal-and-tirtl-count-archive-screen)

🟢 [Done] Audited PORTAL detector metadata and the archived raw schema. The 2022 catalogue returns detector and lane identifiers with activation ranges. The archived format defines interval starts and quality flags. Their applicability to current exports remains open. [PORTAL follow-up](ROADMAP_NEXT_READINESS.md#portal-detector-inventory-and-quality-follow-up)

🟢 [Done] Matched the Barnes southbound OR 217 station to detector 100071 in three 2022 metadata queries. The current highway API describes hourly volume units and sample size, while the archived raw format describes interval counts and quality flags. No current raw provenance contract was verified. [PORTAL export and lane audit](ROADMAP_NEXT_READINESS.md#portal-current-export-and-barnes-lane-audit)

⭕️ [Pending] Hold PORTAL acquisition until a dated lane/device history and a current raw export contract establish 20-second counts, window boundaries and validity. Continue independent candidate screening using those same evidence requirements.

🟢 [Done] Screened National Highways WebTRIS site 5688. Public daily quality metadata covers all proposed 2022–2024 dates. Reported quality includes values above 100, so the scores do not certify complete 15-minute windows. [WebTRIS screen](ROADMAP_NEXT_READINESS.md#webtris-site-5688-quality-metadata-screen)

🟢 [Done] Checked WebTRIS site 5688 daily quality against UK clock changes. All three autumn transitions score 104 and 32 non-transition dates also exceed 100. Window-level provenance and dated instrument history remain unresolved. [WebTRIS follow-up](ROADMAP_NEXT_READINESS.md#webtris-clock-change-and-provenance-follow-up)

⭕️ [Pending] Hold WebTRIS acquisition pending an authoritative interval timestamp and value-provenance contract plus dated site configuration. Keep the proposed 2025 holdout sealed.

🟢 [Done] Screened Oulu neutron-monitor minute counts as an independent alternative. The provider publishes dated configuration changes and a gap/reconstruction ledger. Complete minute-level provenance and unscaled integer-count semantics remain unresolved. [Oulu screen](ROADMAP_NEXT_READINESS.md#oulu-neutron-monitor-minute-count-screen)

⭕️ [Pending] Hold Oulu acquisition. Its historical RECORD schema gives a start time and a count rate. The station ledger omits short outages, and the 2022 export cannot yet identify every complete, directly counted minute. The proposed 2023 holdout stays sealed. [Oulu follow-up](ROADMAP_NEXT_READINESS.md#oulu-minute-export-provenance)

🟢 [Done] Verified all 365 development dates in NASA's 2022 Fermi/GBM processing catalogue. Daily CTIME provides integer counts and interval boundaries for one detector and channel. A documented October incident shows why catalogue dates alone cannot establish eligible intervals. [GBM metadata audit](ROADMAP_NEXT_READINESS.md#fermi-gbm-daily-integer-counts)

⭕️ [Pending] Fermi/GBM documents nominal NaI 0 low-level thresholds in 2022. Continuity of the native channel 4 mapping and the producer's treatment of partial or replaced accumulations remain unresolved. Hold acquisition and transfer budgeting. [Configuration and interval audit](ROADMAP_NEXT_READINESS.md#fermi-gbm-channel-4-and-interval-provenance)

⭕️ [Pending] CALET HXM1's second high-gain band is calibrated at 9.86–24.07 keV. Level 1 records data availability per second. Its propagation to the eight Level 3 count bins and the treatment of voltage ramps remain unverified. Hold acquisition and keep 2024 sealed. [CALET provenance audit](ROADMAP_NEXT_READINESS.md#calet-hxm1-band-and-packet-provenance)

🟢 [Done] Excluded the GOES-16 SEISS instrument calibration product. EHIS publishes a one-minute valid-event fraction by priority and three-second hardware coincidence rates. The other sensors publish one-second rates and correction factors. None supplies a native integer count with validity for the same channel and interval. The capacity check stopped at this gate. [SEISS variable audit](ROADMAP_NEXT_READINESS.md#goes-16-seiss-calibration-count-and-validity-audit)

🟢 [Done] NOAA PSL's Parsivel Stats format pairs a detected-particle count with sample-quality counters for the same instrument and UTC window. Sugar Pine's two listed deployments span at most 175 and 167 calendar dates respectively. Neither can supply 180 eligible fit dates on its own. [Parsivel source audit](ROADMAP_NEXT_READINESS.md#noaa-psl-parsivel-particle-counts-and-window-coverage)

⭕️ [Pending] San Jose's 2019 catalogue links Raw and Stats to one installation. The logger cadence, distinct samples expected per window and serial continuity remain unverified. Hold file enumeration and acquisition. [San Jose configuration audit](ROADMAP_NEXT_READINESS.md#san-jose-2019-parsivel-configuration)

🟢 [Done] Traced Barbados Parsivel 451995's one-minute count to the instrument telegram. The fixed reader drops incomplete rows. The public Level 1 Zarr stores all particle counts in one chunk spanning development and holdout, so acquisition through that route stopped. The UTC timestamp's position within the measurement window remains unresolved. [Barbados source and storage audit](ROADMAP_NEXT_READINESS.md#barbados-parsivel-451995-source-and-storage-audit)

⭕️ [Pending] The Barbados public catalogue search for February–December 2024 returned no Parsivel entry. The instrument manual identifies the sensor clock but leaves the counted minute's endpoint unresolved. Hold acquisition. [Daily access and timing check](ROADMAP_NEXT_READINESS.md#barbados-daily-access-and-interval-endpoint)

🟢 [Done] Mario Zucchelli Station publishes UTC end-labelled five-minute particle counts in separately downloadable monthly files. All 12 development months of 2018 are listed. A sum can include as few as three of five minutes, and the published schema gives no per-window count of contributing minutes. [Alternative source audit](ROADMAP_NEXT_READINESS.md#mario-zucchelli-five-minute-particle-counts)

⭕️ [Pending] Hold the Mario Zucchelli 2018 acquisition. The producer's catalogue exposes five-minute files only. The summer event archive's quality field belongs to a different instrument (Thies LPM) sampled once every five minutes. It cannot identify the five contributing Parsivel minutes. [Minute provenance follow-up](ROADMAP_NEXT_READINESS.md#mario-zucchelli-minute-provenance-follow-up)

🟢 [Done] Located all 12 Cabauw PAR001 monthly files for 2022 in 4TU release v1. Its April schema labels the UTC minute end and distinguishes a zero particle count from missing (−1). The provider documents NA insertion for gaps. The 2024 logger configuration names serial 450542. [Cabauw metadata audit](ROADMAP_NEXT_READINESS.md#cabauw-par001-minute-counts-in-2022)

⭕️ [Pending] Cabauw PAR001 serial 450542 was commissioned in June 2020. A documented 59-second poll carries an OK error code. The 2022 deployment history and v1 export rules for short or duplicate polls remain unresolved. [Cabauw follow-up](ROADMAP_NEXT_READINESS.md#cabauw-commissioning-and-short-polls)

🟢 [Done] Screened the 2022 Palaiseau directory for one Parsivel² serial and filename format. After excluding nine files marked invalid, 248 fit dates and 91 confirmation dates have a processed file. Their one-minute calendar ceiling is 488,160 across development. [Directory counts and split](ROADMAP_NEXT_READINESS.md#palaiseau-parsivel-minute-file-inventory)

⭕️ [Pending] SIRTA's 2022 `Lz1Lpn` reader identifies a particle count and subtracts a configured 60 seconds from each raw timestamp. Its decoded columns omit per-poll duration and serial. Optics status entered the reader in November. The 339 listed dates cannot establish complete, unique minutes. Hold Palaiseau acquisition. [Source audit](ROADMAP_NEXT_READINESS.md#palaiseau-2022-logger-format)

⭕️ [Pending] Voulund's NetCDF header confirms separate integer count, interval and status fields. Its ZIP index places April 2019 and part of the sealed May period in one member. A date-to-record index, UTC interval boundary and dated hardware identity remain unverified. Hold acquisition. [Voulund archive audit](ROADMAP_NEXT_READINESS.md#voulund-archive-boundaries-and-fields)

🟢 [Done] Located 365 separately dated Jülich raw logs in 2022 under serial 403479. Cloudnet's configurations for January 1 and December 31 map interval, count, serial, status and error fields. [Jülich inventory and configuration](ROADMAP_NEXT_READINESS.md#julich-daily-logs-and-telegram)

⭕️ [Pending] The Cloudnet ledger resolves the Jülich telegram definition throughout 2022. The site logger's timestamp trigger relative to poll completion is unverified. The reviewed converter drops malformed rows and collapses repeated timestamps, so its output cannot settle raw poll completeness. Hold acquisition and keep 2023 sealed. [Logger and conversion audit](ROADMAP_NEXT_READINESS.md#julich-logger-timing-and-duplicate-polls)

🟢 [Done] Added a reproducible, offline check of the Hyytiälä 2022 file inventory. It verifies the instrument, split boundaries, distinct dates and file identities, and detects revisions against a pinned digest. All 273 fit and 92 confirmation dates are listed. [Checker, receipt and reproduction command](ROADMAP_NEXT_READINESS.md#hyytiälä-parsivel23-catalogue-and-timing-audit)

⭕️ [Pending] Hyytiälä's reader uses an outer clock and can discard evidence of conflicting tags and duplicate timestamps. One-minute counts are documented for earlier summers. The time at which a 2022 count became available remains unresolved. Hold acquisition and keep 2023 sealed.

🟢 [Done] Screened Chandrayaan-2 XSM Level 1 detected-event counts. An offline check of XSMDAS v1.2 on four synthetic timestamp sequences shows that its first frame-gap pass splits an interior gap but spans the same gap at the end of a file. [Timing evidence and reproduction](ROADMAP_NEXT_READINESS.md#chandrayaan-2-xsm-frame-timing)

⭕️ [Pending] Hold the XSM inventory and acquisition. The spacecraft packet has a UTC timestamp. Its offset from the completed integration, identification of shortened frames and treatment of conflicting retransmissions remain unresolved.

🟢 [Done] Screened GOES-16 GLM and Swift/BAT. GLM's 20-second product cadence does not certify complete detector coverage. BAT survey histograms carry row exposure and quality information. Added a tested upper bound for complete integrations that clips coverage to each development split and merges overlaps. [Source and capacity audit](ROADMAP_NEXT_READINESS.md#swiftbat-survey-integrations-and-goes-16-glm)

🟢 [Done] Traced four 2022-era Swift/BAT pipeline versions to the same `bat2fits6` wrapper. The public bad-time table records a reboot, gain/offset settling and an array latchup in October. The conditional ceiling for complete 300-second confirmation integrations falls from 26,496 to 25,788 when those spans are excluded. [Swift follow-up](ROADMAP_NEXT_READINESS.md#swiftbat-2022-converter-and-bad-time-follow-up)

⭕️ [Pending] Hold Swift/BAT acquisition. Reopen when the histogram decoder documents the complete row boundary, native detector/bin, missing blocks and conflicting copies. The public deduplication code reviewed here applies to other BAT products. [Unresolved converter behavior](ROADMAP_NEXT_READINESS.md#swiftbat-2022-converter-and-bad-time-follow-up)

⭕️ [Pending] Once a separately registered development audit shows 180 eligible days, recurrence at the exact current state, opposing histories and adequate support for both classes, preregister the smallest delayed-eligibility comparison. Share inputs, delivery times and state budgets, keep routing fixed and verify positive, equal actual changed writes. Compare intact, disabled and permuted eligibility with the current-state and sufficient-history controls. Require parity with the equation-matched scalar emulator. Reserve new resource work for a useful independent result, a supported causal effect and a cost question that could change the decision. The fixed negative results, old reproduction failure and test seals remain in force. [Control contract](R2_LOCAL_CREDIT_CONTRACT.md) · [Resource decision](R2_MECHANISM_DECISION_GATE.md)

🟢 [Done] Screened NASA's North Alabama Lightning Mapping Array (NALMA) hospital receiver. Each of January 1 and October 1, 2022 has 144 distinct listed ten-minute files. The instrument design describes per-second diagnostic headers and GPS-based pulse times. [Source and two-day metadata check](ROADMAP_NEXT_READINESS.md#nalma-hospital-station-coverage-screen)

⭕️ [Pending] Hold NALMA hospital acquisition. Two detailed NASA granule records list the observation files. A separate trigger-health log is documented for another LMA deployment. Station J's 2022 raw header and diagnostic retention, firmware history and continuous coverage remain unverified. [Format follow-up](ROADMAP_NEXT_READINESS.md#nalma-hospital-diagnostic-format-follow-up)

🟢 [Done] Screened LIGO Hanford (H1) with public operating segments and the Gravity Spy file catalogue. O2 and O3a are independently packaged. Hanford strain is listed on 216 fit and 183 confirmation UTC dates. The respective 60-second-spacing ceilings are 227,641 and 187,260 cutoffs before trigger-processing, history and outcome exclusions. [Coverage checker and source audit](ROADMAP_NEXT_READINESS.md#ligo-hanford-trigger-coverage-screen)

🟢 [Done] Compared Hanford's O3a public operating and strain segments. The operating flag includes 35,879 seconds beyond the public strain timeline. PyOmicron separately checks expected input and archived trigger-file spans. Gravity Spy's published fields carry event times and its release description gives trigger thresholds. [Coverage and export audit](ROADMAP_NEXT_READINESS.md#hanford-omicron-processing-and-availability-follow-up)

⭕️ [Pending] Hold Hanford acquisition. Reopen on O2/O3a records that tie completed processing spans, including zero-trigger spans, and trigger availability times to the published files under comparable configurations. Keep O3b sealed. [Remaining evidence](ROADMAP_NEXT_READINESS.md#hanford-omicron-processing-and-availability-follow-up)

🟢 [Done] Screened the DMI lightning receiver at Bornholm Airport. Both 2022 development-boundary station queries returned the same current heartbeat. The sensor schema distinguishes event time from database creation, and date filtering permits a development-only request. [Station and delivery audit](ROADMAP_NEXT_READINESS.md#dmi-bornholm-lightning-station-heartbeat-audit)

⭕️ [Pending] Hold Bornholm acquisition until dated receiver and ingest records show coverage through quiet intervals and give a bound on trigger availability. The 2023 candidate test period stays sealed. [Required evidence](ROADMAP_NEXT_READINESS.md#dmi-bornholm-lightning-station-heartbeat-audit)

🟢 [Done] Screened the Kamech I1 tipping bucket and NASA NICER. Kamech preserves original tip times and marks known outages. NICER documents per-detector enablement, prepacket event losses and packet-loss intervals separately. For the exact NICER catalogue name `PSR_J0030+0451`, observation envelopes touch 199 fit dates and 212 confirmation dates. The 60-second ceiling is 112,668 fit and 126,138 confirmation cutoffs before any coverage or history exclusions. [Metadata and replay](ROADMAP_NEXT_READINESS.md#kamech-and-nicer-event-coverage-screen)

⭕️ [Pending] Hold Kamech acquisition until a provider can separate a development-only I1 subset and attest logger and export coverage through dry periods. Hold NICER acquisition until one detector's dated active and loss records establish valid spans and a receipt time or causal availability bound. Calendar and catalogue ceilings leave the eligibility and support gates open. [Evidence required](ROADMAP_NEXT_READINESS.md#kamech-and-nicer-event-coverage-screen)

🟢 [Done] Checked NICER public release and last-processing metadata for 410 development sequences and read two sequences' processing logs. Public-date labels follow the observation end by about 13–14 days. For 26 sequences the last processing day is later than the public-date label. The logs identify Level 0 inputs and processing steps. Availability by the prediction cutoff remains unverified. [Receipt audit and replay](ROADMAP_NEXT_READINESS.md#nicer-receipt-evidence-and-stereo-telemetry-screen)

🟢 [Done] Screened STEREO Ahead HET as an independent alternative. The packet format carries a ground receipt header and spacecraft time. The pulse-height export is sampled onboard, and the minute counters use limited-range reversible telemetry encoding. The recovery and deduplication path leaves receipt latency and coverage unresolved. [Telemetry screen](ROADMAP_NEXT_READINESS.md#nicer-receipt-evidence-and-stereo-telemetry-screen)

🟢 [Done] Implemented a metadata ceiling for observation cutoffs and delayed-outcome delivery on a named access path. The NICER public HEASARC route allows zero timely cutoffs in both development splits. Unknown receipt timing leaves upper bounds of 111,661 fit and 125,078 confirmation cutoffs. Ground delivery still needs independent evidence. [Access-path test and replay](ROADMAP_NEXT_READINESS.md#access-time-ceiling-for-delayed-observations)

🟢 [Done] Checked EarthScope `IU.ANMO.00.BHZ`. Both development probe days report 100% merged archive availability and six real-time latency snapshots. Neither probe supplies continuous receipt evidence. Implemented an explicit catalogue scope for the deadline ceiling so that uninspected intervals remain possible. [EarthScope evidence and counterexamples](ROADMAP_NEXT_READINESS.md#earthscope-receipt-snapshots-and-partial-catalogue-screening)

⭕️ [Pending] Hold EarthScope acquisition and full-year enumeration. Reopen with record-level receipt or a certified completeness timeline linked to the observations and stable channel identity. The snapshot values leave coverage between polls unresolved. [EarthScope evidence](ROADMAP_NEXT_READINESS.md#earthscope-receipt-snapshots-and-partial-catalogue-screening)

🟢 [Done] Verified four SEPTA VehiclePositions development boundary files with `HEAD` and traced the three public clocks to source. `fetch_timestamp` is the HTTP request start. The public export lacks receipt completion and a complete snapshot timeline. Implemented a three-way receipt-deadline check that preserves uncertainty for start-only or straddling bounds. [Capture audit and code](ROADMAP_NEXT_READINESS.md#septa-capture-timing-in-the-gtfs-rt-archive)

⭕️ [Pending] Hold SEPTA acquisition and full inventory. Reopen with matching snapshot receipt-completion or a defensible upper latency bound, and dated evidence of capture completeness and explicit observed statuses. [Missing evidence](ROADMAP_NEXT_READINESS.md#septa-capture-timing-in-the-gtfs-rt-archive)

🟢 [Done] Audited Subway Data NYC's `L` feed. Its published roster lists all 365 fit and 366 confirmation days, and six probed archive sizes match the index. The exporter can include a member stamped exactly at the next midnight. Implemented a half-open member-day check and a conservative receipt upper bound from the millisecond label. [Archive and timing audit](ROADMAP_NEXT_READINESS.md#subway-data-nyc-capture-time-and-archive-boundary-audit)

⭕️ [Pending] Hold Subway Data NYC acquisition. Reopen with separately accessible development-only member and capture records, evidence linking the deployed collector to archived receipt stamps, and a timeline distinguishing unchanged responses, failed polls and downstream loss. Both the member and observation periods need seal checks. [Remaining source evidence](ROADMAP_NEXT_READINESS.md#subway-data-nyc-capture-time-and-archive-boundary-audit)

🟢 [Done] Implemented a check that requires both observation coverage and receipt completeness by the deadline for an entire window. Screened a separate NYC collector's published attempt-log design. Its 232-day outer calendar permits at most 154 fit dates. OpenSky's public Trino snapshot covers one day, and the longer historical service has separate access terms and unresolved quiet-window coverage. [Implementation and source screens](ROADMAP_NEXT_READINESS.md#observation-coverage-and-timely-receipt-evidence)

🟠 [Next] Screen a new source for a development-only outer calendar of at least 270 days, then verify dated observation and timely receipt evidence separately before counting windows or acquiring payloads. Prioritize published attempt logs or a certified completeness timeline. Keep exact state, history, class and coverage gates, test seals and the matched event-driven scalar controls. [Candidate selection and controls](#timing-and-delayed-branch-credit)

🟢 [Done] Screened ONC bottom pressure by deployment and access path. Endeavour East's named ERDDAP series ends in 2022. Endeavour North B9 reports one-second resolution, and the daily log path has zero timely cutoffs. Implemented an independent check of observation and timely completeness at the inclusive outcome expiry. [Deployment audit and tests](ROADMAP_NEXT_READINESS.md#endeavour-pressure-and-inclusive-outcome-coverage)

⭕️ [Pending] Hold Endeavour North acquisition. Reopen with dated B9 coverage, the direct pressure measurement-window contract and evidence of first usable receipt on the near-real-time path. Keep 2024 onward sealed. [Remaining evidence](ROADMAP_NEXT_READINESS.md#endeavour-pressure-and-inclusive-outcome-coverage)

🟢 [Done] Bound possible arrivals and UTC fit dates separately, keeping the full outcome window inside its split. The B9 identity and nominal cadence are documented. Dated observation completeness and timely receipt remain unverified, so the near-real-time path stays on hold. [Capacity checks and B9 evidence](ROADMAP_NEXT_READINESS.md#endeavour-north-capacity-and-receipt-clock-follow-up)

🟢 [Done] Screened OOI Central Caldera BOTPT deployment 1. The 2023 archive lists 259 fit and 65 confirmation dates. The NANO clock is sensor-derived. In the reviewed driver, a split row inherits its starting packet's time. Local outage notices cover only some causes of missing data. The outer capacity allows 393,110 fit arrivals across at most 273 UTC dates, with eligibility unresolved. [Clock, missingness and capacity audit](ROADMAP_NEXT_READINESS.md#ooi-central-caldera-botpt-nano-receipt-and-coverage)

⭕️ [Pending] Hold OOI acquisition. Preserve the 2024 onward test seal. Require deployed logger and export provenance, dated NANO loss and coverage, and a valid complete-row receipt bound. [Evidence required](ROADMAP_NEXT_READINESS.md#ooi-central-caldera-botpt-nano-receipt-and-coverage)

🟢 [Done] Audited 2023 operations and processing provenance for BOTPTA301. Three bounded annotation queries required authentication. Public operations records did not establish the NANO gap intervals. A synthetic check confirmed that particle construction restamps `driver_timestamp` without recording a first-pass or replay marker. [2023 gap and replay audit](ROADMAP_NEXT_READINESS.md#ooi-2023-annotations-and-first-processing-provenance)

⭕️ [Pending] Hold OOI acquisition until dated NANO loss and coverage records and an original complete-row receipt or verified first live processing trace are available. Keep the 2024-onward seal and the fixed 180 eligible fit days and 70,212 arrivals. [OOI disposition](ROADMAP_NEXT_READINESS.md#first-processing-and-replay)

🟢 [Done] Audited CORIOLIX `metsta146581`. R2R confirms 20 native files over 19 distinct dates, including two different file checksums for February 7, 2025. The fixed manifest budget and access timeouts left 16 cruises unresolved. The confirmed dates permit at most 27,350 cutoffs in an optimistic scenario. [Manifest and clock audit](ROADMAP_NEXT_READINESS.md#coriolix-metsta146581-daily-inventory-and-clock-path)

⭕️ [Pending] Hold CORIOLIX acquisition. The 400-date configuration envelope permits 574,551 cutoffs in principle. Dated pressure coverage, a deployed clock and complete-message contract, and development-only access to the native files are unresolved. Keep the 270-calendar-date screen, 180 eligible fit days, 70,212 arrivals and the existing test seals. [Capacity and decision](ROADMAP_NEXT_READINESS.md#capacity-and-decision)

🟢 [Done] Screened Safecast Iitate `100171`, OTHU LevelWAN and the UVA LoRaWAN release. Four development boundary dates have Safecast export objects. The historical handler can fill missing observation time with server time and stamps POST entry before reading the body. LevelWAN's complete deployment has 27,479 online receipts and falls below 70,212. The UVA release gives one reception clock and packages one file per sensor and gateway pair. [Independent source screen](ROADMAP_NEXT_READINESS.md#safecast-iitate-and-two-lorawan-source-screens)

⭕️ [Pending] Hold Safecast and UVA acquisition. Safecast's optimistic fit calendar allows 393,110 cutoffs over 273 dates. Neither source establishes a dated same-instrument loss ledger, complete-measurement receipt by the cutoff or a development-only path with both clocks. Keep the existing 180 eligible fit days, 70,212 arrivals and test seals. [Development-only access and capacity](ROADMAP_NEXT_READINESS.md#safecast-day-listings-and-development-only-access)

🟢 [Done] Screened paired attempt and receipt archives. Southampton's time-window match lacks a common packet ID and its logged 15-minute cadence gives 35,040 reports in a full nominal year. RIPE TTM documents sequence matching and historical daily exports by request. The reviewed perfSONAR archive returns probe summaries. [Public evidence and capacity](ROADMAP_NEXT_READINESS.md#paired-attempt-and-reception-log-screen)

⭕️ [Pending] Hold acquisition. The reviewed sources do not establish both 180 eligible fit days and 70,212 timely arrivals under the existing rules. [Candidate decisions](ROADMAP_NEXT_READINESS.md#paired-network-probes-and-archive-access)

🟢 [Done] Screened the Middle Mountain creepmeter `XMM1`. The 2005–2006 metadata cover 730 UTC dates and 105,078 nominal archive positions. The archive time is derived from rounded receipt time. Added a relative complete-receipt delay bound to the arrival calculator and verified its inclusive expiry and unknown-data behavior. [Source audit and verification](ROADMAP_NEXT_READINESS.md#middle-mountain-telemetry-and-receipt-delay-ceilings)

⭕️ [Pending] Hold `XMM1` acquisition. The archived spans lack original sampling and paired attempt/complete-receipt evidence. NOAA's documented native message retention is too short for 180 eligible fit days. No 70,212-arrival proof or eligibility is inferred from nominal archive positions. [Disposition](ROADMAP_NEXT_READINESS.md#verification-and-disposition)

🟢 [Done] Screened local recording for the Sutherland D037 lower gravity channel and Yarragadee YAR2. Date-filtered YAR2 metadata list 728 days in 2022–2023, including 273 catalogue-valid dates in January–September 2022 under firmware 5.44. The latter calendar permits up to 393,110 cutoffs under ideal timing and coverage. [Local source review](ROADMAP_NEXT_READINESS.md#local-finalization-screen-for-sutherland-and-yarragadee)

⭕️ [Pending] Hold acquisition. Sutherland's target-period station logs and manifest are unverified. YAR2's receiver-origin file labels and known archive gaps do not establish when complete native records became available, within-day uptime or UTC file boundaries. Neither source certifies 180 eligible fit days and 70,212 timely arrivals. [Decision](ROADMAP_NEXT_READINESS.md#capacity-and-disposition)

🟢 [Done] Followed up YAR2 for January–September 2022. Three BKG catalogue rows list Alloy 5.44 and daily endpoint tags. GA confirms an August 3 communications failure and BKG shows resubmissions. Native record finalization, intraday measurement gaps and the original UTC boundaries remain unverified. [Deployment and clock audit](ROADMAP_NEXT_READINESS.md#yar2-deployed-logging-follow-up-and-dart-priority)

🟢 [Done] Screened NOAA DART 46411's exact 2021–2023 deployment. The device design records 15-second pressure integrations in local flash. NCEI's metadata identify the recorder and sensor and advertise a point subset service. An ideal full 2022 permits 525,590 cutoffs across 365 UTC dates. [Independent candidate](ROADMAP_NEXT_READINESS.md#noaa-dart-46411-independent-candidate)

🟢 [Done] Audited DART 46411 flash timing and the 2022 boundary. NOAA documents end-of-integration reads and subsequent flash storage. A date-range service can select archive labels. The optimistic fit calendar allows 349,910 cutoffs on 243 dates. The recovered archive path permits zero timely 2022 cutoffs. [Timing and capacity audit](ROADMAP_NEXT_READINESS.md#dart-46411-flash-records-and-the-2022-boundary)

⭕️ [Pending] Hold DART 46411 acquisition. The deployed UTC integration boundary, onboard completion deadline, dated losses and strict 2022 isolation remain unverified. Neither 180 eligible fit days nor 70,212 timely arrivals are established. [Clock and missingness](ROADMAP_NEXT_READINESS.md#clock-and-missingness)

🟢 [Done] Screened the independent LRO CRaTER D1 counter. The counter latches on the interval-ending pulse. PDS lists 361 separate 2022 UTC days. The optimistic fit ceiling is 344,140 cutoffs on 239 dates. The published spacecraft-bus schedule gives zero current records by their original cutoff. [Timing and capacity audit](ROADMAP_NEXT_READINESS.md#lro-crater-d1-counter-timing-and-development-access)

⭕️ [Pending] Hold CRaTER acquisition. Per-day coverage, UTC conversion uncertainty and complete local availability at the latch remain unresolved. The 180 eligible fit days and 70,212 timely arrivals remain unverified. [Audit decision](ROADMAP_NEXT_READINESS.md#capacity-and-next-evidence)

🟢 [Done] Audited all 361 dated CRaTER secondary processing logs. Six show packet shortfalls. The later JPL clock snapshot reproduces 28 published UTC endpoints within 4.580 ms. The hardware specification documents synchronous capture and later bus retrieval. [Log and UTC audit](ROADMAP_NEXT_READINESS.md#crater-d1-daily-logs-and-clock-correlation-follow-up)

⭕️ [Pending] CRaTER remains on hold. The published bus schedule supplies zero current records at the original cutoff. Independent UTC uncertainty, per-interval completeness and timely instrument-local access remain unverified. [Decision](ROADMAP_NEXT_READINESS.md#local-availability-and-decision)

🟢 [Done] Screened independent GOES-17 XRS-B1 and SDO ESP CH_30. Both public catalogues contain 365 daily development files. The XRS packet follows the exposure-ending tick. The ESP archive documents interval midpoints and transfer quality. [Timing, operations and catalogues](ROADMAP_NEXT_READINESS.md#goes-17-xrs-b1-and-sdo-esp-source-screening)

⭕️ [Pending] Hold acquisition for both sources. XRS has zero timely current records on the documented packet path. ESP lacks evidence of a complete local record by the original cutoff. The 180 eligible fit days and 70,212 timely arrivals remain unverified. [Capacity and decision](ROADMAP_NEXT_READINESS.md#solar-source-capacity-and-decision)

🟢 [Done] Screened SuperDARN Clyde River RAWACF and the independent APOLLO logger campaigns. Clyde River lists 334 dates in 2022 and offers date-filtered file selection. Its autocorrelation is complete after the original transmit-time cutoff. APOLLO's longer campaign covers at most 123 dates. [Timing, archive and capacity audit](ROADMAP_NEXT_READINESS.md#clyde-river-rawacf-and-apollo-source-screening)

⭕️ [Pending] Keep acquisition on hold. The documented RAWACF path supplies zero timely current records and its archive lacks per-integration loss evidence. APOLLO cannot supply 180 eligible fit days. No candidate establishes both 180 eligible fit days and 70,212 timely arrivals. [Audit decision](ROADMAP_NEXT_READINESS.md#independent-source-decision)

🟢 [Done] Implemented exact subsecond receipt, outcome coverage and arrival-capacity checks on a shared integer clock. A one-millisecond delay or coverage gap stays visible, and the existing whole-second behavior and gates are preserved. [Source timing and validation](ROADMAP_NEXT_READINESS.md#exact-subsecond-source-timing-and-coverage)

🟢 [Done] Screened HiSPARC Nikhef 501 and IceCube IceTracks-DR2 using public metadata. Nikhef 501 has at most 90 listed 2022 calendar dates. The two IceTracks good-run tables touch 366 and 363 dates and identify analysis gaps. Both published event paths assemble the current record after the original observation cutoff. [Published timing and good-run audit](ROADMAP_NEXT_READINESS.md#hisparc-nikhef-and-icetracks-source-screening)

⭕️ [Pending] Hold acquisition. Each documented path has zero timely current records. IceTracks allows season file selection, with overlaps and no verified date slicing within those files. Neither source establishes 180 eligible fit days or 70,212 timely arrivals, or both outcome classes for differing histories at a repeated current state in the same context. [Coverage and decision](ROADMAP_NEXT_READINESS.md#detector-source-decision)

🟢 [Done] Screened USGS Little Falls gage height, Auger scalers and Höflein Lightmeter counts using public documentation and metadata. Little Falls supports date filtering. Auger's public rates average detectors over 15 minutes. The Höflein maintenance record identifies a storage and clock failure. [Source timing, coverage and access](ROADMAP_NEXT_READINESS.md#little-falls-auger-and-höflein-source-screening)

⭕️ [Pending] Hold acquisition. The public Auger aggregate fails the native-series and delayed-outcome checks. Little Falls and Höflein lack verified record completion and validity at the original cutoff and a complete UTC loss ledger. The 180 eligible fit days, 70,212 timely arrivals and same-context opposing history and class support remain unverified. [Coverage and decision](ROADMAP_NEXT_READINESS.md#discrete-series-decision)

🟢 [Done] Screened WETI Flensburg and NESO Great Britain grid frequency. Each catalogue has 24 development-month files. WETI exports single-site frequency at 0.001 Hz precision. The documented NESO monthly path has zero timely current records and its schema omits per-record measurement source and fallback status. [Catalogue, clock and timing audit](ROADMAP_NEXT_READINESS.md#flensburg-and-great-britain-grid-frequency-source-screening)

⭕️ [Pending] Hold acquisition. WETI lacks verified local completion and validity at the original cutoff and UTC interval loss evidence. Neither source establishes 180 eligible fit days, 70,212 timely arrivals, or contrasting histories and both classes at the same state and observation context. [Capacity and decision](ROADMAP_NEXT_READINESS.md#grid-frequency-decision)

🟢 [Done] Followed up on the WETI recorder. The 2018 campus study identifies Dewesoft 7.1, a 163.8 ms reporting period and 328 complete days under its own analysis rule. The original timestamp convention, fit completion and validity, and dated UTC loss intervals remain unresolved. [Recorder and coverage audit](ROADMAP_NEXT_READINESS.md#weti-recorder-follow-up-and-zealand-priority)

🟢 [Done] Audited the DTU Zealand 2018 release, meter specifications and related logger documentation. The archive declares annual totals for two meters and missing sample time. The 2020 public edition missed the original cutoffs, and the native record's timing and validity remain unresolved. [Zealand evidence and capacity](ROADMAP_NEXT_READINESS.md#dtu-zealand-recorder-follow-up)

⭕️ [Pending] Hold WETI and Zealand acquisition. Zealand still needs dated UTC meter assignments and gaps, along with evidence of complete valid native records at the original cutoff. The support thresholds and test seals remain in force. [Disposition](ROADMAP_NEXT_READINESS.md#zealand-and-stellenbosch-decision)

🟢 [Done] Audited SAURAN Stellenbosch `SUN` through the university's Sonbesie documentation and code. The CMP11 channel, CR1000 minute schema and an epoch-bounded export from the local archive are documented. The archive is downstream of the recorded observation. The 2019–2020 native measurement window, timely validity and UTC gaps remain unresolved. [SUN logger and export audit](ROADMAP_NEXT_READINESS.md#sauran-sun-logger-and-utc-coverage-follow-up)

⭕️ [Pending] Hold SUN acquisition. Reopen with a dated sensor and logger configuration, original window and completion/validity rules, and a GHI-specific UTC gap ledger. The 180 eligible fit days, 70,212 timely arrivals and both outcome classes for contrasting histories at the same state and context remain unverified. Keep the original gates, matched event-driven scalar controls, negative results and the 2021-onward SUN test seal. [Capacity and decision](ROADMAP_NEXT_READINESS.md#sun-capacity-and-decision) · [Same-context comparison](#history-beyond-shared-context)

🟢 [Done] Screened two independent minute-precipitation series using public metadata. DWD Potsdam `03987` lists all 24 development-month files and documents the `rain[e]H3` UTC measurement end. Da-Tun station `10` has a documented blockage identified after the affected readings and a single release file spanning development and test years. [Archive, timing and provenance audit](ROADMAP_NEXT_READINESS.md#potsdam-and-da-tun-minute-precipitation-screen)

⭕️ [Pending] Hold both acquisitions. Neither source establishes complete, valid native records by the original cutoff, a UTC interval loss ledger, 180 eligible fit days, 70,212 timely arrivals, or both delayed classes for contrasting histories at the same state and context. Keep all prior negative results, test seals and comparison conditions. [Capacity and decision](ROADMAP_NEXT_READINESS.md#precipitation-capacity-and-decision)

🟢 [Done] Followed up on Potsdam's logger and station metadata. DWD documents one-minute AMDA storage with an initial quality check. The WMO precipitation deployment lists a device replacement on 2022-02-03 and an hourly international product. Added an exact integration-window check that requires both the complete value and its validity at the original cutoff. [Logger and integration audit](ROADMAP_NEXT_READINESS.md#potsdam-logger-and-integration-deadline-follow-up)

⭕️ [Pending] Hold Potsdam. The 2022 maintenance entry needs a serial and channel mapping, and the local path needs original value and status timestamps and a UTC interval loss ledger. One cutoff per hourly international report falls short of the 70,212-arrival goal. [Capacity and disposition](ROADMAP_NEXT_READINESS.md#potsdam-follow-up-decision)

🟢 [Done] Added a capacity check for confirmed observation gaps across the current cutoff and the full inclusive delayed-outcome window. MAWI's ordinary daily traces allow at most 1,625 fit cutoffs across 325 listed dates on the documented schedule. Neumayer III documents millisecond pulse timestamps and daily transfer. [Gap-aware bounds and source audit](ROADMAP_NEXT_READINESS.md#mawi-and-neumayer-source-screening)

⭕️ [Pending] Exclude the reviewed MAWI archive from acquisition under the fixed arrival target. Keep Neumayer III acquisition on hold until there is evidence for the first complete and valid native record, a UTC loss ledger and isolated development access to the native series. Same-state, same-context history and class support remain unverified. [Source decisions](ROADMAP_NEXT_READINESS.md#short-capture-and-detector-decisions)

🟢 [Done] Verified the Neumayer electronics evidence and NMDB's interval-start tags. The complete NMDB aggregation has zero timely current records at those tags. Added a capacity check that accounts for the documented integration duration while preserving the source cutoff. Dome C's independent `DOMB` publishes four fit-year archive gap intervals. [Recorder, archive and bounds audit](ROADMAP_NEXT_READINESS.md#neumayer-recorder-follow-up-and-dome-c-domb-screen)

⭕️ [Pending] Hold acquisition. Neumayer III lacks the native value and validity timeline, and the `DOMB` aggregate and transfer logs leave original availability and native loss coverage unresolved. Same-context history and both-class support remain unverified. [Decision](ROADMAP_NEXT_READINESS.md#integration-time-decision)

🟢 [Done] Traced `DOMB`'s Pi and PIC32 clocks, pulse validation and hour-file boundary handling in public hardware and 2021 study documentation. Computed separate ceilings using the four archive gap hours and the later study's 221 excluded hours. The reported data-flow interruption gives no per-interval native loss evidence. [Clock, loss and access audit](ROADMAP_NEXT_READINESS.md#domb-clock-and-loss-follow-up-and-psnm-priority)

⭕️ [Pending] Hold `DOMB` acquisition. Neither target year has a verified UTC clock correlation, original complete value and validity timeline or separate native development access. The calendar bounds permit 180 eligible fit days and 70,212 timely arrivals in principle. Actual support remains unverified. [Capacity and decision](ROADMAP_NEXT_READINESS.md#domb-capacity-and-decision)

🟢 [Done] Audited PSNM's local hit path, optional HitSpool, separate 10-second count recording and public aggregates. Implemented conservative deadline comparison when the UTC cutoff and receipt have uncertainty bounds. Equal reported timestamps can leave the decision unknown. [Path and deadline audit](ROADMAP_NEXT_READINESS.md#psnm-unit-2-records-and-clock-bound-verification)

⭕️ [Pending] Hold PSNM acquisition. The available metadata does not verify a 2022–2023 Unit 2 HitSpool roster, UTC loss and receipt ledger, valid records at their original cutoffs or date-isolated native access. The two numerical gates and same-context support remain unverified. [Capacity and decision](ROADMAP_NEXT_READINESS.md#psnm-capacity-and-next-evidence)

🟢 [Done] Checked the PSNM ten-second scaler path and implemented upper bounds over documented periodic cutoffs. The calculator counts only grid times for the current observation when both cadence and phase are established. It keeps the original timing, gap and support criteria. [Audit and verification](ROADMAP_NEXT_READINESS.md#psnm-ten-second-counts-and-jungfraujoch-priority)

⭕️ [Pending] Hold the PSNM ten-second path. The single-tube integer record, exact UTC edges, timely validity, loss ledger and development-only access are unverified. Retain earlier negative results and the 2024-onward seal. [Scaler path](ROADMAP_NEXT_READINESS.md#psnm-scaler-path)

🟢 [Done] Traced the Jungfraujoch `JUNG1` recorder change. Its new Kiel path allows at most 61 UTC dates in the 2022 fit year. Implemented an upper-bound check that excludes horizons crossing independently documented continuity breaks, including when the break falls during the wait for a delayed outcome. [Recorder and bound verification](ROADMAP_NEXT_READINESS.md#jungfraujoch-recorder-cutover-and-dourbes-priority)

⭕️ [Pending] Hold the `JUNG1` native paths. The new recorder alone falls short of 180 fit dates. Earlier records still need evidence of section continuity, timely count and validity, UTC losses and development-only access. The 2024-onward test seal and earlier negative results stand. [Capacity and disposition](ROADMAP_NEXT_READINESS.md#jungfraujoch-capacity-and-disposition)

🟢 [Done] Traced the original Dourbes `DRBS` tube counts, local correction and station publication paths. A documented spike check can require a following observation. Added a deadline check for mandatory validity inputs, separate from count receipt. [Dourbes audit and verification](ROADMAP_NEXT_READINESS.md#dourbes-cutoff-validity-and-lomnicky-stit-sevan-priority)

⭕️ [Pending] Hold `DRBS` acquisition. The single-tube UTC measurement window, equipment continuity, validity at the original cutoff, interval losses and development-only native access remain unverified. Retain the 2024-onward seal and prior negative results. [Capacity and decision](ROADMAP_NEXT_READINESS.md#dourbes-capacity-and-decision)

🟢 [Done] Reviewed the SEVAN integration tag, buffered host readout and clock evidence. Added deadline comparison with independently bounded offsets between the observation and receipt clocks. [SEVAN timing audit](ROADMAP_NEXT_READINESS.md#sevan-timing-audit-and-aragats-priority)

⭕️ [Pending] Hold Lomnický Štít SEVAN acquisition. The published protocol leaves the deployed 2022–2023 channel 1 UTC window, availability and validity at the original cutoff, interval loss ledger and development-only native access unverified. Keep 2024 onward sealed. [Capacity and decision](ROADMAP_NEXT_READINESS.md#sevan-capacity-and-decision)

🟢 [Done] Audited the GAMMA roof `STAND1` upper scintillator at Aragats. Published examples establish 50 ms series for selected 2023 intervals and distinguish GPS trigger time from accumulator and receipt timing. ADEI supports time-bounded exports in its generic specification. The ideal annual ceiling is 365 UTC dates and 525,590 cutoffs. [Aragats audit and bounds](ROADMAP_NEXT_READINESS.md#aragats-gamma-roof-stand1-metadata-audit)

⭕️ [Pending] Hold Aragats acquisition. The public materials leave the 2022–2023 UTC bin edges, complete count and validity at the original cutoff, channel-specific loss intervals, and a development-only export of native counts and status unverified. The 180 eligible fit days and 70,212 timely arrivals remain unverified. Keep 2024 onward sealed. [Decision](ROADMAP_NEXT_READINESS.md#aragats-capacity-and-decision)

🟢 [Done] Added optional outcome-grid screening for a verified shared observation schedule. A 15-minute grid with one outcome tag per file has zero feasible 300–600-second outcomes. Identified separate 2022 and 2023 Birr archive paths and listed `BIR` focus `01` in six of eight sampled daily catalogues. [Calculator and metadata audit](ROADMAP_NEXT_READINESS.md#birr-archive-and-shared-timing-grid-audit)

🟢 [Done] Audited all 730 daily Birr indexes for `BIR` focus `01`. The 2022 fit split lists 24,856 objects on 349 dates. The 2023 confirmation split lists 25,144 objects on 346 dates. Both object counts fall below 70,212 for a one-cutoff-per-file policy. Historical low-band examples and the network journal leave the fixed-frequency history and native observation coverage unresolved. [Daily catalogue and receiver evidence](ROADMAP_NEXT_READINESS.md#birr-focus-01-development-catalogue)

⭕️ [Pending] Hold Birr acquisition. The catalogue and journal leave per-channel UTC coverage, the first valid digit by the original cutoff, and loss on the logger and transfer paths unresolved. The 180 eligible fit days, 70,212 timely arrivals and matched history and class support remain unverified. Keep all earlier negative results and Birr 2024 onward sealed. [Capacity and decision](ROADMAP_NEXT_READINESS.md#birr-focus-01-capacity-and-decision)

🟢 [Done] The coverage check now accepts verified observation gaps and gaps in receipt by the deadline separately. Either gap blocks full-window verification in its own layer, including at the exact outcome expiry. An archive omission or transfer outage alone leaves coverage unresolved. [Contract and verification](ROADMAP_NEXT_READINESS.md#documented-gaps-in-observation-and-timely-receipt-coverage)

🟢 [Done] Added earliest complete receipt bounds to the metadata-only arrival and UTC-day ceilings. Exclude a cutoff if its outcome window intersects a span that could not be received completely by expiry. A synthetic 270-day case shows how the eligible-day ceiling can fall to 179 while the arrival ceiling stays above 70,212. [Bounds and checks](ROADMAP_NEXT_READINESS.md#delayed-receipt-evidence-in-the-arrival-ceiling)

🟢 [Done] Corrected the UTC-day ceiling to enforce the 60-second cutoff spacing across midnight. A synthetic catalogue with possible cutoffs on 180 dates can cover only 179 dates when its two nearest cross-midnight cutoffs are 59.999 seconds apart. Both dates can count at exactly 60 seconds. [Regression and verification](ROADMAP_NEXT_READINESS.md#utc-date-ceiling-with-cross-midnight-cutoff-spacing)

🟢 [Done] Screened NoRP 3.75 GHz and KATX as independent alternatives to Birr. NoRP lists 363 daily FITS files per year, including dates during the 3.75 GHz suspension. The corrected calculator leaves room above both thresholds for a hypothetical local NoRP path. KATX complete-volume delivery has a zero ceiling at the original volume-start cutoff. [Evidence and capacity](ROADMAP_NEXT_READINESS.md#nobeyama-norp-and-katx-independent-source-screen)

🟢 [Done] Traced NoRP's clock fields and 3.75 GHz analysis mask in the official decoder. The mask can use a later calibration transition to mark earlier samples. The target-period FITS flag's generation time and the deployed logger clock remain unverified. Screened EOVSA and verified the NJIT IDB2 index lists 335 dates in 2022 and 69 in 2023. [Follow-up and clock checks](ROADMAP_NEXT_READINESS.md#norp-validity-timing-and-eovsa-priority)

⭕️ [Pending] Hold NoRP acquisition. Calendar capacity allows both thresholds in principle. The 180 eligible fit days and 70,212 timely arrivals remain unverified without original digit and validity timing and a UTC observation and transfer ledger. Keep Birr on hold and preserve the test seals. [Capacity and decision](ROADMAP_NEXT_READINESS.md#norp-operational-gaps-and-capacity)

🟢 [Done] Audited the EOVSA public catalogue for April–December 2023. The product calendar lists 270 of 275 observing dates with a product. The scan historian gives UTC scan boundaries. The dated native IDB inventory for antenna 1 X and the deployed fixed-frequency timing chain remain unresolved. [Catalogue and cutoff audit](ROADMAP_NEXT_READINESS.md#eovsa-antenna-1-x-catalogue-and-cutoff-audit)

⭕️ [Pending] Hold EOVSA acquisition. The optimistic calendar ceilings allow 180 eligible fit days and 70,212 timely arrivals. Require evidence of value and validity at the original cutoff and UTC coverage separating observation gaps, capture loss and archive transfer gaps for the same channel. Keep the 2024-onward seal and earlier negative results. [Capacity and decision](ROADMAP_NEXT_READINESS.md#eovsa-capacity-and-decision)

🟢 [Done] Screened the GEOFON Walferdange vertical 20 Hz channel and SPT-3G as independent alternatives. GEOFON lists 365 days in each development year and identifies three archive interruptions at sample scale. Its documented time advance would put the completed count after the original cutoff if applied as specified. SPT-3G documents local capture and separate transfer, with public release centred on derived products. [Source evidence](ROADMAP_NEXT_READINESS.md#geofon-walferdange-and-spt-3g-source-screen)

⭕️ [Pending] Hold both acquisitions. GEOFON's retrospective archive cannot establish eligible days or timely arrivals. SPT-3G's public products do not establish dated native access or cutoff-valid detector coverage. Keep earlier negative results and the test seals. [Capacity and decision](ROADMAP_NEXT_READINESS.md#geofon-capacity-and-decision)

🟢 [Done] The metadata ceiling now accepts certified receipt delays relative to each tick in the outcome window, including quiet intervals. A one-microsecond delay at expiry can rule out a cutoff even when an earlier outcome arrived in time. In the 270-date synthetic check, the day bound falls to 179 while the arrival bound stays above 70,212. [Contract and verification](ROADMAP_NEXT_READINESS.md#relative-receipt-delays-in-the-outcome-window)

🟢 [Done] Screened USGS Boulder one-second vertical magnetic variation and Mallorca's EDR frequency series. The Boulder archive lists 351 and 321 gap-free dates in the two development years. Its documented centered filter makes original-cutoff capacity zero if that configuration was deployed. Mallorca's publisher lists a multi-region ZIP and reports a roughly five-year measurement campaign. [Metadata and calculations](ROADMAP_NEXT_READINESS.md#boulder-and-mallorca-source-screen)

⭕️ [Pending] Hold both acquisitions. Boulder lacks dated deployment evidence and a local-versus-transfer gap ledger. Mallorca lacks a verified development-only file route and original value and validity timing. Preserve prior negative results and all test seals. [Capacity and decision](ROADMAP_NEXT_READINESS.md#boulder-and-mallorca-capacity-and-decision)

🟢 [Done] The metadata calculator can apply an exact receipt delay to required records on a verified UTC schedule. Bounds for complete coverage between scheduled ticks still apply independently. Reproduced the conditional Boulder zero ceiling using the original 990 ms delay. [Contract and verification](ROADMAP_NEXT_READINESS.md#receipt-delay-at-required-observation-ticks)

🟢 [Done] Screened Hoko Falls B004 gauge CH0 and the ILDN Kolkata NWC monitor as independent alternatives. The documented Hoko Falls logger timing gives zero capacity at required outcome ticks if the centered window and stated GPS accuracy apply. Kolkata has a 5-second nominal cadence with the deployed timing and development-only access unresolved. [Public evidence and bounds](ROADMAP_NEXT_READINESS.md#hoko-falls-and-kolkata-source-screen)

⭕️ [Pending] Hold both acquisitions. Archive inventories and station latency snapshots leave the cutoff-valid records and UTC interval loss categories unresolved. Keep earlier negative results and sealed tests. [Capacity and decision](ROADMAP_NEXT_READINESS.md#hoko-falls-and-kolkata-capacity-and-decision)

🟢 [Done] Screened the GloCAEM Kakioka high-sensitivity 1-second atmospheric potential gradient and NASA KSC FM31's 1-minute mean. CEDA lists 347 and 358 date-specific files, respectively, in the two development years. NASA documents date/site filtering and an average that can include partially missing minutes. [Public evidence and bounds](ROADMAP_NEXT_READINESS.md#kakioka-and-ksc-field-mill-source-screen)

⭕️ [Pending] Hold both acquisitions. Original-cutoff validity and separate loss histories remain unverified. For the KSC mean, a start-tagged UTC minute would give zero timely outcome capacity if the complete 50 Hz minute is required. The deployed timing convention remains unverified. Keep all prior negative results and test seals. [Capacity and decision](ROADMAP_NEXT_READINESS.md#field-mill-capacity-and-decision)

🟢 [Done] Screened Livingston LIV's 1-second FGE/ObsDAQ vertical component and the Barcelona EuroSea `barc2` primary radar. Livingston documents local power losses and separate recovery of incomplete receptions. Barcelona documents the logger and the different timestamp conventions of its two delivery paths. [Public evidence and bounds](ROADMAP_NEXT_READINESS.md#livingston-and-barcelona-source-screen)

⭕️ [Pending] Hold both acquisitions. The Livingston outage-adjusted fit ceiling is 186 dates and 267,810 cutoffs before applying receipt timing. Under the evaluated timing assumptions, both candidates reach zero when the original cutoff and all required outcome ticks must be timely. Full dated validity and receipt evidence remains outstanding. Preserve earlier negative results and sealed tests. [Capacity and decision](ROADMAP_NEXT_READINESS.md#livingston-and-barcelona-capacity-and-decision)

🟢 [Done] Screened the Amazonas dissolved-oxygen buoy and the NIST GMM radio sensor using public evidence. The buoy study joined local and receiving logs by sequence ID but the entire campaign has only 25,632 scheduled positions. GMM offers date-specific files, with completeness and validity established after the native start tag on the documented capture path. [Source and capacity audit](ROADMAP_NEXT_READINESS.md#amazonas-buoy-and-nist-gmm-source-screen)

⭕️ [Pending] Close the 89-day buoy campaign as an acquisition candidate under the fixed gates. Hold GMM acquisition. Its original-start-tag path cannot supply timely complete current values under the documented capture and processing contract, and no public first-receipt and loss ledger establishes another eligible path. Preserve all prior results and seals. [Capacity and decision](ROADMAP_NEXT_READINESS.md#amazonas-and-gmm-capacity-and-decision)

🟢 [Done] Screened the IITU PM2.5 deployment and the Juno Waves LRS archive. IITU links gateway receptions and ingest validation by uplink ID but a single node has at most 52,560 scheduled positions over the entire campaign. Juno offers separate date-specific archive files and reconstructable onboard packet fields. Ground receipt is later than the original cutoff and the full 600-second outcome horizon on the screened Jovian path. [Source and capacity audit](ROADMAP_NEXT_READINESS.md#iitu-air-quality-and-juno-waves-source-screen)

⭕️ [Pending] Close the IITU campaign on count and hold Juno acquisition. IITU lacks an independent field event log for loss attribution. Juno lacks a public first-complete-receipt crosswalk to the original cuts and a per-record local validity log. Preserve the earlier negative results and test seals. [Capacity and decision](ROADMAP_NEXT_READINESS.md#iitu-and-juno-capacity-and-decision)

🟢 [Done] Verified same-record receipt timing with synthetic metadata. A complete value and its validity decision must be timely on the same copy. An exhaustive receiving ledger is required to rule out an unseen timely delivery, and capture gaps are assessed independently. [Verification contract and tests](ROADMAP_NEXT_READINESS.md#receipt-matching-on-synthetic-records)

🟢 [Done] Screened GISA GPS PRN01 and the Wuhan underground deployment without acquiring observations. The longest single-transmitter fit envelope for GISA spans 171 UTC dates. The Wuhan campaign's generous 15-date envelope allows at most 21,590 arrivals. Keep both acquisitions closed and preserve the existing test seals. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#gisa-gps-prn01-and-wuhan-underground-deployment)

🟢 [Done] Added bounded receiver clock correction to same-record receipt timing. Timing stays unknown when the admissible clock corrections put a complete copy on either side of the deadline and no other copy establishes timely receipt. [Clock contract and tests](ROADMAP_NEXT_READINESS.md#receipt-timing-across-two-clocks)

🟢 [Done] Screened NOAA NDBC buoy 46035 continuous wind direction. Separate annual files allow development-only selection by archive year. The 2021–2022 calendar allows up to 105,119 cutoffs at ten-minute spacing. The complete hourly report scenario gives zero timely cutoff/outcome pairs. Hold acquisition pending evidence of the deployed hardware, original validity and a separate timely receiving path. [Metadata and conditional capacity](ROADMAP_NEXT_READINESS.md#buoy-46035-inventory-and-conditional-capacity)

🟢 [Done] Screened AERPAW Packapalooza and DSCOVR MAG as alternatives to buoy 46035. AERPAW documents packet IDs and source and gateway logs, but even granting the entire campaign month and an extra UTC date caps the source at 32 dates and 46,070 arrivals. DSCOVR lists 365 and 364 development dates. Even with no batching or processing delay, the ground path has zero timely current cutoffs at the original UTC observation time. Keep both acquisitions closed for the screened paths. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#aerpaw-and-dscovr-receipt-provenance-screen)

🟢 [Done] Screened two ground instruments, the CUSSO RS-3D vertical geophone and Potsdam GLESER's PRN01 correlation records. CUSSO publishes multi-channel packet-loss totals, with no verified development catalogue for the exact geophone. GLESER lists 53 weekly objects and documents the local FIFO. Its complete-event-file path has at most 2,581 current cutoffs even across all PRNs. Per-record receiver timing and separate loss ledgers remain unresolved for both instruments. Hold acquisition. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#kentucky-cusso-and-potsdam-gleser-ground-source-screen)

🟢 [Done] Screened SRRL AUXD, an Álava greenhouse and Bazágueda MT1. SRRL gives dated instrument metadata and sampled clock checks, with per-record receipt unresolved. Álava's raw release spans the sealed period in one site CSV. MT1 joins transmissions to gateway receipts by packet ID, with 112 received in the selected one-day configuration. Hold both long sources and close the short campaign. [Source evidence and capacity](ROADMAP_NEXT_READINESS.md#srrl-alava-and-bazagueda-ground-source-screen)

🟢 [Done] Screened Friedrichstadt one-minute air temperature, Pallas PaCE ground temperature and the Flynn et al. industrial power release. Friedrichstadt's fit envelope allows up to 304 days and 437,750 cutoffs, with development-only retrieval and cutoff-time receipt evidence unresolved. PaCE allows at most 16 days and 23,030 cutoffs. The public industrial series allows at most 35,106 windows and has no outcome in the 300–600-second window. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#friedrichstadt-pace-and-industrial-meter-ground-source-screen)

🟢 [Done] The receipt checker now bounds the first complete receipt on the original UTC clock and can certify its copy ID with inclusive ledger coverage and strict precedence. Same-tick or potentially earlier copies leave the ID unknown. [Verification contract and results](ROADMAP_NEXT_READINESS.md#certifying-the-first-complete-receipt)

🟢 [Done] Screened Matterhorn MH10 T4 and Abramov Glacier ABRA AirTC. MH10 publishes generation and sink timestamps, packet identifiers and an acquisition flag. Its logger-to-sink path follows capture, with no public certificate of exhaustive complete reception. ABRA has separate annual development files and a documented logger configuration change. Its first complete receipt and loss attribution remain unresolved. Both nominal fit calendars have capacity above the fixed gates. Hold acquisition. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#matterhorn-and-abramov-first-receipt-source-screen)

🟢 [Done] Screened Nyland SJN1 and xKy Linky Subject1. The fixed Nyland ten-minute fit grid has at most 52,559 cutoffs. xKy's 2024 annual file can be selected separately, with a ceiling of 366 dates and 527,030 cutoffs. The same-ID first-receipt and capture-loss ledgers and a confirmation-only xKy export remain unverified. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#nyland-and-xky-first-receipt-source-screen)

🟢 [Done] Screened the WSDOT I-90 TDAD loop and Wethr Chicago Midway temperature. TDAD documents native count flags and receiving-block storage. The selected fit calendar allows up to 365 dates and 525,590 cutoffs, with original UTC evidence and development-only native access unresolved. Wethr's dedicated five-minute history allows at most 97 dates and 27,934 cutoffs. Its separate one-minute feeds lack a verified same-record join between native validity and first complete receipt. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#wsdot-tdad-and-wethr-first-receipt-source-screen)

🟢 [Done] Screened Utah signal 5306's north-crosswalk detector events and RailState Albion train sightings. Both fit calendars allow up to 365 dates and 525,590 cutoffs. Utah's raw export requires a Data role and normal collection is polled. RailState documents sighting IDs and offline buffering, with no exhaustive same-ID first-receipt ledger for Albion. Actual eligible dates, timely counts and separate observation and transfer losses remain unverified. Hold acquisition. [Source evidence and ceilings](ROADMAP_NEXT_READINESS.md#utah-atspm-and-railstate-first-receipt-source-screen)

🟢 [Done] Verified first-receipt checks with separate certified UTC ledger intervals. A later covered interval leaves earlier gaps visible in the first-copy and deadline verdicts. [Verification contract and results](ROADMAP_NEXT_READINESS.md#first-receipt-checks-with-gaps-in-ledger-coverage)

🟢 [Done] Verified UTC ledger coverage under bounded receiver clock uncertainty. Gaps or unknown clock bounds leave deadline absence and first-copy identity unresolved wherever certified coverage is insufficient. [Verification contract and results](ROADMAP_NEXT_READINESS.md#receiver-clock-uncertainty-in-ledger-coverage)

🟢 [Done] Connected same-ID receipt evidence to the arrival and UTC-day capacity ceiling. The ceiling uses the original observation clock and excludes only arrivals ruled out by the source catalogue and receipt evidence. [Verification contract and results](ROADMAP_NEXT_READINESS.md#applying-first-receipt-evidence-to-the-capacity-ceiling)

🟢 [Done] Added an explicit capacity option for event-presence tasks whose quiet windows can supply absence outcomes. A quiet window stays possible in the ceiling and still needs complete observation and timely receipt evidence for an absence label. [Verification contract and results](ROADMAP_NEXT_READINESS.md#capacity-screening-for-event-absence-outcomes)

🟢 [Done] Added independent current and delayed-outcome catalogues to the capacity calculation. A current record cannot fill a required outcome slot by virtue of its timestamp alone, and each catalogue retains its own uninspected intervals. [Verification contract and results](ROADMAP_NEXT_READINESS.md#separate-current-and-outcome-catalogues-in-capacity-screening)

🟢 [Done] Added an absence-class ceiling for event-presence tasks. It excludes windows where a qualifying event was confirmed completely received by the original expiry. A synthetic calendar cleared the total count and date screens while the absence ceiling was zero. [Verification contract and results](ROADMAP_NEXT_READINESS.md#bounding-event-absence-support-with-confirmed-outcomes)

🟢 [Done] Connected total and class-specific capacity ceilings to the fixed development gates. The screen reports a proven shortfall, missing bounds, or a candidate that remains possible. It catches class shortages even when the overall calendar and count ceilings are sufficient. [Verification contract and results](ROADMAP_NEXT_READINESS.md#applying-the-fixed-numeric-gates-to-development-capacity)

🟢 [Done] Screened the Oklahoma Mesonet Norman `NRMN` primary rain gauge with the fixed development screen. The immediate-receipt scenario allows 365 fit dates and 208,050 development cutoffs. The post-observation radio-only scenario allows zero timely current cutoffs. The dated native record, QA and first-receipt join and observed support for either outcome class remain unverified. Hold acquisition. [Source evidence and calculations](ROADMAP_NEXT_READINESS.md#oklahoma-mesonet-norman-rainfall-receipt-screen)

🟢 [Done] Checked Norman's native record crosswalk, LoggerNet rotation and QA documentation. The public record-level join and coverage remain unresolved. Screened OBSEA `SBE 37 SMP` pressure as an independent alternative using 12 monthly catalogue records. The 2016 fit ceiling falls from 182 to 177 UTC dates when object extents are used. The 515,500-cutoff development ceiling leaves the count gate possible, while 177 fit dates rule out the selected published-file split. [Follow-up evidence and fixed bounds](ROADMAP_NEXT_READINESS.md#norman-ledger-follow-up-and-obsea-pressure-screen)

🟢 [Done] Screened the NIST Ground Array meter and Utrecht `ID023` after checking catalogue dates. Each one-minute series allows an optimistic 1,052,620 development cutoffs. Each allows zero if its sole complete receiving path is strictly after the original cutoff. The dated same-ID receipt and validity evidence and both-class support remain unverified. Hold acquisition. [Source evidence and fixed bounds](ROADMAP_NEXT_READINESS.md#nist-ground-array-and-utrecht-id023-capacity-screen)

🟢 [Done] Traced the NIST Ground Array minute table through LoggerNet and checked the public release and record-retention specifications. The native crosswalk, cutoff-time validity and first-receipt coverage for 2015–2016 remain unresolved. The independent Niwot Ridge five-minute comparison allows up to 365 fit dates and 210,236 development cutoffs with immediate receipt. If its original tags are averaging midpoints, the timely ceiling is zero. Both sources remain on hold. [Receipt evidence and fixed bounds](ROADMAP_NEXT_READINESS.md#nist-ground-array-receipt-follow-up-and-niwot-ridge-capacity-screen)

🟢 [Done] The Niwot Ridge publisher's 2019 header example identifies the NIDAS path, and two historical source versions place the aggregate tag at the window midpoint. The selected two-year configuration and same-record receipt and validity coverage remain unverified. DiVeN Chilbolton 1 lists all 546 development dates as separate daily files. Its immediate-receipt ceiling is 365 fit dates and 786,220 development cutoffs. Both acquisitions remain on hold. [Processing and catalogue audit](ROADMAP_NEXT_READINESS.md#niwot-ridge-processing-follow-up-and-diven-chilbolton-1-screen)

🟢 [Done] Checked Chilbolton 1's native Telegram 4 count field and four development-date schemas. The public link supplies instrument documentation, with the deployed logger and converter, per-record time mapping and complete receipt coverage unresolved. The independent Wallops Pad `PIERS0042` catalogue covers 273 development dates. Its optimistic ceiling is 181 fit dates and 393,100 development cutoffs. The published aggregate's start tag excludes complete counts for both classes at the original cutoff. [Native record and catalogue audit](ROADMAP_NEXT_READINESS.md#chilbolton-1-telegram-4-follow-up-and-wallops-piers0042-screen)

🟢 [Done] Screened two independent sensing networks using public documents and the fixed bounds. SONYC N02 allows up to 365 fit dates and 786,220 development cutoffs under immediate availability, with both classes numerically possible. Acquisition remains on hold pending evidence that the original value and validity are timely and can be joined to first complete receipt. Bristol SYNERGIA allows at most 242 outer dates under the broadest advertised collection period, below the unchanged 270-date gate. No observation files or sealed records were opened. [Receipt and calendar evidence](ROADMAP_NEXT_READINESS.md#sonyc-n02-and-bristol-synergia-first-receipt-screen)

🟢 [Done] Traced SONYC N02's public archive path. Its same-name file handling and derived timestamps do not identify first complete receipt. The research-server export is date-scoped for SPL, with the 2017–June 2018 same-record receipt and cutoff-validity join still unresolved. UWA Ridgefield's entire catalogue allows at most 268 dates even with UTC padding, below the fixed 270-date gate. The exact half-hour scenario also has no next record within the outcome window. [SONYC code and Ridgefield bounds](ROADMAP_NEXT_READINESS.md#sonyc-n02-receipt-follow-up-and-ridgefield-screen)

🟢 [Done] Screened Barcelona Sentilo and Shanghai ChirpBox using public metadata and the fixed gates. Barcelona lists 24 separate development-month archives and an optimistic ceiling of 366 fit dates and 1,052,620 cutoffs. Sentilo's request-context timestamp leaves first complete receipt and ledger coverage unverified. The published ChirpBox release is excluded at 138 outer dates and 122 fit dates even with generous UTC padding. [Catalogue, receipt code and fixed bounds](ROADMAP_NEXT_READINESS.md#barcelona-sentilo-and-shanghai-chirpbox-receipt-screen)

🟢 [Done] Check first complete receipt across multiple eligible receivers with separate clocks and coverage. A ledger gap or incomplete receiver roster keeps a potentially timely copy in the fixed upper bound, while a known complete copy at the deadline still establishes timely availability. The hand cases and 1,024 enumerated configurations establish the arithmetic. The source acquisitions remain on hold. [Receiver evidence and capacity verification](ROADMAP_NEXT_READINESS.md#first-complete-receipt-across-independent-receivers)

🟢 [Done] Linked Barcelona Balmes to TA120 serial `T241006` in 2021 and screened Bruitparif's independent Vincennes station. The 2024–2025 record joins and per-path ledgers remain unverified. Immediate availability leaves up to 366 fit dates and 1,052,620 development cutoffs per station, with both classes possible under the bounds. If the timestamp marks the start of the full measurement, both classes have zero eligible cutoffs. [Deployment, receipt coverage and fixed bounds](ROADMAP_NEXT_READINESS.md#balmes-ta120-deployment-follow-up-and-vincennes-screen)

🟢 [Done] Traced Vincennes's historical 01dB Oper@ installation and 2024–2025 publications. Its one-second UTC window, original validity and per-receiver ledger join remain unverified. Dublin Walkinstown lists two separate development-year packages. Immediate receipt leaves an upper bound of 365 fit days and 210,236 development cutoffs. A sole, aligned 15-minute synchronization path leaves zero cutoffs for both classes because the next batch misses the outcome deadline. [Provenance and fixed upper bounds](ROADMAP_NEXT_READINESS.md#vincennes-provenance-follow-up-and-dublin-walkinstown-screen)

🟢 [Done] Distinguished Walkinstown's on-site Wi-Fi interface, cellular synchronization and historical read API. A second operational receiver and the 2014–2015 same-record UTC window, validity and receipt join remain unverified. Eindhoven Boutenslaan point 466 lists its `laeq` channel from October 2018. Immediate receipt leaves an optimistic ceiling of 366 fit days and 1,052,620 development cutoffs. A UTC development-only export and same-record receiver evidence remain unverified. [Walkinstown paths and Eindhoven fixed bounds](ROADMAP_NEXT_READINESS.md#walkinstown-receipt-follow-up-and-eindhoven-boutenslaan-screen)

🟢 [Done] Traced Eindhoven's device attributes, streaming schema and date-selective portal export. The 2024–2025 binding from point 466 to one device and its validity and receipt ledgers remains unverified. The ODWH reports place Sensornet `UB015` in Rijnsburg during the two development reporting years. Current project listings place that ID in Dronten. Immediate receipt gives the Rijnsburg candidate up to 365 fit dates and 1,052,620 development cutoffs, without establishing observed support. [Eindhoven and Rijnsburg evidence and bounds](ROADMAP_NEXT_READINESS.md#eindhoven-466-provenance-follow-up-and-rijnsburg-ub015-screen)

🟢 [Done] Confirmed the latest published ODWH reporting assignment for Sensornet `UB015` in Rijnsburg through aviation year 2025. Current Sensornet listings associate it with Dronten and supply no date or device transition record. Screened the independent Milan DYNAMAP `hb127` one-second series. The immediate-receipt ceiling is 365 fit days and 1,052,620 development cutoffs. Original UTC window, validity and receipt provenance remain unverified. [Assignment history and fixed bounds](ROADMAP_NEXT_READINESS.md#ub015-assignment-history-and-milan-dynamap-hb127-screen)

🟢 [Done] Confirmed Milan `hb127` at Via Quadrio in both study years and documented date selection for native one-second levels. The individual unit, UTC integration edge, cutoff validity and first complete receipt could not be joined. The independent Monza `hb101` candidate gives an optimistic ceiling of 365 fit days and 1,051,180 development cutoffs. A fixed-phase hourly snapshot path yields zero for both classes because the required +300-second observation misses the +600-second expiry. Both acquisitions remain on hold. [Provenance and fixed bounds](ROADMAP_NEXT_READINESS.md#milan-hb127-provenance-follow-up-and-life-monza-hb101-screen)

🟢 [Done] Added exact +300-second outcome screening to the fixed arrival and UTC-day calculation. On a 70-second grid the broader window permits up to 333,240 arrivals, while the exact comparison has zero eligible outcomes. Receipt at +600 seconds stays eligible. The Milan and Monza bounds reproduce under their registered assumptions. [Exact outcome capacity audit](ROADMAP_NEXT_READINESS.md#capacity-screening-at-the-exact-delayed-outcome-tick)

🟢 [Done] Screened Schuylerville `SCHU/ta9m` and Asheville PurpleAir `139672` using the exact +300-second requirement. Schuylerville has documented UTC window ends and a date-selective request for processed records. Its immediate-receipt ceiling is 365 fit days and 210,236 development arrivals. Asheville's reported five-minute cadence allows up to 212 fit days and 87,548 arrivals if original tags follow that grid. A fixed two-minute grid permits zero exact outcomes. Both sources lack a verified link to first complete receipt and validity at cutoff. [Exact-outcome source screen](ROADMAP_NEXT_READINESS.md#exact-five-minute-source-screen-for-schuylerville-and-asheville)

🟢 [Done] Audited SCHU's 2022–2023 logger and receiving paths and screened Kentucky Mesonet FARM/SRAD. Both operators accept dated requests for processed observations. Neither documents a development-only join of original record, cutoff-time quality and first complete receipt. At immediate receipt each site allows at most 365 fit dates and 210,236 development cutoffs. A sole hourly SCHU backup gives zero. Actual recurrence and both-class support remain open. [Source evidence and exact bounds](ROADMAP_NEXT_READINESS.md#schuylerville-receipt-audit-and-kentucky-farm-solar-radiation)

🟢 [Done] Screened Denver ASOS wind speed on the public five-minute grid. Source messages encode wind speed and sensor status. Development-only archive selection and all 24 KDEN monthly file headers were verified. Immediate receipt gives at most 365 fit dates and 210,236 development cutoffs. If the documented 23-second release delay applies to all copies, the current value misses its deadline and both classes have zero eligible cutoffs. Historical first complete receipt and source/transfer gap coverage remain unverified. [Denver audit and fixed bounds](ROADMAP_NEXT_READINESS.md#denver-asos-wind-speed-and-first-complete-receipt)

🟢 [Done] Connected independent receiver ledgers to the calendar ceiling and added exact +300-second timing to the pair check. Verified that a late copy rules out a cutoff only when other possible paths cannot deliver in time. The tests include receipt exactly at +600, one tick after expiry and a timely observation at the wrong tick. [Exact outcome receipt checks](ROADMAP_NEXT_READINESS.md#exact-outcome-receipt-checks-across-receiving-paths)

🟢 [Done] Screened Marconi100 IPMI GPU temperature and ETH Zürich DISN. Marconi100 lists all 20 development months, and an immediate-receipt model allows at most 365 fit dates and 875,500 development cutoffs. Original observation and per-broker receipt evidence remain unverified. DISN's three-gateway release spans at most 201 dates, and its conditional five-minute grid allows at most 54,716 development cutoffs. [Source evidence and exact bounds](ROADMAP_NEXT_READINESS.md#marconi100-and-disn-exact-five-minute-source-screen)

🟢 [Done] Traced node 381's IPMI conversion and the independent Lyon Taurus-5 wattmeter path. Marconi100's archive floors UTC timestamps to seconds and supplies no join to original validity or receiver logs. Lyon allows 366 fit dates and 876,940 development cutoffs under immediate receipt. A sole start-tagged one-second average makes the current record late and excludes both classes. [Source audit and fixed bounds](ROADMAP_NEXT_READINESS.md#marconi100-node-381-and-lyon-taurus-wattmeter-audit)

🟢 [Done] Screened FNET/GridEye Charleston 762 and the Plochingen mains recorder from public specifications and catalogues. FNET's optimistic ceiling is 366 fit dates and 1,052,620 development cutoffs, with cutoff-time validity and per-path first complete receipt still unverified. Plochingen's 23-week release provides at most 163 outer dates even with boundary allowance and is excluded. No observation or receipt payloads were acquired. [Source audit and caps](ROADMAP_NEXT_READINESS.md#fnet-charleston-762-and-plochingen-mains-frequency-receipt-screen)

🟢 [Done] Added an exact same-series check for two original records, independent capture and native validity, and complete receipt by each deadline. A known timely copy can establish availability while the first-copy ID remains unresolved. Synthetic verification covers wrong-series joins, invalid records, missing capture, incomplete receiver coverage and the exact +300/+600-second boundaries. [Pair verification](ROADMAP_NEXT_READINESS.md#exact-same-series-observation-and-receipt-verification)

🟢 [Done] Added a metadata preflight for overlapping alternate exports, same-deployment intersections with sealed ranges, historical deployment reuse and unresolved provenance. Checked both interval roles against a tick-by-tick reference. [Manifest preflight](ROADMAP_NEXT_READINESS.md#native-source-manifest-overlap-preflight)

🟢 [Done] Connected the lineage preflight to exact +300-second capacity and the fixed numeric gates for a single-series development manifest. Unresolved lineage leaves capacity unset. Gaps in catalogue evidence retain possible observations. Verified timing and split boundaries and reproduced the earlier Plochingen date exclusion. [Manifest capacity screen](ROADMAP_NEXT_READINESS.md#exact-capacity-screening-from-a-development-manifest)

🟢 [Done] Added an offline JSON CLI and screened ECCC Timmins CTMS. The rolling minute route allows at most 21 fit dates and 46,060 development cutoffs under the 32-date immediate-receipt envelope. The hourly archival grid cannot supply an exact +300-second outcome. A long development-only archive joining native validity and first complete receipt remains unverified. [CTMS audit and replay command](ROADMAP_NEXT_READINESS.md#timmins-ctms-minute-temperature-and-offline-manifest-screen)

🟢 [Done] Screened Eidet Sphensor `22040215` room temperature using public documents and the offline manifest CLI. The published schema distinguishes observation time and server arrival, and documents a serial-and-date query. The unknown serial-specific development extent leaves the evidenced capacity unset. The immediate-receipt envelope allows at most 365 fit dates and 920,140 development cutoffs. Acquisition remains on hold. [Source evidence and replay](ROADMAP_NEXT_READINESS.md#eidet-sphensor-temperature-and-receipt-provenance)

🟢 [Done] Followed up on Eidet `22040215` and screened independent Sensor.Community BME280 `22582`. Eidet's public MQTT layout and catalogue leave the dated serial inventory and source-to-receipt join unresolved. The fallback archive listed 22 of 26 probed dates and uses server-generated timestamps. Its unrestricted immediate-receipt envelope allows 365 fit dates and 1,052,620 development cutoffs. A conditional exact 145-second native grid permits zero outcomes. Both acquisitions remain on hold. [Follow-up and fixed bounds](ROADMAP_NEXT_READINESS.md#eidet-record-id-follow-up-and-sensorcommunity-22582-screen)

🟢 [Done] Screened Tudor Hill CR1000 air temperature. The archive preserves UTC labels and logger record numbers and documents date selection for the curated fields. The native logger and table history, cutoff validity and receiver ledger coverage remain unverified. Immediate receipt would allow at most 365 fit dates and 1,051,180 development cutoffs. Sole instantaneous weekly collection would permit zero eligible pairs. [Evidence and fixed upper bounds](ROADMAP_NEXT_READINESS.md#tudor-hill-cr1000-temperature-and-weekly-receipt-screen)

🟢 [Done] Screened TIMED SABER channel 1. The ground receipt format records frame source, path, receiver and quality. The receipt index is designed to merge duplicates and may replace a poor-quality copy, so it cannot establish each path's first complete receipt by itself. The Level 1B catalogue lists 365 dates per development year. The ground-only path yields zero eligible current cutoffs under the original UTC acquisition deadline. [Public evidence and fixed bounds](ROADMAP_NEXT_READINESS.md#timed-saber-channel-1-and-ground-receipt-ledger)

🟢 [Done] Screened UNIDATA water meters and Skopje Madjir Maalo PM10. UNIDATA documents pre-deduplication records, with the public source-to-receipt join and dated coverage unresolved. Its conditional 18-report weekly ceiling allows 954 development cutoffs before other exclusions. Skopje documents date filtering, and the public Wi-Fi v2 send path lacks a native UTC time and per-sample identifier. Its conditional exact 15-minute grid permits zero +300-second outcomes. Neither source qualifies for acquisition. [Evidence and fixed upper bounds](ROADMAP_NEXT_READINESS.md#ground-source-screen-for-unidata-and-skopje-pulseeco)

🟢 [Done] Screened Saint Eynard's outdoor temperature and London LoED. Saint Eynard's published CampusIoT stream alone permits at most 59,494 cutoffs. Joining Requea requires a UTC crosswalk, a stable sample ID and a verified count of distinct records. LoED preserves per-gateway copies before network deduplication, while the original sensor records and dated receiver coverage remain unverified. Both sources remain on acquisition hold. [Evidence and fixed bounds](ROADMAP_NEXT_READINESS.md#saint-eynard-and-london-loed-ground-receiver-screen)

🟠 [Next] Prioritize independent-task qualification. Check for a dated source-side UTC observation and validity journal and a pre-merge receiver ledger that share the same replay-stable sample ID. Verify clock correlation and ledger coverage, native cadence for exact +300-second pairs, and development-only export before applying the fixed capacity checks. Keep Saint Eynard, LoED, UNIDATA, Skopje and earlier acquisition holds in place. Preserve prior negative results, test seals, the +600-second receipt expiry, 180 valid fit dates, 70,212 development arrivals, both-class support and matched actual updates for the event-driven scalar. [Fixed numeric gates](ROADMAP_NEXT_READINESS.md#applying-the-fixed-numeric-gates-to-development-capacity) · [Source ancestry and cue controls](ROADMAP_NEXT_READINESS.md#universal-brain-model-source-and-control-review)

Autobot dashboard verification and the publisher pilot have their own operational milestones. Their results cover monitoring and delivery reliability. [Autobot roadmap](../bot/ROADMAP.md) · [Pilot readiness](ROADMAP_NEXT_READINESS.md#live-pilot-acceptance-procedure)

🔴 [Later] Use the RISA and knowledge-server cache experiments to define the exact-reuse comparison after an independent task qualifies. Compare uncached, second-use admission and a higher threshold before eviction under identical requests and state. Include cold recovery, invalidation on changed dependencies and measured full-path cost. [Cache evidence and adoption conditions](ROADMAP_NEXT_READINESS.md#exact-reuse-evidence)

日本語：研究の最優先は、独立した開発期間で、同じ現在状態でも時間履歴によって未来を識別できる課題を確保すること。成立後に枝ごとの遅延適格性を対照群と比較する。SNN固有の予測効果と省エネルギー性は未確認。

简体中文：研究首先要在独立开发期确认任务成立，即当前状态相同时，不同历史具有可检验的未来结果差异。随后比较分支局部延迟资格迹及其对照。SNN特有的预测收益和节能效果仍待验证。

## Priorities

1. 🟠 [Next] Identify a fresh independently observed delayed-outcome task. Require repeated current states, distinguishable histories, both classes and the existing support and source gates before preregistering a comparison. Use the strongest current-state control and match actual local writes. [MIDAS Open priority and Schiphol station review](ROADMAP_NEXT_READINESS.md#schiphol-station-evidence-and-midas-open-priority) · [KNMI Schiphol ten-minute archive audit](ROADMAP_NEXT_READINESS.md#schiphol-ten-minute-archive-metadata-audit) · [KSEA 112-byte format follow-up](R2_ASOS_KSEA_112_BYTE_FORMAT_REVIEW.md#legacy-documentation-and-published-examples-follow-up) · [KSEA transport V2 framing stop](R2_ASOS_KSEA_TRANSPORT_V2.md#execution-result) · [KSEA format audit and acquisition stop](R2_ASOS_KSEA_FORMAT_AUDIT.md) · [KSEA first-sensor normalization](R2_ASOS_KSEA_FIRST_SENSOR_NORMALIZATION.md) · [KSEA delayed outcome contract](R2_ASOS_KSEA_DELAYED_CONTRACT.md) · [KSEA development timestamp preflight](R2_ASOS_KSEA_TIMESTAMP_PREFLIGHT.md) · [ASOS KSEA inventory and visibility specification](ROADMAP_NEXT_READINESS.md#asos-ksea-inventory-and-visibility-specification) · [ASOS independent task screen](ROADMAP_NEXT_READINESS.md#asos-independent-task-metadata-screen) · [IEBB appendix follow-up](ROADMAP_NEXT_READINESS.md#iebb-appendix-follow-up) · [Overijssel IEBB dwelling screen](ROADMAP_NEXT_READINESS.md#overijssel-iebb-dwelling-screen) · [Minneapolis homedata release screen](ROADMAP_NEXT_READINESS.md#minneapolis-homedata-release-screen) · [Fritz and Cook provenance follow-up](ROADMAP_NEXT_READINESS.md#fritz-and-cook-supplement-and-provenance-follow-up) · [Longitudinal ambient sensing and ARAS screen](ROADMAP_NEXT_READINESS.md#longitudinal-ambient-sensing-and-aras-screen) · [TigerPlace deployment follow-up](ROADMAP_NEXT_READINESS.md#tigerplace-deployment-follow-up) · [TigerPlace and Tokyo smart-room screen](ROADMAP_NEXT_READINESS.md#tigerplace-and-tokyo-smart-room-screen) · [TIHM release follow-up](ROADMAP_NEXT_READINESS.md#tihm-release-follow-up) · [CART dictionary follow-up and TIHM screen](ROADMAP_NEXT_READINESS.md#cart-dictionary-follow-up-and-tihm-screen) · [ORCATECH and Orange4Home screen](ROADMAP_NEXT_READINESS.md#orcatech-and-orange4home-screen) · [E-care@home supplement follow-up](ROADMAP_NEXT_READINESS.md#e-carehome-supplement-follow-up) · [Native-timestamp entrance sensor screen](ROADMAP_NEXT_READINESS.md#native-timestamp-entrance-sensor-screen) · [HOMESENSE release-code audit](ROADMAP_NEXT_READINESS.md#homesense-release-code-audit) · [SHAPES follow-up and HOMESENSE priority](ROADMAP_NEXT_READINESS.md#shapes-follow-up-and-homesense-priority) · [Household uptime screen](ROADMAP_NEXT_READINESS.md#independent-source-screen-with-household-uptime) · [Four-country coverage follow-up](ROADMAP_NEXT_READINESS.md#four-country-coverage-follow-up) · [Alternative-source screen](ROADMAP_NEXT_READINESS.md#refit-alternatives--2026-11-14) · [REFIT metadata review](ROADMAP_NEXT_READINESS.md#independent-delayed-outcome-task) · [Independent-task history and gates](ROADMAP_HISTORY.md#existing-research-queue)
2. 🟠 [Next] On the operations track, prepare the independent producer pilot with reviewed trust material, revision handling and key distribution. Measure authority review, revision completeness, availability, latency and complete-path cost under the existing pilot conditions. [Live pilot acceptance procedure](ROADMAP_NEXT_READINESS.md#live-pilot-acceptance-procedure) · [Publisher pilot readiness](ROADMAP_NEXT_READINESS.md#independent-https-publisher-pilot) · [Publisher pilot context](ROADMAP_HISTORY.md#existing-research-queue)
3. ⭕️ [Pending] Promote a mechanism or begin new resource comparisons only after the independent task and causal gates pass. Existing event-work and allocation diagnostics retain their recorded results. [Research focus and promotion gates](ROADMAP_NEXT_LEVEL.md)
4. 🔴 [Later] Compare bounded local representations at equal total byte budgets, including indexes, decoding, residuals and rare-route retention. [Lossless local count storage](#lossless-local-count-storage) · [Early route selection](#early-route-selection) · [LittleBit design reference](SPARSE_PREDICTIVE_FACTORIZATION.md#littlebit-design-reference)
5. 🔴 [Later] Evaluate exact reuse of local readouts when their dependencies are unchanged, after the independent-task and causal gates pass. [Evaluation contract](#local-readout-reuse)

6. 🔴 [Later] Evaluate bounded inference escalation and event-triggered revalidation after the independent-task and causal gates pass. [Escalation contract](#bounded-inference-escalation) · [Revalidation comparison](#event-triggered-revalidation)
7. 🔴 [Later] Evaluate local repair with explicit constraints and a bounded stopping rule. [Evaluation design](#local-constraint-repair)
8. 🔴 [Later] Compare targeted local-state edits on isolated copies. [Evaluation design](#local-state-edit-evaluation)

### Timing and delayed branch credit

Independent delayed-outcome task qualification comes first. Prefer public source metadata that documents both event timing and coverage of the outcome window. The archived BPI 2012 result shows why irregular timing alone is insufficient evidence for an SNN effect. Timing helped that task and the event-driven scalar reproduced the neuron results exactly. SHD and SSC provide spikes encoded from audio and utterance labels. Keep them as separate timing-classification benchmarks with their published splits. [BPI 2012 final gate](R2_BPI2012_HYBRID_FINAL.md) · [SHD and SSC producer documentation](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/)

🔴 [Later] For the already selected branch-local delayed eligibility candidate, consider a bounded tag generated from a fixed local coincidence window before the outcome is known. Bind the tag to the branch and receipt, and fix its expiry. The existing delivery path can use a matching live tag to assign a local update when the outcome arrives. Preregister the window, capacity, expiry and overflow behavior. Compare intact, disabled and permuted tags under fixed routing. Include a strong current-state control, a non-spiking sufficient-history control with access to the same precise timing, and an event-driven scalar emulator of the same rule for deterministic parity. Match actual changed writes and account for pending tags, idle periods, delivery and expiry. Judge whether the tag helps where order or spacing differs at the same current state. [Local credit contract](R2_LOCAL_CREDIT_CONTRACT.md) · [Resource decision](R2_MECHANISM_DECISION_GATE.md)

Phase 33 already exercised local coincidence and structured branches on designed fixtures. Consider learned delays or prediction-error-based tag selection as separate interventions after a fixed-window comparison on a qualifying task. Preserve the recorded negative results and sealed periods. Treat bit packing and contiguous queues as shared CPU implementation options subject to the existing resource gate. [Phase 33 results](ROADMAP_NEXT_LEVEL_HISTORY.md#phase-33-structured-edge-microcircuits)

日本語　元時刻と稼働記録がそろい、無イベントと欠測を判別できる非同期系列を優先する。独立課題の成立後、固定時間窓の枝局所タグが遅延結果の信用割り当てに寄与するか、同じ時間情報を使うスカラー対照と検証する。

简体中文　优先筛查保留原始事件时间和运行记录、可区分静默与缺测的异步序列。独立任务成立后，再用拥有相同时间信息的标量对照，检验固定时间窗的分支局部标签能否改善延迟信用分配。

### History beyond shared context

🔴 [Later] Adopt the same-system control from *Platonic Reasoning* as a design reference for the next separately registered delayed-outcome comparison. The paper fits a map from a frozen encoder using a small number of pairs. In its 10-pair comparison, random descriptions of the correct system scored 77.3 versus 66.2 for the mapped reader on the overall simulation questions. On the subset asking what happens next in a single run, where the map correctly identified the system, the mapped reader scored 26.3 versus 21.8. These are language-answer scores. They motivate testing within a shared context before attributing an aggregate gain to an individual history. [Balestriero and LeCun, §4.3 and Table 9](https://arxiv.org/html/2611.41696v1)

- Freeze the input representation on development data. Group eligible comparisons by the unchanged exact current state and any preregistered context already observable at the cutoff, such as time of day or a documented operating mode. Use only context with a defensible role independent of the history under test. For registered contrasting histories, report how often the frozen representation preserves a distinction. Identical complete inputs to a frozen deterministic readout give identical predictions. Distinct representations establish only that the readout could distinguish the inputs.
- Use the strongest current-state control with access to the same context. On the subset with a valid match, compare each readout on its original history and a history swapped within the same group. Freeze the matching rule on development data and select swaps without outcome access. Use donor histories already available by the recipient's cutoff and from the same split. Feed relative timing to the frozen diagnostic while preserving the recipient's current state, receipt identity, cutoff, outcome and expiry. Record the eligible and matched denominators, both-class support and missing matches, alongside the full comparison. If little evidence survives matching, keep the history contribution unresolved.
- Apply the same diagnostic to the bounded non-spiking history control and the event-driven scalar emulator. Treat swaps as read-only probes of frozen inputs and state. Keep them out of training and actual changed-write totals. A swap sensitivity result concerns the information the readout uses. The existing intact, disabled and permuted eligibility comparison still tests delayed credit assignment. Qualifying a fresh independent task remains the first priority. Preserve the existing budgets, thresholds, negative results and test seals. [Local credit contract](R2_LOCAL_CREDIT_CONTRACT.md) · [Existing bounded temporal references](../src/sara_engine/evaluation/temporal_capability_boundary.py)

日本語　論文の同一システム対照を採用し、同じ現在状態と観測時点で既知の文脈の中で、履歴が固定表現に残るか、履歴の交換が予測に影響するかを検証候補にする。組み合わせは開発データで規則を固定し、結果を参照せず選ぶ。スカラー対照にも適用し、独立課題の成立確認を優先する。既存の判定条件・負の結果・テスト封印を維持する。

简体中文　采用论文中的同系统对照作为设计参考，在当前状态和观测时已知的上下文相同的情况下，检查冻结表示是否保留历史差异，以及交换历史是否影响预测。在开发数据上固定匹配规则，选择匹配时不访问结果。标量对照采用同一诊断，优先确认独立任务成立，保留现有判定条件、负面结果和测试封存。

#### Outcome-preserving changes to incidental cues

🔴 [Later] StepJEPA's audit found that moving irrelevant branches in an earlier synthetic deduction generator sharply reduced several baselines' accuracy even though the correct answers stayed the same. Add this check to a future preregistered development-only synthetic control for the existing history comparison. Change one incidental cue, such as the position of an irrelevant event within the history, while keeping the exact current state, cutoff-known context, relevant history and delayed outcome fixed. Verify outcome invariance independently of the learner using the generator's rule. Balance the cue assignments across both classes and preserve the registered timing, history length and support requirements. [StepJEPA v3, Appendix F](https://arxiv.org/html/2611.40377v3)

Compare frozen predictions and abstentions on each original and modified pair, then report these alongside the existing matched-history swaps that test sensitivity to relevant history. Give the event-driven scalar control the same inputs and conditions, and match actual local writes in the parent learning comparison. Use the diagnostic to flag possible cue dependence before interpreting synthetic gains. Qualifying the independent delayed-outcome task remains first. Preserve earlier negative results and all test seals.

日本語　結果を変えない無関係な手掛かりだけを変え、予測や保留が動くかを開発用の合成対照で調べる。結果が変わらないことは生成規則で独立に確認し、両クラスで手掛かりを均衡させる。関係する履歴の交換とは別に報告し、イベント駆動スカラー対照にも同じ条件を適用する。独立課題を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文　在开发期的合成对照中，只改变不影响结果的无关线索，检查预测或暂不作答是否变化。用生成规则独立确认结果不变，并在两个类别中平衡线索分配。与交换相关历史的结果分别报告，事件驱动标量对照采用相同条件。优先确认独立任务成立，保留既有负面结果与测试封存。

#### Order-sensitive state tracking

Peng et al. compare cumulative multiplication in order-sensitive and commutative groups. Their RWKV-7 results motivate a test for state tracking under reordered events. The paper evaluates a matrix-valued recurrence with trained parameters, while the SARA diagnostic uses integer event symbols and ordered scalar transitions. The paper's performance figures apply to its own models and hardware. [RWKV-7, §§4.1, 7.6 and 8](https://arxiv.org/html/2503.14456v2#S7.SS6)

🟢 [Done] Verified a two-history synthetic witness with the existing temporal information observer. `ABABBA` and `ABBABA` end at the same query with the same event counts, adjacent-pair counts and two-event suffix. They produce identical TI1 bytes and identical readout values. Starting at point 0, the ordered composition of a swap `A` and a three-cycle `B` reaches points 0 and 2 respectively, giving opposite labels for “ends at 2.” Under the commutative control on integers modulo six, add 3 for `A` and 2 for `B`. Both histories then end at 3. The witness checks representation and oracle behavior directly. [Regression test](../tests/test_temporal_information.py) · [Earlier order-shuffle failure](EVENT_UNIT_CAUSAL_ISOLATION.md#beyond-pair-development-result--2026-09-16)

🔴 [Later] Use this contrast when designing a separately registered synthetic order diagnostic. Match the current observable input, context, event counts, adjacent-pair counts, suffix and event-time slots before testing order. Require both classes for the matched noncommutative histories and a commutative control with the same event vocabulary and group size. Include a current-state control, a bounded ordered scalar transition reference and the existing same-rule event-driven scalar control. Keep the oracle state outside learner inputs. For learned comparisons, freeze allocation and match actual local writes, delayed delivery and state budgets. Give the scalar control the same observations. Treat representation collisions, failure to learn an available distinction and causal effects of spikes as separate outcomes. Independent task qualification remains first. Keep earlier negative results, fixed thresholds and test seals.

日本語　RWKV-7の順序で結果が変わる状態追跡を検証設計に採用した。件数・隣接ペア・末尾が一致する2履歴で、既存の時間表現と読み出しが一致し、整数で順に状態を更新する参照計算では結果が分かれることを確認した。独立課題を最優先とし、将来は同じ入力・実更新回数・遅延条件のスカラー対照と比較する。既存の負の結果とテスト封印を維持する。

简体中文　将 RWKV-7 的顺序敏感状态跟踪用作评估设计参考。两条历史的事件计数、相邻事件对计数和后缀均相同，现有时间表示及读出也一致，但按顺序更新整数状态的参考计算得到不同结果。独立任务资格仍优先，后续比较使用相同输入、实际更新次数及延迟条件的标量对照。保留既有负面结果与测试封存。

### Lossless local count storage

🔴 [Later] Mazumder et al. bound operand and accumulator ranges before selecting lower-precision operations that can reconstruct an integer product exactly. Use that range-first principle to design reversible CPU storage for SARA's local counts. The paper's GPU throughput applies to its dense matrix benchmarks. [Mazumder et al., §§III-C, VI and VIII-C](https://arxiv.org/html/2609.37693v1)

Verify the valid count range for each affected route and the intermediate values of its updates before choosing a storage width. The v2 arithmetic audit's maximum of 6,717,440 fits in 23 unsigned bits and applies to that audit. For valid counts beyond the compact range, use the full-width representation. Preserve the allocation flag so that an unallocated key and a key with two zero counts remain distinct. Decode counts exactly before applying the existing binary64 arithmetic and rounding order. Require bitwise parity with full-width storage for receipt-time probabilities and delayed error increments, and exact agreement for decoded state and actual changed writes. Cover width transitions, delayed deliveries and restart recovery. [Local arithmetic specification v2](LOCAL_ARITHMETIC_RECONSTRUCTION.md#local-arithmetic-specification-v2)

Apply the same encoding, range checks and fallback to the event-driven scalar control. Use the same receipts, delayed outcomes and actual changed writes. Include encoding, decoding, range checks, metadata, temporary buffers and fallback in total CPU work and memory. Qualifying the independent delayed-outcome task remains the highest research priority. Evaluate storage costs after the existing causal and resource gates pass. Preserve historical negative results and test seals. [Decision gate](R2_MECHANISM_DECISION_GATE.md) · [Work accounting](R2_EVENT_WORK_ACCOUNTING.md)

日本語　局所カウントと更新途中の値の範囲を確認し、可逆に格納する。復号後は既存のbinary64演算を使い、受信時確率と遅延誤差増分のビット一致を検証する。イベント駆動スカラー対照にも同じ格納方式を適用する。独立課題の成立確認を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文　确认局部计数及更新中间值的范围，再采用可逆存储。解码后沿用现有binary64运算，逐位核对接收时概率和延迟误差增量。事件驱动标量对照采用相同存储方式。优先确认独立任务成立，并保留既有负面结果和测试封存。

### Early route selection

The Lottery Ticket Hypothesis motivates controlling separately for the retained structure and its initial state. In SARA, test whether a bounded early development prefix can identify local routes worth retaining, using only evidence available at the checkpoint. Take the checkpoint after pending outcomes have settled within the registered horizon. Preserve rare routes with insufficient support and evaluate masking before committing any structural deletion. [Frankle and Carbin](https://arxiv.org/abs/1803.03635)

At the same retained byte budget, compare selected routes with retained local state, the same selection with reset local state, a seeded random selection at the same checkpoint, and a sparse-from-start arm. Keep the unpruned run as a quality reference. Use identical follow-up receipts and delayed outcomes. Fix the update allocation in advance and verify actual local writes for the mechanism comparison. If workloads differ in an end-to-end saving comparison, report the write difference separately. Give the event-driven scalar control the same selection opportunity. Measure immediate loss separately from recovery and dependency retention, including rare histories and regime shifts. Include selection, temporary branches, indexes and fallback in total cost.

日本語：初期の開発データだけで残す経路を選び、経路選択と局所状態の保持の効果を分けて比較する将来候補を追加。

简体中文：新增后续候选，仅在开发期早段选择保留路径，分别检验路径选择与局部状态保留的效果。

### Local readout reuse

The referenced computation-reduction proposal motivates reusing a derived local readout while its key, contributing state versions and time-dependent inputs remain equal. Start with a bounded per-route cache for a read-only probability. Recompute on a missing entry, dependency change or uncertain validity. An unchanged input can still coincide with trace decay, a delayed result, expiry or a restored state, so these transitions must be covered by the reuse check. Capture the probability at receipt time and preserve it through delivery.

Require exact output and state parity with the uncached implementation, including delayed results, expiry, recovery and rare-route cases. Apply the same reuse opportunity to the event-driven scalar control and match actual local writes. Account for dependency checks, cache memory, invalidation, fallback and shared event processing using the existing [work accounting contract](R2_EVENT_WORK_ACCOUNTING.md). Attribute a benefit to SNN dynamics only if an advantage survives the matched scalar comparison and the existing causal gate.

Treat error-based omission of local writes as a separate learning intervention. Small errors alone provide insufficient evidence to skip updates that may preserve rare dependencies or aid recovery. Semantic planning and text rendering separation remains outside this route-level comparison.

日本語：依存状態が一致する局所読み出しの再利用を将来候補に追加。遅延結果・期限切れ・復旧を含む完全一致と、同じ再利用を備えたスカラー対照を条件とする。

简体中文：将依赖状态一致时复用局部读出列为后续候选，要求在延迟结果、过期和恢复时完全一致，并采用具备相同复用机制的标量对照。

#### Share immutable observations across local routes

🔴 [Later] WhiteMatter separates shared storage for past representations from the layer-specific information each consumer uses. Its ablation found that one common mixture with 16 projections performed worse than four distinct mixtures. In the 1.3B GPU experiment, decoding used 39.4% less peak device memory and prefill throughput was 31% of the standard Transformer baseline. Use this as a design reference for preserving specialized readouts and accounting for the work of maintaining shared data. [Zhang and Ren, §§3.1, 4.4 and 5](https://arxiv.org/html/2608.18486v2)

- First trace the existing shared observer and route consumers for duplicated immutable observation fields within a single deployed arm. If there is a duplicate, compare the existing path with one shared snapshot of those fields and bounded references from the routes that use it. Require the same receipt cutoff, observation identity, schema and source versions. Keep each route's key, local counts, eligibility and receipt-time probability independently bound. Preregister reference capacity, lifetime and fallback to the existing path when identity, validity or availability is uncertain. [Shared observer accounting](R2_EVENT_WORK_ACCOUNTING.md#fair-accounting-and-limits) · [Delayed credit contract](R2_LOCAL_CREDIT_CONTRACT.md)
- Require bitwise parity for receipt-time probabilities and delayed error increments, and exact agreement on changed writes and terminal receipt states. Cover snapshots with equal values from different receipts, distinct route histories, expiry in one route while another still needs the snapshot, and restart. Apply the same sharing rules and budgets to the event-driven scalar control, with the same inputs, actual local writes and delayed delivery. Account for snapshot creation, lookup, references, retained data, reclamation, recovery and fallback. Charge each arm its full deployed cost. Independent-task qualification comes first. Keep the existing causal and resource gates, negative results and test seals.

日本語　WhiteMatterを参考に、単一の実行内で複数の経路が同じ観測データを重複保持している箇所を確認し、該当箇所だけ読み取り専用の共有候補とする。受信締切・観測ID・版を照合し、経路ごとの局所状態と受信時確率は個別に保持する。期限切れと復旧を含めて確率・誤差増分のビット一致と実更新回数の一致を検証し、イベント駆動スカラー対照にも同じ条件を適用する。独立課題の成立確認を最優先とし、既存の判定条件・負の結果・テスト封印を維持する。

简体中文　参考 WhiteMatter，先确认单次运行中不同路径是否重复保留同一观测，仅将有重复的观测列为只读共享候选。核对接收截止时间、观测标识和版本，分别保留各路径的局部状态与接收时概率。在过期与恢复等情形下，逐位核对概率和误差增量并验证实际更新次数一致，事件驱动标量对照采用同样条件。优先确认独立任务成立，保留现有判定条件、负面结果和测试封存。

### Bounded inference escalation

🔴 [Later] Jelinčič et al. use successive sparse, locally connected stages for denoising. Use staged local processing as a design reference for SARA's conditional readout. The paper's energy estimate is for specialized hardware on binarized Fashion-MNIST. [Jelinčič et al.](https://www.nature.com/articles/s44335-026-00075-3)

Chen et al.'s *Training-Free Looped Transformers* provides a second design reference. The authors refine inference with bounded, damped iterations on a frozen checkpoint. Undamped repetition can degrade quality, and looping at every decode step raised elapsed time by 21.6% in the reported GSM8K timing run. For SARA, the transferable idea is a bounded extra readout on the same observation, using a fixed state and only information available at the cutoff. [Chen et al., §2 and Appendices G and I](https://arxiv.org/html/2605.23872v1)

Independent-task qualification remains the highest research priority. Evaluate escalation only after the independent-task and causal gates pass. Preserve the recorded negative results and test seals.

Preregister three readout policies on the same eligible receipts and delayed outcomes.

1. **Current state only.** Read the current state without consulting history.
2. **Always consult history.** Use the bounded temporal readout for every eligible receipt.
3. **Consult history only when support is insufficient.** Start with the current-state readout. Consult the same bounded history as policy 2 if the current key is unknown or fails the fixed support rule. Set the rule and quality margins using development data before evaluation.

Apply all three policies to the event-driven scalar control with the same current context, available history, support rule, readout budget, and outcome delivery and expiry conditions. Hold the learning update schedule and receipt lifecycle fixed across policies. Verify equal counts of actual local state changes during learning across compared arms. Evaluate on frozen state with zero learning writes in every policy. Keep the chosen receipt-time prediction fixed through delayed delivery.

Report aggregate quality, performance on receipts that stayed on the current-only path, and performance on rare histories and delayed outcomes. Use the existing work-accounting contract to charge the support check, both reads on fallback, shared event processing and memory. Report fallback frequency and tail latency alongside total work. Evaluate this policy separately from exact reuse before testing their combination. [Work accounting](R2_EVENT_WORK_ACCOUNTING.md)

日本語：Chenらの推論時の限定的な追加計算を設計参考に、現在状態のみ・常に履歴を参照・支持不足時のみ履歴を参照の3方式を比較する。学習時の実際の局所変更回数を揃え、読み出しは状態を固定して検証する。イベント駆動スカラー対照にも同じ入力・判定・予算・配送条件を適用する。独立課題の成立確認を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文：参考 Chen 等人的设计，比较仅读取当前状态、总是读取历史、仅在支持不足时读取历史三种方式。各组训练期间实际改变局部状态的次数相同，读出验证使用冻结状态。事件驱动标量对照使用同样的输入、判定规则、预算、延迟交付和到期条件。优先确认独立任务成立，保留负面结果和测试封存。

#### Select history windows using event counts

🔴 [Later] PHOTON groups adjacent tokens into coarse representations and limits detailed decoding to local windows. Adapt that separation to SARA's CPU event stream after the existing independent-task and causal gates pass. Use counts by event type in bounded, fixed-duration windows to prioritize which original events to read when the current-state support rule calls for history. The paper's GPU benchmarks concern language-model generation. [Ichikawa et al., ACL 2026, §2.1](https://aclanthology.org/2026.acl-long.1778/) · [AgentsPulse overview](https://agentspulse.github.io/tutorials/fujitsu-kozuchi-photon/)

- Preregister the window boundaries, retained history, selection rule and read budget. Use only events and validity information available at the receipt cutoff within the same split. Keep original timestamps and order in the bounded buffer. Treat the counts as a guide to where to read, and preserve the original support and coverage rules. If the selected windows leave the evidence ambiguous, read the remaining history within the registered budget. Abstain if the evidence remains insufficient or unavailable.
- Compare against the same support-gated readout that reads the entire registered history window. Include matched histories with the same current state, context and count summaries but different event order and delayed outcomes. Use the same selection rule, observations, budgets, delivery and expiry conditions in the event-driven scalar control. Match actual local changes during learning and freeze state for the readout comparison. Report skipped reads that change predictions, errors and abstentions by outcome class, and coverage across all eligible receipts. Count summary maintenance, selection, fallback reads and original-event storage in the total cost. Savings shared by the scalar control measure the benefit of selecting history windows.

日本語　PHOTONの粗い表現と詳細処理の分離を参考に、現在状態の支持が足りないとき、固定時間窓ごとのイベント種別カウントで元の履歴の参照先を絞る。元時刻と順序を保持し、判定に必要な証拠が足りなければ予算内で残りの履歴を読み、なお不足する場合は保留する。同じ集計でも順序と遅延結果が異なるケースを含め、全履歴を読む支持不足時の方式と、同じ条件のイベント駆動スカラー対照で比較する。実際の局所変更回数を揃え、見落とし・誤り・保留と、集計維持や元履歴の保持を含む総費用を記録する。独立課題の成立確認を最優先とし、既存の因果判定条件・負の結果・テスト封印を維持する。

简体中文　参考 PHOTON 将粗粒度表示与细节处理分开。当当前状态的支持不足时，用固定时间窗内各类事件的计数确定优先读取的原始历史。保留原始时间戳和顺序，证据不足时在预算内读取剩余历史，仍不足则暂不作答。纳入计数相同但顺序和延迟结果不同的样例，与支持不足时读取完整历史的方式比较，事件驱动标量对照采用相同条件。匹配实际局部状态更改次数，记录漏读、错误、暂不作答，以及维护摘要和保留原始历史的总成本。优先确认独立任务成立，保留现有因果判定条件、负面结果和测试封存。

### Event-triggered revalidation

🔴 [Later] Keep a bounded record of a local decision after returning it, so that a later event can trigger a new decision when the evidence changes. Keep the dependency IDs and versions, the original cutoff and result, and either the unresolved condition or the reason for stopping, such as sufficient support, insufficient support or exhausted budget. Preserve the original receipt-time prediction for delayed evaluation. A new decision has its own input cutoff and receipt ID. Coconut illustrates a separate design choice in which a language model feeds hidden states back through its inference loop. SARA's candidate uses bounded local state and discrete events on the CPU. [Hao et al., Coconut v4](https://arxiv.org/abs/2412.06769v4) · [Existing receipt persistence and replay](SPARSE_ROUTE_DURABLE_COMMIT.md)

- In a small deterministic replay, let two decisions share an event stream and depend on different evidence. Use the existing provenance rules for accepted versions, invalidation, duplicate delivery and expiry. A relevant accepted change may schedule one bounded local recheck. An invalid dependency must immediately suspend use of the old decision. If the recheck cannot finish within its preregistered work and state budgets, record an explicit abstention. Check unchanged dependencies, duplicate deliveries, invalidation without a replacement, and restart with a pending recheck.
- Compare dependency-triggered rechecks with rechecking all live decisions on the same accepted event stream. Use the same readout, cutoff-known information, routing, expiry and work and state budgets, and apply both policies to the event-driven scalar control. Require the same answer or abstention whenever the full recheck fits the budget. After duplicate delivery or restart, verify that the final decisions, consumed IDs and state match the uninterrupted run. Freeze learning for the comparison and count dependency lookup, recheck work, pending state and recovery. Report stale answers, unnecessary rechecks and end-to-end cost. Treat any savings reproduced by the scalar control as a scheduling result.
- Keep independent-task qualification first and register this comparison only after the independent-task and causal gates pass. Preserve prior negative results, test seals and the receipt-time and delayed-outcome contracts.

日本語　回答時の根拠と判断を保持し、依存する証拠に有効な改訂・撤回が届いたときだけ、予算内で再検証する候補を追加した。元の受信時予測は固定し、新しい判断には別の受信IDと締切を使う。全件再検証とイベント駆動スカラー対照で、古い回答、重複・復旧、総処理量を比較する。独立課題の成立確認を最優先とし、既存の負の結果とテスト封印を維持する。

简体中文　保留回答时的依据与决策，在依赖证据收到有效修订或撤回时才进行预算内的复核。原接收时的预测保持固定，新决策使用独立的接收 ID 和截止时间。与全量复核及事件驱动标量对照比较过时回答、重复投递、恢复与总处理量。优先确认独立任务成立，保留既有负面结果和测试封存。

### Local constraint repair

CRAM motivates updating one variable at a time, scoring a change from its incident constraints, and checking whether further search is needed. Explore this on a small CPU-only constraint task with fixed observations. Maintain an index from variables to constraints and update only affected scores. Learn any weights from local training evidence without differentiating through the search. Compare learned weights with hand-set weights and a direct constraint solver. [Hoover, Blayney and Whittington, arXiv v1](https://arxiv.org/html/2611.17309v1)

Accept early only when an independent verifier confirms the required constraints. For tasks with soft constraints, register the quality requirement separately. Keep a fixed step budget and record exhaustion or stalled search. Compare against fixed-budget search and give the event-driven scalar control the same stopping rule. Count score updates, queue operations and verification work at matched solution quality. The paper's GPU timings and puzzle results apply to its own benchmarks. Use the existing promotion gates before new resource comparisons or claims of SNN-specific benefit.

日本語：局所的な制約修復と検証付き早期停止を将来候補に追加。手設計と直接ソルバーも対照に含める。

简体中文：将局部约束修复和经验证的提前停止列为后续候选，并与手工设置及直接求解器比较。

### Local-state edit evaluation

Adapt Fan et al.'s paired edit evaluation to a bounded copy of SARA's local route state. Use development diagnostics to select a fixed set of fields, apply the proposed edit to a copy, and validate the exact write set and resulting numerical deltas. Keep the original snapshot available for recovery. Treat recovery from injected damage and improvement of intact state as separate hypotheses. [Fan et al., arXiv v1](https://arxiv.org/html/2611.21885v1)

Compare targeted edits with a no-edit reference and a seeded control that changes the same number of local fields by comparable magnitudes. Fix the evaluation protocol before proposing edits and use paired inputs and delayed outcomes. Check target recovery and unrelated-route retention, including rare histories. Record withdrawals and regressions. Candidate selection uses development evidence, with sealed evaluation subject to the existing gates.

🔴 [Later] Use evolution strategies as a design reference for a seed-reproducible, CPU-only search over a fixed set of branch-local fields on isolated snapshots. Register the allowed write set, seed and generator version, candidate count, perturbation scale, delayed-outcome horizon and stop rule before evaluation. Replay the same development receipts and settled outcomes from the same snapshot for each candidate. Restore from the original snapshot between trials and verify the restored state, since applying inverse floating-point edits is insufficient for exact recovery. Compare with the unchanged snapshot, a budget-matched control that evaluates the same proposals and selects one at random and an event-driven scalar with the same search opportunity. Keep actual changed local writes matched in comparisons that allow learning. Record candidate replay, temporary state, writes and delayed delivery work separately. [Qiu et al., arXiv v3, §3.2 and Appendix A.8](https://arxiv.org/html/2509.24372v3)

The paper evaluates population search with global response-level rewards on GPU-based LLMs. SARA's end-to-end cost and spike-specific effect require separate evidence. This candidate evaluates offline local edits and preserves the existing online credit assignment, independent-task and causal gates, negative findings and test seals. Any experiment requires separate preregistration after those gates.

日本語：局所状態の複製に対する編集を対応比較し、故障からの回復と正常状態の改善を別々に検証する。固定した枝の局所状態を対象に、乱数シードで再現できるオフライン探索を将来候補に追加する。

简体中文：在局部状态副本上配对比较编辑效果，分别验证故障恢复与完好状态的改进。将可用随机种子重现的分支局部状态离线搜索列为后续候选。

#### Fixed and recent references for local-update evaluation

🔴 [Later] Maeda's MeJA preprint uses an initial reference for behavior it aims to preserve and a moving reference for decisions it allows to adapt. Use this distinction in a future preregistered, read-only evaluation of local updates. Freeze supported, unchanged dependencies and their pre-change reference before replay. At fixed checkpoints, report per-dependency probability error and retention against that reference, including rare supported histories. On changed dependencies, report delayed-outcome error and recovery against the existing outcome and time criteria. Also report changes since the previous scheduled checkpoint on matched examples. Small changes between adjacent checkpoints can accumulate, so keep the original reference visible throughout. [MeJA preprint, §§2.2, 3.4 and 5](https://github.com/AwakeningOS/meja/blob/main/paper/paper_en.md) · [Existing recovery and retention evidence](SPARSE_ROUTE_MEMORY_FACTORIAL_V4.md)

Give the event-driven scalar control the same cases, delayed outcomes, checkpoints and actual local-write budget. Keep the diagnostic separate from candidate selection and scoring during learning. The preprint reports GPU-based Transformer post-training, with single-seed long runs and an official Instruct comparison trained on a different corpus. Use the evaluation idea within SARA's existing CPU-local design. Qualify the independent task first and preserve the causal gates, historical failures, negative results and test seals.

日本語　MeJAの固定基準と移動基準を参考に、変化していない依存関係は更新前からの累積劣化を、変化した依存関係は遅延結果に対する回復を調べる。直前のチェックポイントとの差も記録し、小さな変化の積み重ねを見逃さない。診断は学習時の選択から分離し、イベント駆動スカラー対照にも同じ入力・遅延結果・実更新回数を適用する。独立課題の成立確認を最優先とし、既存の因果判定条件・失敗・負の結果・テスト封印を維持する。

简体中文　参考 MeJA 的固定与滚动基准。对未变化的依赖检查相对于更新前的累积退化，对发生变化的依赖按延迟结果检查恢复。另行记录与上一个检查点的差异，以发现逐步累积的变化。诊断独立于学习时的候选选择，事件驱动标量对照使用相同输入、延迟结果和实际更新次数。优先确认独立任务成立，保留现有因果判定门槛、失败、负面结果及测试封存。

### Read-only comparison of local route state

🔴 [Later] Theta's model comparisons motivate separating similarity in stored state from agreement in behavior. Use a separately registered, read-only audit of saved development snapshots to check whether a comparison based on local counts can miss consequential differences. Keep the values typed and bound to the route role, schema, and receipt boundary. Compare a counts-only summary with the exact recorded fields, including allocation and any recorded history or eligibility. Preserve the distinction between an unallocated key and allocated zero counts. [Theta, §§5.1–5.3](https://weightspacelabs.ai/theta/#results) · [Existing snapshot contract](../src/sara_engine/evaluation/route_snapshot_contract.py)

Compare pairs with the same current state, context and counts. Report summaries that agree while the saved receipt-time probabilities, delayed error increments or actual changed writes differ. Use only paired evidence available for the same inputs and receipt conditions, with the same comparison applied to the event-driven scalar control. Record missing fields as unavailable. Preserve the exact state and its digest for verification. Keep independent-task qualification first and retain the existing causal gates, negative findings and sealed tests.

日本語　独立課題の成立確認を優先する。将来は保存済み開発スナップショットを読み取り専用で比較し、現在状態・文脈・局所カウントが同じでも、割り当て、履歴、適格性の違いに伴って受信時確率・遅延誤差増分・実変更数が異なる例を調べる。同じ条件をイベント駆動スカラー対照にも適用し、既存の負の結果とテスト封印を維持する。

简体中文　优先确认独立任务成立。将来可对已保存的开发期快照进行只读比较，检查当前状态、上下文和局部计数相同时，分配状态、历史或资格迹的差异是否伴随接收时概率、延迟误差增量或实际写入次数的变化。对事件驱动标量对照采用相同条件，保留既有负面结果及测试封存。

### Reconstruct local arithmetic from a written specification

Adopt the iWSP reconstruction audit as a research and implementation target for SARA's local readout. The paper tests whether a fresh session can rebuild a model from a short description. SARA can apply a stricter, numerical check to its deterministic local arithmetic. [Mehta et al., arXiv v1](https://arxiv.org/html/2611.18114v1)

The specification defines allocation, prior mass, probability and the receipt-time error increment. Give only the specification and input interface to an independent implementer. Freeze the reconstructed implementation before comparing it against the existing eleven literal records. Require exact agreement for probability and error increment, including the distinction between an unallocated key and allocated zero counts. Add separately registered boundary cases to distinguish rules that happen to agree on the existing examples. Keep the original expected values and test seals intact. A pass would establish reproducibility of the documented rules on those cases. [Existing independent arithmetic test](../tests/test_route_independent_scalar_preflight.py)

🟢 [Done] The written rules and boundary expectations were registered in commit `e714ec3`. The standalone implementation was committed as `0f1d8be` before running the comparison. All eleven literal records and four registered boundary cases matched exactly for both outputs. This was a separate implementation with no imports from the existing arithmetic, developed in the same session as the specification. [Registered specification](LOCAL_ARITHMETIC_RECONSTRUCTION.md)

🟢 [Done] A separate agent received only the registered calculation rules and interface, with no inherited conversation or tool use. Its implementation was frozen in `00c46bf` before comparison. Probability and receipt-time error increment matched exactly on all 11 literal records and four registered boundaries. The unallocated and allocated-zero cases retained distinct probabilities of null and 0.5 with equal error increments. The comparison used only registered hand records.

🟢 [Done] The registered rounding audit found zero probability mismatches and eight increment mismatches across 8,192 cases. Multiplication matched the rational oracle in those eight cases. Specify the squaring operator explicitly in any future bitwise contract. [Audit and first counterexample](LOCAL_ARITHMETIC_RECONSTRUCTION.md#rounding-audit-results)

🟢 [Done] Specification v2 fixes the square to binary64 multiplication and defines the rounding order. The versioned implementation matched the rational reference for both outputs on all 8,207 cases. The eleven literal records and four boundary cases also retained exact agreement with their registered expectations. [Specification v2](LOCAL_ARITHMETIC_RECONSTRUCTION.md#local-arithmetic-specification-v2)

🟢 [Done] A separate agent received only the v2 calculation rules and interface, without inherited context, repository access or expected values. Its code was frozen in `bb8df9b` before testing. The blind reconstruction matched both rational-reference outputs on all 8,207 cases, including the unallocated and allocated-zero boundaries. The audit used the existing 11 literal records, four boundaries and 8,192 generated cases.

🟢 [Done] The v2 transition and count-limit audit was registered in `3c3fa46`. Both frozen v2 implementations matched the rational reference for both outputs on all 4,352 cases per implementation. Coverage included every tick scale transition, maximum and near-maximum masses, and all history, weighting and outcome combinations. The audit used generated inputs and kept the historical evidence and test seals intact. [Registered cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-limit-and-transition-audit-preregistration)

🟢 [Done] Both frozen v2 implementations rejected all 18 registered invalid inputs with `ValueError`. The cases covered out-of-range ticks and counts, booleans in integer fields, unknown rules and outcomes, and nonzero masses on unallocated keys. Both zero-mass controls still matched the rational reference. [Registered invalid input cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-invalid-input-audit-preregistration)

🟢 [Done] Each frozen v2 implementation rejected all 32 registered invalid types with `ValueError`. The audit covered floats, numeric strings and nonfinite numbers in integer fields, non-booleans in allocation, and non-strings in history, weighting and outcome. [Registered type cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-invalid-type-audit-preregistration)

🟢 [Done] Both frozen v2 implementations rejected all 13 registered subclass and conversion-probe cases with `ValueError`. No instrumented conversion or comparison method ran. [Registered audit](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-subclass-and-coercion-audit-preregistration)

🟢 [Done] Both frozen v2 implementations matched the rational reference for both outputs on 32,768 generated cases each. The audit covered every tick, asymmetric small and maximum counts, and all history, weighting and outcome combinations for those count pairs. [Registered cases](LOCAL_ARITHMETIC_RECONSTRUCTION.md#v2-all-tick-audit-preregistration)

日本語　短い仕様だけから局所計算を再実装し、固定記録で数値と欠損の意味を照合する。

简体中文　仅依据简短规格重建局部计算，并用固定记录核对数值与缺失状态。

## Reproducibility for independent review

The independent-task qualification remains the highest research priority. Give reviewers a single local command for checking the registered arithmetic and roadmap gates. From the repository root with the project test environment active, run:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python -m pytest -q -p no:cacheprovider tests/test_route_arithmetic_reconstruction.py tests/test_roadmap_gate_check.py
```

This verifies the frozen arithmetic against the existing fixtures and reference and checks roadmap gate status. Full experiment replay and promotion require their own registered evidence. [Arithmetic specification](LOCAL_ARITHMETIC_RECONSTRUCTION.md) · [Roadmap gate checker](ROADMAP_GATE_CHECK.md)

🟠 [Next] For the next authorized experiment, start with one machine-readable receipt using the existing runner and artifact layout. Record the effective configuration, seeds, source commit and dirty-tree status, protocol identifier and digest, input split and fixture digests, and runtime versions. Link the receipt to the result and recorded gate verdict. Add a CI check against an existing permitted fixture once the receipt format is stable. State the replay scope explicitly and require bitwise agreement only where the numerical contract guarantees it. Use the existing evidence gates for promotion.

🔴 [Later] Add benchmark stages when a task isolates a specific claim. Static or event-based image benchmarks can assess sparse representation separately from delayed credit assignment. A tiny synthetic traffic fixture can exercise order sensitivity and the reporting path if an independent task needs it. The completed negative CartPole V2 and Backblaze results remain historical evidence. [CartPole gate](#selected-execution-gates) · [Backblaze cross-year result](R2_BACKBLAZE_2014_CROSS_YEAR.md)

日本語　既存の固定記録とゲートの確認を1コマンド化し、次の承認済み実験で実行条件と判定を機械可読に記録する。

简体中文　用一条命令检查既有固定记录和门槛，并在下一项获准实验中以机器可读形式记录运行条件和判定。

## Selected execution gates

- 🟢 [Done] Fixed CartPole comparison completed with a negative V2 gate; no retry. <!-- gate:cartpole-fixed-comparison -->
- ⭕️ [Pending] New task/hypothesis and fresh development identities before another local-credit trial. <!-- gate:cartpole-fresh-task -->
- ⭕️ [Pending] Trusted owner/revision/pause and outcome-free access before actual receipt capture. <!-- gate:authoritative-receipt-capture -->
- ⭕️ [Pending] SNN-specific causal benefit over matched event-driven scalar controls. <!-- gate:snn-specific-advantage -->

## Evidence and phase plans

- [Roadmap history through the delivery ingress milestone](ROADMAP_HISTORY.md) preserves the previous roadmap, including negative and failed attempts, execution decisions and Phases 6–20.
- [Implemented features](IMPLEMENTED_FEATURES.md) lists completed capabilities. [Pre-v1.1 archive](old/ROADMAP_v1_1_completion_archive.md) records the release baseline.
- [Next-level roadmap](ROADMAP_NEXT_LEVEL.md) tracks promotion conditions and links to the detailed plans for Phases 21–46.
- Consumed experiments and sealed splits retain their recorded status. The selected execution gates are checked by the [roadmap gate checker](ROADMAP_GATE_CHECK.md).

日本語：合成入力での局所学習、独立スカラーとの照合、復旧可能な永続化、認証付き受信まで完了。次は独立課題の選定と外部送信元の試験準備。SNN固有の効果と資源上の優位性は検証待ち。

简体中文：已完成合成输入下的局部学习、独立标量对照、可恢复持久化与认证接收。下一步是筛选独立任务和准备外部发布方试点。SNN 特有的因果效果和资源优势仍待验证。

## Release baseline audit

* **ROADMAP closure audit:**
  - DONE: release-critical path is complete for the v1.1 baseline.
  - DONE: observed-only evidence remains labeled until stronger external or physical measurements pass.
  - DONE: long-term research backlog is separated into Phase 6 and later roadmap work.
  - DONE: roadmap completion audit is present for the current baseline.
  - DONE: research product completion gate is part of the active release evidence surface.
