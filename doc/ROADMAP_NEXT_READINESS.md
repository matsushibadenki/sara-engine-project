# Independent task and publisher pilot readiness

## Independent delayed-outcome task

The REFIT Smart Home dataset (DOI 10.17028/rd.lboro.2070091.v1) is a candidate for a new task. The catalogue identifies a 2013–2015 study of 20 UK households with motion and door sensors and measurements before and after installation. The project span does not establish continuous coverage for any household. [University catalogue](https://www.research.ed.ac.uk/en/datasets/refit-smart-home-dataset/)

A hypothesis to review is whether the order of recent motion events predicts a later opening on a separately recorded door channel when the current sensor state is the same. First verify that the released files contain synchronized motion and door channels with stable household and sensor identities, explicit coverage and missingness, and usable timestamps. The repository README documents the join from time-series variable IDs to the building survey XML. It places smart-device installation in June or October 2014 and collection end in April 2015. Even granting the first day of each installation month and the last day of April, the inclusive calendar ceilings are 334 and 212 days respectively. These are ceilings on calendar span, with no guarantee of overlap, continuity or usable development days. Earlier building survey dates cannot extend coverage of these smart devices.

The deposit lists CC BY 4.0 and a 98,567,363-byte compressed time-series archive. The README reports 25,312,397 rows across all variables. Neither figure bounds expanded bytes or establishes motion arrivals or door coverage for an individual household. This review retrieved only public metadata and the README. At that stage the survey XML and observation archive were unopened. [Loughborough deposit](https://repository.lboro.ac.uk/articles/dataset/REFIT_Smart_Home_dataset/2070091)

**Decision:** retain REFIT as a candidate. The next bounded check is the household-to-sensor mapping and paired coverage, using source metadata first. Where continuity cannot be established, an absent door opening cannot be classified as a negative outcome. No fixed household roster or archive acquisition is justified by the aggregate figures alone.

**Survey inventory:** The [bounded stdin checker](../scripts/eval/refit_metadata_inventory.py) was verified against the published 1,755,414-byte survey XML. It reports 90 Motion variables, 56 Open/Closed variables, and 15 of 20 buildings containing both types. Open/Closed may describe a window or a door. The counts establish co-location at building level. The output keeps coverage unverified because variable presence does not establish synchronized uptime or distinguish silence from outages. The observation archive stayed unopened. A follow-up structural check found all 56 contact variables under building-level sensors, with no opening-type link on those sensor records. All 146 motion and contact variables lack an explicit missing-data flag. The public survey therefore leaves door identity and continuous paired coverage unresolved. Keep REFIT on hold until a source-provided door mapping and coverage evidence are available. Prioritize an alternative with documented outcome identity and observation coverage if that evidence cannot be obtained.

Before acquisition, fix the household roster, acquisition and state budgets, chronological development split and outcome horizon. Require coverage through the entire horizon for both classes. Keep the established current-state definition and support thresholds, and verify in development that identical current states recur across distinct histories with adequate support and both outcomes. Compare against the strongest current-state control and an event-driven scalar with the same delayed outcomes and actual local writes. Stop before scoring if any gate fails. The proposed door outcome is a separate hypothesis. The original Kitchen ON outcome and its 70,212-arrival gate retain their recorded status. [Decision gate](R2_MECHANISM_DECISION_GATE.md) · [Prior task evidence](ROADMAP_HISTORY.md#existing-research-queue)

## REFIT alternatives — 2026-11-14

This screen covers two independent residential releases and uses only the authors' papers and deposit listings. Advance a candidate only with a physical outcome mapping and evidence of paired channel observation throughout each eligible outcome window. Keep the 180-day development requirement, the existing current-state and support gates, and the established scalar comparison at matched actual local writes. The original Kitchen ON definition and its 70,212-arrival gate still apply to that original task.

| Candidate | Verified metadata | Decision |
| --- | --- | --- |
| Winterberger et al., Zenodo v1 | A separate reed contact at the main entrance of some homes records open or closed. PIR reports motion events. The study spans 359 days across 62 installations, with no event sensors in Switzerland. The authors report server, gateway and sensor outages and staggered installation. Event archive is 6.8 MB as listed. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12145531/) · [Deposit](https://zenodo.org/records/14243471) | First choice for a coverage follow-up. Published global extent and aggregate counts give no 180-day paired development guarantee. Require per-installation deployment dates and timestamped availability for both channels. Verify reuse terms and fix the acquisition budget before obtaining observations. |
| Residential homecare, Data 11(9), 233 | Authors document door-contact streams and per-participant spans, including a wholly absent contact stream and a roughly 11-day interruption on another. Table 4 reports a maximum actual span of 34.0 days across ten participants. [Paper, Table 4](https://www.mdpi.com/2306-5729/11/9/233#table4-data-11-00233) | Exclude at the duration gate. Combining several households cannot satisfy the single-household development requirement. |

No candidate qualified. A periodic reading on the separate environmental pipeline cannot certify availability of the PIR or reed contact, and gaps between contact events cannot establish either outage or a no-opening outcome. If adequate availability evidence is obtained, fix the development roster and delayed outcome window before checking exact current-state recurrence, history support and both classes. No archive was acquired. Existing negative results and sealed test periods remain in force.

日本語：玄関ドアの結果が明記された欧州4か国データを追跡候補に選定。世帯別の連続観測と180日の開発期間は未確認。期間が最長34日の在宅ケアデータは除外。

简体中文：将明确记录入户门开闭的四国数据列为首选跟进对象。各户成对观测覆盖及180天开发期尚未确认。最长34天的居家护理数据未达到时长门槛。

### Four-country coverage follow-up

Reviewed the authors' data format, acquisition and validation sections, limitations, and the v1 deposit file listing. The deposit lists only event and periodic observation archives. No separate public installation schedule or availability log was identified in these materials. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12145531/) · [Deposit v1](https://zenodo.org/records/14243471)

- **180-day development period — unverified.** The 359-day project extent and the anonymized installation IDs do not give installation or removal dates for the paired PIR and entrance contact at any household. The authors report staggered installation and no event sensors at Swiss sites. No household can be certified from this evidence.
- **Coverage of outcome windows — unverified.** The documented event schema contains timestamp, installation, country, room, sensor type and value. It has no availability field. The authors report interruptions at the devices, gateways and server without providing dated intervals by installation. The PIR spot checks used care visit diaries for a subset of households and do not establish continuous PIR or door coverage. An event confirms a reported transition at its timestamp. It does not resolve subsequent silence. Environmental samples come through a separate path and cannot certify the event path.

**Decision:** keep this candidate on hold. Reassess only with a source-provided installation schedule keyed to anonymized IDs and dated availability evidence covering both devices and their delivery path. Intersect the documented intervals with the development split and require coverage for the full history and outcome windows. Treat unverifiable windows as missing. Both archives and their previews stayed unopened. No threshold, negative finding or test seal changed.

日本語：公開資料では世帯別設置期間と両センサーの稼働区間を確認できず、180日の開発期間と欠測を区別できる観測範囲は未確認。

简体中文：公开资料未证实各户安装时间和双传感器可用区间，180天开发期及可区分缺测的观测覆盖仍未确认。

## Independent source screen with household uptime

**UK-DALE, January 2015 release.** Prioritized because Table 1 gives household observation dates and mains uptime separately. House 1 first recorded on 2012-11-09, finished meter installation on 2013-04-12 and last recorded on 2015-01-05. The paper reports 786 days of total span and 655 days of aggregate mains uptime. The other houses report 140, 36, 155 and 131 days of mains uptime. Only House 1 clears a necessary aggregate-uptime screen for a mains-based 180-day task. The published mean dropout rate excludes large gaps. The figures establish neither 180 eligible days in a frozen development split nor coverage of a particular appliance channel during each history and outcome window. [Original paper, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4432654/) · [Release notes](https://jack-kelly.com/data/index.html)

**Outcome decision.** A dedicated appliance submeter could support a separate future electrical-activation hypothesis if its channel, activation rule and missingness semantics were fixed before acquisition. The original paper documents electricity meters, so this source cannot establish the PIR-to-entrance-opening outcome or the original Kitchen ON event. Aggregate mains uptime cannot certify a submeter outcome, and an unobserved sample cannot be counted as an inactive appliance. UK-DALE stays unqualified under the existing task conditions.

**Outcome-compatible lead.** The SHAPES household deposit describes motion and magnetic sensors, but its public listing does not provide household deployment dates, dated channel availability or a mapping that distinguishes the entrance from other doors or windows. The listing alone cannot establish 180 development days or the delayed outcome. The public listing was checked without opening its archive or preview. [SHAPES deposit v1](https://zenodo.org/records/14832143)

Neither candidate advanced. Require a published household-level channel map and dated paired coverage before fixing a development roster. Recurring current states, contrasting histories, both development classes and the existing support thresholds remain required. No observations were acquired. The 70,212-arrival target for the original Kitchen ON task, previous negative results and test seals remain in force.

日本語：UK-DALEは世帯別の期間と主電力計の稼働日数を確認できるが、玄関ドア結果は観測対象外。SHAPESは動体・開閉センサーを含むが、世帯別の設置期間と稼働範囲は未確認。

简体中文：UK-DALE 公开了各户记录时段及总电表运行天数，但未记录入户门结果。SHAPES 包含运动和磁性传感器，仍缺少逐户安装日期及可用区间的公开证据。

## SHAPES follow-up and HOMESENSE priority

**SHAPES remains on hold.** The [household deposit](https://zenodo.org/records/14832143) lists an observation archive without a separate deployment or uptime supplement. The related [Smart Mirror validation paper](https://mdpi-res.com/d_attachment/sensors/sensors-21-07938/article_deploy/sensors-21-07938.pdf) reports a two-month validation in March–April 2021 and combines door and window counts. That validation falls short of 180 days, and the reviewed sources do not link its installation to a specific household in the deposit. The later [anomaly-detection paper](https://pure.qub.ac.uk/en/publications/unsupervised-convolutional-neural-networks-using-home-presence-se/) and [MIRATAR release](https://zenodo.org/records/15800926) concern a separate 50-home collection and synthetic anomaly labels. They supply no basis for certifying the SHAPES deposit's per-household deployment dates, entrance mapping or paired PIR/contact uptime.

**Prioritize HOMESENSE for metadata follow-up.** The independent Dutch release documents a 366-day publication grid across 11 dwellings and per-value flags that distinguish observed, interpolated, reset-imputed and missing values. Its [release preparation code](https://zenodo.org/records/21687970/files/preprocess_release.py?download=1) documents aggregation of categorical states onto the 10-minute grid. The grid length is a calendar ceiling. Public materials reviewed did not establish a specific home's front-door mapping, 180 development days with paired observed coverage, or whether an opening and closing within one bin survive aggregation. An observed flag proves support for the published value. It does not certify every instant in the bin or show that no transition occurred. [Data descriptor](https://www.nature.com/articles/s41597-026-08321-w) · [Deposit](https://zenodo.org/records/21687970)

Before advancing, require a published channel map and development-only paired coverage summary for the full history and outcome windows. If exact opening events cannot be recovered, any grid-defined outcome needs a separate hypothesis and registration under the existing gates. No observation archive, CSV or data preview was opened. The 180-day gate, current-state and support conditions, Kitchen ON target, negative results and test seals retain their recorded status.

日本語：SHAPESは根拠不足で保留。欠測フラグが公開されているHOMESENSEを優先するが、世帯別の180日と玄関開放の識別は未確認。

简体中文：SHAPES 证据不足，继续暂缓。优先核查公开质量标记的 HOMESENSE，各户180天覆盖和入户门开启识别仍待确认。

### HOMESENSE release-code audit

Reviewed the v1.0.0 deposit listing, data descriptor and public preprocessing script (SHA-256 `f0103df987df4b39ec8dd979b41dca76fced18d4f24d12cc0bc0654e3266740f`). The script was inspected as text. Household CSVs and previews stayed unopened. [Deposit](https://zenodo.org/records/21687970) · [Descriptor](https://www.nature.com/articles/s41597-026-08321-w) · [Preprocessing code](https://zenodo.org/records/21687970/files/preprocess_release.py?download=1)

- **Entrance mapping — unverified.** The code uses a location from the input manifest and identifies the reed-contact channel. The reviewed public documentation gives no household-by-household correspondence between those channels and physical entrance doors.
- **180 paired development days — unverified.** The common 366-day grid includes missing and filled bins. The reviewed material lacks a dated household-level intersection of observed PIR and entrance-contact coverage. AM307 PIR uses maximum reported status without gap fill. WS202 can fill eligible internal gaps with zero. Such zeros are distinct from observed reports.
- **Within-bin opening — lost in general.** The digital contact retains the last valid state per 10-minute bin. The current contact gap limit cannot fill a whole empty bin. QC therefore distinguishes a bin with a valid contact report from a missing bin, but a closed-only report sequence and an open-then-closed sequence produce the same observed closed output. Within-bin order and event time are lost, and an observed bin does not establish uninterrupted coverage.

**Decision:** hold HOMESENSE for the exact entrance-opening hypothesis. A separately registered grid-state hypothesis would need its own outcome definition plus a source-backed entrance map and paired development coverage. Keep the 180-day requirement, current-state and support rules, original Kitchen ON target, negative results and test seals.

日本語：実測と欠測は区別できるが、10分枠内で開いて閉じた事象は失われる。玄関の対応と180日の実測重複も未確認のため保留。

简体中文：质量标记可区分实测和缺测，但同一十分钟内先开后关的事件会丢失。各户入户门映射及180天共同实测覆盖尚未确认。

## Native-timestamp entrance sensor screen

**Prioritize Örebro E-care@home v1 for a coverage follow-up.** Table 3 maps D01 to the entrance reed contact and M01–M06 to room PIR sensors at the same residence (location 711). The release describes native one-second timestamped state samples, including explicit open and closed observations. Consecutive valid samples can bracket a sampled closed-to-open transition. They cannot recover transitions that open and close between samples. An absent sample is unobserved and cannot be classified as closed. This source supplies native samples, with no separate exact transition timestamp established. [Original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7758366/) · [Deposit](https://data.mendeley.com/datasets/t9n68ykfk3/1)

The campaign ran from 2020-02-26 through 2020-08-26, a ceiling of 183 calendar dates including both endpoints. Sensors were installed on a rolling basis. Figure 2 summarizes recorded days by sensor. Separate day totals cannot establish their dated intersection, within-day gaps, or the portion available before a sealed test boundary. No dated paired PIR/D01 availability record was verified in the materials reviewed. The 180-day development gate and coverage of complete history and outcome windows remain unverified.

**UMass Smart* 2013 Home A does not advance.** Table 2 describes timestamped motion and contact events, but the original deployment identifies the documented contacts as refrigerator and freezer doors. The release listing does not establish an entrance channel or a dated paired-uptime record. [Original paper](https://www.ecs.umass.edu/irwin/sustkdd12.pdf) · [Release listing](https://traces.cs.umass.edu/docs/traces/smartstar/)

No source qualified for the existing exact entrance-opening task. Reassess E-care@home only with dated development-only coverage for D01 and the required PIR channels and evidence that the outcome timing meets the registered definition. A sampled-state transition would require a separate hypothesis if exact events are required. No data files or previews were opened. Existing thresholds, negative results and test seals remain in force.

日本語：玄関センサーを特定できるE-care@homeを優先。公開資料では180日の同時稼働と正確な開閉イベント時刻は未確認。

简体中文：优先跟进可识别入户门传感器的 E-care@home。公开资料尚不能确认180天共同覆盖及精确开闭时间。

### E-care@home supplement follow-up

The original article XML indexes Figure 2 as a sensor-level day-count figure and contains no separate supplementary-material entry. The v1 deposit and article did not establish the D01 or PIR installation dates, dated outage intervals, or shared recording dates. Aggregate counts cannot certify paired coverage within development. The campaign ceiling remains 183 calendar dates, and the native one-second state samples bound a detected transition to the interval between reports. Exact opening time and openings entirely between samples remain unobservable under this format. Keep E-care@home on hold. [Article and Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7758366/#fig0002) · [Deposit](https://data.mendeley.com/datasets/t9n68ykfk3/1)

The alternative screen prioritized releases with timestamped contacts. Mi4A-HomeData documents timestamped contact and PIR states, but its release dates (3–16 April 2024) cap development at 14 calendar dates. The independent DomoCare study documents entrance open/close events, PIR and sensor-day validity methods, but access to original observations requires ethics approval and its public aggregates cannot certify dated paired coverage. Neither advances. Prioritize a fresh independent release that publicly documents a dated household-level coverage intersection and original entrance-event timestamps. No observation files or previews were opened. The 180-day requirement, outcome definition, other eligibility conditions, previous negative results and test seals stay fixed. [Mi4A deposit](https://zenodo.org/records/19182995) · [DomoCare study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9381599/)

日本語：E-care@homeは同時稼働と正確な開放時刻の根拠不足で保留。代替2候補も成立条件を満たす公開証拠がない。

简体中文：E-care@home 暂缓，缺少共同覆盖和精确开门时间的证据。两项替代来源也未通过公开证据筛查。

### ORCATECH and Orange4Home screen

Prioritized ORCATECH/CART because its public protocol documents room PIR and egress-door contacts, timestamped hub records and monitoring for outages. An ORCATECH-based protocol plans up to 40 weeks per participant. That planned duration cannot certify 180 eligible development days at any household. The reviewed public materials do not give a dwelling-level main-entrance channel map, confirm that exported timestamps preserve original contact-event times, or provide dated paired uptime and outage intervals. OHSU lists a request process for research data. Public evidence leaves the delayed outcome and duration gates unverified. [Study protocol](https://formative.jmir.org/2024/1/e53192) · [OHSU data resources](https://www.ohsu.edu/oregon-center-for-aging-and-technology/data-resources)

Orange4Home independently fails the duration screen. The authors' release dates, January 30 through February 24, 2017, allow at most 26 calendar dates even before accounting for recording hours or a sealed split. [Author's release documentation](https://github.com/JCumin/jcumin.github.io/blob/main/datasets.md)

No source advances. Keep ORCATECH/CART on hold pending public evidence that ties a household's entrance channel and original event times to dated paired coverage. Silence in an outcome window needs coverage evidence before it can be counted as no opening. No observation files or previews were opened. The 180-day gate, existing eligibility conditions, negative results and test seals remain in force.

日本語：ORCATECH/CARTは世帯別の同時稼働・欠測と元時刻を確認できず保留。Orange4Homeは最大26暦日で期間条件を満たさない。

简体中文：ORCATECH/CART 缺少逐户共同运行、缺测区间及原始时间戳的证据。Orange4Home 最多覆盖26个日历日，未达到时长门槛。

### CART dictionary follow-up and TIHM screen

**CART remains on hold.** The February 2020 sensor activity dictionary covers watch, computer-use and scale fields. It does not supply the dwelling-to-entrance mapping or dated PIR/contact availability. OHSU's home guide identifies a front-door use case, while the technical protocol describes internal outage monitoring. Neither publishes dwelling-level paired operating days or outage intervals. The NYCE technical specification documents state changes and two-hour heartbeat reports. It explicitly dates both PIR and contact reports at hub arrival. That timestamp has no documented bound to the physical transition in the reviewed materials. The device-origin timestamp specification for the TimerCap applies to pillbox doors. The reviewed public evidence cannot certify 180 development days or exact opening timestamps. [CART dictionary](https://www.ohsu.edu/sites/default/files/2020-02/CART%20Study%20-%20Sensor%20Activity%20Data%20Dictionary%20-%20Feb%202020.pdf) · [CART Home](https://www.ohsu.edu/collaborative-aging-research-using-technology/cart-home) · [Technical protocol](https://www.ohsu.edu/sites/default/files/2019-11/CART-VA-Protocol-Template.pdf) · [NYCE specification](https://api.orcatech.org/orcatech/v0.9/docs/items.html#nyce)

**Prioritize TIHM for metadata follow-up.** The independent release documents a main-entrance sensor, hallway and living-room PIR, a Front Door location in the Activity schema and second-resolution event timestamps. Figure 2 identifies a collection-server failure on 2019-06-14. The reported mean of about 50 days per participant is insufficient to determine the longest eligible household span. The public materials reviewed provide no household-level paired coverage calendar or complete outage intervals. They also do not establish that the exported front-door records preserve separate opening and closing transitions at source event times. The next check requires those three items before any development roster can be fixed. [TIHM descriptor](https://www.nature.com/articles/s41597-023-02519-y) · [TIHM deposit](https://zenodo.org/records/7622128)

No source qualified. Observation files and previews stayed unopened. The existing 180-day requirement, outcome definition, current-state and support gates, negative findings and test seals retain their recorded status.

日本語：CARTの玄関センサー時刻はハブ受信時刻。同時稼働は未確認。次の公開資料確認はTIHMを優先する。

简体中文：CART 的门传感器采用网关接收时间，共同运行区间未确认。优先核查 TIHM 的公开元数据。

### TIHM release follow-up

**Exclude TIHM at the duration gate.** The authors' Activity schema dates the release from April 1 through June 30, 2019, inclusive. This caps the entire release at 91 calendar dates before any development split or coverage exclusions. The descriptor identifies a collection server failure on June 14 but gives no dated household-level intersection of PIR and entrance-contact operation or complete outage intervals. [Release schema](https://github.com/PBarnaghi/TIHM-Dataset/blob/main/README.md#activity) · [Descriptor](https://www.nature.com/articles/s41597-023-02519-y)

The Activity schema documents participant, location and date fields. The descriptor identifies the entrance location and second-resolution event times. Neither document establishes a direction field separating open from close or specifies whether event time originates at the sensor or is assigned downstream. A front-door record alone therefore cannot certify a delayed opening label. The outcome remains unverified independently of the duration failure.

**Alternative screened.** Prioritized the independent LACE House release because its public sensor map distinguishes the entry contact from the fridge contact and documents room multisensors. The companion study reports 31 days of readings, so it also fails the 180-day gate. Continue the search for a source with sufficient release span, a directional entrance event schema and dated paired coverage. [LACE release](https://lcas.lincoln.ac.uk/wp/research/data-sets-software/lace-house-domotic-sensors-dataset/) · [Companion study](https://www.research.unipd.it/bitstream/11577/3494789/4/Fernandez-Carmona2024.pdf)

No observation files or previews were accessed. Existing eligibility rules, negative results and test seals remain in force.

日本語：TIHM公開版は最大91暦日、LACE Houseは31日で期間条件を満たさない。TIHMの開閉方向・時刻由来・同時稼働範囲は未確認。

简体中文：TIHM 公开版本最多覆盖91个日历日，LACE House 为31天，均未达到时长门槛。TIHM 的开闭方向、时间来源和共同运行范围尚未确认。

### TigerPlace and Tokyo smart-room screen

**TigerPlace remains unqualified.** Prioritized this independent deployment because researchers documented monitoring over years and sensors at the front door and in rooms. The multi-year research description does not identify a released household trace with directional contact events or define where its timestamps originate. A separate TigerPlace paper reports 3–48 months for its Kinect cohort. Those durations concern depth-sensor recordings and cannot verify PIR and entrance-contact coverage. The reviewed public material gives no dwelling-level intersection of operating days or dated outage intervals for those two channels. Neither 180 eligible development days nor a delayed entrance-opening outcome can be certified. [Deployment paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3001103/) · [Longitudinal research overview](https://c2ship.missouri.edu/wp-content/uploads/2024/01/TigerPlace-An-Innovative-Educational-and-Research-Environment.pdf) · [Kinect cohort](https://pmc.ncbi.nlm.nih.gov/articles/PMC5272917/)

**Tokyo smart rooms fail the duration gate.** The data descriptor documents PIR and open/closed sensors but reports individual recording stays from one week to two months. Combining stays from different residents cannot meet the same-household development requirement. The duration failure rules out advancement even if channel direction, time provenance and coverage are documented separately. [Data descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC9898591/)

Keep the independent task pending. Advance a release only with a source-backed residential entrance channel map, directional opening and closing timestamps with documented provenance, and dated paired availability and outage intervals sufficient for 180 development dates and complete history and outcome windows. No data files or previews were opened. Existing eligibility rules, negative findings and sealed test periods remain in force.

日本語：TigerPlaceでは年単位の研究を確認したが、玄関接点とPIRの同時稼働や開閉時刻の由来は未確認。東京のスマートルームは個人あたり最長2か月で除外。

简体中文：TigerPlace 有多年研究记录，但入户门与 PIR 的共同覆盖及事件时间来源仍未确认。东京智能房间每位住户最长记录两个月，未达时长门槛。

### TigerPlace deployment follow-up

The TigerPlace sensor-network paper documents a ceiling-mounted PIR near the entrance to infer departures. It explains that residents often left entrance doors ajar, making magnetic contacts unreliable for that departure measure. Its typical floor plan does not link dwelling IDs to physical entrance contact IDs. The published motion density maps include different months for the same resident, but provide no dated paired PIR and entrance-contact coverage or outage intervals. The reviewed technical papers and linked public material provide no contact-event schema establishing separate open and close labels and the origin of their timestamps. Keep TigerPlace on hold. Neither 180 eligible development days nor the exact delayed entrance-opening outcome is established. [Sensor-network paper](https://c2ship.missouri.edu/wp-content/uploads/2024/01/Using-Sensor-Networks-to-Detect-Urinary-Tract.pdf) · [Motion density study](https://c2ship.missouri.edu/wp-content/uploads/2024/01/Density_Map_Visualization_from_Motion_Sensors_IEEE-1.pdf)

Prioritized an independent residential release with binary door sensing, the original van Kasteren home study. Its authors document 28 days of sensor data, so the release fails the 180-day gate even if every day were usable. Continue screening independent releases with a documented span of at least 180 development days before investing in event provenance and outage checks. [Original study](https://dare.uva.nl/id/1d2afcf6-c9a0-4a65-bb28-2646924685a6)

No observation files or previews were accessed. Existing eligibility rules, negative findings and sealed test periods remain in force.

日本語：TigerPlaceは玄関付近のPIRを確認したが、開閉イベントと同時稼働の証跡が不足。van Kasterenの原公開版は28日で除外。

简体中文：TigerPlace 证实入口附近装有 PIR，但缺少门开闭事件及共同覆盖证据。van Kasteren 原版仅28天，未达时长门槛。

### Longitudinal ambient sensing and ARAS screen

**Fritz and Cook longitudinal study.** Prioritized this lead because the authors report at least one year of collection per participant using room PIR and magnetic contacts on exterior doors and cabinets. The reported study span is compatible with a 180-day development period in principle. The authors removed unreliable sensors and excluded dates when all sensors failed to report. The public methods do not identify a released household trace with a physical entrance map, separate open and close values, original event timestamp provenance, or dated paired coverage and outage intervals. The publication does not establish a release independent of the existing CASAS evidence. Keep the study as an unqualified lead. Its deployment duration cannot certify 180 eligible development days or a delayed opening outcome. [Original study](https://nursing.jmir.org/2025/1/e69052)

**ARAS independent release.** The authors report a month per dwelling across two homes. Each dwelling fails the duration gate on its own. The combined duration cannot qualify a household and no channel or timestamp assumption can change that bound. [Original dataset paper](https://open.metu.edu.tr/bitstream/handle/11511/36652/index.pdf)

No candidate advanced. Require a documented independent release, a dwelling-level entrance channel map, directional opening and closing records with timestamp provenance, and dated paired availability sufficient for the existing 180-day gate and full history and outcome windows. No observation files or previews were accessed. The existing eligibility rules, negative results and test seals remain in force.

日本語：年単位の住宅観測研究では公開データの独立性・開閉時刻・同時稼働が未確認。ARASは各世帯約1か月で期間条件を満たさない。

简体中文：年度住宅观测研究未证实公开数据的独立性、开闭时间来源及共同覆盖。ARAS 每户约一个月，未达到时长门槛。

### Fritz and Cook supplement and provenance follow-up

**Keep the source on hold.** The publisher's article exposes no linked appendix with a deployment ledger, sensor dictionary or outage calendar. The article and the CASAS free-living deposit acknowledge the same two NIH awards, R01NR016732 and R01EB009675. This establishes a shared funding lineage. Household-level overlap remains unresolved because the reviewed publications provide no cohort-to-release crosswalk. The CASAS deposit's generic contact schema cannot establish how the study's physical entrance channels were mapped, how open and close were encoded, or where original timestamps were assigned. [Fritz and Cook article](https://nursing.jmir.org/2025/1/e69052) · [CASAS deposit metadata](https://zenodo.org/records/15708568)

The article reports monitoring for at least one year and describes exclusion of unreliable sensors and dates without sensor reports. Those statements provide no dwelling-specific dates or intervals for joint PIR and entrance-contact coverage. They cannot establish 180 eligible development days or distinguish a missing outcome window from a window with no entrance opening. Eligibility requires an independent provenance record, a directional entrance-event schema with timestamp provenance, and dated paired coverage through the full history and outcome windows.

**Independent alternative screened.** The Grenoble LIG VocADom@DOMUS release documents synchronized home automation recordings in an instrumented apartment. Its public duration table reports 14 hours, 51 minutes and 30 seconds across the listed participants, so it fails the 180-day gate. Continue to prioritize independent residential releases with a documented long deployment span. [Project corpus documentation](https://vocadom.imag.fr/index4df3.html?page_id=290)

Observation files and previews stayed unopened. Existing eligibility rules, negative findings and sealed test periods remain in force.

日本語：Fritz・Cook研究とCASASは助成番号が共通し、世帯単位の独立性と同時稼働範囲は未確認。VocADom@DOMUSは期間条件で除外。

简体中文：Fritz 和 Cook 的研究与 CASAS 共用资助编号，各户独立性与共同观测范围仍未确认。VocADom@DOMUS 未达到时长门槛。

### Minneapolis homedata release screen

The independent LinkNLearn release documents a single residence and distinguishes its front and back doors. Its README reports four months of door open/close data alongside multiyear environmental logs. The door stream therefore falls short of the 180-day development requirement even before reserving any test dates. Temperature and humidity coverage cannot extend the door stream. [Publisher README](https://github.com/LinkNLearn/homedata#included-within-dataset)

The public README establishes the physical front-door location and describes open/close data. It does not establish the released direction encoding or whether the timestamp is assigned at the sensor, gateway or database. It does not document a paired PIR stream, joint operating dates or dated outages. An interval with no reported opening cannot be classified as a negative example on that evidence. Exclude the release at the duration gate and record the other checks as unverified. [Publisher README](https://github.com/LinkNLearn/homedata)

No qualifying source was identified in this search. Observation files and previews stayed unopened. Existing eligibility rules, negative results and sealed test periods remain in force.

日本語：homedataは玄関・裏口の開閉を記録するが、対象期間は4か月で除外。元時刻とPIRとの同時稼働は未確認。

简体中文：homedata 区分前门与后门，开闭记录仅四个月，未达时长门槛。原始时间来源与 PIR 共同覆盖仍未确认。

### Overijssel IEBB dwelling screen

Prioritized the Overijssel IEBB study because it documents one year of monitoring in each of three dwellings, from December 2021 through November 2022. Section 2.1 reports recording door and window openings and closings on action. Table 1 documents 12-month availability in all three dwellings for living-room movement/light and the doors from the living room to the hall, storage and staircase. This supports a calendar span longer than 180 days for those channels. The table provides month-level availability and does not certify dated development coverage. [SHE2024 proceedings, section 2, Figure 1 and Table 1](https://pure.tue.nl/ws/portalfiles/portal/355569775/SHE2024_Book_of_Proceedings_Second_Edition_1.pdf)

**Hold at the entrance-outcome and coverage gates.** The published floor plan shows door and movement/light sensor placements, but the availability table covers bedrooms and living rooms and does not map a released channel to the physical entrance for any dwelling. The paper describes event-triggered collection without specifying the released open/close encoding, timestamp assignment point or original event resolution. It does not identify PIR hardware for the movement/light channel or provide a dated intersection of PIR and entrance-contact uptime and gaps. No public observation release or separate coverage manifest was verified. An eligible 180-day development period and a delayed opening label therefore remain unverified. Reassess only with those source records.

No observations or previews were accessed. Existing eligibility gates, negative results and sealed test periods remain in force.

日本語：IEBBは3世帯で1年の観測を確認。玄関イベントの元時刻、PIRとの共通稼働日と欠測区間が未確認で保留。

简体中文：IEBB 记录了三户一年的观测，入户门原始事件时间、与 PIR 的共同运行日期及缺测区间尚未确认。

### IEBB appendix follow-up

TNO report 2025 R11086, Appendix A, names the same three dwellings (HKJH, QIMU and WEJH) and confirms the 12-month campaign. The appendix reports window-opening analyses using environmental, movement/light and window-contact measurements. It supplies no dwelling-level entrance contact ID, PIR device specification, original door timestamp definition, or dated joint uptime and outage records. The existing proceedings describe action-triggered opening and closing but document interior doors in the availability table. Taken together, the public materials establish the campaign span but leave 180 eligible development days and complete delayed entrance-opening windows unverified. Keep IEBB on hold. [TNO report, Appendix A](https://publications.tno.nl/publication/34644624/pPpnNquM/TNO-2025-R11086.pdf#page=21) · [Proceedings, section 2](https://pure.tue.nl/ws/portalfiles/portal/355569775/SHE2024_Book_of_Proceedings_Second_Edition_1.pdf)

Screened the independent Home Monitoring System release because its public schema names a front-door signal and hallway motion. Its single 21-day period fails the duration gate. The six-minute rows also provide no verified original directional entrance events. Prioritize independent releases with a documented longer span and dated paired coverage. [Publisher README](https://github.com/MBJamshidi/HomeMonitoringSystemDataSet)

Observation files and previews stayed unopened. Existing eligibility rules, negative findings and test seals remain in force.

日本語：TNO付録で同じ3世帯の12か月観測を確認。玄関イベントの元時刻とPIRとの同時稼働は未確認。代替候補は21日で除外。

简体中文：TNO 附录确认同三户的12个月监测。入户门原始事件时间及与 PIR 的共同覆盖仍未确认。替代来源仅21天。

## ASOS independent task metadata screen

Prioritize a separate weather hypothesis alongside the held entrance-opening task. NOAA's ASOS archive offers scheduled one-minute observations. Its metadata documents a one-minute visibility window, a one-minute temperature and dew-point window, and a two-minute wind window. These documented input and outcome channels make it possible to define a future visibility result at a fixed positive lag and distinguish a valid observation from an absent report. The outcome would describe visibility in its documented measurement window. [NOAA metadata](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00544) · [Archive guide](https://www.ncei.noaa.gov/products/land-based-station/automated-surface-weather-observing-systems)

Before acquisition, inspect the release specification and public station inventory for a finite roster with at least 180 calendar days available for development at one station and room for a separate sealed period. Fix the station identity, calendar split, available-at-prediction inputs and their encoding, history and outcome windows, visibility class boundary, quality codes and acquisition budget before reading observations. Exclude windows with missing or invalid required readings, and ensure each outcome measurement window lies strictly after prediction. A station inventory can establish file availability. Eligible days, repeated exact current states, contrasting histories and support for both classes require a later development-only preflight under the existing gates. Include a strong current-state control with the latest permissible visibility information and a matched event-driven scalar control. Preserve the real local-write accounting.

This initial screen established the metadata criteria. The station and calendar follow-up is recorded below. The prior household tasks retain their own outcome definitions, thresholds and sealed periods.

日本語　NOAA ASOSの将来視程を独立課題の候補とし、観測仕様を確認した。地点別の収録範囲と開発期間での成立は確認待ち。

简体中文　将 NOAA ASOS 的未来能见度列为独立任务候选，已核对观测规格，站点覆盖和开发期可行性待核实。

## ASOS KSEA inventory and visibility specification

The NOAA station list maps Seattle–Tacoma to ICAO **KSEA**, WBAN **24233**. The public DSI-6405 page 1 directory indexes each of the eight station-month filenames `asos-1min-pg1-KSEA-202401.dat` through `asos-1min-pg1-KSEA-202408.dat`. Select this single station and split by the archive's local standard date.

| Role | 2024 local standard dates, inclusive | Calendar days | Listed files |
| --- | --- | ---: | --- |
| Development candidate | January 1–June 30 | 182 | January–June |
| Excluded gap | July 1–31 | 31 | July |
| Sealed temporal holdout | August 1–31 | 31 | August |

File entries establish calendar availability. The 182 days are a calendar span and valid-minute coverage, sensor continuity and class support remain unverified. The July gap separates development from the sealed August period. Histories and outcome windows must stay within their assigned split. [NOAA station list](https://vlab.noaa.gov/web/mdl/verif-station-list) · [NCEI 2024 monthly indexes](https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg1/access/2024/)

DSI-6405 stores the first and second visibility sensors' extinction coefficients and corresponding `D` (day) or `N` (night) indicators. The coefficient averages the preceding minute. The ASOS surface-visibility report uses a distinct rolling 10-minute harmonic mean of derived one-minute visibilities and requires at least eight values. A delayed outcome based on page 1 must define its coefficient-based visibility proxy or documented conversion, sensor, threshold and lag before acquisition. Require the whole outcome window to fall strictly after prediction and hold sensor identity fixed. [DSI-6405 §§2, 8](https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg1/doc/asos-1min-pg1_documentation.pdf) · [ASOS User's Guide §4.2.3](https://www.weather.gov/media/asos/aum-toc.pdf) · [NCEI metadata](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00544)

The archive specification describes numeric missing or unknown fields as spaces or occasionally `[M]`, and space padding for truncated records. `D` and `N` describe lighting. The page 1 layout provides no separate per-coefficient quality grade. NOAA describes limited station QC and no NCEI correction for transmission errors. METAR/SPECI maintenance and sensor-status indicators such as `$` and `VISNO LOC` belong to that report format. At a later authorized preflight, exclude required minutes with a missing row, missing or malformed field, or unsupported indicator. Preserve gaps as unknown rather than labeling them as either outcome class. [DSI-6405 §§2, 8](https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg1/doc/asos-1min-pg1_documentation.pdf) · [ASOS User's Guide §§1.4, 5.3.2](https://www.weather.gov/media/asos/aum-toc.pdf)

The calendar inventory gate is met. The independent-task gate remains open pending a preregistered acquisition budget and development-only validation of coverage, repeated current states, contrasting histories and both classes under the existing support criteria. Retain the strongest current-state control, event-driven scalar control and matched actual local writes. This screen requested directory indexes and documentation only. The prior negative results and all test seals remain in force.

日本語　KSEAの開発候補は2024年1〜6月の182暦日、7月は除外、8月は封印した独立テスト候補。1分消散係数・欠測表現・品質管理の範囲を確認し、データ本体は未取得。有効観測と両クラスの支持は開発期間で確認が必要。

简体中文　选定KSEA，2024年1至6月共182个日历日作为开发候选，排除7月，8月作为封存的独立测试候选。已核对一分钟消光系数、缺测表示及质控范围，未获取观测数据。有效覆盖与双类别支持仍待在开发期确认。

## Independent HTTPS publisher pilot

Use the existing authoritative evidence V2 runner. Before scheduling the pilot, record the independent operator and scope owner, approved HTTPS endpoint and publisher ID, TLS trust and certificate rollover plan, and whether the sequence store is single-host or backed by a reviewed transactional authority. Confirm with the operator how complete revisions and withdrawals are produced and agree on the expected cadence and outage behavior. Keep the approved configuration and trust material in the managed workspace.

### Live pilot acceptance procedure

Before connecting, have the scope owner confirm the exact HTTPS URL, publisher ID, scope, permitted trial questions and independent operator through an established contact channel. Record the trust source, expected hostname, and who approves certificate changes. For a private CA, compare the bundle fingerprint against the value supplied through that channel. Run the offline check with the planned configuration and report path. Reserve one sequence file for the approved publisher and scope, and reuse it across the trial launches. Agree on the trial window, expected availability, and any latency or cost limits before running. Record missing limits as unassessed.

Choose two disjoint trial questions, one for a record to revise and withdraw and one for an unaffected record. The CLI reports response kinds in configuration question order alongside the aggregate counts. Use both questions in one configuration to attribute the two outcomes to the same snapshot. Have the operator provide a dated list of expected sequences and record changes. Compare the actual approved answer with the anticipated value through a restricted operator check because the CLI report contains counts rather than answer text.

| Step | Evidence required for a pass |
| --- | --- |
| Initial publication and revision | The operator supplies complete snapshots with increasing sequences. The CLI reports `published` and the expected new sequence. The approved answer check confirms the revised value and the unaffected record. |
| Conditional refresh | The operator observes the expected validator and returns an empty page-zero 304. The CLI reports `publisher_not_modified` and keeps the sequence. Use a bounded multi-cycle run with a loaded snapshot to check answer continuity. A new process retains the sequence but does not reload the prior snapshot contents. |
| Withdrawal | The operator lists the removal and publishes a higher complete snapshot omitting the withdrawn record while retaining the unaffected record. Check `published`, the higher sequence, verified abstention for the withdrawn record and a verified answer for the unaffected record. Check both against the same published revision. |
| Replay and recovery | In the agreed trial scope, serve an earlier sequence as HTTP 200. After a fresh CLI launch, verify `publisher_rollback` and the previous on-disk value. Serve a higher valid snapshot on the next launch and verify `published`, with the accepted sequence matching the on-disk value. |
| Availability and cost | Record attempted and successful refreshes during the agreed window, request counts, response-body bytes and refresh latency. Compare measurements with the agreed limits. Record publisher-side work and transport overhead separately if evaluating complete-path cost. |

For the withdrawal check, use three refresh cycles in one CLI invocation. Coordinate the publisher to serve the complete pre-withdrawal snapshot first, the higher withdrawal revision second, and an empty conditional 304 third. On the third cycle, require the same per-question response kinds as the withdrawal cycle and the same accepted sequence in the report and on disk.

Mark the live pilot **pass** only when the trust review and every required row have matching operator and client evidence. Mark an observed mismatch **fail** and preserve its report and sequence state before investigating. Mark missing independent evidence or unassessed required measures **pending**. A local success establishes the client behavior exercised by the fixture. The local TLS rehearsal also covered abstention for an omitted record and a verified answer for the retained record on separate launches. Withdrawal completeness and independent operational evidence require the live checks above.

日本語：接続先と信頼元を事前確認し、改訂・撤回・304・再起動を公開者側の記録と照合する。証拠が不足する項目は保留とする。

简体中文：预先核实端点与信任来源，并将修订、撤回、304 和重启结果与发布方记录核对。证据不足的项目保持待定。

Use the following placeholder configuration as a starting point. Replace the values with approved settings and save it to `workspace/config/authoritative_external_pilot.json`.

```json
{
  "schema": "sara-authoritative-external-pilot-config-v1",
  "endpoint": "https://publisher.example/evidence",
  "publisher_id": "replace-with-reviewed-publisher-id",
  "scope": "replace-with-reviewed-scope",
  "language": "en",
  "aliases": [
    ["tank temperature", "tank:temperature"]
  ],
  "markers": ["temperature"],
  "ca_file": null,
  "timeout_seconds": 5.0,
  "max_bytes": 262144,
  "max_snapshot_lifetime_seconds": 300,
  "max_future_skew_seconds": 5,
  "max_fetch_seconds": 8,
  "sequence_state_path": "data/interim/authoritative/publisher-sequence.json",
  "questions": [
    "Report tank temperature."
  ]
}
```

🟢 [Done] Validate the operator configuration locally before attempting a live cycle:

```text
workspace/.venv310/bin/python scripts/eval/authoritative_external_pilot.py --config workspace/config/authoritative_external_pilot.json --check-config
```

This mode checks the same schema, limits, HTTPS endpoint, CA bundle and question routing as a live run. It validates the managed sequence and lock paths without opening or creating state files. Both CLI modes reject a report path that overlaps the configuration, sequence state or lock before connecting. Existing watermark contents and write access are checked during the live run. It prints only validation status and a question count. The mode exits before runtime initialization, HTTPS access or report creation. Publisher identity and trust still require the independent operator review.

The live CLI opens a temporary report in the destination directory before contacting the publisher. It replaces the previous report after the new JSON is fully written. A run or serialization exception leaves the prior report available. Publisher sequence persistence is independent of report completion.

Each refresh records the accepted sequence before and after the request and the deadline of any snapshot held in memory at refresh completion. Use the deadline to check that a warm 304 preserves expiry. A cold 304 can report a persisted sequence with a null snapshot deadline. Compare those values with the decision to distinguish a published revision from a 304 that preserves the accepted sequence. On a restart, the first cycle starts from the loaded sequence. Use the publisher's revision and withdrawal records to assess completeness.

🟢 [Done] The scripted lifecycle check applies sequence 1, preserves it on 304, starts a new runtime against the same on-disk watermark, rejects a replay of sequence 1 as rollback, and applies sequence 2. The restarted client uses sequence 1 as its conditional validator for both requests. This exercise uses an in-process transport and a new runtime instance. The independent HTTPS pilot remains pending.

🟢 [Done] A localhost HTTPS integration test ran five separate CLI processes against a simulated publisher and a shared sequence file. The CLI published sequences 2 and 3, preserved 3 on a conditional 304, rejected sequence 2 as rollback, and published 4 on the next launch. Each report's final accepted sequence matched the on-disk value. Each new process reported the previous persisted value before its request. The independent publisher trial remains pending.

🟢 [Done] The localhost HTTPS rehearsal now uses seven CLI launches. Sequence 4 answers both trial questions. Sequence 5 omits the tank record from the complete snapshot and the tank question yields verified abstention. Sequence 6 republishes the same reduced record set and the vent question yields a verified answer. The two questions were checked separately because the CLI reports aggregate response counts. This checks the two snapshots across process restarts. Live review still checks the operator's withdrawal record and the actual retained answer.

🟢 [Done] A three-cycle localhost HTTPS run applied sequence 7, applied withdrawal sequence 8 and received an empty conditional 304 for sequence 8 in one CLI process. Both questions yielded verified answers on 7. On 8 the tank question yielded verified abstention and the vent question still yielded a verified answer. The 304 retained both response kinds and the accepted sequence. The persisted sequence matched the report at 8. The report includes response kinds by question position, with question and answer text omitted.

🟢 [Done] The localhost HTTPS rehearsal used the production runtime with a controlled clock to receive an empty 304 one second before withdrawal sequence 8's original expiry. The tank answer remained withheld and the vent answer remained available. One second after the original expiry, both questions yielded verified abstention. The in-memory and persisted accepted sequence remained 8. The controlled-clock check uses the runtime directly.

🟢 [Done] After withdrawal sequence 8 expired, the same runtime rejected a simulated sequence 7 response with a current validity window as `publisher_rollback`. Both questions still yielded verified abstention and the accepted sequence stayed at 8 in memory and on disk. A fresh sequence 9 retained the withdrawal and restored only the vent answer. The accepted sequence advanced to 9 in memory and on disk on that publication.

🟢 [Done] Three fresh CLI processes reused the on-disk state from withdrawal sequence 8, with the runtime clock set one second past its original expiry. The first request received an empty conditional 304 for sequence 8. Both questions yielded verified abstention and the report and disk retained sequence 8. The next process rejected a time-valid sequence 7 and verified the same abstentions and persisted value. The final process started at 8, applied sequence 9 carrying the withdrawal, and restored only the vent answer. The report and disk both advanced to 9.

🟢 [Done] The localhost HTTPS CLI reports the published withdrawal deadline unchanged on the next empty 304 within the same process. After expiry, a fresh CLI process receiving an empty 304 reports a null snapshot deadline and verified abstention for both questions. The report and on-disk sequence remain 8 across both 304 responses. During the first 304, the unaffected vent still yields a verified answer.

Run one explicit cycle:

```text
workspace/.venv310/bin/python scripts/eval/authoritative_external_pilot.py --config workspace/config/authoritative_external_pilot.json --cycles 1
```

Record operator-side revision and withdrawal evidence alongside the client decisions, requests, response-body bytes and complete-refresh latency. An unchanged 304 preserves the original expiry. Report authority review, revision completeness and availability separately from client timing and byte counts. The runner measures response bodies, so full-path costs require separate evidence for publisher-side work and transport overhead. Use the existing bounded pilot conditions and preserve the disabled promotion and automatic-default flags. [Pilot runner](../scripts/eval/authoritative_external_pilot.py)

### Pilot observation summary

🟢 [Done] The runner adds `observation_summary` to its JSON report. It separates accepted refreshes (`published` or `publisher_not_modified`) from the fraction of question checks yielding `verified_answer`. An accepted cold 304 can still yield abstention; an intended withdrawal can also reduce the answer rate. Neither rate establishes answer correctness or independent service availability.

The invocation summary also groups response counts by zero-based question position. This lets the operator track abstention for a withdrawn record independently of answers for retained records across the invocation. Match positions to the configuration used for that run.

Request counts, response-body bytes and refresh duration include measured-cycle counts and observed totals. Complete totals are null when any cycle lacks the measurement. Maximum duration covers measured cycles only. Durations cover refresh processing, excluding subsequent question checks. These summaries describe the bounded invocation, not an agreed operational window. Authority review, revision completeness, independent availability, agreed limits and complete-path cost remain explicitly unassessed. Promotion and automatic-default flags remain disabled.

日本語：更新受理率と回答率を分離し、通信量・処理時間の未計測を明示する集計を実装。独立運用の可用性や合格条件は未評価のまま保持する。

简体中文：已实现分别汇总刷新接受率与回答率，并明确标注通信量及耗时的缺失测量。独立运行的可用性及验收条件仍未评估。

🟢 [Done] The three-cycle localhost HTTPS withdrawal rehearsal reconciles the invocation summary with the cycle records. The tank yields one verified answer and two abstentions. The vent yields three verified answers. All three refreshes are accepted and four of six question checks yield verified answers. Three requests were recorded. The two published snapshots have positive response-body byte counts and the 304 has zero. The test reconciles measured-cycle counts, complete and observed totals, and maximum refresh duration with the individual records.

🟢 [Done] The live runner supports a bounded inter-cycle wait. For a coordinated three-cycle withdrawal rehearsal, use `--cycles 3 --interval-seconds 10` if the operator needs ten seconds between cycles. The interval defaults to zero and accepts whole seconds through 60. The report records the configured interval. Refresh duration metrics exclude these waits and the questions that follow each refresh.

🟢 [Done] In a localhost HTTPS rehearsal, the wait callback advanced both test clocks by ten seconds per interval. During the first wait the publisher replaced sequence 7 with sequence 9 withdrawing the tank record. During the second wait it enabled conditional 304 for sequence 9. The refresh reports and persisted sequence agreed at 7, 9 and 9. The tank produced one answer and two abstentions. The vent produced three answers. The controlled refresh durations were 0.25, 0.5 and 0.125 seconds and the report totaled 0.875 seconds while the simulated waits totaled 20 seconds.

The local runner tests cover its conditional refresh, observation summaries and configuration checks. Independent operation remains pending because the operator, endpoint and approved trust material were unavailable.

日本語：REFIT は別の遅延結果課題の候補です。取得前にCC BY 4.0 と圧縮サイズを確認済みで、世帯別の同期・観測範囲は未確認です。HTTPS 試験は独立運用者・接続先・審査済み信頼情報の確定待ちです。

简体中文：REFIT 是另一项延迟结果任务的候选来源。已确认 CC BY 4.0 和压缩大小，仍需核实各家庭的时间同步和观测覆盖。HTTPS 试点仍需独立运营方、端点和经审核的信任材料。

## KNMI Schiphol independent visibility candidate

🟠 [Next] Prioritize station **240, Schiphol Airport**, from the Dutch KNMI hourly archive. KNMI collects these in-situ observations in a separate network from NOAA ASOS. The public archive lists an ASCII package for this station under 2021–2030, and the public selection service exposes a named `VV` horizontal visibility field and station 240. These establish a candidate inventory and field identity. They do not establish coverage for every date in the directory label. [KNMI hourly archive](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens) · [Station and variable list](https://www.daggegevens.knmi.nl/klimatologie/uurgegevens)

KNMI documents `VV` as visibility over the preceding ten minutes at the observation time, published hourly. Code `0` represents visibility below 100 m and must count as an observed value. KNMI describes adjustment and completion of missing values during validation of its hourly archive. Before acquisition, verify whether the chosen release exposes original missingness and provenance for corrected or filled values, or whether a separate documented product is needed. An hourly future observation can put its full ten-minute window after prediction. The time convention, availability, lag, threshold, current key and history must be fixed for a separate hypothesis, preserving existing controls and evidence thresholds. [Hourly field definitions](https://dataplatform.knmi.nl/dataset/docs/hourly-in-situ-meteorological-observations-1-0) · [KNMI visibility technical report](https://cdn.knmi.nl/knmi/pdf/bibliotheek/knmipubTR/TR298.pdf)

⭕️ [Pending] Confirm station-specific coverage and dated retrieval that keeps the future test split out of the acquired payload. Register a bounded development-only acquisition and require 180 eligible days, exact current-state recurrence, contrasting histories and both classes with sufficient support before scoring. If the provenance is insufficient, hold this release instead of treating filled or absent entries as outcomes. No observation payload was acquired. KSEA's V2 result, July exclusion and August seal, and all prior negative results and task conditions remain in force.

日本語　KSEAの形式根拠が不足したため、視程欄が明示されたKNMIのSchiphol 240を独立候補として優先。実測と補完の区別、180日の有効観測、履歴・両クラスの支持は確認待ち。

简体中文　KSEA格式证据不足，优先核查明确提供能见度字段的KNMI Schiphol 240。原始观测与补值的区分、180天有效覆盖及历史与双类别支持仍待确认。

### Schiphol provenance and split follow-up

🟢 [Done] KNMI maps Schiphol to station 240 and WIGOS `0-20000-0-06240`. The hourly archive lists a station package labelled 2021–2030. That package label and the station listing support screening a calendar split, but do not establish dated visibility uptime or the provenance of a given value. KNMI documents multiple sensor sublocations at some airports and selection of a representative synoptic observation. The station identifier alone does not certify instrument continuity. [KNMI station identifiers](https://english.knmidata.nl/latest/news/2024/11/18/changes-to-the-naming-of-weather-stations) · [Hourly archive](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens) · [Station and sensor documentation](https://dataplatform.knmi.nl/dataset/docs/10-minute-in-situ-meteorological-observations-1-0)

| Product | Observed, filled and missing values | Development-only access |
| --- | --- | --- |
| Validated hourly `VV` | KNMI explicitly fills gaps and corrects measurements. The reviewed published fields and CSV format examples provide no per-value provenance to separate untouched, corrected and filled `VV`. Code 0 denotes less than 100 m. The exact missing-value encoding for this field was not established from these materials. | Legacy hourly selection documents station, variable and start/end filters and hours 01–24. The decade ZIP spans the candidate test period and is unsuitable for a sealed development-only download. |
| Operational hourly `VV` | KNMI distinguishes operational checks from manual validation. Public documentation did not establish the original-value and replacement policy or a per-value provenance flag for this field. | KNMI documents variable and spatiotemporal selection through EDR. |
| Near-real-time 10-minute `vv` | KNMI specifies measured horizontal visibility averaged over the preceding 10 minutes, in metres. The historical product is not manually validated, can be incomplete, and missing observations may be added for up to seven days. The reviewed documentation does not establish a Schiphol-specific missing/fill representation or original-versus-replacement provenance. | EDR documents location, parameter and UTC interval filters. The exact station coverage, response limits and boundary behaviour for the selected collection remain unverified. |

[Validated hourly product](https://dataplatform.knmi.nl/dataset/hourly-in-situ-meteorological-observations-validated-1-0) · [Hourly technical documentation](https://dataplatform.knmi.nl/dataset/docs/hourly-in-situ-meteorological-observations-1-0) · [Visibility corrections, KNMI TR-298 §3](https://cdn.knmi.nl/knmi/pdf/bibliotheek/knmipubTR/TR298.pdf) · [Hourly selection protocol](https://www.knmi.nl/kennis-en-datacentrum/achtergrond/data-ophalen-vanuit-een-script) · [Ten-minute product](https://dataplatform.knmi.nl/dataset/docs/10-minute-in-situ-meteorological-observations-1-0) · [EDR documentation](https://developer.dataplatform.knmi.nl/edr-api)

Use 2024 UTC as the calendar candidate: January 1–June 30 (182 calendar days) for development, July excluded, and August 1–31 (31 days) as a separate temporal holdout. This is a proposal, with no dates qualified as eligible by the audit. The documented EDR request can select a closed interval ending at the last allowed development timestamp. A later contract must pin exact timestamp endpoints and require every history and outcome measurement window to stay within its split. Both unauthenticated EDR collection location-list requests returned HTTP 401. No location-specific observation endpoint was called, no ZIP was opened, and the proposed test period remains uninspected. [EDR location and time parameters](https://developer.dataplatform.knmi.nl/edr-api)

⭕️ [Pending] Hold the validated hourly release for this task. Prioritize publication evidence for the ten-minute product's Schiphol visibility provenance, explicit missing-value representation and dated station coverage before registration or acquisition. The acquisition filter is documented, but 180 eligible development days, usable independent test coverage, exact current-state recurrence, opposing histories and supported classes remain unverified. Keep existing criteria, prior negative findings and the KSEA August test seal.

日本語　Schiphol 240の地点・期間指定は公開仕様で確認した。2024年1〜6月の182暦日と8月の31日を候補とし、実測・補完・欠測の値別識別と有効日数は未確認。観測本体は未取得。

简体中文　已核对Schiphol 240的站点和时间筛选接口，候选开发期为2024年1至6月共182个日历日，留出期为8月31天。实测、补值与缺测的逐值区分和有效天数尚未确认，未获取观测正文。

### Schiphol ten-minute archive metadata audit

🟢 [Done] Reviewed KNMI's current ten-minute collection, its release notice, public OpenAPI definition, station metadata and the CoverageJSON standard. The OpenAPI location operation for this specific collection lists Schiphol as `0-20000-0-06240` and accepts `parameter-name`, a closed RFC 3339 `datetime` interval and `CoverageJSON`. The official variable table defines lowercase `vv` as horizontal visibility in metres averaged over the preceding ten minutes, with a UTC interval-end timestamp. This confirms development-only selection at the interface level. The location operation itself was not called. [KNMI OpenAPI 1.0.0](https://api.dataplatform.knmi.nl/edr/v1/openapi.json) · [Ten-minute product specification](https://dataplatform.knmi.nl/dataset/docs/10-minute-in-situ-meteorological-observations-1-0)

**Value provenance.** The near-real-time historical archive has no manual validation step and can receive previously missing observations for up to seven days. This describes a late-arrival policy, leaving the provenance of individual numeric values unverified. The reviewed public field table and interface provide no documented flag that identifies a numeric Schiphol `vv` as an original measurement or a replacement. CoverageJSON defines a returned `null` value as missing. A timestamp absent from the returned axis would be a separate coverage gap on the expected grid. Whether KNMI emits nulls, omits timestamps or uses both for this station was not checked against payloads. Neither category can serve as a negative outcome. The time of observation and time of availability also differ, so a future experiment must specify when a delayed or backfilled value can be used as input. [KNMI collection release notice](https://english.knmidata.nl/latest/news/2025/07/03/edr-api-new-10-minute-in-situ-meteorological-observations-collection) · [OGC CoverageJSON §8.1](https://docs.ogc.org/cs/21-069r2/21-069r2.html)

**Calendar bounds.** KNMI documents archive-wide availability since 2012 and notes that individual stations and variables can have narrower coverage. Its general station catalogue describes identity, type and location, and its digitized historical metadata archive covers up to 2015. These sources do not establish dated `vv` uptime or gaps for station 240 in either proposed 2024 period. The published interface can express the conservative development-only closed interval below. The bounds omit the boundary-midnight timestamps so the request returns only dates within the intended split and each preceding ten-minute window starts within that split.

| Role | 2024 UTC calendar dates | Calendar days | Candidate interval-end timestamps, inclusive |
| --- | --- | ---: | --- |
| Development | January 1–June 30 | 182 | January 1 00:10 to June 30 23:50 |
| Excluded gap | July 1–31 | 31 | No selection |
| Sealed temporal holdout | August 1–31 | 31 | August 1 00:10 to August 31 23:50, unrequested |

[Station metadata](https://dataplatform.knmi.nl/dataset/waarneemstations-csv-1-0) · [Digitized archive scope](https://dataplatform.knmi.nl/dataset/digitalized-weather-station-metadata-archive-1-0) · [EDR location and time selection](https://developer.dataplatform.knmi.nl/edr-api)

⭕️ [Pending] The latest evidence supports a bounded development-only request in principle. Actual server enforcement, historical response limits, station-variable coverage over both periods, 180 eligible development days and per-value provenance remain unverified. Keep acquisition on hold pending station-specific coverage and visibility-provenance evidence. No observation API, observation preview or data package was accessed. Existing exact-current recurrence, differing histories, class/support and matched-update rules, prior negative findings and the KSEA August test seal remain in force.

日本語　Schipholの10分視程だけを開発期間に限定できるAPI仕様を確認した。CoverageJSONのnullは欠測だが、地点別の出力実態、数値の実測・補完区分、2024年の有効な収録範囲は未確認。取得は保留。

简体中文　已确认API可按站点、变量和时间限定Schiphol十分钟能见度开发期。CoverageJSON的null表示缺测，但站点实际输出、实测与补值的区分及2024年有效覆盖仍待确认，暂缓获取。

### Schiphol station evidence and MIDAS Open priority

🟢 [Done] KNMI's station naming register ties Schiphol 240 to WIGOS `0-20000-0-06240`. The station catalogue documents location and station type. KNMI describes automatic visibility as a point measurement, distinct from a human observer's airport-wide assessment. Its observation handbook describes repair procedures after a visibility outage. These records establish instrument context and operational procedure. They supply no dated `vv` uptime or gap log for January–June or August 2024. The February 20, 2024 EDR maintenance notice describes deferred ingestion and expected later delivery. It cannot identify a Schiphol sensor gap, and the absence of a station-specific notice cannot certify uptime. [KNMI station register](https://english.knmidata.nl/latest/news/2024/11/18/changes-to-the-naming-of-weather-stations) · [Station metadata](https://dataplatform.knmi.nl/dataset/waarneemstations-csv-1-0) · [Schiphol observation practice](https://www.knmi.nl/kennis-en-datacentrum/achtergrond/knmi-waarnemers-op-schiphol) · [KNMI observation handbook](https://cdn.knmi.nl/knmi/pdf/bibliotheek/knmipubDIV/handboekwaarnemingen.pdf) · [Platform notices](https://developer.dataplatform.knmi.nl/news)

⭕️ [Pending] The legacy ten-minute product describes adding missing observations within four hours, and the replacement collection allows up to seven days. The reviewed field specifications provide no value-level flag for a directly observed versus substituted `vv`, and a delayed arrival does not establish either provenance. CoverageJSON defines `null` as missing. The product's station-specific use of nulls versus omitted times and any NetCDF sentinel for `vv` remain unverified. There is insufficient evidence to qualify 180 eligible development days or the August holdout. Keep Schiphol acquisition on hold. [Legacy ten-minute documentation](https://english.knmidata.nl/open-data/actuele10mindataknmistations) · [Replacement collection notice](https://english.knmidata.nl/latest/news/2025/07/03/edr-api-new-10-minute-in-situ-meteorological-observations-collection) · [OGC CoverageJSON](https://docs.ogc.org/cs/21-069r2/21-069r2.html)

🟠 [Next] Prioritize **UK Met Office MIDAS Open hourly weather**, with Camborne as the first station to screen. This is a separate observation network and would require its own delayed-outcome contract. The MIDAS hourly schema publishes `visibility_q` and `visibility_j`. CEDA describes annually partitioned station files and retention of the original received row in `qc-version-0` when QC changes it, alongside the latest `qc-version-1`. A QC flag or the latest version alone does not establish observed rather than estimated visibility. Check the exact release's flags, descriptors and missing conventions, availability of both versions, station-specific coverage and separate calendar-year files for development and holdout. The attempted v202507 station-metadata lookup failed with a connection reset, so Camborne's release membership and coverage remain unverified. The collection-level record reaches December 2024, and this alone is insufficient to confirm station coverage or a development-only acquisition plan. [MIDAS Open release catalogue](https://catalogue.ceda.ac.uk/uuid/99173f6a802147aeba430d96d2bb3099/) · [Hourly visibility schema](https://artefacts.ceda.ac.uk/badc_datadocs/ukmo-midas/WH_Table.html) · [CEDA file and QC-version guide](https://help.ceda.ac.uk/article/4982-midas-open-user-guide) · [CEDA Camborne station search example](https://help.ceda.ac.uk/article/269-midas-faq)

No observation files or response payloads were acquired. Existing eligibility and evidence thresholds, prior negative results and the KSEA August seal remain in force. The proposed Schiphol August holdout was left untouched.

日本語　Schipholの公開資料からは2024年の指定期間の視程稼働日・欠測区間と値の由来を確定できず、取得を保留した。観測値の品質欄と原報の版が文書化された英国MIDAS Openを次候補とする。

简体中文　公开资料不足以确认Schiphol指定期间的能见度运行日、缺测区间及数值来源，继续暂停获取。下一步优先核查具有字段级质控及原始版本说明的英国MIDAS Open。


### Camborne hourly visibility metadata audit

🟢 [Done] CEDA identifies Camborne as MIDAS source 1395 and WMO 03808. The station FAQ lists SYNOP reporting from 1978-09-01 onward. The pinned v202507 hourly collection ends on 2024-12-31. The station-specific v202507 inventory was inaccessible in this review. The published reporting dates establish station history, with the actual first and last hourly visibility records, valid days and gaps in that release still unresolved. [CEDA station FAQ](https://help.ceda.ac.uk/article/269-midas-faq) · [Pinned release](https://catalogue.ceda.ac.uk/uuid/99173f6a802147aeba430d96d2bb3099/)

The hourly weather schema stores horizontal visibility in decametres. Its hour-ending timestamp describes archive placement. The Met Office documents human estimates, instrument-derived meteorological optical range and possible observer overrides. The reviewed documents supply no Camborne-specific visibility integration window or mapping from report time to the end of that window. An hourly report supplies no evidence by itself that the target measurement window starts after prediction. The release lists field-level quality and descriptor fields. CEDA's version 1 is the latest row, and version 0 stores the first received row when QC changes it. A first received report may itself contain an estimate. A complete Camborne mapping for instrument readings, estimates, corrections and the visibility missing marker remains unverified. Treat absent hours separately from unavailable visibility on a present row and keep both out of outcome labels. [Hourly schema](https://artefacts.ceda.ac.uk/badc_datadocs/ukmo-midas/WH_Table.html) · [Met Office visibility and record timing](https://artefacts.ceda.ac.uk/badc_datadocs/ukmo-midas/ukmo_guide.html) · [CEDA quality versions](https://help.ceda.ac.uk/article/4982-midas-open-user-guide)

CEDA partitions station files by calendar year and QC version. An illustrative 2023 development year and 2024 holdout year could be physically isolated if both station files exist. A January–June 2024 download via the documented annual-file route would include the rest of 2024. A month-level selection service for MIDAS Open and the Camborne files needed for the annual split were unverified. [CEDA file partitioning](https://help.ceda.ac.uk/article/4982-midas-open-user-guide)

For one station and one distinct hourly cutoff, allow at most one candidate per hour across all reporting streams and QC versions. Even with complete visibility and no history or outcome losses, the upper bounds are 4,320 for 180 calendar days, 4,368 for January–June 2024 and 8,760 for calendar 2023. The 2023/2024 two-year ceiling before any split is 17,544. Missing values, unsupported histories and an outcome beyond the development boundary can only reduce these counts. At 24 cutoffs per day the fixed 70,212-arrival target would need at least 2,926 calendar days even before those losses. This is a capacity comparison with the existing planning target. A separate hourly weather task would require its own preregistered delayed outcome and evidence of support under the existing gates.

⭕️ [Pending] The annual split permits 180 days on the calendar. The reviewed material does not establish 180 eligible days, exact current-state recurrence, distinct histories or adequate support for both classes. The evaluated windows also fall short of the fixed arrival target. Keep Camborne acquisition on hold. No observation payload or sealed period was accessed. Existing conditions, negative results and test seals are preserved.

日本語　CamborneのSYNOP報告履歴と年別ファイル方式を確認した。180暦日で最大4,320件、2023年全体で最大8,760件。既存の70,212件の目標には届かず、視程の測定窓・値の由来・有効日数と支持も未確定のため取得を保留する。

简体中文　已确认Camborne的SYNOP报告历史和按年分档规则。180个日历日最多4,320条，2023年最多8,760条。低于既定的70,212条目标，且测量窗口、数值来源、有效天数和支持仍未确认，暂缓获取。


### DWD CDC hourly visibility screen

🟢 [Done] The German DWD CDC index lists station 00003 in one historical ZIP dated 1950-04-01 through 2011-04-01. Counting both dates at one cutoff per hour gives a calendar ceiling of 534,744 before gaps and history or outcome exclusions. The fixed 70,212-arrival target requires at least 2,926 days at hourly cadence. A 180-day window permits at most 4,320 cutoffs. Valid coverage, exact-current recurrence and support for opposing histories and both classes remain unverified. [DWD historical index](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/visibility/historical/)

DWD documents metres, the missing marker `-999` and the human (`P`) versus instrument (`I`) provenance field. `QN_8` indicates the quality procedure. The published schema has no per-value flag certifying that visibility was neither corrected nor calculated, and no station-specific measurement window was verified. The historical ZIP covers the full listed period. The recent archive rolls over 500 days and may overlap historical packages. The reviewed inventory supplies no way to obtain a historical development window while isolating a later holdout for this station. [DWD schema and archive maintenance](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/visibility/DESCRIPTION_obsgermany_climate_hourly_visibility_en.pdf)

⭕️ [Pending] Hold DWD acquisition. Prioritize sources with date-filtered access or disjoint files and enough calendar capacity. Observation payload reads were zero. Existing conditions, negative results and sealed tests are preserved.

日本語　DWD地点00003は暦上の上限が目標を超える。開発期間の分離と視程の測定窓・値の由来が未確認のため取得を保留。

简体中文　DWD站点00003的日历上限超过目标。开发期隔离、能见度测量窗口及数据来源仍待确认，暂缓获取。


### FMI Helsinki-Vantaa visibility metadata screen

🟢 [Done] Prioritize the Finnish Meteorological Institute (FMI) station Helsinki-Vantaa, FMISID 100968, as a separate network. The WFS documentation and public stored-query source expose station, parameter and UTC start/end filters, with a selectable timestep. The query includes visibility as `vis`. This supports a development-only retrieval design using bounded, disjoint request windows. As a capacity illustration, 2023–2024 could be queried separately from 2025, with the last requested timestamp before the holdout and all history and outcome windows confined to development. These years are illustrative. No observations were requested and the station-specific archive coverage and native cadence for these years are unverified. [FMI station identifier](https://www.ilmatieteenlaitos.fi/1991-2020-auringonpaiste-ja-sateilytilastot) · [WFS timing parameters](https://en.ilmatieteenlaitos.fi/open-data-manual-wfs-examples-and-guidelines?doAsUserLanguageId=en_US) · [Stored query source](https://github.com/fmidev/smartmet-plugin-wfs/blob/master/cnf/opendata_stored_queries_github/fmi%3A%3Adatasets%3A%3Aobservations%3A%3Aweather%3A%3Atimevaluepair.conf)

At one cutoff per ten minutes, 180 days cap at 25,920 arrivals, and 731 days cap at 105,264. The fixed 70,212 target requires at least 488 calendar days at that cadence, with no losses. The two-year scenario can reach the target in principle. Request timestep does not create observations. Valid days, exact-current recurrence, contrasting histories and both-class support remain unknown.

FMI's guidance labels horizontal visibility as instantaneous at the reported time and describes automatic and historical manual observations. FMI maps both `vis` and `vis_pt1m_avg` to observation parameter 54. This suggests a one-minute mean, with the Helsinki-Vantaa sensor's exact integration window and its alignment to report time still unverified. FMI's generic guidance identifies absent observations, and its FAQ documents `NaN` for missing precipitation. The reviewed sources do not establish the visibility-specific missing representation or a field that separates sensor readings from corrected or filled visibility at this station. A dated source-specific mapping is required before accepting delayed outcomes. [Observation guidance](https://en.ilmatieteenlaitos.fi/guidance-to-observations) · [Parameter mapping](https://opendata.fmi.fi/open1.smartmet.fmi.fi/info?what=obsparameters) · [Missing observations FAQ](https://en.ilmatieteenlaitos.fi/open-data-questions)

The Hong Kong Observatory is a secondary candidate. Its provisional regional product documents ten-minute mean visibility, and Chek Lap Kok can substitute a neighboring runway meter. The latest-value API documentation does not establish a bounded historical series or a per-value substitution flag. [HKO API specification](https://data.weather.gov.hk/weatherAPI/doc/HKO_Open_Data_API_Documentation.pdf) · [HKO visibility notes](https://www.hko.gov.hk/en/wxinfo/awsgis/remark_notes.html)

⭕️ [Pending] Hold acquisition until public station-specific evidence resolves coverage, measurement-window alignment and provenance. Observation payload reads were zero. Existing eligibility rules, negative results and sealed tests are preserved.

日本語　FMIのHelsinki-Vantaaを優先候補とする。WFSの日付指定と10分間隔での件数上限を確認した。地点別の収録範囲、測定窓、実測・補完・欠測の判定が未確定のため取得は保留。

简体中文　优先核查FMI Helsinki-Vantaa。WFS支持日期筛选，十分钟间隔的理论容量可达目标。站点覆盖、测量窗口及实测、补值与缺测的区分仍待确认，暂缓获取。


### Helsinki-Vantaa station evidence and ARM priority

🟢 [Done] FMI-affiliated authors identify Helsinki-Vantaa (100968), the Vaisala FS11P sensor and its horizontal visibility variable `VIS_PT1M_AVG` in their public research deposit. The metadata describes a UTC extraction from 2021-05-01 through 2021-11-30 and a one-minute mean. The extraction bounds cover 214 calendar days. They leave the day-by-day coverage, actual spacing between successive valid records, and alignment of the minute averaging window to the timestamp unverified. A one-minute mean describes aggregation length. The stated lack of additional quality control applies to the authors' extraction and leaves upstream edits or imputation unresolved. The deposit does not specify a visibility missing sentinel or per-value provenance rule for the open WFS series. The 2023–2024 illustrative period remains unverified. [FMI research deposit metadata](https://fmi.b2share.csc.fi/records/g0j7m-15367)

For those 214 days, one distinct cutoff per ten minutes permits at most 30,816 arrivals. A verified native one-minute stream for the same period could permit 308,160 before exclusions. The metadata therefore leaves 180 eligible days and 70,212 usable arrivals unresolved. Retrieval remains held. The deposit files and WFS observation endpoint were left untouched.

🟠 [Next] Prioritize US DOE ARM North Slope of Alaska `nsametC1.b1`, an independent network. The public handbook includes the header of a dated daily file with 1,440 time positions, UTC time coordinates, the one-minute sensor mean `pwd_mean_vis_1min`, a field-specific QC variable and a missing sentinel of −9999. ARM documents date-bounded datastream file selection. A 180-day development window has a ceiling of 259,200 one-minute cutoffs before exclusions. Verify a fixed development and later holdout with public inventory and quality reports, the averaging window's alignment to file time, and whether QC and ingest documentation identify substitution or interpolation. A documented file layout and timestamp count leave valid-day coverage, recurrence and class/history support unresolved. [ARM MET handbook, Appendix A](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-136.pdf) · [ARM dated file selection](https://armlive.svcs.arm.gov/)

No observation payload was retrieved. Existing conditions, negative results and test seals are preserved.

日本語　FMIの地点別資料から2021年5〜11月の抽出範囲と視程の1分平均を確認。実際の観測間隔、時刻との対応、実測・補完・欠測の識別は未確定。次は日付別ファイルと欠測コードが文書化された米国ARMを優先する。

简体中文　FMI站点资料确认了2021年5月至11月的提取范围和一分钟平均能见度。实际观测间隔、窗口与时间戳的对应关系及实测、补值和缺测识别仍待确认。下一步优先核查美国ARM。


### ARM Barrow visibility audit and Graciosa priority

🟢 [Done] ARM lists Barrow's `nsametC1.b1` in its archive and documents daily UTC filenames and date-bounded file selection. An illustrative January–June 2024 development request can exclude July and a later August holdout by selecting only approved daily filenames. The public handbook identifies the daily file format. The FY2024 Q2 report confirms the stream through March 31 and gives 1,440 expected records per day. A complete public per-day inventory for the proposed development and later holdout was unverified. [ARM archive catalogue](https://adc.arm.gov/discovery/#/results/s::nsametC1.b1) · [Dated file selection](https://armlive.svcs.arm.gov/) · [Barrow completeness report](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2024_Q2/qtr_report_nsa_2024_2_open.html)

The published Barrow sample header assigns UTC timestamps to the end of the averaging interval. For the PWD one-minute mean this places its nominal support in the preceding 60 seconds. This convention is verified for the documented header, with its applicability to the proposed dates still to be confirmed. The field is in metres with missing sentinel `-9999` and a dedicated QC bitmask. The header identifies the instrument source and explains that zero denotes no failed check among those performed. The reviewed metadata supplies no affirmative per-value distinction between direct measurements and any upstream replacements. The public completeness row links D140221.1, D191016.2 and D240124.3, whose bodies could not be retrieved. A published variable-level DQ Explorer example shows `N/A` visibility hours even when other fields have good hours. Stream completeness cannot establish visibility uptime. [ARM sample header](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-136.pdf) · [Variable-level DQ Explorer example](https://asr.science.energy.gov/meetings/stm/presentations/2011/kehoe_dq.pdf)

At one cutoff per minute, 180 days allow at most 259,200 positions and January–June 2024 allows at most 262,080, before missingness, history or delayed-outcome losses. The 70,212-arrival threshold fits the calendar capacity. Public evidence did not establish 180 eligible days, 70,212 usable arrivals, exact-current recurrence or both-class and opposing-history support. Hold Barrow acquisition.

🟠 [Next] Prioritize Graciosa, Azores (`enametC1.b1`), a separately observed ARM site. The site-specific handbook lists a one-minute PWD visibility field with dedicated QC. ARM's June 2025 completeness report shows 1,440 expected records per day and monthly stream completeness reported as 1.00 from October 2024 through June 2025. This makes it a candidate for a development-only file roster and later holdout. Verify the daily inventory, visibility-specific DQRs and window and provenance contracts before acquisition. [Graciosa variables](https://www.arm.gov/publications/tech_reports/handbooks/met/azoresvariables.pdf) · [Graciosa completeness report](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q3/qtr_report_ena_2025_3.html)

Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　Barrowの公開ヘッダーで1分視程の時刻が平均窓の終端であることを確認。視程固有の有効日と補完判定が未確定のため取得は保留し、別地点のGraciosaを優先する。

简体中文　Barrow公开文件头说明时间戳对应一分钟平均窗口的末端。能见度有效天数及补值识别仍待确认，暂缓获取并优先核查独立站点Graciosa。


### Graciosa visibility metadata audit

🟢 [Done] For `enametC1.b1`, the public FY2025 Q3 report gives 1,440 expected samples per file, monthly stream completeness rounded to 1.00 from October 2024 through June 2025, and zero reported missing days. This counts stream samples. It leaves valid visibility by day unknown. The archive catalogue returned HTTP 403 during this review, so a complete daily filename roster and its file boundaries could not be checked. ARM supports date-bounded file selection. For this audit an illustrative split places October 2024–May 2025 in development and June 2025 in holdout. The development period has 243 calendar days and at most 349,920 minute cutoffs before visibility, history and delayed-outcome exclusions. The calendar ceiling permits 70,212 arrivals. Whether it contains 180 eligible days and adequate exact-current, history and class support remains unresolved. [ARM completeness report](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q3/qtr_report_ena_2025_3.html) · [ARM date selection](https://armlive.svcs.arm.gov/)

The Graciosa table documents `pwd_avg_vis_1_min` in metres, the one-minute averaging duration and one-minute reporting cadence. It specifies the dedicated `qc_pwd_avg_vis_1_min` with a 0–20,000 m range check. The reviewed sources provide no dated Graciosa header tying the value's averaging window to the file timestamp, no verified visibility-specific missing sentinel, and no data-quality report or ingest rule that identifies substituted or interpolated values in the proposed period. The Barrow header describes a different site and schema. Hold Graciosa acquisition. [Graciosa variable and QC tables](https://www.arm.gov/publications/tech_reports/handbooks/met/azoresvariables.pdf)

🟠 [Next] Prioritize the Hong Kong Observatory's Chek Lap Kok series for a finite archive-metadata check. HKO places its ten-minute visibility average immediately before the reported time and documents possible neighboring-meter substitution. Check whether the historical archive indexes the regional CSV at its native cadence across at least 488 days and whether the published format identifies substitution and unavailable readings. Both archival coverage and the substitution flag remain unverified. [HKO observation notes](https://www.weather.gov.hk/en/vis/vis_index.shtml) · [Hong Kong historical archive API specification](https://data.gov.hk/en/help/api-spec)

Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　Graciosaは243暦日で最大349,920件。視程の有効日数、測定窓と時刻の対応、補完・欠測の識別が未確定のため取得を保留し、次は香港天文台の履歴目録を優先する。

简体中文　Graciosa的243个日历日最多有349,920个分钟位置。能见度有效天数、窗口对齐、补值和缺测识别仍待确认，暂缓获取并优先核查香港天文台历史目录。

### Chek Lap Kok historical archive screen

🟢 [Done] The English HKO LTMV resource is a provisional snapshot updated every ten minutes. The portal's date-filtered version-list API returns archive timestamps and sizes, with a 10,000-version response limit. The one-day metadata request for 2025-01-01 could not be opened in this review. Resource membership, archived snapshot cadence and the distinction between archive capture times and actual observation times remain unverified. A full-cadence archive would require bounded date batches for listing and a separate development-only version roster before any acquisition. [HKO resource](https://data.gov.hk/en-data/dataset/hk-hko-rss-regional-weather-latest-10-min-mean-visibility/resource/12f67366-39df-4bf7-a366-8c4fa512f42b) · [Archive API](https://data.gov.hk/en/help/api-spec)

The public HKO observation notes place the mean in the ten minutes ending at the stated observation time. They also allow neighboring-meter substitution. No per-value substitution marker or historical CSV missing-value contract was verified. The metadata-only calendar helper gives 25,920 slots per 180 days. An illustrative 2024-01-01 through 2025-05-02 inclusive gives 70,272 slots, only 60 above the fixed 70,212 target before eligibility losses. The preceding 487-day window gives 70,128. These are grid ceilings. The 180 eligible days, repeated exact current states and sufficient opposing-history and class support remain unverified. [HKO observation notes](https://www.weather.gov.hk/en/vis/vis_index.shtml) · [Calendar helper](../src/sara_engine/evaluation/calendar_slot_ceiling.py)

⭕️ [Pending] Hold HKO acquisition. Prioritize a source with a published historical inventory and documented observation-level provenance. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　Chek Lap Kokの測定窓を確認。履歴目録とセンサー代替の識別が未確認のため取得は保留する。

简体中文　已确认Chek Lap Kok的测量窗口。历史目录及替代传感器识别仍待确认，暂缓获取。

### SMHI minute visibility period inventory

🟢 [Done] Queried the public SMHI parameter 51 metadata and a finite roster of three listed stations: Abisko Aut (188790), Arvidsjaur A (159880) and Falsterbo A (52240). Parameter 51 specifies a one-minute mean each minute. Each station's period inventory listed only `latest-hour` and `latest-day`, with neither a historical archive period nor a date selector. Even one complete day offers only 1,440 slots. These public routes cannot supply 180 historical development days, 70,212 arrivals or a separately retrievable historical holdout for the screened stations. A finite roster leaves other products and stations outside this conclusion. [Parameter metadata](https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/51.json) · [Abisko](https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/51/station/188790.json) · [Arvidsjaur](https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/51/station/159880.json) · [Falsterbo](https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/51/station/52240.json)

The parameter metadata establishes averaging duration and cadence. Exact alignment to the timestamp and per-value provenance for corrections, supplementation and missingness remain unresolved. Only inventory JSON was read. Observation payloads, prior results and test seals were preserved.

🟠 [Next] Screen JMA's aeronautical observations for a historical record-level product. The published commentary documents instrument one-minute means and visually determined prevailing visibility. Verify the availability of dated development-only files, native reporting cadence and a field-level observation method before considering acquisition. [JMA aeronautical climatology commentary](https://www.jma.go.jp/jma/kishou/know/kouku/2_kannsoku/28_kikohyo/commentary_e.pdf)

日本語　SMHIの3地点では1分視程の公開期間は直近1時間と直近1日。過去の開発期間は確保できず、次は気象庁の航空観測の公開目録を確認する。

简体中文　SMHI三个站点的分钟能见度仅提供最近一小时和最近一天。继续核查日本气象厅航空观测的公开目录。

### JMA aeronautical visibility and CARATS screen

🟢 [Done] JMA distinguishes fully automated METAR/SPECI, which uses a one-minute mean of instrument meteorological optical range (MOR), from conventional human prevailing visibility. Automated routine METAR is hourly or half-hourly. SPECI is event-triggered. The legacy ten-minute METAR AUTO reports the lesser of the one- and ten-minute means. Keep these report types distinct and use the report cadence for capacity. The reviewed public material establishes the averaging duration for automated METAR. Airport-specific timestamp alignment, sensor changes and a complete per-record missing or substituted-value contract for the historical CSV remain unverified. [JMA automated reporting specification](https://www.jma.go.jp/jma/kishou/know/kouku/2_kannsoku/27_jidoka/jidoka_gaiyo.pdf)

MLIT CARATS supplies observation-level METAR/SPECI and SCAN, with airport/date CSV naming documented and access through application and credentialed storage. Its 2023 and 2024 fiscal-year notices each list twelve seven-day blocks with some missing hours. One release supplies at most 84 dates and the two releases together at most 168 dates before any holdout or valid-visibility exclusions. The best-case half-hourly scheduled METAR counts are 4,032 and 8,064 respectively. Those counts apply to scheduled METAR only. SPECI can add irregular records, with the date ceiling unchanged. At the faster regular half-hour cadence, 180 days permit 8,640 records and the fixed 70,212 target requires at least 1,463 days before exclusions. File naming permits a development-only roster in principle, conditional on access and file-level selection. Current project use and access conditions would require review before requesting data. [CARATS file layout](https://www.mlit.go.jp/koku/content/001580956.pdf) · [Release calendar and application](https://www.mlit.go.jp/koku/carats/get-open-data/)

⭕️ [Pending] Hold the evaluated CARATS split. No credential request or observation download was made. Existing conditions, negative results and test seals are preserved.

🟠 [Next] Check the IEM historical METAR index for a bounded Japanese-airport development split. IEM documents station and date filtering. Confirm airport-specific historical coverage, availability of unmodified report text and sufficient instrument-only cadence before considering any acquisition. Treat JMA reports mirrored by IEM as the same observation source as the corresponding CARATS records. [IEM archive interface documentation](https://mesonet.agron.iastate.edu/request/download.phtml?network=IO__ASOS)

日本語　CARATSの2023・2024年度版は合計最大168日で、180日基準に届かない。次はIEMの日時指定と日本の空港の収録範囲を確認する。

简体中文　CARATS两个年度版本合计最多168天，低于180天门槛。下一步核查IEM的日期筛选能力及日本机场覆盖范围。

### IEM Kansai METAR archive screen

🟢 [Done] The IEM station inventory lists Kansai (RJBB, JP__ASOS) with an archive start of 1995-08-26 and no end date. IEM documents half-open date selection in a chosen timezone, routine and special report filters, and a raw reported `metar` field. A development-only UTC query is supported in principle. Station inventory dates leave visibility coverage and historic report provenance unresolved, and the decoded missing token can represent an omitted value, a missing report field or quality-control rejection. [IEM RJBB inventory](https://mesonet.agron.iastate.edu/sites/site.php?station=RJBB&network=JP__ASOS) · [IEM retrieval and schema](https://mesonet.agron.iastate.edu/request/download.phtml?network=JP__ASOS)

JMA lists Kansai as partly automated. Its local schedule places human observations from 06:00 through 22:59 JST. Using the documented seven-hour automatic interval and the fastest 30-minute automatic routine cadence yields at most 14 scheduled instrument reports per day under that schedule. At this rate 180 days allow 2,520 reports and at least 5,016 days are needed for 70,212 before exclusions. This ceiling applies to scheduled reports under the stated regime. Event-triggered SPECI has a different sampling process. The inventory start cannot be used as the date that this automatic regime began. Earlier ten-minute METAR AUTO and human prevailing visibility have different definitions. Public metadata leaves the applicable historical intervals, visibility availability and per-value substitution unresolved. Hold acquisition. IEM and CARATS reports with the same JMA observation identity remain one source. [JMA station automation list](https://www.jma.go.jp/jma/kishou/know/kouku/2_kannsoku/27_jidoka/27_jidoka.html) · [Kansai observation schedule](https://www.data.jma.go.jp/kansai-airport/works/kansoku/shurui/shurui.html)

🟠 [Next] Screen a JMA ground station's hourly visibility inventory for a long uniform instrument regime before considering acquisition. JMA documents dated access and hourly visibility availability since April 1989 at the product level. Verify station-specific coverage, the change from visual to automatic observation and quality fields that identify supplemented values. At hourly cadence the target requires at least 2,926 days. [JMA historical availability](https://www.data.jma.go.jp/stats/data/mdrr/man/kikan.html) · [JMA ground observation practice](https://www.jma.go.jp/jma/kishou/know/chijyou/surf.html)

Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　IEMの関西空港は日付指定が可能。現行の自動定時観測枠では最大14件/日で、過去の同一方式による視程の有効範囲は未確定。

简体中文　IEM关西机场支持日期筛选。按现行自动定时观测时段每天最多14条，采用同一方式的历史有效覆盖仍待确认。

### JMA ground-station hourly visibility audit

🟢 [Done] Screen Tateno (47646) as the long-duration candidate and Sapporo as a recent-change comparison. JMA's normals documentation (Table 7) dates the start of visibility-meter observations at Tateno to 2016-04-01. The observatory describes its JMA-10 system and visibility meter. These records support screening a post-transition interval. They leave the installed meter's continuity, visibility-specific gaps, and hourly publication coverage across that interval unverified. The station-specific element inventory could not be confirmed in this review. Sapporo's public announcement places the switch from visual reports to a new visibility meter on 2024-03-26 (scheduled). Even assuming complete hourly coverage through 2026-11-29, that recent regime falls short of 70,212. [JMA normals guide](https://www.data.jma.go.jp/stats/data/mdrr/normal/2020/doc/kaisetsu.pdf) · [Tateno instrumentation](https://www.data.jma.go.jp/kousou/obs_second_div/surface/index.html) · [Sapporo transition notice](https://www.data.jma.go.jp/sapporo/oshirase/2023/sp_press240209_kansoku.pdf)

JMA documents hourly visibility publication at the product level from April 1989. Its historical download interface supports station, element and dates, permitting a development-only CSV request in principle once station/element availability is confirmed. For a capacity check only, Tateno development from 2017-01-01 through 2025-12-31 and a later 2026 holdout yield 3,287 development dates and at most 78,888 hourly cutoffs before exclusions. A 180-day window permits 4,320 cutoffs. The 70,212 target requires at least 2,926 days at full hourly cadence and would consume nearly 89% of the illustrative nine-year grid. Valid dates, same-current recurrence, contrasting histories and both-class support remain unknown. [JMA publication coverage](https://www.data.jma.go.jp/stats/data/mdrr/man/kikan.html) · [Date selection](https://www.data.jma.go.jp/risk/obsdl/top/help1.html)

The hourly format identifies visibility and its reference hour. The reviewed station and format documentation does not specify the meter's integration duration and its alignment to that timestamp. The historical download's numeric format exposes a quality field, documents null for missing values, and can expose a homogeneity identifier. The latter identifies comparability breaks. No visibility-specific mapping was verified that certifies an instrument value separately from a supplemented or corrected value. The dated monthly distribution from JMBSC is a distinct access path that groups all stations per delivery period. It requires its own coverage and access review. [Hourly format](https://www.data.jma.go.jp/suishin/jyouhou/pdf/596.pdf) · [Historical CSV specification](https://www.data.jma.go.jp/risk/obsdl/top/help3.html) · [JMBSC dated package description](https://jmbsc.or.jp/jp/online/cloud/x-online30001.html)

⭕️ [Pending] Hold acquisition. Prioritize station-level inventory, visibility-meter history and timing/provenance metadata for Tateno. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　館野の視程計開始は2016年4月。9年間の時別上限は78,888件だが、地点別収録・測定窓・補完判定が未確定のため取得を保留。

简体中文　馆野于2016年4月开始使用能见度仪。九年逐小时上限为78,888条，站点覆盖、测量窗口与补值识别仍待确认，暂缓获取。

### Tateno station inventory follow-up

🟢 [Done] Opened the actual element inventory linked from the Tateno (47646) station page. Its scope ends in 1990 and it contains no visibility column. The table cannot establish post-2016 hourly visibility coverage. The observatory's centenary history independently confirms that it commissioned a visibility meter and automated visibility in April 2016. Its current instrumentation page lists a visibility meter. The reviewed records leave intermediate sensor replacements, outage dates and continuous publication under one method unresolved. [Tateno element inventory](https://www.data.jma.go.jp/stats/etrn/view/available_table.php?prec_no=40&block_no=47646&year=&month=&day=&view=) · [Observatory history](https://www.data.jma.go.jp/kousou/information/journal/2021/pdf/1_3_1.pdf) · [Current instrumentation](https://www.data.jma.go.jp/kousou/obs_second_div/surface/index.html)

The hourly format supplies a reference hour, and the historical CSV specification describes missing-value handling and homogeneity identifiers. No Tateno-specific document established the visibility integration window or its relation to the reference hour, or a record-level way to distinguish direct sensor values from replacements or corrections. Date filtering remains available in principle. The illustrative 2017–2025 ceiling stays at 78,888 hourly positions. The actual 180 eligible days, 70,212 usable arrivals and history and class support remain unverified. Hold Tateno acquisition. [Hourly format](https://www.data.jma.go.jp/suishin/jyouhou/pdf/596.pdf) · [Historical CSV specification](https://www.data.jma.go.jp/risk/obsdl/top/help3.html)

🟠 [Next] Prioritize the independently observed Cabauw site, distinct from Schiphol. KNMI's catalogue dates ten-minute visibility to January 2008 and lists validated and gap-filled products separately. The validated product's catalogue notes an upload pause from June 2021, so verify the actual dated file roster before assigning splits. At ten-minute cadence, the target needs at least 488 calendar days before exclusions. Check the validated product's sensor and window metadata, missingness and edit provenance, and confirm development-only file selection. [Validated Cabauw catalogue](https://data.overheid.nl/dataset/54418-meteo-surface---validated-observations-of-common-atmospheric-variables-at-10-minute-interval-a) · [Gap-filled product catalogue](https://data.overheid.nl/dataset/43839-meteo-surface---validated-and-gapfilled-observations-of-common-atmospheric-variables-at-10-min)

Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　館野の地点別公開期間表は1990年まで。2016年以降の時別視程の連続収録と値の由来は未確定のため、別地点のCabauwを優先する。

简体中文　馆野站点要素目录仅覆盖至1990年。2016年后的逐小时能见度覆盖与数值来源仍待确认，优先核查独立观测地点Cabauw。

### Cabauw validated surface visibility audit

🟢 [Done] Screened KNMI's validated surface product `cesar_surface_meteo_lb1_t10/v1.0` at Cabauw (WMO 06348). TR384 identifies the 2 m visibility instrument as a Vaisala FD12P and dates the visibility variable `ZMA` to January 2008. The published NetCDF schema identifies metres, a time mean, UTC coordinates, explicit `time_bnds`, and the `-9999` fill value. Use the coordinate bounds for a future delayed-outcome contract. The document does not show where timestamps fall within those bounds. `valid_dates` indicates any data on a date across the product, so it cannot certify a valid visibility day. The separate gap-filled product is excluded from this screen. An explicit rule for any corrections, substitutions or retained estimates in validated `ZMA` remains unverified. [KNMI technical report](https://cdn.knmi.nl/knmi/pdf/bibliotheek/knmipubTR/TR384.pdf) · [Published header schema](https://ruisdael-observatory.nl/cesar-database/documents/cesar_surface_meteo_lb1_t10_v1.0.pdf)

The catalogue documents monthly publication and individual-file selection through a key-authenticated API. The public metadata probe did not yield a dated file list. The catalogue also records an upload pause from June 2021. For illustration only, 2018–2019 development would allow 105,120 ten-minute positions with a disjoint later 2020 holdout, provided those files exist. The fixed target needs at least 488 calendar days before exclusions. Actual file coverage, 180 eligible days, 70,212 usable arrivals and class and history support remain unverified. [Catalogue](https://data.overheid.nl/dataset/54418-meteo-surface---validated-observations-of-common-atmospheric-variables-at-10-minute-interval-a) · [KNMI file access specification](https://dataplatform.knmi.nl/dataset/access/cesar-surface-meteo-lb1-t10-v1-0)

⭕️ [Pending] Hold acquisition. Verify the bounded monthly inventory and visibility-specific edit provenance using metadata before opening an observation file. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　Cabauwの視程変数、時刻境界、欠測コードを確認。月別実収録と検証済み視程の修正・代替規則が未確認のため取得を保留する。

简体中文　已确认Cabauw的能见度变量、时间边界字段和缺测码。实际月度覆盖及质控值的修正和替代规则仍待确认，暂缓获取。

### Cabauw monthly inventory and validation follow-up

🟢 [Done] Queried only the KNMI file-list endpoint for `cesar_surface_meteo_lb1_t10/v1.0` using the published anonymous access route. One response listed 305 entries with no truncation flag set. A search for eight-digit date strings did not confirm any target months, and HTTP 429 prevented verification using the unfiltered names. The 24 development months (2018–2019) and 12 holdout months (2020) thus remain unresolved individually. The listing count and filename search provide insufficient evidence of either presence or absence. KNMI documents individual-file retrieval, so the split is feasible in principle once actual month boundaries and filenames are verified. [KNMI API](https://developer.dataplatform.knmi.nl/open-data-api) · [Dataset access](https://dataplatform.knmi.nl/dataset/access/cesar-surface-meteo-lb1-t10-v1-0)

The published header specifies `ZMA` as a time mean, `time` in UTC, and `time_bnds` as the coordinate bounds. It provides no actual bound offsets, so timestamp position within the measurement window remains unconfirmed. Use both bounds to check overlap in any future preregistered protocol. TR384 §6.3 identifies the surface 2 m Vaisala FD12P and XZ4-SIAM logger. Its §7 describes a separate tower visibility system, including a different 2 m instrument. For surface `ZMA`, `-9999` marks missing and `valid_dates` applies across the file. The validated and gap-filled products are separate. The reviewed surface schema and sensor description give no per-value rule distinguishing direct, corrected and substituted `ZMA`. [Published header](https://ruisdael-observatory.nl/cesar-database/documents/cesar_surface_meteo_lb1_t10_v1.0.pdf) · [TR384](https://cdn.knmi.nl/knmi/pdf/bibliotheek/knmipubTR/TR384.pdf)

⭕️ [Pending] The 730-day development grid has at most 105,120 cutoffs. The 2020 holdout grid has at most 52,704. The 70,212-arrival target fits the development ceiling, with 180 eligible days, usable arrivals and class/history support still unverified. Hold acquisition pending a month-by-month roster and visibility-specific provenance and timing evidence. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　目録の総数は取得できたが対象36か月の対応は未確定。測定区間フィールドと欠測コードを確認し、修正・代替の識別と有効件数は保留する。

简体中文　取得文件目录总数，目标36个月的对应文件仍待核实。已确认时间边界字段及缺测码，修正与替代标识和有效数量仍待确认。

### Cabauw filename and quality-rule recheck

🟢 [Done] The KNMI v1.0 file-list endpoint returned HTTP 429 on both bounded metadata requests. The later response supplied no Retry-After header. The previous audit's 305 total entries remain the only successful API count. The CESAR documentation identifies a dated directory convention derived from the first valid record, but this describes the legacy archive, and the current API filename syntax and all 36 month-to-file mappings remain unconfirmed. Status for 2018, 2019 and 2020 remains unknown for each of the twelve months in each year. [KNMI listing specification](https://developer.dataplatform.knmi.nl/open-data-api) · [CESAR legacy archive convention](https://ruisdael-observatory.nl/cesar-database/pages/introduction.html)

TR384 §5 documents original logger output at level la1, manual and logbook-based rejection at lb1, and a separate gap-filling stage at lc1. This identifies rejection and gap filling at product level. The surface ZMA schema documents a time mean and a -9999 fill value, but supplies no value-level status distinguishing an untouched observation from a correction or a sensor substitution. The UTC time coordinate explicitly references time_bnds. The published header supplies no numerical offsets establishing start, centre or end alignment. Retain the interval endpoints as the basis for a future delayed-outcome definition. [TR384, §§5 and 6.3](https://cdn.knmi.nl/knmi/pdf/bibliotheek/knmipubTR/TR384.pdf) · [Surface header documentation](https://ruisdael-observatory.nl/cesar-database/documents/cesar_surface_meteo_lb1_t10_v1.0.pdf)

⭕️ [Pending] The 2018–2019 calendar ceiling of 105,120 includes the 70,212 target in principle. It leaves 180 eligible days, usable arrivals and class and history support unestablished. Keep the 2020 holdout sealed and hold acquisition. A successful metadata response must be retained before matching filenames. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　公開APIは429を返し、対象36か月の照合は保留。検証済み版の除外手順と補完版の分離を確認したが、値別の修正・代替フラグと時刻の位置は未確認。

简体中文　公开API返回429，目标36个月仍待核对。已确认质控剔除和独立补值产品，逐值修正与替代标识和时间戳位置仍待确认。

### Cabauw alternate index and SGP E13 priority

🟢 [Done] The legacy CESAR statistics index lists 233 published monthly products for the exact validated surface dataset and version. It provides an aggregate rather than month labels. The legacy KDC documentation gives a dated directory layout, and KNMI's alternate catalogue view provided no dated roster. The 24 development months and 12 holdout months remain individually unconfirmed. The legacy count and previous API count come from different inventories and cannot establish which months are present. [CESAR published-product index](https://ruisdael-observatory.nl/cesar-database/pages/stats_datasets.html) · [Legacy directory layout](https://ruisdael-observatory.nl/cesar-database/pages/introduction.html) · [KNMI catalogue](https://dataplatform.knmi.nl/dataset/access/cesar-surface-meteo-lb1-t10-v1-0)

Cabauw remains on hold. The public header specifies UTC interval bounds and a missing sentinel, with no numerical timestamp offset. TR384 describes manual and logbook-based rejection at level lb1 and separate gap filling at level lc1. The reviewed sources still leave surface visibility corrections and substitutions unresolved at value level. The illustrative development ceiling remains 105,120, with 180 eligible days and 70,212 usable arrivals unverified. [Surface schema](https://ruisdael-observatory.nl/cesar-database/documents/cesar_surface_meteo_lb1_t10_v1.0.pdf) · [TR384](https://cdn.knmi.nl/knmi/pdf/bibliotheek/knmipubTR/TR384.pdf)

🟠 [Next] Prioritize the independently observed ARM Southern Great Plains E13 station (`sgpmetE13.b1`). ARM identifies E13 as the SGP extended facility equipped with a Vaisala PWD22 visibility detector. Its MET documentation describes minute collection into daily quality-flagged files, and the December 2024 completeness report lists 1,440 expected records per file. At one cutoff per minute, 180 days have a calendar ceiling of 259,200. Verify a dated development and holdout inventory, visibility-specific quality reports and coverage, and the timestamp and correction contract for E13 before considering acquisition. Stream completeness alone leaves usable visibility unknown. [ARM MET handbook](https://www.arm.gov/publications/tech_reports/handbooks/met_handbook.pdf?id=74) · [SGP completeness report](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q1/qtr_report_sgp_2025_1.html)

Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　旧CESAR索引は月別製品233件の総数のみで、対象36か月は未確定。Cabauwは保留し、別地点のARM SGP E13を優先する。

简体中文　旧CESAR索引仅给出233个月度产品的总数，目标36个月仍待核实。暂缓Cabauw，优先核查ARM SGP E13。

### ARM SGP E13 visibility audit

🟢 [Done] ARM's E13-specific published NetCDF header (TR-128 Appendix A, April 2021) identifies the one-minute PWD visibility mean in metres, missing sentinel `-9999`, dedicated quality bits and a detector alarm field. The header assigns the timestamp to the end of a 60-second average. In that documented version the measurement window is the preceding minute. The applicable ingest and header version for the candidate dates remains unverified. No value-level rule distinguishing direct measurements from corrected or substituted values was verified. [E13 sample header](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-128.pdf)

The FY2025 Q3 report lists 1,440 expected positions per file, rounded monthly stream completeness of 1.00 through June 2025 and zero missing days in its summary. An illustrative October 2024–March 2025 development split has 182 calendar days and at most 262,080 minute cutoffs, with April–June 2025 reserved as a separate 91-day holdout. ARM supports date-bounded file selection. The public aggregate does not provide the exact daily filename roster or valid visibility counts. DQR D120928.1 identifies low logger voltage affecting E13 visibility in September 2012 and illustrates why stream completeness alone cannot certify the target field. It falls outside the proposed split. A complete visibility-specific DQR inventory for the proposed dates remains unresolved. [Stream completeness](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q3/qtr_report_sgp_2025_3_open.html) · [Dated file selection](https://armlive.svcs.arm.gov/) · [Visibility DQR example](https://asr.science.energy.gov/meetings/stm/presentations/2016/131.pdf)

⭕️ [Pending] The grid permits the fixed 70,212 target, with 180 eligible days, actual arrivals and history/class support unverified. Prioritize the date-specific filename roster and field-level ingest and quality evidence before acquisition. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　E13の公開ヘッダーで1分平均の終端時刻と欠測コードを確認。対象期間の視程有効日数と補完・修正値の識別は未確定のため取得を保留する。

简体中文　E13公开文件头确认一分钟平均窗口终点和缺测码。目标期间能见度有效天数及补值和修正识别仍待确认，暂缓获取。

### E13 dated inventory and visibility DQR follow-up

🟢 [Done] Checked the fixed UTC development dates 2024-10-01 through 2025-03-31 (182 days) and holdout dates 2025-04-01 through 2025-06-30 (91 days). ARM's FY2025 Q3 row reaches June 30, gives 1,440 expected records per file and reports rounded 1.00 stream completeness for all nine months with zero missing days. Exact development and holdout filenames remain unverified. Data Discovery returned HTTP 403 to the metadata client, and the dated ARM Live file-list route requires an ARM ID and token unavailable in this environment. The documented listing route can isolate development dates once its returned filenames and boundaries are verified. [Completeness report](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q3/qtr_report_sgp_2025_3_open.html) · [ARM Live query](https://armlive.svcs.arm.gov/)

The public DQR query for this stream and period returned HTTP 200 for missing, incorrect and suspect assessments. Its three reports were D241031.3 (wind) and D241211.6 and D250122.4 (optical rain gauge). None listed the one-minute visibility field. This result covers the queried reports and does not establish positive visibility uptime, an exhaustive history of earlier-starting incidents, or per-value provenance. [DQR query](https://dqr-web-service.arm.gov/dqr_full/sgpmetE13.b1/20241001/20250630/missing,incorrect,suspect)

The published E13 ingest header identifies `met-b1-7.3` and an end-of-window timestamp for the 60-second average, together with `-9999`, detector alarm and visibility QC fields. It is a 2021 example. The target-period ingest version and a rule that distinguishes measured, corrected and substituted visibility remain unverified. A clear QC result cannot establish that distinction by itself. [E13 ingest header](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-128.pdf)

⭕️ [Pending] The development grid permits at most 262,080 cutoffs. The 70,212 target fits that ceiling, with only two calendar days of headroom for the 180 eligible-day gate. The actual eligible dates, arrivals, repeated current states and class/history support remain unverified. Hold acquisition until the filename roster, applicable ingest schema and visibility provenance are confirmed. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　公開品質報告3件は風または雨量が対象で、1分視程への指定はなかった。日別目録と対象期間の取込・値の由来を確認できず、取得は保留する。

简体中文　公开质量报告中的三项涉及风或降水，未列出一分钟能见度。逐日目录、目标日期的处理版本及能见度来源仍待确认，暂缓获取。

### E13 alternate inventory and Météo-France priority

🟢 [Done] Checked alternate E13 references without requesting observations. ARM's ACT documentation identifies an exact daily filename for 2024-04-08 and gives a separate filename example from 2019. The ARM test-data index lists a 2021 sample. All are outside both fixed partitions. The alternate references provide no daily roster for October 2024–June 2025. The published ingest header remains the April 2021 example. ARM's reprocessing documentation describes archive revisions in general and supplies no target-period E13 visibility ingest version or direct/corrected/substituted classification. Keep E13 acquisition held and its holdout sealed. [ARM exact filename example](https://arm-doe.github.io/ACT/blog_posts/2024/2024_Eclipse_SGP.html) · [ARM filename conventions](https://arm-doe.github.io/ACT/auto_examples/utils/plot_parse_filename.html) · [ARM reprocessing](https://asr.science.energy.gov/meetings/stm/posters/pdf/2018/P001887.pdf)

🟠 [Next] Prioritize a long-running Météo-France station using the qualified hourly archive. The official API documents a station inventory and date-bounded requests of at most one year, permitting separate development requests if the station and visibility element qualify. At hourly cadence 180 days permit 4,320 positions. A development period with at least 2,926 calendar days could reach the 70,212 target before exclusions. An illustrative 2010–2019 development grid offers 87,648 positions, with a separate 2020 holdout, subject to station-level evidence. Verify a persistent automatic visibility field, its measurement window, dated coverage and the meaning of quality flags before fixing a split. The advertised six-minute historical base product is precipitation-only. AERIS's real-time network description is insufficient to establish archived six-minute visibility. [Météo-France hourly archive catalogue](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires) · [Dated station API](https://confluence-meteofrance.atlassian.net/wiki/spaces/OpenDataMeteoFrance/pages/854196251/API%2BCibl%2Be%2BClim%2BEN) · [Six-minute product](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-6-minutes) · [AERIS network](https://www.aeris-data.fr/en/projects/observation-data-from-the-meteo-france-ground-based-observation-network/)

Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　E13の別資料では対象期間の日別目録と値の由来を確認できず取得保留。開発期間だけを指定できるMétéo-Franceの時別資料を次候補とする。

简体中文　E13替代资料未确认目标日期的逐日目录和数值来源，暂缓获取。优先核查支持按日期请求的法国气象局逐小时档案。

### Météo-France Roissy hourly visibility screen

🟢 [Done] Select Roissy–Charles de Gaulle (95527001) for further metadata review. Its station sheet records opening on 1974-01-01 at the same listed airport site and visibility performance class B from 2007-11-02 through 2010-02-28 (NS/162/07), followed by class B from 2010-03-01 with no end date listed (NR37). These entries describe measurement performance under different classification references. The sheet leaves the visibility instrument assignment and its replacement and outage history unverified. No complete station-level hourly VV coverage was established. [Roissy station sheet](https://donneespubliques.meteofrance.fr/metadonnees_publiques/fiches/fiche_95527001.pdf)

The hourly dictionary includes `VV` as integer metres. Its general quality codes describe first-level filtering (9), final protection (0), validation (1) and doubt under review (2) for fields with associated quality codes. These definitions yield no separate observed-versus-filled distinction for VV. The aviation guide gives a ten-minute instrument mean for METAR prevailing visibility. The reviewed documents leave the hourly archive VV measurement window and timestamp alignment at Roissy unverified, as well as its missing and replacement rules. [Hourly dictionary](https://www.data.gouv.fr/api/1/datasets/r/c7da02fc-bc66-412b-a2fb-0b9b7920e794) · [Aviation guide](https://aviation-pro.meteo.fr/documentation/pochette_vol.pdf)

The official API documents one-station UTC requests of up to one year, so development-only batches are possible in principle. For capacity only, 2011–2019 development and a separate 2020 holdout stay within the newer performance-class period. The 3,287 development days allow at most 78,888 hourly positions. The fixed 70,212 target fits the calendar ceiling, but actual valid coverage, 180 eligible days, arrival count and class/history support remain unverified. [Dated station API](https://portail-api.meteofrance.fr/api/am/devportal/v3/apis/a5935def-80ae-4e7e-83bc-3ef622f0438d/documents/dfb294f0-1870-450b-9c94-255f6aa7edb8/content)

⭕️ [Pending] Hold acquisition until station-level VV period and instrumentation, measurement timing and value provenance are established. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　Roissyを優先候補に選定。視程の性能分類の長期履歴は確認したが、時別収録、測定窓と補完・欠測判定が未確定のため取得は保留。

简体中文　优先核查Roissy。已确认能见度性能等级的长期记录，逐时覆盖、测量窗口及补值和缺测判定仍待确认，暂缓获取。

### Roissy station inventory follow-up and SIRTA priority

🟢 [Done] Roissy's official station sheet (95527001, edition 2025-06-27) includes a principal-measurements chart with a long VV availability bar spanning the illustrative 2011–2019 development and 2020 holdout years. The chart gives coarse period evidence. It supplies no hourly uptime or gap counts. The visibility class-B entries document performance classification from November 2007, with a reference change in March 2010. The instrument table provides no traceable mapping from a dated visibility meter or replacement to hourly VV. The reviewed sources still leave the window alignment and record-level identification of measured, supplemented and missing VV unverified. The aviation METAR averaging rule remains scoped to that product. [Roissy station sheet](https://donneespubliques.meteofrance.fr/metadonnees_publiques/fiches/fiche_95527001.pdf) · [Hourly schema](https://www.data.gouv.fr/api/1/datasets/r/c7da02fc-bc66-412b-a2fb-0b9b7920e794)

The dated station API permits development-only requests in principle. The 2011–2019 calendar ceiling remains 78,888 hourly positions before exclusions. Actual 180-day eligibility, 70,212 usable arrivals and class/history support remain unverified. Hold Roissy acquisition. [Station API](https://confluence-meteofrance.atlassian.net/wiki/spaces/OpenDataMeteoFrance/pages/854196251/API%2BCibl%2Be%2BClim%2BEN)

🟠 [Next] Prioritize the separately observed SIRTA site at Palaiseau. The observatory lists PWD22 horizontal visibility at 20 m with one-minute resolution and documents a public data selection tool. Check whether that exact instrument series has a dated file roster supporting separate development and holdout, sufficient coverage, and documented averaging and quality rules. At one cutoff per minute, 180 days permit at most 259,200 positions. The instrument listing establishes no eligible day count. Determine the native series coverage before considering acquisition. [SIRTA instrument index](https://sirta.ipsl.polytechnique.fr/sirta/data/quicklooks/) · [SIRTA public data access](https://sirta.ipsl.fr/data-overview/)

Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　Roissyの地点票で対象年を含むVVの掲載図を確認。視程計との対応、有効日数、値の由来が未確定のため、別観測地点SIRTAを優先する。

简体中文　Roissy站点图表覆盖目标年份。仪器对应关系、有效天数及数值来源仍待确认，优先核查独立观测站SIRTA。

### SIRTA PWD22 archive screen and Hartheim priority

🟢 [Done] SIRTA's instrument inventory lists a Vaisala PWD22 for 20 m horizontal visibility in zone Z1 from January 2013. Its quicklook index lists a one-minute series, including on the dated 2024-02-27 index. These establish deployment and nominal cadence. The dated index is for quicklooks, and SIRTA's general public download guidance gives no dated observation-file roster for this exact sensor. The download-tools page timed out during the review. Development-only selection, the sensor's averaging window relative to the stored timestamp, and measured, filled and missing-value semantics are unverified. At one position per minute 180 days would permit 259,200 positions. No public evidence established 180 eligible days, 70,212 valid arrivals or the history/class support. Hold acquisition. [SIRTA instruments](https://sirta.ipsl.fr/wp-content/uploads/2024/01/Instruments-SIRTA.pdf) · [Dated quicklook index](https://sirta.ipsl.polytechnique.fr/sirta/data/quicklooks/2024/02/27/) · [Public data access](https://sirta.ipsl.fr/data-overview/)

🟠 [Next] Prioritize Freiburg University's Hartheim Forest Research Site (DE-Har), a separate CS125 observation site. Its independent 2024 and 2025 deposits list individual ten-minute CSVs and companion metadata, document UTC intervals, and explicitly describe the series as gap-filled. Review the companion documentation for per-interval fill provenance and check earlier or later same-station ten-minute files before choosing a split. One complete leap year allows 52,704 positions and the two documented years together allow 105,264, before any split or exclusions. Taking 2024 alone for development with all of 2025 held out falls short of 70,212. A longer development roster and a disjoint holdout are required. [2024 deposit and file inventory](https://zenodo.org/records/18474650) · [2025 deposit and file inventory](https://zenodo.org/records/18473838)

Observation file reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　SIRTAの測器と1分索引を確認したが、日別観測目録、測定窓、品質規則が未確定。年別ファイルと補完資料があるHartheimを次候補とする。

简体中文　已确认SIRTA仪器及一分钟速览目录，逐日观测文件、测量窗口及质量规则仍待确认。优先核查具有年度文件和补值说明的Hartheim。

### Hartheim annual split and visibility provenance

🟢 [Done] Zenodo's metadata API resolves the earlier Hartheim DOI to record 18474615 v1.1 for 2023. Its file inventory lists `HARTHM_2023_Visibility_10min_UTC.csv`, separate from the 2024 v1.2 and 2025 v1.0 annual CSVs. The accompanying specifications identify the same DE-Har site and CS125 at 20 m. Use 2023–2024 as the candidate development roster and 2025 as a sealed holdout. The two development files can be selected individually. Use the corrected 2024 version because the publisher documents a time-axis overflow in an earlier release. [2023 record metadata](https://zenodo.org/api/records/13905125) · [2024 inventory and revision](https://zenodo.org/records/18474650) · [2025 inventory](https://zenodo.org/records/18473838)

The companion specifications describe 10-minute mean visibility in kilometres, UTC, and per-interval percentages for gap filling and missing data, with error value `-9999`. The 2024 revision explicitly labels the interval endpoints From and To. Verify equivalent bound columns in the 2023 development file under a separately registered preflight before accepting any outcome. The processing logs distinguish linear interpolation from substitution by Freiburg-Chemiehochhaus (FRCHEM). For a future measured-only screen require both percentages to be zero and a valid value. Exclude any interval with a positive percentage, unknown provenance or an error value. The percentages describe aggregate composition. They do not identify which individual minute contributed or how it was filled. [2023 companion specification](https://zenodo.org/records/18474615/files/HARTHM_2023_Visibility_MetaData.txt) · [2024 companion specification](https://zenodo.org/records/18474650/files/HARTHM_2024_Visibility_MetaData.txt) · [2025 companion specification](https://zenodo.org/records/18473838/files/HARTHM_2025_Visibility_MetaData.txt)

⭕️ [Pending] The 731 development days allow at most 105,264 ten-minute positions. The 70,212 target would require about 66.7% of that grid to remain eligible. File separation, the calendar ceiling and documented interval-level quality fields justify retaining Hartheim as the priority candidate. The metadata leaves 180 eligible days, 70,212 usable arrivals, recurrence, history contrast and both-class support unverified. Preregister a separately authorized development-only format and support audit before opening observation files. Observation payload reads were zero. Existing conditions, negative results and test seals are preserved.

日本語　2023・2024年の開発ファイルと2025年のテストファイルを分離でき、区間別の補完率と欠測率を確認した。実際の有効日数と件数は未確認。

简体中文　已确认可分离2023–2024年开发文件和2025年测试文件，并核实区间补值率和缺测率。实际有效天数及条数仍待验证。

🟢 [Done] The [registered Hartheim format and support audit](R2_HARTHEIM_SUPPORT_AUDIT.md#execution-result) verified the 2023 CSV's size and identity, then stopped at the UTC interval structure check before requesting 2024. Measured-only coverage and support remain inconclusive. The 2025 test remains sealed. Prioritize a separate candidate with explicit interval semantics while Hartheim is held.

### Cardington one-minute visibility metadata audit

🟢 [Done] Select the UK Met Office Cardington Boundary Layer Facility as the priority independent candidate. Screen only the 2 m Campbell CS125 series, `visibility_cs125_2m`, in the one-minute core product. The authors' instrument table gives the CS125 deployment as 2021–2024. The CEDA summary groups present-weather coverage under the Biral instrument, so use the sensor-specific variable and the supplement's deployment table to identify the stream. No cross-sensor stitching is assumed. The core record is documented as unfilled. The gap-filled JULES forcing product is excluded. [CEDA catalogue](https://catalogue.ceda.ac.uk/uuid/fe75afd7723140c19edfdeb75fed1e48/) · [Data paper, §3.1 and §4](https://essd.copernicus.org/articles/18/1575/2026/essd-18-1575-2026.html) · [Supplement, Table S2](https://essd.copernicus.org/articles/18/1575/2026/essd-18-1575-2026-supplement.pdf)

The public directory listings contain exactly one `metoffice-obr-fluxtower_cardington_boundary-layer-met_YYYYMMDD_01min_v1.nc` for every calendar date in 2022 (365), 2023 (365) and 2024 (366). Use 2022 fit, 2023 confirmation and 2024 as the proposed holdout for this screen. Individual daily files are selectable, allowing development-only retrieval under a later contract. The 2024 directory was used only to match names. [2022 listing](https://data.ceda.ac.uk/badc/ukmo-cardington/data/complete-collection/surface-met/01min-averages/2022) · [2023 listing](https://data.ceda.ac.uk/badc/ukmo-cardington/data/complete-collection/surface-met/01min-averages/2023) · [2024 listing](https://data.ceda.ac.uk/badc/ukmo-cardington/data/complete-collection/surface-met/01min-averages/2024)

Public OPeNDAP DDS and DAS for 2022-01-01 and 2023-12-31 both declare 1,440 time slots, midpoint `time` and Float64 `time_bnds[time][2]` for start and end. Both use Gregorian hours since 1970-01-01 00:00:00, with the CF default zero offset and explicit Z-suffixed daily coverage from midnight to the next midnight. For a future audit, the right bound is the earliest candidate arrival time and actual bounds need verification across every development file. The same declarations identify CS125 time-mean visibility in km, `_FillValue=1.0E10` and a same-length visibility QC array. Flag 1 means good, 7 missing, 8 bad, 2–6 suspect and 0 unused. With the core product's no-gap-filling policy, a measured-only audit can use finite physical values with flag 1 and exclude fill values and all other flags. On 2022-01-01 both advertised valid extrema are `1.0E11`, which gives no evidence of usable readings. The inventory and schema cannot establish how many minutes are good. [First development day attributes](https://dap.ceda.ac.uk/thredds/dodsC/badc/ukmo-cardington/data/complete-collection/surface-met/01min-averages/2022/metoffice-obr-fluxtower_cardington_boundary-layer-met_20220101_01min_v1.nc.das) · [Last development day attributes](https://dap.ceda.ac.uk/thredds/dodsC/badc/ukmo-cardington/data/complete-collection/surface-met/01min-averages/2023/metoffice-obr-fluxtower_cardington_boundary-layer-met_20231231_01min_v1.nc.das) · [CF-1.8 time coordinates](https://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#time-coordinate)

The 730 development days allow at most 1,051,200 distinct minute cutoffs before quality, history and delayed-result exclusions. A 180-day grid allows 259,200, and 70,212 needs at least 49 days at full minute coverage. The calendar can accommodate both gates. Actual eligible dates, arrivals, repeated exact current states, opposing histories and both-class support remain unknown. Before acquisition, preregister a bounded file or variable-subset budget, the independent weather outcome and the support checks. Keep the 2024 candidate holdout and all existing seals closed, including Hartheim 2025. Observation payload reads were zero. Existing conditions and negative results are preserved.

日本語　CardingtonのCS125による1分視程を優先候補とする。開発730日とテスト候補366日の日別目録、開発両端のUTC区間・欠測・品質属性を確認した。暦上限は両基準を超えるが、実際の有効日数と支持は未確認。

简体中文　优先核查Cardington的CS125一分钟能见度。已核对730个开发日和366个候选测试日的文件目录，以及开发期两端的UTC区间与缺测和质量属性。日历容量满足两项门槛的可能性，实际有效天数及支持仍待验证。

🟢 [Done] The [Cardington development audit](R2_CARDINGTON_SUPPORT_AUDIT.md#v2-execution-result) passed UTC, coverage and overall class checks. Neither split met the registered opposing-history support gate at the exact current state. Preserve this negative support result, the initial transport-budget stop and the 2024 seal.

### MnDOT native detector-count screen

🟢 [Done] Prioritize the Minnesota DOT IRIS/Mayfly single-detector vehicle-count series as an independent candidate after the Cardington support failure. Screen native 30-second counts for one physical detector without aggregating lanes, rounding counts or selecting the detector on labels. A count is an integer from the instrument's vehicle detections, making exact repeated current values plausible. A later contract could compare rising and falling recent counts at the same exact count, weekday, hour and quarter-hour, with a binary outcome from the same detector in a fully observed future bin ending five minutes after cutoff. The cutoff is the right edge of the current bin. The binary threshold and strongest current-state control require a separate preregistration. Missing bins cannot become zero counts or negative outcomes. [MnDOT volume definition](https://data.dot.state.mn.us/datatools/dataextract.html) · [IRIS binned format](https://mnit-rtmc.github.io/iris/vehicle_detection.html#binned-data)

The native IRIS archive describes signed 8-bit counts, a missing sentinel of -1 and daily bins anchored at midnight. IRIS can also distribute longer reporting intervals across 30-second bins. Require historical configuration evidence of direct native 30-second reporting, a stable detector and lane identity, and the Mayfly JSON missing-value and clock contract before acquiring counts. Resolve the timestamp offset, day boundary and daylight-saving handling. The Mayfly documentation offers a counts endpoint keyed by district, detector and date, so development-only access is supported by design. Detector 363 is a documented API example and a metadata probe only. Its identity and coverage have yet to qualify. [IRIS archive and collection](https://mnit-rtmc.github.io/iris/vehicle_detection.html) · [Mayfly API](https://data.dot.state.mn.us/mayfly/) · [MnDOT archive technical report](https://cts-d10resmod-prd.oit.umn.edu/pdf/mndot-2020-31.pdf)

Use 2022 fit, 2023 confirmation and separate 2024 candidate holdout for capacity screening only. The metadata probes requested district date lists for 2022–2024 and detector lists for January 1, June 30 and December 31 in each development year. All nine requests ended in connection resets. A 2022 date-list probe on the other official host also reset. No roster was verified. On a complete 24-hour grid with at most one cutoff per minute, 180 days permit 259,200 positions and the 730-day development scenario permits 1,051,200 positions before losses. At full minute coverage 70,212 positions need at least 49 days, while the independent 180-valid-day requirement still applies. The grid can accommodate both gates. Neither detector-level coverage nor eligible counts, opposing histories or both-class support was established. [Primary API](https://data.dot.state.mn.us/mayfly/) · [Alternate official host](https://iris.dot.state.mn.us/mayfly/)

For comparison, Caltrans PeMS five-minute lane flow offers 210,240 positions over a hypothetical complete 730-day development grid. Its documentation distinguishes imputed lanes from observed lanes but also normalizes flows from partial samples. Confirm ten good native 30-second samples per selected lane interval and verify a dated station roster and access before considering acquisition. The public clearinghouse documents the raw feed but currently supplies no raw download links in that section. Prioritize MnDOT's detector/date route over this fallback. [Caltrans clearinghouse](https://pems.dot.ca.gov/?dnode=Clearinghouse) · [Caltrans normalization rules](https://cagov.github.io/caldata-mdsa-caltrans-pems/data/data-transform/)

⭕️ [Pending] Confirm a dated detector roster, native-bin provenance and clock semantics from public metadata before preregistering a bounded development-only audit. Observation payload requests were zero. Maintain all existing thresholds, the Cardington negative support finding, prior negative findings and all test seals.

日本語　MnDOTの単一検出器の30秒車両カウントを優先候補とする。整数の原観測と日付指定APIを確認。暦上は両基準に届き得るが、公開目録への接続が切断され、対象検出器の稼働・時刻・有効支持は未確認。

简体中文　优先核查MnDOT单检测器的30秒原始整数车流量及按日接口。日历容量可容纳两项门槛，但目录请求连接中断，检测器覆盖、时钟和有效支持仍待核实。

### MnDOT Mayfly detector provenance and clock follow-up

🟢 [Done] Reviewed the University of Minnesota Duluth getTraf manual, MnDOT's detector-health report, and public IRIS source at commit `8dbb5e78937211e632b90c1029b90dd256a78cab`. The manual's dated detector listing uses the same Mayfly endpoint and illustrates 2021 only. The linked legacy All Detector Report returned HTTP 404, and the Data Tools landing page and the documented HTTP Mayfly route timed out on direct probes. MnDOT's detector-health report describes daily snapshots of the live configuration taken by the research pipeline. It supplies no public 2022–2023 snapshot inventory. The reviewed Mayfly `/detectors` implementation accepts IDs from any of `.vlg`, `.vlog`, `.v30`, `.c30` and `.s30`. Even a positive listing establishes archive membership, with count-file availability, stable lane identity and valid bins still unverified. No 2022–2023 same-detector roster was established. [getTraf manual, §2.1](https://www.d.umn.edu/~tkwon/Download/getTraf_UserManual.pdf) · [MnDOT report, §3.3.1](https://cts-d10resmod-prd.oit.umn.edu/pdf/mndot-2020-02.pdf) · [Mayfly routes](https://github.com/mnit-rtmc/iris/blob/8dbb5e78937211e632b90c1029b90dd256a78cab/mayfly/src/routes.rs)

For an unfiltered request, the reviewed source prefers the detector's stored `.v30` and falls back to counting events in `.vlg` or `.vlog` if the member is missing. Both branches produce a JSON array without per-bin source labels. IRIS also documents allocation from longer reporting periods into 30-second bins. Historical controller and polling records or an independent provenance manifest would be needed to exclude this allocation. The stored count decoder interprets negative signed-byte values as missing and serializes them as JSON `null`, distinct from observed zero. The event path can also return `null` around gaps or resets, and the response builder returns 404 if no bin has a valid value. A 404 alone does not identify the reason for unavailability. These are findings about the reviewed source, with historical deployment equivalence unverified. [Vehicle detection and binned format](https://mnit-rtmc.github.io/iris/vehicle_detection.html#binned-data) · [Mayfly counts and binning](https://github.com/mnit-rtmc/iris/blob/8dbb5e78937211e632b90c1029b90dd256a78cab/mayfly/src/binned.rs) · [Mayfly lookups and responses](https://github.com/mnit-rtmc/iris/blob/8dbb5e78937211e632b90c1029b90dd256a78cab/mayfly/src/routes.rs)

The publisher documents a midnight-anchored archive. The reviewed event decoder uses the server's system zone and elapsed time since zoned midnight. Both the stored-bin path and the event bin iterator yield 2,880 thirty-second positions for a day. This fixed output size does not resolve how historical spring gaps or repeated autumn hours map into the array. The 2022–2023 deployment zone, rollover and DST treatment remain unverified. Even if the four US Central transition dates were excluded in a capacity scenario, 726 days would allow 1,045,440 positions at one cutoff per minute, and 2022 alone would allow 522,720 across 363 calendar dates. Both gates fit the hypothetical grid. Actual 180 eligible days, 70,212 usable arrivals and opposing-history and class support remain unestablished. [IRIS binned format](https://mnit-rtmc.github.io/iris/vehicle_detection.html#binned-data) · [IRIS event timestamps](https://github.com/mnit-rtmc/iris/blob/8dbb5e78937211e632b90c1029b90dd256a78cab/resin/src/event.rs)

⭕️ [Pending] Hold Mayfly acquisition until a dated count-specific roster, historical native sampling provenance and a reproducible clock contract are available. Prioritize another independent candidate with native discrete observations and stronger public evidence. No traffic payload requests or 2024 checks were made in this follow-up. Keep all existing thresholds, negative results and seals.

日本語　公開実装で負値とJSON null、実測由来を区別できない応答、固定2,880枠を確認した。対象年の同一検出器の収録日と時刻・按分の識別が未確定のため取得保留。

简体中文　公开实现确认负值映射为JSON null，响应不标识观测来源，每日固定2,880个时段。目标年份的同一检测器覆盖、时钟与分摊识别仍未确认，暂缓获取。

### NOAA Seattle verified six-minute water-level screen

🟢 [Done] Prioritize NOAA CO-OPS Seattle (9447130), an independent tide gauge, as a candidate for a separate delayed-outcome task. The official station inventory XML lists verified six-minute water level from 1995-06-01 00:00 through 2026-10-31 23:54 at the time of review. This is a product span. The XML does not enumerate valid dates or internal gaps. For a capacity scenario use 2022 fit, 2023 confirmation and 2024 as a separate sealed candidate holdout. The Data API supports station plus begin/end dates, GMT, metric units and a fixed datum, with up to one month per six-minute request. Development can be requested in 24 disjoint calendar-month batches. [Station inventory XML](https://opendap.co-ops.nos.noaa.gov/axis/webservices/datainventory/response.jsp?stationId=9447130&format=xml&Submit=Submit) · [CO-OPS Data API](https://api.tidesandcurrents.noaa.gov/api/prod/)

The sensor metadata currently lists Y1 microwave water level and U1 tsunami water level. NOAA specifications describe millimetre resolution for listed radar models and centered averaging at the six-minute mark. Documented integration lengths differ across specifications and sensor roles. The current sensor list does not establish the model, configuration, or primary/backup history for 2022–2023. Verify the applicable historical window before treating its right edge as a causal cutoff. Use the exact published metric level under one datum without additional rounding. The published measurement resolution makes exact repetition plausible. For a future water-level contract, compare rising and falling histories at that same level and clock context, with the outcome determined by a later measured interval. Fix the future horizon and class rule before observations. Include a tide-phase or astronomical tide prediction control to test whether history adds information beyond the known tidal cycle. [Seattle sensors](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/9447130/sensors.json) · [NOAA sensor measurement specifications](https://tidesandcurrents.noaa.gov/publications/CO-OPS_Measurement_SpecUpdated_4.pdf) · [NWLON project instructions](https://tidesandcurrents.noaa.gov/publications/Standing_Project_Instructions_for_Coastal_and_Great_Lakes_Water_Level_Stations_Updated_October_2013.pdf)

The verified API documents a separate inferred-value flag and flat, rate and limit flags. Its daily completeness documentation specifies 240 expected slots per day. In a future audit, compare timestamps against the explicit GMT grid, classify absent timestamps separately from present inferred/flagged values, and exclude absent, blank, invalid or unknown-quality observations from both outcome classes. The exact wire representation of present missing values and whether unflagged values can come from a backup sensor remain open. The existing native Kitchen ON timing and outcome gates remain in effect for that task. [NOAA response and completeness specification](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html)

At 240 slots/day, 180 calendar days allow 43,200 positions and cannot alone yield 70,212. The 365-day fit year allows 87,600 and the 730-day development grid allows 175,200 before exclusions. The target needs at least 293 full-grid days and about 40.1% of the two-year grid. These ceilings permit both gates across the proposed split, with actual eligible dates, arrivals, exact-current recurrence and opposing histories and classes unverified. NSW's published permanent traffic counts are hourly and allow only 17,520 slots over the same two-year example. [NSW permanent counts specification](https://opendata.transport.nsw.gov.au/dataset/nsw-roads-traffic-volume-counts-api)

⭕️ [Pending] Confirm Seattle's historical sensor configuration, measurement window, and missing-value representation through public specifications before preregistering acquisition. Observation payload requests were zero. All existing thresholds, negative results and test seals remain in force.

日本語　Seattleの検証済み6分水位を優先候補とする。開発2年の暦上限は175,200件。対象年の観測窓、欠測形式、実際の有効日数・支持は未確認。

简体中文　优先核查Seattle经验证的六分钟水位。两年开发期日历上限为175,200条，历史观测窗口、缺测格式及实际有效天数与支持仍待确认。

### Seattle historical sensor and provenance follow-up

🟢 [Done] The Seattle entry in CY 2015 project instructions concerns water temperature, benchmark stability and barometer calibration. It supplies no 2022–2023 water-level installation or switch dates. The public sensor metadata lists Y1 Microwave WL and U1 Tsunami WL without dated assignments for the verified product. NOAA's 2022 survey specification identifies eSite reports and maintenance forms as records of replacements and adjustments. No public Seattle eSite or dated primary/backup assignment and transition log for 2022–2023 was located in this review. The station product inventory establishes outer dates without establishing sensor continuity or day-level valid coverage. [Seattle CY2015 instructions, p. 132](https://tidesandcurrents.noaa.gov/publications/CY2015_Project_Instructions.pdf#page=132) · [Seattle sensors](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/9447130/sensors.json) · [2022 survey specification, §4.2.4.2](https://www.nauticalcharts.noaa.gov/publications/docs/standards-and-requirements/specs/HSSD_2022.pdf)

The 2013 NWLON instructions specify three-minute averages centered on each six-minute mark for primary and redundant platforms (nominally timestamp ±90 seconds). The December 2025 sensor table specifies a centered 360 one-second sample window for listed primary and backup coastal microwave radars (nominally timestamp ±180 seconds). The date/role/model mapping needed to select an applicable window for Seattle in 2022–2023 remains unresolved. GMT output avoids civil-time DST ambiguity. The tag is the nominal center under these specifications. A causal cutoff must use the applicable window end and keep subsequent outcome measurements strictly after that cutoff. Retrospective verified publication is separate from sensor observation time. [2013 standing instructions, §2.3](https://tidesandcurrents.noaa.gov/publications/Standing_Project_Instructions_for_Coastal_and_Great_Lakes_Water_Level_Stations_Updated_October_2013.pdf) · [December 2025 sensor specifications](https://tidesandcurrents.noaa.gov/publications/CO-OPS_Measurement_Spec.pdf) · [API clock selection](https://api.tidesandcurrents.noaa.gov/api/prod/#time_zone)

CO-OPS technical guidance describes possible gap handling with backup observations, interpolation, tide predictions or nearby station information. The public verified response exposes a binary inferred flag and QC flags but contains no per-row primary/backup sensor or method identifier. `I=0` establishes the published non-inferred flag status. It cannot establish primary-sensor identity. The API help labels `T` as an expected-level-limit flag, while the CO-OPS ERDDAP schema labels its `T` as temperature-difference tolerance. Keep endpoint-specific interpretations. Detect absent timestamps against the expected GMT grid. A documented wire marker for a present missing height was not established in the reviewed schemas. Keep missing timestamps, present missing heights and inferred values separate. [NOAA datum and processing guidance](https://prod.tidesandcurrents.noaa.gov/publications/tidal_datums_and_their_applications.pdf) · [Verified response help](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html) · [CO-OPS ERDDAP schema](https://opendap.co-ops.nos.noaa.gov/erddap/info/IOOS_SixMin_Verified_Water_Level/index.html)

⭕️ [Pending] Development-only monthly requests remain possible in principle. At 240 positions/day, 180 calendar days allow 43,200 positions and 730 days allow 175,200. At least 293 full-grid days are needed for 70,212 before eligibility losses. Actual 180 eligible days, 70,212 arrivals and exact-current, opposing-history and class support remain unverified. Hold Seattle acquisition pending dated sensor/window and provenance evidence. Prioritize a separate candidate with these fields documented. Observation payload requests were zero. Preserve prior negative results, existing criteria and all test seals, including Seattle 2024.

日本語　6分値の時刻は測定窓の中心。Seattleの対象年に適用した窓長、主・予備切替、欠測値の応答表現が未確認のため取得保留。

简体中文　六分钟时间戳为测量窗口中心。Seattle目标年份的实际窗口长度、主备切换和缺测编码仍未核实，暂缓获取。

### Kakioka definitive minute geomagnetic screen

🟢 [Done] Prioritize JMA Kakioka (KAK), an independent geomagnetic observatory. Screen the definitive digital one-minute horizontal intensity `H` under DOI `10.48682/186bd.3f000`. The station metadata documents fluxgate vector and Overhauser scalar instrumentation, one-second sampling and native published H resolution of 0.1 nT. Preserve the published H value exactly. This finite-resolution measurement can recur without analytical rounding. The product is edited and converted to absolute values, so it represents calibrated sensor observations with retrospective processing. Actual same-state and opposing-history support remain unknown. [Kakioka product metadata](https://www.kakioka-jma.go.jp/obsdata/metadata/en/products/kak_geomag_1-min) · [JMA processing levels](https://www.kakioka-jma.go.jp/publ/journal_DB/en/obsdata/data_plot_en.html)

The metadata documents a one-minute average over seconds 00:30–01:29 around the nominal minute. The March 2023 station technical paper describes the operational arithmetic mean of sixty one-second readings and evaluates Gaussian filtering as a proposed change. For a candidate audit verify the applicable dated regime and use the end of the UTC window as the earliest physical cutoff. A nominal 00:00 row can include samples from the preceding UTC date, so enforce split boundaries on the whole measurement window. Definitive publication is retrospective. Before any comparison establish whether calibration and edits permit the intended causal interpretation. The IAGA-2002 specification assigns 99999.00 to missing and 88888.00 to an unobserved element. Treat both and absent timestamps as unavailable. Public evidence does not establish how KAK handles partially missing one-second windows or marks any substituted or interpolated minutes in the target years. [Kakioka technical report](https://www.kakioka-jma.go.jp/publ/journal_DB/pdf_files/technical_report_of_KMO_23_01.pdf) · [IAGA-2002 data format](https://tech-man.intermagnet.org/latest/appendices/dataformats.html)

JMA's definitive product inventory spans the proposed 2022 fit, 2023 confirmation and 2024 candidate holdout. Its data request form allows start/end month selection for up to one year and asks for email and purpose. Two separately bounded requests can select development only in principle. No form was submitted. The inventory is a product-level range and leaves daily completeness and instrument-specific outages unknown. At one cutoff per minute, 180 calendar days allow 259,200 positions, 2022 alone allows 525,600 and development allows 1,051,200 before window, history and delayed outcome exclusions. The 70,212 target needs 49 full-grid days at minimum. Both gates fit the grid, with actual eligible days, counts and both-class support unverified. As a cadence comparison, GFZ's three-hour Kp has 28 values but offers only 5,840 positions over the same 730 days. [JMA definitive inventory](https://www.kakioka-jma.go.jp/cgi-bin/plot/plotSetNN.pl) · [Kakioka order form](https://www.kakioka-jma.go.jp/obsdata/metadata/en/orders/new/kak_geomag_1-min) · [Kp cadence and scale](https://isgi.unistra.fr/indices_kp.php)

⭕️ [Pending] Confirm the dated aggregation and substitution rules, then preregister a bounded development acquisition and a separate delayed geomagnetic outcome. Compare same exact current H with differing recent histories and preregister a strong clock-aware current-state control before assessing incremental history support. Preserve the original task rules, prior negative results and all test seals. Observation payload requests were zero.

日本語　柿岡の確定1分地磁気Hを優先候補とする。0.1 nT分解能、平均化窓、欠測コード、開発期間の分離を確認した。部分欠測・補完の扱いと実際の支持は未確認。

简体中文　优先核查柿冈的确定版一分钟地磁水平分量H。已确认0.1 nT分辨率、平均窗口、缺测代码和开发期分离方式。部分缺测、补值规则及实际支持仍待核实。

### Kakioka partial-window follow-up and USCRN Tucson priority

🟢 [Done] Kakioka's March 2023 technical report describes the operational arithmetic mean of sixty one-second values and studies Gaussian filtering as a possible change. The definitive product metadata specifies 00:30–01:29 around the tagged minute, corresponding to UTC t−30 s through t+29 s on the one-second grid. These sources support that nominal 2022–2023 measurement regime. A predictor must wait for the window to finish and exclude split-crossing windows. The reviewed sources provide no dated change log for all 24 months. [Kakioka technical report](https://www.kakioka-jma.go.jp/publ/journal_DB/pdf_files/technical_report_of_KMO_23_01.pdf) · [Product metadata](https://www.kakioka-jma.go.jp/obsdata/metadata/en/products/kak_geomag_1-min)

JMA's distribution service explicitly says definitive data undergo baseline correction, spike removal and gap filling where possible. IAGA-2002 identifies missing and unobserved elements, with no standard per-row flag for replacement or counts of contributing seconds. The reviewed Kakioka sources did not identify a partial-window acceptance rule, a per-minute fill flag or a dated edit log for H. A numeric definitive value alone therefore cannot establish an entirely observed window. The two year-bounded development requests remain possible in principle. At one cutoff/minute, the ceilings are 259,200 over 180 calendar days and 1,051,200 over 730 days. Both gates fit the grid, with 180 eligible days, 70,212 usable arrivals and support unverified. Hold acquisition. [JMA distribution notes](https://www.kakioka-jma.go.jp/obsdata/metadata/?locale=en) · [IAGA-2002 format](https://tech-man.intermagnet.org/latest/appendices/dataformats.html)

🟠 [Next] Prioritize USCRN Tucson 11 W five-minute wind speed as a separate task candidate. NOAA documents a 1.5 m anemometer and data-logger averaging of two-second readings. Its fixed-width product identifies the UTC end of the preceding five-minute window, a wind-specific QC flag (0 good, 1 overflow, 3 erroneous), and a numeric field-width-dependent missing sentinel. Preserve the finite-resolution wind value as published. A delayed wind outcome and exact-current history contrast would need their own preregistration. Verify the station's dated measurement regime, wind field precision and exact sentinel, partial-window and substitution rules before requesting data. [USCRN measurements](https://www.ncei.noaa.gov/access/crn/measurements.html) · [Five-minute product specification](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/readme.txt)

The official listings show one Tucson 11 W file for each of 2022 and 2023 (14,191,200 bytes each) and a separate 2024 file (14,230,080 bytes). Use 2022 fit, 2023 confirmation and 2024 sealed for capacity screening. The two annual development files can be selected separately from 2024. Verify UTC year edges under a future contract. At 288 slots/day, 180 days permit 51,840, 365 days permit 105,120 and the two-year grid permits 210,240. At least 244 complete calendar days are needed for 70,212 slots before exclusions. The catalogue and byte sizes do not establish valid wind coverage or class/history support. As a second candidate, NEON tipping-bucket minutes have native discrete tips, but NEON explicitly documents that no-tip intervals cannot distinguish dry conditions from missing observations. [2022 inventory](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/2022/) · [2023 inventory](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/2023/) · [2024 inventory](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/2024/) · [NEON tipping-bucket algorithm, §4.2](https://data.neonscience.org/documents/10179/11204/NEON.DOC.000816vD/6556f6e8-4b61-84a5-668d-d35bfce63120?download=true&version=1.0)

No observation payload was requested or used. Preserve the existing timing and support gates, prior negative results and all seals, including 2024. Kakioka remains held.

日本語　柿岡の60秒平均とUTC窓を確認。部分欠測・補完を分値ごとに識別できないため取得保留。UTC終了時刻と風速の品質フラグを公開するUSCRN Tucsonを次候補とする。

简体中文　已核实柿冈的60秒平均及UTC窗口。各分钟的部分缺测及补值无法识别，暂缓获取。优先核查公开UTC窗口结束时间及风速质量标志的USCRN Tucson。

### Tucson wind provenance follow-up and ARM tower priority

🟢 [Done] NOAA HOMR identifies Tucson 11 W as WBAN 53131, station-history ID 30014656 and platform USCRN. The public station record provides identifiers and location metadata without a dated wind instrument list. The station-specific ISIS page returned HTTP 503 when checked. NOAA identifies the network wind instrument as a Met One 014A at approximately 1.5 m and describes a five-minute average of two-second readings. This does not establish the Tucson serial number, replacement dates or uninterrupted operation in 2022–2023. [Tucson HOMR metadata](https://www.ncei.noaa.gov/access/homr/services/station/30014656) · [Tucson ISIS record](https://www.ncei.noaa.gov/access/isis/station.htm?stationid=1011) · [USCRN measurements](https://www.ncei.noaa.gov/access/crn/measurements.html)

The Subhourly01 specification puts the window end at the printed UTC minute: 04:20 covers just after 04:15 through 04:20, and 00:00 ends the previous day's final window. `WIND_1_5` is in m/s in a six-character field; `WIND_FLAG` is 0 for good, 1 for overflow and 3 for erroneous data. The README defines numeric missing sentinels by field format but leaves the wind decimal places and exact literal unspecified. The legacy design document specifies 1 m/s resolution and accuracy of ±1 m/s or ±2%, whichever is greater, for its hourly reporting design. Do not transfer those numbers to the target five-minute export. The reviewed public wind fields do not include contributing-sample counts or a replacement/source flag. A good flag cannot establish that all nominal two-second samples contributed or that no substitution occurred. The actual partial-window acceptance and substitution rules remain unresolved. [Five-minute format and QC](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/readme.txt) · [Legacy wind design §3.2.6](https://www.ncei.noaa.gov/pub/data/uscrn/documentation/program/X040_d0.pdf)

The listed 2022 and 2023 annual files remain separately selectable. At 288 slots/day, 180 calendar days allow 51,840, 2022 allows 105,120 and the combined 730-day grid allows 210,240. At least 244 complete days are needed for 70,212 before exclusions. These ceilings allow both gates, with actual valid days, arrivals and same-current history/class support unknown. Hold Tucson acquisition. [2022 inventory](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/2022/) · [2023 inventory](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/2023/)

🟠 [Next] Prioritize the independent ARM Southern Great Plains Central Facility tower stream `sgptowermetC1.b1` for a single-height, single-channel wind screen. This is a distinct instrument stream from the prior E13 visibility candidate. ARM documents its April 2019 start and a FY2025 Q3 inventory line with 1,440 expected daily samples and zero missing stream days. The Oct 2024–Mar 2025 calendar scenario permits 262,080 minute cutoffs over 182 days. Stream completeness gives no wind-specific coverage or provenance guarantee. Verify a dated daily manifest, the selected channel's published precision, UTC window, instrument continuity, sample coverage and replacement rules before acquisition. ARM historical ordering can select dated daily files. No observation files or 2024 Tucson test payloads were opened. Existing conditions, negative results and seals remain in force. [ARM stream history](https://www.osti.gov/servlets/purl/1804448) · [ARM completeness report](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q3/qtr_report_sgp_2025_3_open.html) · [ARM file ordering](https://armlive.svcs.arm.gov/)

日本語　TucsonのUTC終了時刻とQCは確認済み。対象年の機器履歴、風速欄の精度、部分欠測・代替の識別が未確認のため取得を保留し、ARM中央施設のタワー風速を次候補とする。

简体中文　已核实Tucson的UTC窗口结束时间及质控标志。目标年份的仪器履历、风速字段精度及部分缺测与替代规则仍未确认，暂缓获取并优先核查ARM中央设施塔架风速。

### ARM SGP TOWERMET wind channel audit

🟢 [Done] Correct the prior assumption that `sgptowermetC1.b1` supplies wind. ARM's published 2021-04-14 header (DOE/SC-ARM-TR-128 Appendix A, pp. A.29–A.41) lists temperature, relative humidity and vapor pressure at 25 and 60 m on the southeast and west sides, plus logger and location fields. It lists no wind variable. The tower handbook's SGP elevator description also identifies temperature and humidity instruments. A 2026 study cites TOWERMET for temperature and the separate CO2FLXWIND product for wind. No target-period source establishes a wind variable in the requested datastream, so no single-height wind series can be selected from it. [Published TOWERMET header](https://www.osti.gov/servlets/purl/1804448) · [Tower handbook, §7.1.2](https://arm.gov/publications/tech_reports/handbooks/twr_handbook.pdf) · [Study data availability](https://doi.org/10.1029/2026JD047976)

For 2024-10-01 through 2025-03-31, the public FY2025 Q1 and Q2 reports list 1,440 expected daily samples, monthly completeness rounded to 1.00 and zero missing stream days. They do not enumerate filenames. The dated ARM Live metadata query without credentials returned HTTP 400. The documented filename service requires a user ID and token, and ARM provides separate ordering for historical files. No complete 182-day filename roster was verified. [FY2025 Q1](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q1/qtr_report_sgp_2025_1.html) · [FY2025 Q2](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q2/qtr_report_sgp_2025_2_open.html) · [ARM Live file queries](https://armlive.svcs.arm.gov/)

The published TOWERMET example declares a UTC time axis and bounds of 0 and +60 seconds relative to its time coordinate. Its temperature and humidity QC and missing-value declarations apply to those named variables. No wind-specific measurement window, instrument continuity, precision, QC, partial-sample handling or substitution rules can be verified for this stream. The 182-day calendar permits 262,080 one-minute positions before exclusions, with just two calendar days above the 180-day gate. That ceiling applies to the time grid and provides no evidence of eligible wind days or 70,212 wind arrivals. Close this wind candidate. [Published header](https://www.osti.gov/servlets/purl/1804448)

🟠 [Next] Screen the separate ARM CO2FLXWIND product (DOI 10.5439/1365398) for a single-height wind-speed channel. The published study cites 60 m wind from this product; verify its native cadence, dated file roster, UTC bounds, instrument and processing provenance, quality and precision before making a capacity decision. No observation payload requests were made in this audit. Keep existing conditions, negative results and all test seals. [CO2FLXWIND dataset citation](https://doi.org/10.5439/1365398) · [Study data availability](https://doi.org/10.1029/2026JD047976)

日本語　指定ストリームの公開ヘッダーに風速欄がなく、期間集計から風速の有効日数や件数は判断できない。風速は別製品CO2FLXWINDを次候補とする。

简体中文　指定数据流的公开文件头未列风速，完整率汇总无法确定风速的有效天数或条数。后续核查独立产品CO2FLXWIND。

### ARM C1 60 m CO2FLXWIND timing and coverage audit

🟢 [Done] Screened the 60 m channel only for the existing 2024-10-01 through 2025-03-31 development scenario (182 calendar dates). The ARM completeness report identifies high-frequency `sgpco2flxwind60mC1.a1` at 864,000 expected samples per day (10 Hz nominal) and aggregate `sgpco2flxwindC1.b1` at 48 rows per day. The public quality metadata names `u_wind`, `v_wind` and `w_wind` in a1 and `wind_speed_60m`, `qc_wind_speed_60m` and `time_bounds` in b1. Keep the single-height b1 scalar series distinct from the a1 vector components. [ARM completeness report](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2024_Q3/qtr_report_sgp_2024_3_open.html) · [a1 quality reports](https://dqr-web-service.arm.gov/dqr_full/sgpco2flxwind60mC1.a1/20241001/20250331/missing,incorrect,suspect) · [b1 quality reports](https://dqr-web-service.arm.gov/dqr_full/sgpco2flxwindC1.b1/20241001/20250331/missing,incorrect,suspect)

The reviewed FY2025 Q1 and Q2 tables did not list these datastreams. The unauthenticated, date-bounded ARM Live filename query for a1 returned HTTP 400. ARM documents authenticated date-bounded filename queries and archive ordering, permitting a development-only selection in principle. No public daily manifest or development byte budget was verified. DQR D250110.2 records no a1 data collected from 2025-01-04 23:45:01 through 2025-01-06 15:44:59, including all of January 5. The b1 query also reports an October acquisition failure. These incidents establish known gaps, with eligible days and sample completeness unresolved. [FY2025 Q1 table](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q1/qtr_report_sgp_2025_1.html) · [FY2025 Q2 table](https://site-completeness-ui.svcs.arm.gov/Metrics/FY2025_Q2/qtr_report_sgp_2025_2_open.html) · [ARM filename and ordering interface](https://armlive.svcs.arm.gov/)

ARM's instrument paper identifies the Gill R3-50 sonic anemometer for the tower flux streams and documents start-labelled half-hour timestamps for CO2FLX outputs. Gill specifies 0.01 m/s instrument resolution and speed accuracy below 1% under its stated conditions. The reviewed sources leave the target-period 60 m instrument serial and replacement history, b1 published precision, per-bit wind QC meanings, exact UTC bounds and alignment for this stream, and a1 timestamp/sample semantics unverified. Resolve those from stream-specific metadata before using any right-bound cutoff. The public reports show complete outages, with no established per-window count of contributing samples, missing-value encoding or partial-window/substitution rule for this audit. Instrument specifications cannot supply those fields. [ARM instrument paper, §§3.3–3.5 and C4](https://essd.copernicus.org/articles/17/5007/2025/essd-17-5007-2025.html) · [Gill datasheet](https://gillinstruments.com/wp-content/uploads/2022/08/1210-0012-R3-50-Iss-3-Datasheet.pdf)

⭕️ [Pending] At 48 cutoffs/day, b1 permits at most 8,736 arrivals over development, below 70,212 even before losses. It needs at least 1,463 full-grid days at that cadence. For a1, a calendar comparison at one cutoff per minute permits up to 262,080 positions before exclusions, or 260,640 after excluding the known fully missing date. This arithmetic does not authorize converting 10 Hz rows into eligible arrivals or creating a scalar wind product. The 180-day requirement has at most one date of headroom after that known outage. Actual eligible days, arrivals, recurrence, histories and both classes remain unverified. Hold acquisition. Next verify a1's dated manifest and stream schema or prioritize an independent stream with explicit coverage and provenance. No observation payload was requested. Preserve all criteria, prior negative results and test seals.

日本語　公開資料で60 mの10 Hz系列と30分風速を区別した。30分値は件数不足。高頻度系列は日別目録、時刻と品質の契約が未確定のため取得保留。

简体中文　已区分60米10 Hz分量与30分钟风速。30分钟产品容量不足，高频数据的逐日目录、时间和质量规则仍待核实，暂缓获取。

### ARM 10 Hz alternate inventory and Kloten priority

🟢 [Done] Checked alternate metadata routes for `sgpco2flxwind60mC1.a1` for 2024-10-01 through 2025-03-31. ARM's public GUC sitemap responded, with no CO2FLXWIND entry found. The corresponding product XML path returned HTTP 404. OSTI and DataCite describe DOI 10.5439/1365398 as the merged 4, 25 and 60 m wind product. Those records yielded neither an a1 daily manifest nor a stream-specific schema. ARM's published instrument paper distinguishes the high-frequency measurements from the processed half-hour products and documents an archive request route for raw data. The half-hour timestamp convention cannot be applied to the a1 rows. The reviewed public sources still leave a1 UTC sample timing, internal missing-value encoding and substitution rules unverified. The prior ARM Live filename query returned HTTP 400 without credentials. [ARM public metadata index](https://adc.arm.gov/metadata/guc/sitemap.xml) · [OSTI bibliographic record](https://www.osti.gov/biblio/1365398) · [DataCite metadata](https://api.datacite.org/dois/10.5439/1365398) · [ARM instrument paper, Appendix C4](https://essd.copernicus.org/articles/17/5007/2025/essd-17-5007-2025.html#appendixc4)

DQR D250110.2 documents no data from 2025-01-04 23:45:01 to 2025-01-06 15:44:59, covering one full date and parts of two others. Excluding only the fully missing date gives a loose upper bound of 181 potentially eligible dates and 260,640 positions at one cutoff per minute, before excluding partial outages or incomplete history and outcome windows. The 70,212 threshold fits that ceiling, but the 180-day requirement has at most one date of headroom. The report does not enumerate all valid days or certify partial windows. The native 30-minute scalar alternative remains capped at 8,736. Hold ARM acquisition and preserve both prior findings. [ARM outage report query](https://dqr-web-service.arm.gov/dqr_full/sgpco2flxwind60mC1.a1/20241001/20250331/missing,incorrect,suspect)

🟠 [Next] Prioritize MeteoSwiss Zürich/Kloten (KLO) scalar ten-minute mean wind `fkl010z0`. The official station-parameter inventory dates this field from 2009-08-24 15:10, with no end date listed. The parameter dictionary specifies one decimal place in m/s. Exact comparison can use the publisher's native precision. MeteoSwiss identifies the timestamp as the UTC window end and empty fields as missing. Its quality guide describes plausibility checks, with per-value correction or substitution provenance and dated instrument continuity still unverified. The STAC item lists separate ten-minute 2010–2019 and 2020–2029 assets. For capacity screening, select the former as development (2010–2014 fit, 2015–2019 confirmation) and keep the latter closed as a separate candidate holdout asset. At 144 positions/day, 180 days allow 25,920, the 3,652-day development decade allows 525,888, and 70,212 needs at least 488 full days before exclusions. These are calendar bounds. Actual eligible days, arrivals and exact-current history/class support remain unverified. Verify provenance before preregistering a bounded acquisition. [KLO STAC item](https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/klo) · [Parameter coverage metadata](https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_datainventory.csv) · [Parameter dictionary](https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_parameters.csv) · [UTC and missing values](https://opendatadocs.meteoswiss.ch/general/download) · [Quality guidance](https://opendatadocs.meteoswiss.ch/general/faq)

No observation payloads were requested. Existing criteria, prior negative results and all sealed test periods remain in force.

日本語　ARMの別経路でも対象日別目録と10 Hzの時刻・欠測仕様は未確認。停電を含む日程には最大1日の余裕しかない。次候補は年代別に取得できるKlotenの10分風速。

简体中文　ARM替代公开渠道仍未确认逐日目录及10 Hz时间和缺测规则。扣除整日停电后最多只余一天缓冲。优先核查按年代分档的Kloten十分钟风速。

### Kloten provenance follow-up and Falkenberg priority

🟢 [Done] MeteoSwiss's KLO inventory dates scalar wind `fkl010z0` from August 2009 and lists it at 0.1 m/s resolution. The 2010 annual report corroborates station-level scalar-wind publication. Neither source provides 2010–2019 anemometer model, serial, siting and replacement chronology. A public OSCAR API lookup for WIGOS 0-20000-0-06670 returned HTTP 404. Instrument continuity remains unverified. [Kloten parameter inventory](https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_datainventory.csv) · [2010 annual report](https://www.meteoschweiz.admin.ch/assets/weather-archive/annalen-2010.pdf)

The documented UTC timestamp marks the end of each ten-minute interval. An empty field denotes a missing value; a wholly empty parameter column can indicate an unmeasured parameter. The public station CSV schema lists station, reference timestamp and parameter values. It does not document a per-value flag distinguishing measured, corrected or substituted wind. The quality FAQ documents automated and manual plausibility checks. The climate normals explain that corrections and interpolation are used for that separate product, which does not establish whether or when individual KLO OGD wind values were filled. The reviewed materials also leave partial-window acceptance unresolved. Hold acquisition. [MeteoSwiss download and missing rules](https://opendatadocs.meteoswiss.ch/general/download) · [Station CSV schema](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a1-automatic-weather-stations) · [Quality FAQ](https://opendatadocs.meteoswiss.ch/general/faq) · [Climate normals methodology](https://www.nodc.noaa.gov/archive/arc0216/0253808/3.3/data/0-data/documents/Explanatory_Information_Region6.pdf)

Separate decade assets still permit development-only retrieval in principle. The 3,652-day grid permits 525,888 positions at one per ten minutes. A 180-day grid permits 25,920, and 70,212 requires at least 488 days before exclusions. The decade can accommodate both gates, with actual eligible days, arrivals and history/class support unknown. Keep the 2020s KLO asset sealed. [KLO asset inventory](https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/klo)

🟠 [Next] Prioritize the independent DWD Falkenberg tower SAMD level-1 product `sups_rao_mett00_l1_any`. Select the 10 m `wspeed` channel for screening, since the archive describes measured wind direction at that height in its rule for selecting representative speed from the tower booms. The archive documents 1 Hz sampling and a ten-minute mean labelled at interval end. A public DAS for the first 2013 file declares Gregorian epoch seconds with `time_bnds`, a wind sentinel of −999.0 and wind-specific flags 0 undefined, 1 missing, 2 bad, 3 dubious, 4 interpolated and 5 good. It does not identify the active boom for each interval or establish native decimal precision, a dated replacement history or partial-sample rules. Verify these and the timestamp grid before a bounded acquisition contract. The catalogue specifies non-commercial use. [DWD provider documentation](https://www.geo.uni-hamburg.de/service/icdc/data/atmosphere/samd-ltl-datasets/samd-lt-rao/sups-rao-mett00-l1-any.html)

The THREDDS XML catalogues list 365 distinct expected daily filename dates in each of 2013, 2014 and 2017. For capacity screening use 2013 fit, 2014 confirmation and 2017 as a separate sealed candidate holdout. Daily file selection permits development-only retrieval in principle. At 144 positions/day the 730-day development ceiling is 105,120, with actual eligible days and 70,212 usable arrivals still unverified. The channel's recurrence and opposing-history/class support require separate development evidence. Observation payload requests were zero. Preserve all existing gates, negative results and test seals. [2013 inventory](https://icdc.cen.uni-hamburg.de/thredds/catalog/ftpthredds/samd/data/mett/00/any/l1/sups/rao/2013/catalog.xml) · [2014 inventory](https://icdc.cen.uni-hamburg.de/thredds/catalog/ftpthredds/samd/data/mett/00/any/l1/sups/rao/2014/catalog.xml) · [2017 inventory](https://icdc.cen.uni-hamburg.de/thredds/catalog/ftpthredds/samd/data/mett/00/any/l1/sups/rao/2017/catalog.xml)

日本語　KlotenはUTC区間終了と空欄欠測を確認したが、機器履歴・値の由来が未確定のため保留。風速の補間を明示するFalkenbergを次候補とする。

简体中文　Kloten已确认UTC窗口结束时间及空字段缺测，仪器履历与数值来源仍未核实。优先核查明确标记插值的Falkenberg风速。

### Falkenberg 10 m provenance follow-up and Hamburg priority

🟢 [Done] The SAMD product describes selection of the representative 10 m speed from three boom anemometers according to measured wind direction. The site study explains that the preferred boom minimizes tower-induced flow distortion. Neither source establishes the exact 2013–2014 sector boundaries, tie and failed-sensor handling, or a per-row boom identifier. The SAMD catalogue gives a Thies cup anemometer model string (4.33303.22.000); the later campaign metadata gives 4.3303.22.000. The later product and manufacturer documentation do not resolve the earlier identifier or provide dated serial or replacement records. The manufacturer's 0.05 m wind-run pulse resolution for 4.3303.22.000 is an instrument specification. The export's wind-speed increment remains unknown. [SAMD selection and instrument](https://www.geo.uni-hamburg.de/service/icdc/data/atmosphere/samd-ltl-datasets/samd-lt-rao/sups-rao-mett00-l1-any.html) · [Site study](https://doi.org/10.1080/16000870.2020.1804294) · [Later campaign metadata](https://www.fdr.uni-hamburg.de/record/14516) · [Thies manual](https://www.thiesclima.com/db/dnl/4.3303.xx.x0x_Wind_Transmitter-classic_frequency_eng.pdf)

Compared only the public OPeNDAP DAS for January 1 and December 31 in each development year. All four declare Gregorian epoch seconds, `time_bnds`, Float32 wind in m/s, the −999.0 sentinel and `wspeed_flag`. Under CF the unspecified offset is zero. The provider documents 1 Hz sampling and ten-minute means labelled at interval end, yielding the nominal UTC window from t−600 s to t. Actual coordinate and bounds arrays were left unopened. Flag 1 identifies missing, 4 interpolated and 5 good, with 0 undefined, 2 bad and 3 dubious. None of these declarations provides the number of contributing seconds, the minimum coverage rule or the identity of the contributing boom. Treat interval interpolation and choice of a different sensor as distinct provenance questions. [Provider timing and QC](https://www.geo.uni-hamburg.de/service/icdc/data/atmosphere/samd-ltl-datasets/samd-lt-rao/sups-rao-mett00-l1-any.html) · [First development day DAS](https://icdc.cen.uni-hamburg.de/thredds/dodsC/ftpthredds/samd/data/mett/00/any/l1/sups/rao/2013/sups_rao_mett00_l1_any_v00_20130101000000.nc.das) · [Last development day DAS](https://icdc.cen.uni-hamburg.de/thredds/dodsC/ftpthredds/samd/data/mett/00/any/l1/sups/rao/2014/sups_rao_mett00_l1_any_v00_20141231000000.nc.das)

The previous listing check establishes 730 selectable daily files. At 144 positions per day the two years allow up to 105,120 before exclusions, and 180 calendar days allow 25,920. The 70,212 threshold requires at least 488 complete dates at that cadence before exclusions, or about 66.8% of the development grid. Actual 180 eligible days, usable arrivals and exact-current history/class support remain unknown. Hold Falkenberg acquisition pending historical instrument and partial-window evidence. Retain the 2017 seal.

🟠 [Next] Prioritize a device-specific Hamburg Weather Mast minute wind export as a separate candidate. Its provider documents sensor-specific export names, fixed UTC+1 throughout the year and original timestamps at window end. Its public specification also identifies the merged 10 m `FF010` series and wind cleaning procedures including single-value interpolation. Verify whether the provider can supply a dated single-device export with interpolation distinguishable and with separate development dates. Minute records are available by request. The public ICDC route is hourly or daily. For a hypothetical two-year minute split, 730 calendar days would allow 1,051,200 slots. Actual dated coverage and native precision remain unknown. No request to the provider or observation payload request was made. Preserve prior negative results, existing criteria and all test seals. [Hamburg export specification, §§1.1–1.2](https://wettermast.uni-hamburg.de/Downloads/Wettermast_Datenbeschreibung.pdf) · [Hamburg archive access](https://www.cen.uni-hamburg.de/en/icdc/data/atmosphere/weathermast-hamburg.html)

日本語　Falkenbergの代表値選択と補間フラグを確認。対象年の機器履歴、区間内の部分欠測、配信分解能が未確認のため取得保留。次候補は機器別Hamburg 1分風速。

简体中文　已核实Falkenberg代表值选择原则与插值标志。仪器历史、区间部分缺测及发布分辨率仍待核实，暂缓获取。优先核查Hamburg单仪器一分钟风速。


### Hamburg Weather Mast minute wind provenance

🟢 [Done] Screened the Billwerder 10 m mast using provider documents only. The archive describes recording since March 1995. The April 2015 field list identifies `MIN_FF010` as 10 m cup-anemometer speed. The generic `FF010` combines old and new sonics. The same list describes the `SONIC010` turbulence group at five-minute cadence, so the generic one-minute archive description does not establish the cadence of every 10 m field. No public date-by-device inventory, serial/replacement log or dated outage ledger was identified for a nominated series. [Field list](https://wettermast.uni-hamburg.de/Downloads/Kurzelliste_Wettermast.pdf) · [Archive description](https://wettermast.uni-hamburg.de/frame.php?doc=Daten.htm)

For an original one-minute value, the timestamp labels window end and is fixed UTC+01:00 year-round. Subtract one hour to obtain UTC end and another minute to obtain UTC start. Standard ASCII missing readings use `99999`, with blank fields or lines in some formats. Database export preserves available decimal places but does not establish the native step for the selected field. The wind cleaning specification includes deletion, interpolation of isolated gaps and clipping. A missing sentinel does not identify an already filled or corrected value. Device-specific daily formats are described, but the public documents do not establish a dated export with per-window source, correction and sample completeness for the selected speed. [Export specification, §§1.1–1.2 and 2.1](https://wettermast.uni-hamburg.de/Downloads/Wettermast_Datenbeschreibung.pdf)

At one minute, 180 calendar days offer at most 259,200 slots. The 70,212 target alone requires at least 49 full date equivalents and about 27.1% of the 180-day grid before exclusions. This is a ceiling only. Neither 180 eligible days nor arrival, repeated-current, history or two-class support is established. Minute data require a provider request, and the ICDC route describes hourly and daily summaries. The documented export format supports date bounds in principle, but public evidence does not confirm availability of a single-instrument, development-only slice with the required provenance. [Provider access conditions](https://wettermast.uni-hamburg.de/frame.php?doc=Daten.htm) · [ICDC access and resolution](https://www.cen.uni-hamburg.de/icdc/data/atmosphere/weathermast-hamburg.html)

⭕️ [Pending] Hold Hamburg acquisition. No provider contact, observation payload, learning or scoring was used. Preserve all gates, prior negative results and existing test seals, including Falkenberg 2017. Prioritize another independent archive with date-selectable development files and dated instrument and window quality metadata.

日本語　Hamburgの1分値のUTC窓と欠測形式は確認できた。単一機器の対象日と区間別の補間・部分欠測を確認できず、取得は保留。

简体中文　已确认Hamburg原始分钟值的UTC窗口与缺测编码。尚无单仪器覆盖日期以及逐窗口插值和部分缺测证据，暂缓获取。


### SURFRAD and BSRN alternatives to Hamburg

🟢 [Done] Screened two archives using public documentation and catalogue pages. NOAA SURFRAD Table Mountain lists an RM Young tower wind monitor. NOAA documents UTC daily release files and one-minute means of one-second meteorological samples since 2009. The 2019 station directory did not resolve through the public routes checked, so daily coverage was not established. The station description and NOAA issue log do not establish dated wind-monitor serial continuity, wind-window timestamp alignment, or wind-specific identification of partial sampling and filled values. The issue log documents a historical time correction, underscoring the need for window evidence specific to the proposed development interval. [Station](https://gml.noaa.gov/grad/surfrad/tablemt.html) · [NOAA acquisition and sampling metadata](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00540) · [Issue log](https://gml.noaa.gov/grad/surfrad/problems.html)

Prioritize the independent NASA Langley Research Center BSRN station in Hampton, Virginia. Restrict the candidate to the published short-wave downward irradiance (SWD) channel of the physical pyranometer. The PANGAEA series lists separate objects for all 12 months of 2019 and all 12 months of 2020. Use 2019 as the proposed development window and keep 2020 closed. Month-specific objects make development-only retrieval possible at month granularity. January and April metadata both identify Kipp & Zonen CM22 serial 040100. Two matching months do not establish deployment continuity or exchange dates for the full year. [Series catalogue](https://doi.pangaea.de/10.1594/PANGAEA.971610) · [January](https://doi.pangaea.de/10.1594/PANGAEA.898660) · [April](https://doi.pangaea.de/10.1594/PANGAEA.901325)

BSRN specifies 1 Hz sampling and one-minute radiation statistics. The LR0100 format documents missing-value codes and reported precision, but its minute radiation fields do not include a contributing sample count or an explicit per-window interpolation/source flag. The catalogue timestamps do not by themselves establish the exact UTC interval alignment of the Langley instrument. Verify station-specific alignment, dated deployment and maintenance, and a rule to exclude incomplete, corrected or substituted windows before authorizing acquisition. Keep the physical-pyranometer channel distinct from any component-sum irradiance. [Sampling standard](https://epic.awi.de/id/eprint/45991/1/McArthur.pdf#page=20) · [LR0100 format](https://bsrn.awi.de/fileadmin/user_upload/bsrn.awi.de/Publications/gcos-174.pdf#page=22)

The proposed 365-day development grid contains at most 525,600 one-minute slots, and 180 calendar days contain at most 259,200. The 70,212 arrival target needs at least 49 complete-date equivalents at one minute before exclusions. The cadence is feasible, but 180 eligible days and 70,212 eligible arrivals are unverified. Exact-current recurrence, differing histories and support for both delayed-outcome classes remain open. No thresholds or current-state conditions were changed. No observation payload was retrieved and all existing negative results and test seals remain in force.

日本語　Langleyは2019年の12か月を個別取得できる目録と一部月の機器番号を確認。UTC窓の端点、機器の連続性、部分欠測・補間の識別が未確認のため取得保留。

简体中文　Langley目录可按月选择2019年开发文件，部分月份公布仪器序列号。UTC窗口端点、仪器连续运行和部分缺测或插值的识别仍待核实，暂缓获取。


### Langley 2019 SWD follow-up and NEON priority

🟢 [Done] Checked the 12 monthly entries in the Langley collection and attempted each public DOI landing page. Available landing-page metadata or indexed copies independently identify the SWD sensor as Kipp & Zonen CM22 serial 040100 (WRMC 39039) for January, March, April, June and August. February, May, July and September through December were verified at catalogue level only. These records identify the nominated sensor but do not establish installation and removal dates, a dated exchange history, uninterrupted operation, or the source of individual windows. [Collection](https://doi.pangaea.de/10.1594/PANGAEA.971610) · [January](https://doi.pangaea.de/10.1594/PANGAEA.898660) · [March](https://doi.pangaea.de/10.1594/PANGAEA.900596) · [April](https://doi.pangaea.de/10.1594/PANGAEA.901325) · [June](https://doi.pangaea.de/10.1594/PANGAEA.903899) · [August](https://doi.pangaea.de/10.1594/PANGAEA.905735)

BSRN confirms the published timestamps are UTC and specifies one-minute statistics from 1 Hz sampling. The Langley metadata and reviewed specifications do not establish whether the 2019 SWD timestamp denotes the start or end of the actual one-minute interval. LR0100 encodes full-value missingness and publishes summary statistics. It contains neither a valid-sample count nor a minute-level fill or source field for SWD. Month-level instrument attribution cannot establish absence of partial windows, interpolation or component-sum substitution. [BSRN FAQ](https://bsrn.awi.de/faq/) · [LR0100 specification](https://bsrn.awi.de/fileadmin/user_upload/bsrn.awi.de/Publications/gcos-174.pdf#page=22)

The year offers at most 525,600 minute positions and 180 calendar days offer at most 259,200. The 70,212 arrival threshold requires at least 49 complete-date equivalents at this cadence before exclusions. These ceilings establish cadence feasibility only. Neither 180 eligible days nor 70,212 usable arrivals, exact-current recurrence, differing histories or support for both delayed classes is established. Hold acquisition. No observation payload was retrieved. Preserve current-state and support requirements, prior negative results and all test seals including Langley 2020.

🟠 [Next] Prioritize independent NSF NEON Harvard Forest (HARV), primary pyranometer Level 1 product DP1.00022.001. The public product lists HARV, provides 1-minute means of 1 Hz observations, and documents that Level 1 values are not gap filled. Its API supports site and month selection. Check a dated development-only month inventory, beginning and ending timestamps, per-window valid sample counts or equivalent flags, and device exchange and calibration history before any acquisition. Keep the Level 2 interpolated product outside this candidate. [Product](https://data.neonscience.org/data-products/DP1.00022.001) · [Level 1 guide](https://data.neonscience.org/api/v0/documents/quick-start-guides/NEON.QSG.DP1.00022.001v2?fallback=html&inline=true) · [Date-bounded API](https://data.neonscience.org/data-api/endpoints/data-query/)

日本語　Langleyの5か月で日射計番号が一致し、時刻はUTC。測定窓の端点、交換履歴、部分欠測・補間・代替の識別が未確認のため取得を保留し、NEON Harvard Forestを優先する。

简体中文　Langley五个月的日射计序列号一致，时间使用UTC。窗口端点、仪器更换以及部分缺测、插值和替代值的标记仍待核实，暂缓获取并优先核查NEON Harvard Forest。


### NEON HARV primary pyranometer metadata

🟢 [Done] Selected January–December 2022 as the proposed development-only window for HARV DP1.00022.001, `SRPP_1min`. The public product API listed all 12 distinct months for HARV. The API documents site, month and release selection. A metadata-only lookup for January 2022 with RELEASE-2026 returned HTTP 403, so the file-specific inventory, byte budget and released column set remain unverified. No download links or observation files were opened. [Product API](https://data.neonscience.org/api/v0/products/DP1.00022.001) · [Query documentation](https://data.neonscience.org/data-api/endpoints/data-query/)

NEON specifies tower-top Kipp & Zonen CMP22 instrumentation and routine annual calibration. Its sensor-position file describes physical locations. Neither the model and location nor a passed calibration metric establishes device identity across months. No public HARV 2022 serial-number deployment and exchange ledger, or dated outages for the nominated channel, was verified. The announced position validity fields identify dates for a location and do not establish the serial of the device attached there. [Product](https://data.neonscience.org/data-products/DP1.00022.001) · [Sensor-position fields](https://www.neonscience.org/impact/observatory-blog/new-date-time-columns-added-sensor-positions-file-instrument-system)

The primary-pyranometer ATBD defines one-minute means of 1 Hz measurements over a half-open 60-second interval, with 60 contributing observations for a full window. NEON documents UTC start and end timestamps. The older weather-summary ATBD identifies `shortRadNumPts` as a one-minute field. If verified for the selected release, a contributing count below 60 identifies an incomplete window. Validate count semantics and bounds, including whether 60 counts can conceal duplicate or missing source seconds. The Level 1 guidance excludes gap filling, and the product describes calibrated output from the primary instrument. Exclude the separate interpolated Level 2 product. Release-2026 reprocessing adds valid-calibration quality metrics to expanded packages, so do not infer completeness, calibration or device continuity from `finalQF` alone. Confirm the actual release schema and any source-switch exceptions using metadata before acquisition. [Primary pyranometer ATBD](https://data.neonscience.org/api/v0/documents/NEON.DOC.000810vD?inline=true#page=10) · [UTC conventions](https://www.neonscience.org/resources/learning-hub/tutorials/get-started-neon-data-series-data-tutorials) · [Count field](https://data.neonscience.org/documents/10179/2403599/NEON.DOC.004737vA/b4287cb2-f970-40b9-a2d6-457c4d08ed2a?version=1.0#page=6) · [Level 1 guide](https://data.neonscience.org/api/v0/documents/quick-start-guides/NEON.QSG.DP1.00022.001v2?fallback=html&inline=true) · [Pipeline update](https://www.neonscience.org/impact/observatory-blog/shortwave-radiation-primary-pyranometer-algorithm-updates)

⭕️ [Pending] Hold acquisition. The 365-day grid allows at most 525,600 minute positions, and 180 calendar days allow 259,200. The 70,212 threshold requires at least 49 complete-date equivalents before exclusions. Neither 180 eligible days nor eligible arrivals, exact-current recurrence, different histories or both delayed classes are established. Keep all existing conditions, negative results and test seals, including Langley 2020. The HARV check used only proposed development-month metadata.

日本語　HARVの2022年12か月とUTCの1分窓は確認済み。対象版のファイル目録と有効サンプル数の列、機器交換履歴が未確認のため取得を保留する。

简体中文　已确认HARV在2022年有12个月的目录记录及UTC一分钟窗口。目标版本的文件清单、样本计数字段和仪器更换历史仍需核实，暂缓获取。


### HARV RELEASE-2026 catalogue and count follow-up

🟢 [Done] Verified the release-specific month catalogue through the public product endpoint, separate from the previous monthly file endpoint that returned 403. Filtered `siteCodes[HARV].availableReleases` to `RELEASE-2026` and then to 2022. It returned every month from January to December. This confirms month inclusion in the named release. Exact `SRPP_1min` basenames, package types and sizes remain unverified. The provider documents token authentication for the file query; the cloud mode of its client is a transfer option and does not establish an independent public manifest. [Product endpoint](https://data.neonscience.org/api/v0/products/DP1.00022.001) · [Product response schema](https://data.neonscience.org/data-api/endpoints/products/) · [File query](https://data.neonscience.org/data-api/endpoints/data-query/) · [Client guide](https://www.neonscience.org/resources/learning-hub/tutorials/neondatastackr)

The public release notes confirm shading and valid-calibration quality metrics for the reprocessed product. Calibration metrics in the expanded package do not change `finalQF`. The older technical documents identify `shortRadNumPts` and define the mean over a half-open UTC minute with 60 expected 1 Hz samples. The current ATBD revision E is listed in the public library, but its document endpoint returned HTTP 200 with an empty body. The package guide places the variable definitions in the download package. No independent public copy of the 2026 minute dictionary was verified. If the released field counts distinct valid seconds contributing to the mean, values below 60 identify incomplete windows. A value of 60 establishes completeness only given that count semantics, including duplicate handling. Neither shading nor valid-calibration metrics supplies that proof. [Release notes](https://www.neonscience.org/release-2026) · [ATBD E endpoint](https://data.neonscience.org/api/v0/documents/NEON.DOC.000810vE) · [ATBD D](https://data.neonscience.org/api/v0/documents/NEON.DOC.000810vD?inline=true#page=10) · [Legacy count field](https://data.neonscience.org/documents/10179/11204/NEON.DOC.004737vB/2b489b64-1156-53d3-97b1-3c06f97d14fd?download=true#page=7)

The product page documents the CMP22 and an observatory-wide calibration interval change. Neither the quality metrics, generic issue log nor position validity fields identifies the 2022 HARV instrument by serial or dates its installation and replacement. A dated device ledger remains required. At 1,440 possible positions per day the full year has an upper bound of 525,600 and 180 calendar days have an upper bound of 259,200. The 70,212 target requires at least 49 complete-date equivalents before exclusions. Release month presence leaves 180 eligible days, usable arrivals, exact-current recurrence, history support and both delayed classes unverified. Hold acquisition with prior conditions, negative results and all test seals preserved. Observation payload retrieval was zero. [Product and issue log](https://data.neonscience.org/data-products/DP1.00022.001) · [Position metadata](https://www.neonscience.org/impact/observatory-blog/new-date-time-columns-added-sensor-positions-file-instrument-system)

日本語　対象版の全12か月を確認。ファイル別目録、2026版のサンプル数の定義、製造番号別の稼働・交換履歴が未確認のため取得保留。

简体中文　已核实目标版本包含全部12个月。逐文件目录、2026版有效样本计数定义和按序列号记录的部署与更换历史仍待核实，暂缓获取。

### Montréal permanent bicycle counter screen

🟢 [Done] Prioritize Montréal's Eco-Compteur archive as an independent alternative to HARV. The city describes detector counts of cyclist passages at one-minute resolution and lists automated aggregates including 15 minutes. One fixed counter and direction with published integer passage counts could supply naturally repeated current values. A count of one, for example, could follow an empty or active history and could precede either zero passages or at least one in the next complete interval. This is an illustrative delayed outcome. The catalogue supplies no matched history-by-outcome counts. Diurnal variation could explain an apparent history effect, so retain the strong current-state comparator and preregister the task before any data acquisition. [City catalogue mirrored by ARTM](https://donnees.artm.quebec/catalogue/dataset/cyclistes)

The proposed development period is 2022–2024, with 2025 reserved separately. The catalogue lists separate Eco-Compteur files of 95.0, 86.8 and 83.9 MB for the three development years (265.7 MB combined at displayed precision), plus the separate 2025 file. It does not establish single-counter server-side filtering or a transfer budget. The nominal 15-minute grid gives 17,280 slots in 180 days, 70,176 in 2023–2024, and 105,216 in 2022–2024. At least 732 complete-day equivalents are needed for 70,212 arrivals before eligibility exclusions. This calculation assumes one cutoff per quarter hour on a normalized UTC grid. It does not establish that each selected annual file supplies this cadence for the same counter and direction. [Annual catalogue](https://donnees.artm.quebec/catalogue/dataset/cyclistes)

The catalogue attributes gaps to equipment, communications, maintenance and relocation. Verify timestamp start/end semantics and time zone including daylight-saving transitions, completeness of the constituent minutes, true zero versus outage, and any corrected or substituted counts. Counter-specific continuity, 180 eligible days, usable arrivals, repeated-current support and both delayed classes remain unverified. Acquisition stays on hold. No observation files were opened. Existing conditions, negative results and test seals remain in force. [Provider methodology](https://donnees.artm.quebec/catalogue/dataset/cyclistes#methodologie)

Caltrans PeMS remains a secondary candidate. Its raw 30-second detector counts have a favorable cadence, and the public processing specification documents imputation downstream. Historical access via the Clearinghouse is documented, while a dated raw inventory and time bounds for a single lane remain unresolved. [Caltrans data loading](https://cagov.github.io/caldata-mdsa-caltrans-pems/data-loading/) · [Processing specification](https://cagov.github.io/caldata-mdsa-caltrans-pems/data/data-transform/)

日本語　モントリオールの自転車カウンターを優先する。年別に開発ファイルを選べる。単一方向の稼働範囲、測定窓、ゼロと欠測の判別、履歴別の両クラス支持は未確認。

简体中文　优先核查蒙特利尔自行车计数器。开发文件可按年选择，单方向覆盖范围、测量窗口、零值与缺测区分及两类结果支持仍待确认。

### Montréal counter schema follow-up

🟢 [Done] The Données Québec public dictionary identifies a counter ID and describes the hour field as the measurement period. It also describes unidirectional counters and gaps caused by processing removals, including in an archive that retains retired sites. The public schema listings for the 2023 and 2024 Eco-Compteur resources list date, time, counter ID, coordinates and passage count, without a separate direction, valid-minute count or quality field. These listings identify fields and do not establish that the same ID refers to one unchanged physical device and direction across 2022–2024. The 2022 file is listed in the annual catalogue. Comparable field-level evidence for 2022 and a dated device-to-direction mapping remain unverified. [Données Québec dictionary](https://www.donneesquebec.ca/recherche/fr/dataset/vmtl-cyclistes) · [Annual catalogue](https://donnees.artm.quebec/catalogue/dataset/cyclistes) · [2023 schema index](https://canquery.com/resources/ckan-montreal-open-data-resource-7215a1e9-a532-44ac-903f-f505ffc2b48b) · [2024 schema index](https://canquery.com/resources/ckan-montreal-open-data-resource-d27ba191-1c4d-4600-97d0-cce568732a91)

The period description does not identify the start or end of the 15-minute window, its UTC conversion or the treatment of repeated local times. Documented gaps can reflect outages or processing removal. The public definitions do not resolve whether explicit zero proves a complete monitored window or whether a published aggregate can contain missing minutes or replacements. The nominal 105,216 slots over three years leave the 70,212 target possible, with at least 732 full-day equivalents needed before exclusions. Neither 180 eligible days nor matched support for both delayed classes is established. Hold Montréal acquisition. No observation payload was retrieved. Preserve all existing thresholds, negative results and seals, including the proposed Montréal 2025 holdout.

🟠 [Next] Prioritize Caltrans PeMS field-reported 30-second passage counts. Its public documentation describes raw per-lane samples and downstream 5-minute imputation. At one cutoff per 30 seconds, a normalized 180-day UTC grid has 518,400 nominal slots. Before acquisition, verify a date-bounded raw file inventory, a single lane's mapping continuity, timestamp alignment and whether missing samples, reported zero and field-side replacements can be distinguished. [Caltrans feed specification](https://pems.dot.ca.gov/) · [Caltrans transformations](https://cagov.github.io/caldata-mdsa-caltrans-pems/data/data-transform/)

日本語　モントリオールの公開辞書で計測期間欄と処理による欠落を確認した。同一機器・方向、窓の境界、完全な実測ゼロを確認できず、取得を保留する。

简体中文　公开字典确认了测量时段字段及处理造成的缺口。仪器和方向连续性、窗口边界与完整实测零值仍待核实，暂缓获取。

### PeMS raw lane count audit

🟢 [Done] Caltrans specifies a field-reported timestamp, a station identifier and repeating per-lane flow, occupancy and speed fields. Flow counts vehicles that passed the detector during the sample period. The timestamp format has no UTC offset and the field description does not specify which window boundary it labels. The station identifier and lane position do not establish a stable physical-detector mapping across configuration changes. [Public feed specification](https://pems.dot.ca.gov/)

The public upgrade page describes 30-second raw data and leaves its download links pending. Its live downloads are five-minute aggregates. The historical Clearinghouse is documented and an earlier Caltrans report describes daily district-wide raw exports, which would allow date selection if the relevant files are still available. Historical access requires a PeMS account. A dated raw file list, development-only retrieval at the proposed cadence and continuity for one physical lane remain unverified. [Historical feed](https://cagov.github.io/caldata-mdsa-caltrans-pems/data-loading/) · [Daily export report](https://dot.ca.gov/-/media/dot-media/programs/research-innovation-system-information/documents/2011-12-task-1215-tsm-a11y.pdf#page=14) · [Access requirements](https://dot.ca.gov/programs/traffic-operations/mpr/pems-source)

Caltrans documents missing-sample and detector-health diagnostics and downstream five-minute imputation. A reported zero can arise under detector faults, so a complete raw window with zero passages requires an availability and health check. The public field list supplies no per-window provenance field establishing that distinction or ruling out field-side replacement. UTC conversion, including repeated local timestamps, remains unresolved. [Detector diagnostics](https://cagov.github.io/caldata-mdsa-caltrans-pems/data/detector-health/) · [Processing specifications](https://cagov.github.io/caldata-mdsa-caltrans-pems/data/data-transform/)

The nominal UTC grid permits 518,400 positions over 180 dates, with 70,212 requiring at least 25 complete-date equivalents before exclusions. Fixed-lane integer counts can naturally repeat. Opposing histories and both delayed outcomes within the same current state still require development evidence. Neither 180 eligible days nor 70,212 eligible arrivals is established. Acquisition stays on hold. No observation payloads were retrieved and existing conditions, negative results and test seals remain in force.

日本語　PeMSの30秒車線別計数仕様を確認した。公開の日別目録、測定窓のUTC対応、機器の継続性と実測ゼロの判定が未確認のため取得保留。

简体中文　已核实PeMS按车道发布的30秒计数格式。公开逐日目录、UTC窗口、设备连续性与有效零值判定仍待核实，暂缓获取。

### PORTAL and TIRTL count archive screen

🟢 [Done] Prioritize the Portland State University PORTAL archive for a single ODOT lane. Station documentation describes native 20-second samples, date selection and individual lane export. Detector metadata can be queried for a date or range and maps identifiers to locations. The download dictionary shows offset-bearing timestamps. A range query establishes activity within the range and cannot prove continuous service across it. A dated inventory for one unchanged detector, exact bin-boundary semantics and the rules for missing, invalid or replaced volume remain unresolved. Keep the acquisition decision pending. [Station exports](https://adus.github.io/portal-documentation/documents/stations/) · [Detector metadata](https://adus.github.io/portal-documentation/documents/detectormetadata/) · [Data dictionary](https://adus.github.io/portal-documentation/documents/downloads/)

At one cutoff per 20 seconds, 180 UTC days permit 777,600 nominal positions. The 70,212 target requires at least 17 complete-day equivalents before exclusions. Native integer counts can repeat and the next complete interval can in principle distinguish zero passages from one or more. The same-current history-by-outcome support, actual eligible days and arrivals require development evidence. Preregister the detector, dates, controls, delayed outcome and transfer limit after the metadata checks pass.

Victoria TIRTL publishes a site-key mapping and monthly files of 15-minute vehicle counts by heading, vehicle class and speed bin. Its published reporting span of 1 November 2025 through 23 November 2026 covers 388 dates inclusive, with 37,248 nominal quarter-hour cutoffs on a normalized UTC grid even before a holdout. This is below 70,212 for one fixed series. The provider also reports site-specific outages and retirements. [TIRTL catalogue](https://opendata.transport.vic.gov.au/dataset/tirtl-traffic-counts)

No observation payloads were retrieved. Preserve existing conditions, negative results and test seals.

日本語　日付指定と車線別20秒値の手順が公開されているPORTALを優先する。検出器履歴、窓の境界、欠測判定は追加確認が必要。

简体中文　优先核查PORTAL按日期和车道提供的20秒计数。仍需核实检测器连续性、窗口边界和缺测规则。

### PORTAL detector inventory and quality follow-up

🟢 [Done] Queried the public detector metadata API for 2022-01-01 alone and for 2022-01-01 through 2022-12-31 as a proposed development year. Each response contained 1,555 records. The year response included detector 101763 at station 10347, lane index 5 and agency lane 2, with a half-open activation range starting 2015-09-16 and no recorded upper bound. This is a configuration record. Physical device continuity, ODOT attribution for this example and observation availability remain unverified. The matching response sizes alone provide no per-day coverage evidence. [Dated inventory](https://new.portal.its.pdx.edu/highways/api/detectormetadata/?start_date=2022-01-01&end_date=2022-12-31) · [API contract](https://adus.github.io/portal-documentation/documents/detectormetadata/)

The historical freeway loop export defines its offset-aware timestamp as the start of the 20-second window and includes count and quality fields. The ODOT research report documents absent records, invalid values and upstream faults. The current highway dictionary shows offset-aware `starttime` timestamps. Its separately documented `bin_time` field belongs to the vehicle-length product. No mapping from the current highway export to the historical quality flags was verified. The status of reported zero, missing and replaced volume therefore still requires confirmation for the selected export. [Historical dictionary](https://new.portal.its.pdx.edu/static/files/fhwa/Freeway%20Data%20Documentation.pdf#page=9) · [ODOT report](https://rosap.ntl.bts.gov/view/dot/17196/dot_17196_DS1.pdf#page=26) · [Current dictionary](https://adus.github.io/portal-documentation/documents/downloads/)

⭕️ [Pending] Hold acquisition. The proposed 2022 grid has at most 1,576,800 positions, and 180 UTC dates permit 777,600 positions. These bounds leave the fixed 70,212 target possible. Actual eligible days, arrivals and matched history-by-outcome support remain unverified. Only detector metadata and documentation were retrieved. Existing gates, negative results and holdout seals are preserved.

日本語　2022年の検出器目録と旧形式の窓開始・品質欄を確認。現行出力と物理機器の連続性は未確認のため取得保留。

简体中文　已核实2022年检测器目录和旧格式窗口起点及质量字段。现行导出语义和物理设备连续性仍待确认，暂缓获取。


### PORTAL current export and Barnes lane audit

🟢 [Done] Joined the public 2022 station catalogue to detector metadata. Selected detector 100071 as the provisional metadata candidate at station 1118, `Barnes (2R349) to SB OR 217`, highway 10, milepost 0.08. It appears with PORTAL lane 2 and agency lane 1 on 2022-01-01, 2022-12-31 and the full-year query. The metadata shows activation from 2014-04-15 with no upper bound. Preserve both lane identifiers. These are catalogue records without a hardware serial, replacement log or interval coverage. The station catalogue also resolves the earlier detector example's station 10347 to `D Far Side`, leaving its ODOT attribution unverified. The ODOT handbook names a Barnes westbound US 26 frontage example as `2R3355`. PORTAL station 1146 uses `2R355` in its frontage name, so the labels were not used as an exact agency crosswalk. [Station API](https://adus.github.io/portal-documentation/documents/stationmetadata/) · [Detector API](https://adus.github.io/portal-documentation/documents/detectormetadata/) · [ODOT handbook](https://www.oregon.gov/odot/Planning/Documents/RITIS_Handbook.pdf#page=26)

The current highway API accepts 20-second resolution and documents offset-bearing `starttime`, `detector_id`, `volume` and `countreadings`. Its generic dictionary describes volume in vehicles per hour and `countreadings` as sample size. It does not define count units or exclusion, duplicate and fill handling specifically for the 20-second route. Its documented response does not list the old `status` and `dqflags` fields. The station UI documents per-lane export but supplies no corresponding field-level validity contract. The archived 2011 schema does describe an interval-start timestamp, interval vehicle count and both quality fields. The 2011 schema does not establish equivalent semantics for the proposed 2022 export. [Current highway API](https://adus.github.io/portal-documentation/documents/freewaydata/) · [Data dictionary](https://adus.github.io/portal-documentation/documents/downloads/) · [Station UI](https://adus.github.io/portal-documentation/documents/stations/) · [Archived raw schema](https://new.portal.its.pdx.edu/static/files/fhwa/Freeway%20Data%20Documentation.pdf#page=10)

⭕️ [Pending] The cadence supports up to 777,600 positions in 180 UTC days. At least 17 complete-date equivalents are required for 70,212 arrivals before exclusions, alongside the separate 180 eligible day requirement. Actual eligible coverage, valid zeroes and matched history-by-outcome support remain unknown. Only station and detector metadata were queried. No observation payload was retrieved and existing test seals and negative results are preserved.

日本語　Barnes南行の候補IDと両端日の登録を確認。現行20秒出力の実測カウントと品質情報、機器の交換履歴は未確認のため取得を保留する。

简体中文　已核实Barnes南向候选检测器及开发年份首尾登记。现行20秒观测计数、质量字段和设备更换历史仍待核实，暂缓获取。

### WebTRIS site 5688 quality metadata screen

🟢 [Done] Selected National Highways WebTRIS as an independent candidate with site- and date-selectable reports. The site endpoint identifies 5688 as active MIDAS site M602/6051A eastbound, priority 1 on link 115042101. This establishes the published site ID and direction. A dated hardware, lane coverage and source-priority history remains unverified. The illustrative split uses 2022–2024 for development and reserves 2025 separately. [Site metadata](https://webtris.nationalhighways.co.uk/api/v1/sites/5688) · [Public API](https://webtris.nationalhighways.co.uk/api/swagger/ui/index)

A daily-quality query for those development dates returned 1,096 records for 1,096 distinct dates. The score was exactly 100 on 878 dates and 101 on 13 dates. The FAQ describes a ratio of reported minutes to nominal minutes. The scores are useful for coverage screening, with no established interpretation of 101 for this site or guarantee that a score of 100 certifies every individual observed interval. The report API accepts site and date filters and documents interval-ending and total-volume fields. Exact UTC alignment, daylight-saving handling and interval-level raw, missing, corrected and substituted value semantics remain open. [Daily quality metadata](https://webtris.nationalhighways.co.uk/api/v1/quality/daily?siteId=5688&start_date=01012022&end_date=31122024) · [Quality FAQ](https://webtris.highwaysengland.co.uk/Home/Faqs)

The proposed normalized quarter-hour grid has 105,216 positions. The 70,212 target requires 732 complete-day equivalents before exclusions. The 878 dates scoring exactly 100 correspond to 84,288 nominal positions, a capacity calculation without interval-level validation. Actual 180 eligible days, 70,212 eligible arrivals and matched history-by-outcome support remain unverified. Integer site counts can recur naturally. Test differing histories and both outcomes within the same current-state key only under a preregistered development contract. Acquisition stays on hold. No traffic observation payload or proposed holdout metadata was retrieved. Existing conditions, negative results and test seals are preserved.

日本語　WebTRISの5688地点で開発候補3年の日別品質目録を確認。100を超える値もあり、完全な実測窓の証明にはならないため取得保留。

简体中文　已核实WebTRIS站点5688三年开发期的逐日质量目录。部分分数超过100，仍需核实完整实测窗口，暂缓获取。

### WebTRIS clock change and provenance follow-up

🟢 [Done] Compared site 5688's 2022–2024 daily quality metadata with Europe/London clock changes. Spring transition scores were 93, 92 and 94. Each autumn transition scored 104, consistent with a 25-hour local day divided by the FAQ's 1,440-minute denominator. Another 32 dates exceeded 100, all in April–June 2022. Clock changes alone therefore cannot explain all above-100 scores. Daily scores cannot establish row-level UTC alignment, duplicate handling or completeness. [Daily metadata](https://webtris.nationalhighways.co.uk/api/v1/quality/daily?siteId=5688&start_date=01012022&end_date=31122024) · [Quality calculation](https://webtris.highwaysengland.co.uk/Home/Faqs)

The official report schema identifies report date, period ending, time interval and total volume. It supplies no explicit per-row UTC offset or observed, corrected and substituted classification. The current site record identifies M602/6051A eastbound, priority 1. The public specification supplies no dated device, lane configuration or priority history for 5688. Site type and active status leave the physical sensor and its continuity unverified. [Report and site schemas](https://webtris.nationalhighways.co.uk/api/swagger/ui/index) · [Site record](https://webtris.nationalhighways.co.uk/api/v1/sites/5688)

⭕️ [Pending] Hold acquisition. The previous normalized grid bound of 105,216 and the 84,288 nominal positions on exactly-100 dates establish possible capacity before exclusions. They leave 180 eligible days, 70,212 usable arrivals and matched history/outcome support unresolved. No observation file, report payload or 2025 holdout metadata was requested. Preserve existing test seals, thresholds and negative results.

日本語　秋の時刻切替3日はすべて104で、切替日以外にも100超が32日あった。窓単位の時刻・値の由来と機器履歴が未確認のため取得保留。

简体中文　三次秋季时钟切换日的质量分数均为104，另有32个非切换日超过100。逐窗口时刻、数值来源和设备履历仍待核实，暂缓获取。

### Oulu neutron monitor minute count screen

🟢 [Done] Prioritize the University of Oulu / Sodankylä Geophysical Observatory OULU 9-NM-64 station as a candidate independent of the traffic archives. The station documents online minute data since 1996 and date-bounded requests. A published format example identifies an integer uncorrected column alongside a pressure-corrected column. The station also documents efficiency normalization, so confirm the exact export column semantics and whether the value is the original integer pulse count before using it. The archive's publication terms permit research use with acknowledgement. [Station documentation](https://cosmicrays.oulu.fi/readme.html) · [Format description](https://cosmicrays.oulu.fi/ICRC_NMdb.pdf#page=4) · [Detector description](https://www.nmdb.eu/station_information/OULU_1964-04-01.html)

The public configuration history lists dated changes to the data registration system and section A high-voltage equipment. The operator's ledger gives UT intervals of known gaps and reconstructions from a subset of counters or the separate 10-second channel. The OULU ledger cautions about short gaps and does not establish uninterrupted full-counter coverage. NMDB likewise warns that its original table can contain station-side corrections. Neither source reviewed establishes a complete per-minute validity or provenance flag for the nominated channel or whether a timestamp denotes window start or end. The dated history is useful for screening and leaves device continuity in the proposed year unverified. [Configuration history](https://cosmicrays.oulu.fi/readme.html) · [Gap ledger](https://cosmicrays.oulu.fi/bad_data.html) · [NMDB table semantics](https://www.nmdb.eu/nest/help.php)

Use calendar 2022 as the illustrative development period and reserve 2023 as the proposed holdout. At one cutoff per minute, 365 days allow at most 525,600 positions and 180 days allow 259,200. The 70,212 threshold requires 49 complete-day equivalents before exclusions. These bounds support cadence feasibility. Actual eligible days, arrivals and matched history-by-outcome support remain unknown. Exact pulse counts could recur without binning. A later preregistration can test whether identical current counts with different prior trajectories support both directions of a subsequent count change, using an explicit rule for ties. Hold acquisition until timing and value provenance are resolved. No observation payload or holdout series was retrieved. Preserve prior thresholds, negative results and test seals.

日本語　Ouluの1分中性子計数を独立候補とした。機器変更と欠測・再構成の公開記録はあるが、各分の実測整数と完全性の識別は未確認。

简体中文　选择Oulu中子监测分钟计数作为独立候选。已找到设备变更及缺测重建记录，逐分钟原始整数和完整性仍待核实。

### Oulu minute export provenance

🟢 [Done] The 2003 RECORD paper includes Oulu and defines the minute timestamp as the start of accumulation. Its uncorrected field is a floating-point count rate. The station's own illustrated export uses five-minute averages of minute data and labels the output in counts per minute. Neither document connects the 2022 public field to an unscaled pulse total for a complete minute or confirms that the later exporter retained the RECORD timestamp convention. [RECORD schema, §2](https://cc.oulu.fi/~usoskin/personal/ICRC03_record.pdf#page=3) · [Station export, fig. 4](https://cosmicrays.oulu.fi/ICRC_NMdb.pdf#page=4)

⭕️ [Pending] The Oulu ledger omits periods under two hours and documents recovery from subsets of counters or a separate ten-second channel. The NMDB original table also permits station-side repair before submission. Absence of a ledger entry therefore cannot certify any given minute as complete. The 2022 ceiling remains 525,600 minute slots, with 180 eligible days and 70,212 eligible arrivals unverified. Reopen only with a 2022-applicable field and provenance specification. [Station gap ledger](https://cosmicrays.oulu.fi/bad_data.html) · [NMDB table definitions](https://www.nmdb.eu/nest/help.php)

日本語　旧仕様では分の開始時刻が分かる。2022年の未補正列の由来と、2時間未満の欠測・再構成を各分で識別する方法は未確認のため、取得を保留した。

简体中文　旧规范明确了分钟起点。2022年未校正列的来源以及逐分钟识别短时缺测和重建的方法仍待核实，暂缓获取。

### Fermi GBM daily integer counts

🟢 [Done] Selected Fermi/GBM daily CTIME, NaI detector 0, native channel 4, for a metadata screen. The FITS spectrum stores eight unsigned integer channel counts per accumulation. Each row carries start and stop times relative to the mission epoch, detector livetime and a spectrum quality flag. Use native counts for an exact current value. Rates divided by exposure would change that key. Convert the declared TT time reference to UTC before assigning dates. [NASA daily CTIME format, GS-001](https://fermi.gsfc.nasa.gov/ssc/library/support/Science_DP_FFD_RevA.pdf#page=43) · [GBM products](https://fermi.gsfc.nasa.gov/ssc/data/access/gbm/gbm_data_products.html)

The development-only catalogue query `SELECT DISTINCT day_number FROM fermigdays WHERE day_number >= 59580 AND day_number < 59945 ORDER BY day_number` returned exactly the 365 consecutive MJD integers for 2022. Two directory checks found `glg_ctime_n0_220101_v00.pha` and `glg_ctime_n0_221009_v00.pha`, each listed as 11M. The catalogue counts days processed for the mission. Only those two detector filenames were checked. Daily files can overlap adjacent UTC dates and be reprocessed. A future acquisition budget needs pinned versions, exact sizes and complete file coverage. Screen January–September as fit (273 dates), October–December as confirmation (92), leave 2023 as a buffer and reserve 2024 as the sealed holdout. [Catalogue and overlap rules](https://heasarc.gsfc.nasa.gov/W3Browse/all/fermigdays.html) · [January directory](https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily/2022/01/01/current/) · [October directory](https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily/2022/10/09/current/)

At the nominal 0.256-second width there is room for 337,500 non-overlapping full bins per day, 60,750,000 over 180 days and 123,187,500 over 2022. This ceiling counts only nominal-width intervals. Trigger-mode 0.064-second bins, gaps, partial intervals, cross-split windows and duplicate intervals cannot increase it. Both planning thresholds fit. Actual eligible fit dates, usable arrivals and opposing histories with both delayed outcomes at identical current keys remain open. A discrete channel count makes recurrence possible. The much shorter counting windows could also be dominated by counting noise. [NASA cadence and mode boundaries](https://fermi.gsfc.nasa.gov/ssc/data/analysis/GBM_caveats.html)

⭕️ [Pending] NASA identifies two bad intervals for the 9 October 2022 burst, at 219–277 and 508–514 seconds after the trigger, and cautions about adjacent bins. Both intervals fall on a date with a published detector file. The team records bad intervals as needed and separately lists prolonged shutdowns, including dated NaI 0 thermal shutdowns. Livetime reflects detector dead time even in normal operation. The reviewed sources do not establish which combination of flags, good-time intervals and packet checks certifies every nominal count as directly observed. Verify the 2022 channel mapping, threshold history and producer treatment of lost or replaced bins before budgeting any files. No observation file, holdout listing, training or scoring was used. All previous failures, negative results, comparison conditions and test seals remain in force. [October incident](https://fermi.gsfc.nasa.gov/ssc/data/analysis/grb221009a.html) · [GBM quality procedure](https://fermi.gsfc.nasa.gov/ssc/data/analysis/documentation/Cicerone/Cicerone_BTI/) · [Detector gap ledger](https://fermi.gsfc.nasa.gov/ssc/data/access/gbm/gbm_data_gaps.html) · [Calibration products](https://fermi.gsfc.nasa.gov/ssc/data/access/data_products.html)

日本語　Fermi/GBMは2022年の365日すべてが処理目録に載り、同一検出器の整数計数と測定区間が仕様にある。欠測・再構成の判定と機器設定の連続性を確認するまで取得を保留する。

简体中文　Fermi/GBM处理目录覆盖2022年全部365天，规范给出了单个探测器的整数计数和测量区间。确认缺测与重建的判定规则及设备设置的连续性后，再决定是否获取。

### Fermi GBM channel 4 and interval provenance

🟢 [Done] The Fermi team reports that its low-level discriminator settings have remained nominal since the last exceptions in 2012. This covers NaI 0 throughout 2022. The notice numbers CTIME bands 1–8, while the GS-007 lookup table numbers them 0–7. The candidate is FITS channel 4 (the fifth band). GS-007 records changes to the grouping of internal pulse-height channels, with each table's validity beginning at its effective time. GS-005 separately records detector gain and resolution. The 1 January directory lists the NaI 0 gain-history file. The reviewed public indexes and specifications did not establish an applicable sequence of lookup tables for the full development year. A nominal discriminator setting alone leaves the channel boundaries unresolved. [Threshold history](https://fermi.gsfc.nasa.gov/ssc/data/access/gbm/llt_settings.html) · [GS-005 and GS-007 specification](https://fermi.gsfc.nasa.gov/ssc/library/support/Science_DP_FFD_RevA.pdf#page=89) · [Development-day index](https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily/2022/01/01/current/)

⭕️ [Pending] GS-001 defines detector-specific good-time intervals, spectrum-wide quality and detector livetime. It gives no packet-completeness or replacement field among the five spectrum columns. The reviewed producer documentation does not map each missing, partial or reconstructed accumulation to a row omission, a flag value or a GTI boundary. The October 2022 pile-up notice provides specific exclusions but does not resolve this provenance question. Keep acquisition and the full transfer budget on hold. The 273 fit calendar dates and nominal 123,187,500 development slots still leave the 180 eligible fit dates and 70,212 usable arrivals unverified. [GS-001 spectrum and GTI](https://fermi.gsfc.nasa.gov/ssc/library/support/Science_DP_FFD_RevA.pdf#page=43) · [GBM bad-interval procedure](https://fermi.gsfc.nasa.gov/ssc/data/analysis/documentation/Cicerone/Cicerone_BTI/) · [October incident](https://fermi.gsfc.nasa.gov/ssc/data/analysis/grb221009a.html)

日本語　2022年の下限しきい値は通常設定。生チャネルの割り当て履歴と、部分欠測・再構成を区間別に判別する規則は未確定のため、取得・転送予算の算定を保留した。

简体中文　2022年使用常规下限阈值。通道映射历史及逐区间识别部分缺测和重建的规则尚未核实，暂缓获取和核算传输预算。

### CALET HXM1 development inventory

🟢 [Done] Selected the second stored band of the CALET HXM1 high-gain time-history (TH) monitor on the ISS, independently of the Fermi instrument. The Level 3 archive guide lists four integer counts per 0.125-second interval, an end-of-bin timestamp, row exposure and a sequence number. It also documents separate detector high-voltage intervals, timing and dead-time products. The archived Level 3 science data still require screening. Use the Level 3 schema for this candidate. The older 2018 TH example has a different column layout including a quality byte. [Level 3 format, §2](https://heasarc.gsfc.nasa.gov/docs/calet/archive/calet_archive_20250720.pdf#page=17) · [Archive release history](https://heasarc.gsfc.nasa.gov/docs/calet/whatnew/) · [Earlier TH schema](https://cgbm.calet.jp/docs/data/TH_descr.html)

Compared the distinct eight-digit directories in the 2022 index with the UTC calendar. Of 365 dates, 357 were listed. Missing directory dates were January 8–9, February 16, June 2, June 29–30, October 28 and November 29. The 1 January monitor index includes `cgbm_20220101_hx1_hth.fits.gz`. Only that day's detector filename was checked. For the same illustrative split (January–September fit, October–December confirmation, 2023 buffer, 2024 sealed), the index gives 267 of 273 fit dates and 90 of 92 confirmation dates. At 691,200 nominal windows per UTC day, those listed dates could accommodate at most 246,758,400 full windows, including 124,416,000 in any 180 full days. Both gates fit before eligibility exclusions. [2022 directory](https://heasarc.gsfc.nasa.gov/FTP/calet/data/cgbm/obs/2022/) · [1 January monitor index](https://heasarc.gsfc.nasa.gov/FTP/calet/data/cgbm/obs/2022/20220101/monitor/)

The inventory left the TH producer's sequence and loss rules, timing correction, stable band mapping and treatment of zero counts across high-voltage transitions for the follow-up below. The older product documents recorded zeroes while high voltage was off. The Level 3 guide defines a voltage GTI and a science GTI but does not establish that the former certifies complete receipt. Require evidence for both window validity and count provenance before budgeting files. Actual eligible days, arrivals, repeated exact current states, opposing histories and delayed-class support are unverified. This review used documentation and development directory names only. Prior negative results, thresholds and test seals remain in force. [Earlier zero and timing caveats](https://cgbm.calet.jp/docs/data/data_description.html) · [Level 3 GTI definitions](https://heasarc.gsfc.nasa.gov/docs/calet/archive/calet_archive_20250720.pdf#page=10)

日本語　CALET HXM1は2022年の開発候補365日中357日が目録にある。電圧停止時のゼロと実測ゼロ、パケット欠落を区別できるかを現行形式で確認する。

简体中文　CALET HXM1的2022年目录收录了365个候选开发日中的357日。下一步核实当前格式能否区分高压关闭时的零值、实测零值和数据包缺失。

### CALET HXM1 band and packet provenance

🟢 [Done] Read the 20,160-byte HXM TH calibration table in the 20240419 CALDB release (SHA-256 `fcae4285d61b4082d5cd6047e847b70d97bc6b29309011e8cd6be9d343617b8b`). Selecting the FITS extension by `DATAMODE=TH_HIGH` gives one calibration row, effective from mission second 493257604 in 2015. The second vector element is `TH_CHAN=1`, ADC channels 411–1002, approximately 9.86–24.07 keV. The guide makes each row effective until the next one. This release therefore specifies one nominal mapping across 2022. Detector uptime and gain stability still require separate evidence. [Calibration table](https://heasarc.gsfc.nasa.gov/FTP/caldb/data/calet/cgbm/cpf/ebounds/cgbm_hxm_ebthall_20000101v001.fits) · [CALDB validity rule, §4.2](https://heasarc.gsfc.nasa.gov/docs/calet/caldb/calet_caldb_v20220120.pdf#page=19)

| Eligibility question | Published evidence and decision |
| --- | --- |
| Did the source receive the count? | The Level 1 GBM format assigns bit 0 of `fTHAtt` to availability for one second. The HXM1 high-gain histogram has eight time bins and four energy bands in that block. The Level 3 TH table lists `SEQNUM` but gives no rule for how a missing second or partial block affects its eight output rows. Row presence, a zero count and adjacent sequence numbers cannot independently certify receipt. [WCOC GBM volume, Table 2](https://indico.cern.ch/event/280769/contributions/1628226/attachments/1150351/1651008/CALET_Level1_Format-rev150708.pdf) · [Level 3 TH fields](https://heasarc.gsfc.nasa.gov/docs/calet/archive/calet_archive_20250720.pdf#page=18) |
| Was the detector live throughout the bin? | Level 3 provides HXM1 voltage-on intervals in the auxiliary GTI and a separate science GTI. Exclude a bin crossing either interval boundary. The earlier release wrote zeroes with voltage off and described ramps around the 90% threshold. A v3.2a rule for fully nominal voltage through a ramp and for zero placeholders inside a retained interval was not found. The published HEASoft burst and light-curve tools take event files and do not specify TH packet conversion. [Level 3 auxiliary products](https://heasarc.gsfc.nasa.gov/docs/calet/archive/calet_archive_20250720.pdf#page=6) · [Earlier TH caveats](https://cgbm.calet.jp/docs/data/data_description.html) · [HEASoft task list](https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/calet.html) |
| When would a count be available? | The Level 3 TH schema places the timestamp at bin end (`TIMEPIXR=1`), declares satellite time in TT, clock correction and an integration width. Use the corrected end time for a completed count and convert it to UTC for the date split. The schema alone does not quantify residual timing error for the 2022 files or establish uninterrupted acquisition across neighboring bins. [TH timing fields](https://heasarc.gsfc.nasa.gov/docs/calet/archive/calet_archive_20250720.pdf#page=18) |

⭕️ [Pending] Hold acquisition. The existing inventory gives at most 267 listed fit dates and 90 confirmation dates. Its nominal 246,758,400 windows leave 180 eligible fit dates and 70,212 usable arrivals possible. No eligible day, same-current opposing-history contrast or delayed class was counted. Reopen CALET if release-specific producer evidence connects source availability and stable voltage to individual bins. Only the calibration table and published documentation were read for this follow-up. Observation files and the 2024 holdout stayed closed. All earlier negative results and comparison criteria stand.

日本語　較正表から第2帯域の公称範囲を確認した。元の1秒ごとの受信フラグが公開版の8区間にどう伝わるか、電圧移行時のゼロをどこまで除外できるかが未確定のため、取得を保留する。

简体中文　已核实第二能段的标称范围。每秒接收标志如何传递到公开版的八个时间窗，以及如何排除高压切换期间的零值，仍待确认。暂缓获取观测数据。

### GOES-16 SEISS calibration count and validity audit

🟢 [Done] Excluded the GOES-16 SEISS instrument calibration product (NOAA collection C01531) at the registered count-and-validity gate. The catalogue describes raw digital counts transmitted to the ground. The archived hourly calibration file contains derived parameters on three reporting clocks. PUG Volume 3, revision 2.3, §5.4.6 and Table 5.4.6.2-2 identify the quantity, units and dimensions of each exported field. [NOAA collection](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01531) · [Calibration file and reporting clocks](https://www.ospo.noaa.gov/resources/documents/PUG/GS%20Series%20416-R-PUG-L1B-0347%20Vol%203%20Rev%202.3.pdf#page=301)

| Sensor | Published count-related quantity | Scope of validity evidence |
| --- | --- | --- |
| EHIS | `ehis_hcr_priority_count_rate` is a floating-point hardware coincidence rate in counts per three seconds, with six entries for three priorities under prime and non-prime conditions. The relative HCR field is a difference of rates. | `ehis_relative_pec_counts` is the valid share of pulse-height-analysis events in each of three priorities, reported once per minute. Its documented range is 0–1 and its units label is percent. Its denominator is the pulse-height event population. The fraction has neither the HCR condition dimension nor its three-second clock. Even a full validity fraction cannot certify an individual HCR interval. [EHIS field definitions](https://www.ospo.noaa.gov/resources/documents/PUG/GS%20Series%20416-R-PUG-L1B-0347%20Vol%203%20Rev%202.3.pdf#page=304) |
| MPS-HI and SGPS | The MPS-HI electron and proton singles fields and both SGPS orientations report floating-point counts per second for telescope/detector combinations. | Their one-second dead-time factors describe corrections. The table defines no paired native integer accumulation and channel-validity fraction. [MPS-HI and SGPS fields](https://www.ospo.noaa.gov/resources/documents/PUG/GS%20Series%20416-R-PUG-L1B-0347%20Vol%203%20Rev%202.3.pdf#page=305) |
| MPS-LO | The electron and ion background fields report average count rates per sensor head on the one-second clock. | The dead-time factors are indexed by angular zone and energy step. They cannot certify a complete integer count for one head and interval. [MPS-LO fields](https://www.ospo.noaa.gov/resources/documents/PUG/GS%20Series%20416-R-PUG-L1B-0347%20Vol%203%20Rev%202.3.pdf#page=305) |

The exclusion applies to this calibration product. The 180 eligible fit days and 70,212 usable arrivals were not evaluated because the required input pair is absent. No inferred counts, resampling, observation downloads or holdout queries were used. All existing gates, negative results and test seals remain in force.

日本語　EHISの有効割合は優先度別のパルス波高解析イベントを分母とする1分値で、3秒ごとのハードウェア同時計数率とは対応しない。単一チャネルの実測整数カウントと同一区間の品質情報が揃わないため、較正製品を候補から除外した。

简体中文　EHIS按优先级每分钟报告有效脉冲高度分析事件的比例，硬件符合计数率则每三秒报告一次。该校准产品缺少同一通道、同一时间窗的实测整数计数与完整性信息，因此已排除。

### NOAA PSL Parsivel particle counts and window coverage

🟢 [Done] The optical disdrometer offers a discrete current state with a physical interpretation: the total number of particles detected during one acquisition window. In PSL's Stats dictionary, fields 1–2 give the UTC bounds, field 38 (`NumParticle`) gives the count, and the hourly header identifies the model and serial number. In the same record, fields 35–37 count samples excluded during clock synchronization, accepted by logger quality checks, or rejected. Field 43 counts samples reporting a dirty or damaged laser. These counters describe sampling of the same detector and window. [PSL Stats field definitions](https://psl.noaa.gov/data/obs/data/view_data_type_info.php?DataOperationalID=683&OperationalID=610&SiteID=spd)

A reported zero could represent a fully observed dry interval. To use it, the site specification must establish the expected number of distinct, directly observed samples in the window and how the logger treats missing, duplicate or substituted samples. Zero rejected samples alone is compatible with a missed transmission. If provenance is established, a development audit can compare identical particle counts after different histories and check support for both delayed classes. Repetition and class support remain unmeasured.

| Site | Public deployment evidence | Decision |
| --- | --- | --- |
| Sugar Pine, California (`spd`) | The instrument ledger lists 2011-11-16 through 2012-05-08 and 2012-11-01 through 2013-04-16. Including both endpoints gives upper bounds of 175 and 167 dates. | Stop for each individual deployment. Even perfect coverage falls short of 180 fit dates. The ledger does not establish serial or configuration continuity between installations. [Sugar Pine instrument ledger](https://psl.noaa.gov/data/obs/sites/view_site_details.php?siteID=spd) |
| San Jose State University, California (`sjs`) | The ledger lists a Parsivel installation from 2018-11-28 through 2022-05-11. A study at the same coordinates describes a single instrument on Duncan Hall and constructs five-minute statistics after filtering rain events. | Prioritize this site for a configuration check. The study's five-minute analysis does not establish the reporting cadence or dry-window coverage of the PSL Stats archive. [San Jose instrument ledger](https://psl.noaa.gov/data/obs/sites/view_site_details.php?siteID=sjs) · [Site study, §2.1](https://www.mdpi.com/2073-4433/14/6/1029) |

⭕️ [Pending] Use 2019 as a development-only metadata screen for San Jose. The deployment spans all 365 calendar dates that year. On a hypothetical regular five-minute grid the annual ceiling would be 105,120 windows before exclusions, versus 52,560 at ten minutes. The actual Stats cadence therefore matters to the 70,212-arrival decision. Verify the site's dated acquisition settings, serial history, completeness rules and development-file inventory before considering acquisition. PSL documents a site-specific Stats download path. No file availability or eligible day was inferred from it. Only public specifications, installation records and study methods were consulted. Prior negatives, thresholds and test seals remain in force. [PSL archive guide](https://psl.noaa.gov/data/obs/download/DownloadUsage.html)

日本語　Sugar Pineでは粒子数と同じ区間の品質情報を対応付けられるが、各設置期間の上限は175日と167日だった。次はSan Joseの2019年について、乾燥時も含む記録間隔、区間ごとの予定サンプル数、欠落・重複時の処理、同一機器の継続を公開資料で確認する。

简体中文　Sugar Pine 的粒子计数与质量信息对应同一时间窗，但两次部署分别最多覆盖175天和167天。下一步核查圣何塞站2019年的记录间隔、干燥时段覆盖、每个时间窗的预期样本数、缺失或重复样本的处理，以及仪器连续性。

### San Jose 2019 Parsivel configuration

🟢 [Done] A PSL product-inventory query limited to site `sjs`, instrument type 6 and calendar 2019 returned one installation ID (2311) for two archived ASCII products. The Raw product ID is 5706 and the Stats product ID is 5707. Both entries cover 2018-11-28 through 2022-05-11. This establishes a common archive installation and a way to select the site. The station ledger lists no site outages, but supplies neither a serial-number history nor an audit of logger transmissions. [Raw catalogue result](https://psl.noaa.gov/data/obs/data/view_data_type_detailed_xml.php?CategoryID=%25&AgencyID=%25&DataTypeID=1&SiteID=sjs&DataStateID=%25&InstTypeID=6&StartDate=2019-01-01&EndDate=2019-12-31) · [Stats catalogue result](https://psl.noaa.gov/data/obs/data/view_data_type_detailed_xml.php?CategoryID=%25&AgencyID=%25&DataTypeID=2&SiteID=sjs&DataStateID=%25&InstTypeID=6&StartDate=2019-01-01&EndDate=2019-12-31) · [Station ledger](https://psl.noaa.gov/data/obs/sites/view_site_details.php?siteID=sjs)

| Question | Evidence and decision |
| --- | --- |
| How many direct samples should a window contain? | The manufacturer documents a logger-controlled sampling mode. The local study formed five-minute intervals after selecting rain events and filtering drops. Neither source gives the 2019 PSL logger configuration, the number of distinct telegrams expected in a Stats window, or whether it emitted records during dry weather. [Operating manual, §7.2](https://psl.noaa.gov/data/obs/instruments/OpticalDisdrometerV1.pdf#page=17) · [Local study, §2.1](https://www.mdpi.com/2073-4433/14/6/1029) |
| Can a zero count be accepted? | The published Stats format counts accepted, rejected and clock-excluded samples. The reviewed material does not specify how an absent, repeated or substituted telegram contributes to these counters at San Jose. For example, losing one transmission and counting another twice could leave the expected total unchanged. Until distinct coverage and serial continuity can be checked, a zero with zero reported errors is ambiguous. [PSL Stats dictionary](https://psl.noaa.gov/data/obs/data/view_data_type_info.php?DataOperationalID=683&OperationalID=610&SiteID=spd) |
| Does 2019 have enough capacity? | The 365 calendar dates allow at most 31,536,000 seconds. To fit 70,212 complete, consecutive, nonoverlapping windows of equal length, each must be at most 449 whole seconds. At 450 seconds even the ideal ceiling is only 70,080. The archived reporting interval is unresolved. Neither 180 eligible fit dates nor 70,212 usable arrivals can be established from deployment dates. |

⭕️ [Pending] Hold San Jose until dated acquisition settings and the logger's treatment of missing and repeated transmissions are documented. No development files were enumerated, no observations were retrieved, and all holdouts stayed sealed. Exact-current recurrence, history contrasts and both delayed classes remain untested. Earlier negative results and comparison thresholds stand.

For the next metadata check, Barbados Cloud Observatory identifies its instrument by serial (451995) and publishes time-indexed fields for particle count, sample interval, sensor status and serial. This directly addresses two missing facts at San Jose. Establish their timing and provenance and check the storage boundaries before selecting any development data. [BCO instrument and dataset schema](https://tcodata.mpimet.mpg.de/BCO/parsivel2/index.html)

日本語　San Joseの元電文と集計値は同じ設置IDに対応する。欠落した電文を区別する規則と機器番号の継続性は確認できなかった。180有効日・70,212件は未確定のため取得を保留し、次は各時刻の測定間隔と機器番号が公開されているバルバドスの451995号機を調べる。

简体中文　圣何塞的原始报文和汇总值对应同一安装编号。公开资料尚未说明如何识别缺失或重复的报文，也未证实仪器序列号在全年保持一致。暂缓获取数据。下一步核查巴巴多斯451995号仪器，其公开格式为每个时间点提供采样间隔和序列号。

### Barbados Parsivel 451995 source and storage audit

🟢 [Done] The Barbados Cloud Observatory configured the instrument to push one telegram per minute over a serial connection. Each telegram carries the instrument date and time (%20/%21), sample duration in seconds (%09), detected and validated particle count (%11), serial number (%13), status (%18) and error code (%25). In the catalogue's default processing revision, `ed74299`, the reader maps %11 directly to the signed 32-bit integer `number_of_particles`. The status flag triggered by rain rates above 20 mm/h applies to rain-rate reliability. It cannot certify completeness of the particle count. [Site configuration](https://gitlab.dkrz.de/tco/bco/-/blob/ed74299/instrument_docs/parsivel2/README.md) · [Fixed reader](https://gitlab.dkrz.de/tco/bco/-/blob/ed74299/packages/bcoproc/src/bcoproc/l1/parsivel2.py) · [Instrument fields](https://tcodata.mpimet.mpg.de/BCO/parsivel2/index.html)

| Check | Evidence and consequence |
| --- | --- |
| Dry interval or missing telegram | The reader retains a complete zero-count row, drops rows with missing fields, skips undecodable or undated lines and attempts to recover a timestamped suffix from damaged lines. It does not insert a zero for a missing minute. Its monotonicity check permits equal timestamps. A later audit would need one distinct, intact telegram of the expected duration and serial per used window, with valid instrument status. The published count alone cannot establish that a row was intact before cleaning. [Reader, lines 183–212 and 271–317](https://gitlab.dkrz.de/tco/bco/-/blob/ed74299/packages/bcoproc/src/bcoproc/l1/parsivel2.py#L183) |
| UTC and delayed outcome | The provider defines the time coordinate as UTC. The reader joins the telegram date and time and retains the sample duration separately. The product metadata has no time bounds, and the reviewed sources do not establish whether the timestamp marks the beginning or end of the counted minute. The nightly UTC transfer schedule dates the file handling. It cannot set the time when an individual count becomes available for prediction. [Coordinate convention](https://tcodata.mpimet.mpg.de/datasets.html#coordinate-conventions) · [Fixed conversion](https://gitlab.dkrz.de/tco/bco/-/blob/ed74299/packages/bcoproc/src/bcoproc/l1/parsivel2.py#L286) |
| Can development be read in isolation? | The default Zarr (`ed74299/0`) declares 1,476,118 positions on the time axis. The particle count, serial, duration and status arrays each use chunks of 4,194,304 positions. The time array uses chunks of 16,000,000. Each of these arrays therefore occupies one time chunk for the entire deployment. A client-side 2024 slice would fetch other years. The available `main/2` metadata also shows one chunk each for count and time. The other two revision/build combinations returned HTTP 404 for consolidated metadata. [Published catalogue](https://tcodata.mpimet.mpg.de/BCO/catalog.yaml) · [Default storage metadata](https://swift.dkrz.de/v1/dkrz_948e7d4bbfbb445fbff5315fc433e36a/airflow_production/BCO.parsivel_451995_ed74299_0.zarr/.zmetadata) · [Alternate storage metadata](https://swift.dkrz.de/v1/dkrz_948e7d4bbfbb445fbff5315fc433e36a/airflow_production/BCO.parsivel_451995_main_2.zarr/.zmetadata) |

⭕️ [Pending] The provider documents daily compressed Level 0 files and a year/month path for this serial. The documented destinations are institute storage paths. A publicly retrievable, development-only daily inventory remains unverified. For a metadata screen, use February–September 2024 for fit (243 calendar days), October–December for confirmation (92), and reserve 2025 as holdout. February starts after the logged December–January outage. At the documented minute cadence the development ceiling is 482,400 windows across 335 days, before gaps, quality checks, history or outcome exclusions. The calendar allows 180 eligible fit days and 70,212 development arrivals in principle. Actual eligibility, exact-current repetition, contrasting histories and both delayed classes remain unmeasured. Only documentation, code and storage metadata were read. No observation or coordinate chunks were fetched. Prior negative results, comparison conditions and test seals stand. [Dated instrument log and daily filename rule](https://gitlab.dkrz.de/tco/bco/-/blob/ed74299/airflow/dags/bcologs/__init__.py#L1015)

日本語　451995号機は粒子数を毎分送信し、固定版の変換器は欠損欄のある行を除外する。2024年2〜12月の暦上限は482,400件。公開Zarrでは件数と時刻がそれぞれ全期間で1チャンクとなるため取得を保留した。日別の元電文を開発期間だけ取得できる経路と、UTC時刻が測定区間のどの端を表すかが未確認。

简体中文　451995号仪器每分钟发送粒子计数，固定版本的转换器会舍弃字段缺失的记录。2024年2月至12月的日历上限为482,400个时间窗。公开Zarr将整个时期的计数和时间分别存入单个数据块，因此暂缓获取。仍需确认可单独获取开发期逐日原始报文的公开途径，以及UTC时间戳对应的测量区间端点。

### Barbados daily access and interval endpoint

⭕️ [Pending] MPI's RAMADDA service publishes selected institute datasets through entries configured by the operator. A local daily filename alone does not establish public access. A public metadata search for `Parsivel` bounded to 2024-02-01 through 2024-12-31 returned no matches. A second search for the expected daily filename `Parsivel2_BCO_20240411.dat.bz2` within that period also returned an empty listing. These checks leave a public mirror unverified. [MPI publication procedure](https://wiki.mpimet.mpg.de/doku.php?id=observations:ramadda) · [Bounded RAMADDA search](https://observations.mpimet.mpg.de/repository/search/do?text=Parsivel&datadate.from=2024-02-01&datadate.to=2024-12-31)

The manufacturer's telegram specification identifies the date and time from the sensor clock. The site transmits that clock reading with the particle count and sample duration every minute. Neither document assigns the clock reading explicitly to the beginning or end of that accumulation. The precise time at which the count is available for delayed prediction remains unresolved. The 482,400-window calendar ceiling and the 2025 seal from the previous audit stand. [Manufacturer manual, §11.2](https://www.ott.com/download/operating-instructions-present-weather-sensor-ott-parsivel2-without-screen-heating-1/) · [Site telegram configuration](https://gitlab.dkrz.de/tco/bco/-/blob/ed74299/instrument_docs/parsivel2/README.md)

### Mario Zucchelli five-minute particle counts

🟢 [Done] Screened the CNR-ISAC Parsivel at Mario Zucchelli Station, Antarctica, using release 1.0.2. The provider defines each time as the **end** of a five-minute UTC accumulation. Thus a count labelled 00:05 covers seconds 00:00:01 through 00:05:00. The integer `spectrum` contains counts by diameter and velocity for each interval. A fixed pair of bins could provide a discrete current state. The producer processes spectra regardless of precipitation type. Dry-window completeness still needs verification. [Producer's release and variable definitions](https://zenodo.org/records/22922844)

| Check | Metadata result |
| --- | --- |
| Development-only access | The catalogue lists all 12 monthly files for 2018 as separate objects with MD5 entries, totalling 456,598,840 bytes. This is a listed size, with zero observation bytes retrieved. For a feasibility screen, use January–September 2018 for fit and October–December for confirmation. Reserve 2019 as holdout. [Versioned file inventory](https://zenodo.org/api/records/22922844/files) |
| Calendar capacity | The 273 fit dates and 92 confirmation dates give at most 78,624 and 26,496 five-minute slots, respectively. The development ceiling of 105,120 leaves 70,212 usable arrivals and 180 eligible fit days possible before exclusions. The catalogue establishes neither usable total. |
| Complete interval and valid zero | The producer sums a five-minute spectrum when at least three of the five one-minute inputs are available. The published schema lists monthly coverage but no per-window number or mask of contributing minutes. Three observed zeros and two missing minutes can therefore yield the same bin count as five observed zeros. This ambiguity also applies to positive sums. The monthly coverage figure cannot identify which windows qualify. [Aggregation rule and schema](https://zenodo.org/records/22922844) |

⭕️ [Pending] Hold acquisition until the producer's original date-isolated minute records or a per-window completeness record can identify all five direct measurements from a stable instrument. The MALOX summer precipitation-event product has a different selection rule and cannot supply unselected dry-period controls. Same-current recurrence, contrasting histories and support for both delayed classes remain unmeasured. No observations were downloaded, trained on or scored. Earlier negatives, thresholds and test seals remain in force. [MALOX dataset scope](https://amrdcdata.ssec.wisc.edu/dataset/malox-mario-zucchelli-radar-disdrometric-snow-gauge-measurements-summer-precipitation-events)

日本語　バルバドスの日別配布と時刻の端点は確認できなかった。マリオ・ズッケッリ基地ではUTCの区間終了時刻と開発用12か月の個別配布を確認した。5分値は3分の観測でも成立するため、元の5分すべてが揃った区間を特定するまでは取得を保留する。

简体中文　巴巴多斯的逐日公开下载途径和时间戳所指的区间端点仍未确认。马里奥·祖凯利站明确标注UTC区间结束时间，2018年的12个月文件可分别获取。五分钟计数只需三个有效分钟即可生成，因此在能够逐窗识别五分钟完整观测之前，暂缓获取数据。

### Mario Zucchelli minute provenance follow-up

⭕️ [Pending] The reviewed sources establish that the OTT Parsivel measured minute spectra. They do not identify which 2018 five-minute sums contain five distinct, valid minutes from the same instrument.

| Public record | What it establishes for 2018 |
| --- | --- |
| CNR distribution metadata | The national catalogue's ISO record supplies one distribution URL, the Zenodo collection DOI. In release 1.0.2 every listed object matches the monthly five-minute filename pattern. There are 12 such objects for 2018 and no separately listed minute archive or completeness mask. The published variable definitions give no per-window count of contributing minutes. [CNR distribution record](https://antarcticdatacenter.cnr.it/geonetwork/srv/api/records/ed6ea5bf-3f59-467b-9914-f4db387bb55d/formatters/xml) · [Release inventory](https://zenodo.org/api/records/22922844/files) · [Variable definitions](https://zenodo.org/records/22922844) |
| Deployment and incident reports | The field team records a levelled Parsivel on the PAT roof acquiring data from November 11, 2017. It describes stream interruptions requiring PC restarts during backups. The following expedition reports operation at the same site. The joint radar–Parsivel study also cites time synchronization, maintenance and power issues in its period selection. These reports document deployment and real interruptions without identifying serial, status and UTC coverage for each 2018 minute. The study's exclusions cannot assign specific gaps to the Parsivel. [Installation and backup incidents, pp. 54–56](https://mzs.rm.ingv.it/rapporti_campagna/CA_2017-2018.pdf#page=54) · [Following expedition, APP](https://www.pnra.aq/sites/default/files/report%20spedizioni/Report_2019_XXXIV%20spedizione.pdf#page=52) · [Joint study, §2](https://www.mdpi.com/2072-4292/14/1/82) |
| MALOX one-minute spectra and quality | The publisher identifies a Thies LPM. Its event files sample one minute's particle spectrum every five minutes and attach a quality score to that instrument. Even a perfect score leaves the other minutes and the OTT instrument's status unknown. [PANGAEA product dictionary](https://doi.pangaea.de/10.1594/PANGAEA.921490) · [Observatory instrument register](https://www.climantartide.it/strumenti/disdrometri/index.php?lang=en) |

The ceiling remains 105,120 development slots, with at most 273 calendar days for fit. Neither 180 eligible fit days nor 70,212 usable arrivals can be certified. Reopen only on publication of date-isolated, attributable native minutes or a producer record of complete windows. No observation files, test-period values or model scores were accessed. Existing negative results and seals stand.

🟠 [Next] Prioritize the single TU Delft PAR001 disdrometer at Cabauw for a 2022 metadata check. The provider describes one-minute counts, UTC times and laser status. The 4TU catalogue lists individually named monthly files, and the April file's published schema identifies the logger project. This permits a direct check of how a missing telegram differs from an observed zero. At one minute the annual ceiling is 525,600 before exclusions. Verify the full inventory, endpoint convention, handling of repaired records and dated hardware identity before budgeting retrieval. No Cabauw data were retrieved. [Instrument specification](https://research.tudelft.nl/en/datasets/tu-delft-optical-disdrometer-data-par001-at-cabauw-2/) · [4TU monthly catalogue](https://opendap.4tu.nl/thredds/catalog/data2/djht/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/1/catalog.html) · [April metadata and logger reference](https://opendap.4tu.nl/thredds/dodsC/data2/djht/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/1/PAR001_Cabauw_202204.nc.html)

日本語　CNRの配布記録には、2018年のParsivelについて5分すべての実測を識別できる資料が見当たらなかった。同じ基地のMALOX品質値は別機種のThies LPMに対応する。取得を保留し、次はCabauwのPAR001で粒子数・欠測・機器履歴の対応を確認する。

简体中文　CNR公开目录未提供可逐窗确认五个实测分钟的2018年Parsivel记录。同站MALOX质量评分来自另一台Thies LPM。暂缓获取，下一步核查Cabauw的PAR001粒子计数、缺测处理和仪器历史。

### Cabauw PAR001 minute counts in 2022

🟢 [Done] Screened TU Delft's PAR001 monthly NetCDF release **v1**. The archived THREDDS catalogue lists each filename from `PAR001_Cabauw_202201.nc` through `PAR001_Cabauw_202212.nc` individually. The twelve displayed sizes sum to approximately 60.3 MB. The DOI record's own file list contains the README, while THREDDS lists the observations. The direct XML endpoint reset the connection during this audit, so the check establishes the published inventory only. No byte-exact transfer budget or current download availability was certified. [Versioned catalogue](https://opendap.4tu.nl/thredds/catalog/data2/djht/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/1/catalog.html) · [v1 release metadata](https://data.4tu.nl/v2/articles/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/versions/1)

| Question | Evidence and decision |
| --- | --- |
| Which minute and count? | The April v1 dictionary defines `epoch_time` as the UTC end of the one-minute observation, rounded to the nearest second. `number_particles_validated` is the integer from Parsivel field 11. Its missing value is −1, so zero is a possible measured count. Field 25 (`error_code`) distinguishes OK (0), dirty screens (1 or 2), laser damage (3) and missing (−1). A future audit would need a complete minute with a nonnegative count and OK status. [April variable definitions](https://opendap.4tu.nl/thredds/dodsC/data2/djht/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/1/PAR001_Cabauw_202204.nc.html) |
| How does a gap appear? | The release README describes a separate R program that combines daily records, inserts missing values for gaps and preserves measured values. The April time dimension has 43,199 rows versus 43,200 calendar minutes. Even a stored row may contain a missing count or error code. The README does not specify what happens to two polls assigned to the same second or how to identify a shortened exposure after restart. Neither adjacency nor OK status resolves those cases. [v1 README, §§2–3](https://data.4tu.nl/file/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/4b717408-92a0-4b42-9526-c3f890b94979) |
| Which hardware produced it? | The public logger configuration at revision `1330da2` (September 2024) assigns serial **450542** to PAR001. Its logger timestamps the poll and its daily exporter uses the recorded UTC timestamp. The SQLite schema makes the row ID unique and allows repeated timestamps. The April monthly schema names PAR001 but exposes neither a serial field nor a per-row sample duration. The reviewed evidence does not establish the deployed 2022 revision, hardware continuity or how the monthly R export resolved collisions. Both the raw Parsivel and processed disdrometer metadata queries for Cabauw in 2022 returned empty lists in Cloudnet. [Site configuration](https://github.com/ruisdael-observatory/disdroDL/blob/1330da2e62782dc361f90a3afcbd3576ef205e7b/configs_netcdf/config_PAR_001_CABAUW.yml) · [Logger](https://github.com/ruisdael-observatory/disdroDL/blob/1330da2e62782dc361f90a3afcbd3576ef205e7b/main.py) · [Database schema](https://github.com/ruisdael-observatory/disdroDL/blob/1330da2e62782dc361f90a3afcbd3576ef205e7b/modules/sqldb.py) · [Cloudnet raw inventory](https://cloudnet.fmi.fi/api/raw-files?site=cabauw&instrument=parsivel&dateFrom=2022-01-01&dateTo=2022-12-31) · [Processed inventory](https://cloudnet.fmi.fi/api/files?site=cabauw&product=disdrometer&dateFrom=2022-01-01&dateTo=2022-12-31) |

⭕️ [Pending] For the capacity check use January–September 2022 for fit (273 calendar days) and October–December for confirmation (92). Reserve 2023 as holdout. At 60 seconds the calendar ceilings are 393,120 and 132,480 windows respectively. The combined 525,600 ceiling allows the 70,212-arrival target in principle. The number of eligible fit days, repeated exact counts, contrasting histories and support for both delayed classes remain unknown. Reopen acquisition planning only with the dated serial history and producer evidence for duplicate and partial intervals. No observation files, coordinate arrays or holdout records were retrieved. Earlier failures, comparison thresholds and test seals stand.

日本語　2022年の月別12件、UTCの計数終了時刻、粒子数ゼロと欠測値−1の区別を確認した。製造番号450542は2024年の設定で確認できる。2022年の機器の継続性と重複・部分区間の扱いが未確定のため取得を保留する。

简体中文　已核实2022年12个月的文件目录、UTC计数结束时间，以及零计数和缺测值−1的区别。序列号450542见于2024年的配置。2022年的仪器连续性及重复或不完整时间窗的处理仍待核实，暂缓获取。

### Cabauw commissioning and short polls

⭕️ [Pending] The instrument registry ties PAR001 to serial **450542** and gives a commissioning date of **2020-06-22**. The public record supplies no dated history of swaps or outages during 2022. The registry log endpoint required authentication (HTTP 401). The Cabauw study describes two units with separate clocks. Its comparisons cannot identify which serial supplied every archived minute. [Instrument PID record](https://hdl.handle.net/api/handles/21.12132/3.c55b141f99424547) · [Cabauw study](https://amt.copernicus.org/articles/17/4789/2024/index.html)

The logger documentation gives a Cabauw example with serial 450542, **59 seconds** in sample-interval field 09 and **OK** in error field 25. This is a format example from 2024. It establishes that OK can accompany a short poll. Its frequency in the 2022 release is unknown. The April v1 dictionary omits the interval and serial fields. The release README explains gap filling but gives no rule for short polls or collisions at a rounded timestamp. Acquisition remains on hold. [Documented telegram](https://github.com/ruisdael-observatory/disdroDL/wiki/Parsivel) · [April v1 dictionary](https://opendap.4tu.nl/thredds/dodsC/data2/djht/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/1/PAR001_Cabauw_202204.nc.html) · [v1 export description](https://data.4tu.nl/file/7f3cbf43-c2a2-4db4-8a55-d5ca0ee3abec/4b717408-92a0-4b42-9526-c3f890b94979)

### Palaiseau Parsivel minute file inventory

🟢 [Done] Queried Cloudnet's raw-file **metadata** for Palaiseau, instrument type `parsivel`, from 2022-01-01 through 2022-12-31. All 373 entries name IPSL's instrument **450058**. Restricted the screen to the 348 filenames containing `_Lz1LpnF60secPrainratePsize_v01_` to avoid pooling different logger formats. These cover 346 distinct measurement dates. Nine files have status `invalid`. On February 23 and March 4 the directory also lists a processed file for the same date. On January 19–25 only invalid files occur in this family. The remaining 339 files total 83,571,703 listed bytes and each has a different date. The catalogue supports development-only file selection. File status does not certify individual minutes. [Bounded file inventory](https://cloudnet.fmi.fi/api/raw-files?site=palaiseau&instrument=parsivel&dateFrom=2022-01-01&dateTo=2022-12-31) · [Instrument identity](https://hdl.handle.net/21.12132/3.7e13f3f243854ae8)

| 2022 development partition | Distinct dates with a processed file | Calendar ceiling at 1,440 minutes per listed date |
| --- | ---: | ---: |
| January–September fit | 248 | 357,120 |
| October–December confirmation | 91 | 131,040 |
| Total | 339 | 488,160 |

The inventory leaves room for 180 eligible fit days and 70,212 development arrivals. Missing polls, incomplete exposures and windows without valid history or delayed outcomes reduce usable support. Repeated exact counts, contrasting histories and both delayed classes remain unmeasured. The 2023 holdout stays sealed.

🟠 [Next] Identify the 2022 site configuration or column dictionary for this filename family. The November 2022 SIRTA workshop specifies one-minute UTC sampling and illustrates a telegram containing interval (09), particle count (11), serial (13) and error (25). It describes several acquisition methods. Cloudnet accepts multiple formats and can obtain a headerless file's field order from a separate configuration. The reviewed workshop and directory metadata do not establish which fields the Palaiseau logger retained or whether its timestamp marks the start or end of the measured interval. Resolve those points and missing/duplicate handling before registering any acquisition. This screen used public documentation and catalogue metadata only. Existing negative results and comparison conditions stand. [ACTRIS acquisition guidance, pp. 4–14](https://actris.eu/sites/default/files/inline-files/Sess05-2022_CCRES_Dupont-DCRCC-DD-monitoring.pdf#page=4) · [Cloudnet format guidance](https://docs.cloudnet.fmi.fi/upload-file-types/parsivel.html)

日本語　Cabauwの450542号機は2020年に使用を開始した。公開電文例には正常コードの59秒計測があり、2022年の月別版で短い計測や重複を識別できるかは未確認。代替候補Palaiseauの同一形式・同一製造番号では、無効ファイルを除くと訓練248日、確認91日が目録に載る。次に現地ロガーの列定義とUTC時刻の意味を確認する。

简体中文　Cabauw的450542号仪器于2020年启用。公开报文示例中有一次59秒的采样带有正常状态码。仍需核实2022年月文件如何处理短采样和重复记录。Palaiseau目录中，同一格式和序列号的文件排除无效项后，覆盖训练期248天、确认期91天。下一步核实当地记录器的字段和UTC时间戳的含义。

### Palaiseau 2022 logger format

🟢 [Done] SIRTA's v1.1.7 source (commit `59730c88`, November 28, 2022) names the `Lz1LpnF60secPrainratePsize_v01` family in a conversion test for November 1. This ties the field mapping to the site and format. The audit read the source and configuration only. [Site's conversion test](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/test/test_01_run_1a.py#L48-58) · [Station configuration](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/conf/conf_parsivel_Lz1Lpn.py)

| Question | Finding from the versioned source |
| --- | --- |
| What does each row measure? | After date and time, the sixth scalar is `n_parts`, the number of detected particles. The writer stores it as a signed 32-bit integer. The reader defines optics status 0–3. The July reader lacked that column, and the November release added support for it. The release dates do not date a logger change at the site. Neither version decodes a poll duration or hardware serial. The inventory's serial 450058 applies at file level. [Field order and status codes](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/processing_modules/parsivel.py#L31-48) · [Integer output](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/processing_modules/parsivel.py#L832-843) · [July reader](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/625841b6/processing_modules/parsivel.py) · [Changelog](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/CHANGELOG) |
| When is the count available? | For a 2022 date, the reader parses the raw clock and subtracts a fixed 60 seconds. It writes that adjusted time against a UTC epoch. This is consistent with relabelling an end timestamp as the nominal start. Neither the reader nor its time coordinate supplies measured interval bounds or establishes when a shortened poll became available. Using its earlier timestamp as the prediction time could expose the current interval's count too early. [Dated configuration](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/processing_modules/parsivel.py#L215-238) · [Timestamp conversion](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/processing_modules/parsivel.py#L359-375) · [Output time coordinate](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/processing_modules/parsivel.py#L590-610) |
| Can gaps and repeated times be resolved? | The scalar reader concatenates the input rows and the driver filters by date. This path neither inserts a particle count for an absent minute nor rejects equal timestamps. The driver sums spectra with equal time, size and speed keys. A summed spectrum cannot establish that a single intact poll produced it. [Concatenation](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/processing_modules/parsivel.py#L495-514) · [Date filter and spectrum grouping](https://gitlab.in2p3.fr/ipsl/sirta/parsivel/-/blob/59730c88/parsivel_0a_to_1a.py#L110-131) |

⭕️ [Pending] Hold acquisition of this Palaiseau release. The nominal 488,160-minute ceiling still leaves eligible days, repeated current counts, contrasting histories and both delayed classes unknown. A dated logger specification or an independent per-poll record would be needed to identify full exposures and their completion time. The 2023 holdout stays sealed.

### Voulund development access

The DTU/DMI Voulund archive documents one-minute Parsivel² observations over about 1.67 years. The project database dictionary distinguishes detected and validated particle counts and lists a sample interval in seconds, sensor status and station name. The report dates the start of continuous raw size/speed recording to April 23, 2018. The meaning of the archived interval, instrument serial and UTC endpoint still need station-specific evidence. [Voulund release](https://doi.org/10.11583/dtu.14501628.v2) · [EROSION report, tables 2 and 5](https://www.rain-erosion.dk/-/media/sites/erosion/publications/reports/erosion-d1-4-data_dsd_selected_sites_1year_database_20190620.pdf)

For a metadata screen, use May 2018–January 2019 for fit (276 days) and February–April 2019 for confirmation (89). Reserve May–September 2019 for a sealed test period. At one minute the development calendar ceiling is 525,600, including 397,440 fit windows. Both the 180-day and 70,212-arrival targets fit on the calendar. Actual support is unknown.

🟠 [Next] Establish development-only access first. The v2 manifest lists one NetCDF file spanning January 2018–October 2019 (2,462,962,500 bytes) and a ZIP (21,987,291 bytes) without a member list in the manifest. Seek a published index of dated files or a documented server-side date selection. If available, check the Voulund column dictionary and sensor history, including UTC interval endpoints, measured exposure, missing and duplicate records. No observation files, ZIP members, development or test values were retrieved. Prior failures, thresholds and seals stand. [Versioned file manifest](https://api.figshare.com/v2/articles/14501628/versions/2)

日本語　Palaiseauの2022年版変換器は粒子数を整数で出力し、元時刻から一律60秒を引く。各行の実計測秒数と製造番号は読み取らず、同じ時刻の粒子数行も排除しないため取得を保留する。Voulundは開発期間の暦上限が525,600件で、次に開発期間だけを取得できる公開経路を確認する。

简体中文　Palaiseau的2022年转换器将粒子数保存为整数，并从原时间戳统一减去60秒。它不读取逐行实测时长和序列号，也不排除同一时刻的重复计数行，因此暂缓获取。Voulund开发期的日历上限为525,600个时间窗，下一步核实能否单独获取开发期数据。

### Voulund archive boundaries and fields

🟢 [Done] Inspected structural metadata for the two files in DTU release v2 using HTTP byte ranges. For ZIP file 57591214 (21,987,291 bytes), the 22-byte footer points to a 995-byte central directory starting at byte 21,986,274. All 12 member names were read from that directory. No member was opened. For NetCDF file 27780360 (2,462,962,500 bytes), the classic CDF-1 header ends immediately before byte 7,300. No coordinate or observation arrays were read. [Versioned file IDs, sizes and checksums](https://api.figshare.com/v2/articles/14501628/versions/2)

| Check | Finding |
| --- | --- |
| Can the ZIP isolate the fixed dates? | Its six ATM4 files and six PAR files span different periods and formats. The member ending in `092018_032019.ATM4` falls within development, but the one ending in `032019_15052019.ATM4` covers April and crosses the May 1 holdout boundary. There is no separate April 2019 member. The earlier `042018_092018.ATM4` also starts before the May 2018 fit period. Selecting whole members cannot isolate the complete registered development period. |
| Is the NetCDF date-addressable? | There are 589,788 records across the entire release. The record section starts at byte 7,812 with a stride of 4,176 bytes, consistent with the exact published size. The header supplies first and last collection times but no date-to-record index. Byte-range support alone does not establish the offsets for May 2018 through April 2019. Counting nominal minutes from the first record would assume gap-free coverage. |
| Which quantities and times are identifiable? | The actual export defines `number_of_particles`, `sample_interval` (seconds) and `status` as per-record signed integers, each with fill value −9999. Zero is distinct from fill. The time unit is minutes since the Unix epoch, with no bounds or endpoint label. The header describes onboard quality control, gives the instrument model and contains no serial or replacement ledger. It does not document whether shortened or repeated polls were retained or how the interval was populated across the two raw formats. The shared NetCDF reader maps a count named `particles`; that source name differs from this file's header. [NetCDF reader at the reviewed revision](https://github.com/ltelab/disdrodb/blob/ccca01c72afc0ec074180ebe1e57c83bd29e1682/disdrodb/l0/readers/PARSIVEL2/DENMARK/EROSION_nc.py#L35-L60) |
| Does the text reader resolve provenance? | The ATM4 reader maps telegram IDs 09, 11 and 18 to interval, count and status. It builds time from sensor date/time (21/20) and leaves the serial mapping (13) disabled. The PAR path identifies a scalar particle count but has no named measured interval. The common reader fills absent output columns with missing values. The station metadata gives nominal 60 seconds and no serial. Its issues file contains commented examples only. These sources cannot certify full, unique exposures for the archive. [Raw reader](https://github.com/ltelab/disdrodb/blob/ccca01c72afc0ec074180ebe1e57c83bd29e1682/disdrodb/l0/readers/PARSIVEL2/DENMARK/EROSION_raw.py) · [Station metadata](https://github.com/ltelab/DISDRODB-METADATA/blob/32ab64e60d2c9e5036f76505823ba081cf9a3d92/DISDRODB/METADATA/DENMARK/EROSION/metadata/Voulund.yml) · [Station issues](https://github.com/ltelab/DISDRODB-METADATA/blob/32ab64e60d2c9e5036f76505823ba081cf9a3d92/DISDRODB/METADATA/DENMARK/EROSION/issue/Voulund.yml) |

⭕️ [Pending] Hold Voulund acquisition. The 525,600 development calendar slots remain an upper bound. A published daily index or date-filtered service would address access. Dated instrument identity and the timing and quality rules would still need evidence. May–September 2019 stays sealed.

### Julich daily logs and telegram

🟢 [Done] Jülich (JOYCE-CF, Germany) documents one-minute measurements. The date-bounded Cloudnet raw inventory lists exactly one `parsivel_jue_YYYYMMDD.log` per calendar day in 2022. All 365 entries are marked processed and name serial **403479** (PID ending in `3.2a1ca46ed70c4929`). They total 2,409,712,928 listed bytes. Daily objects allow the development files to be selected individually. For metadata screening, January–September provides 273 fit dates (393,120 nominal minutes) and October–December 92 confirmation dates (132,480). Reserve 2023 as holdout. The 180 eligible fit days and 70,212 development arrivals are possible on the calendar. A directory entry cannot establish a day of good polls, repeated counts, contrasting histories or delayed class support. [Bounded raw inventory](https://cloudnet.fmi.fi/api/raw-files?site=juelich&instrument=parsivel&dateFrom=2022-01-01&dateTo=2022-12-31) · [Site operation and history](https://obs.meteo.uni-koeln.de/doku.php?id=disdrometer)

The public calibration queries for this PID on January 1 and December 31 return the same timestamp format and telegram order. Both specify fields 09 (sample interval), 11 (particle count), 13 (serial), 18 (status) and 25 (error). The 2022 ACTRIS workshop describes the same sequence for the University of Cologne recording method and instructs operators to use a UTC PC clock. The timestamp in the configuration carries no UTC offset. Neither two matching configurations nor the workshop establishes how each 2022 file was timestamped around the end of a poll or handled duplicates and restarts. [January configuration](https://cloudnet.fmi.fi/api/calibration?instrumentPid=https://hdl.handle.net/21.12132/3.2a1ca46ed70c4929&date=2022-01-01) · [December configuration](https://cloudnet.fmi.fi/api/calibration?instrumentPid=https://hdl.handle.net/21.12132/3.2a1ca46ed70c4929&date=2022-12-31) · [Recording instructions, pp. 8–13](https://actris.eu/sites/default/files/inline-files/Sess05-2022_CCRES_Dupont-DCRCC-DD-monitoring.pdf#page=8)

🟠 [Next] Seek the 2022 Jülich logger configuration history and timestamp convention. Establish the UTC time at which a complete count was available, how a short exposure or missing poll is distinguished from a measured zero, and how repeated times are identified. Use those findings before fixing a development acquisition budget. Prior failures, comparison conditions and test seals stand.

日本語　VoulundのNetCDFヘッダーで粒子数・実測間隔を格納する欄・状態・欠測値を確認した。ZIPには2019年4月と封印対象の5月を分離する境界がなく、取得を保留する。Jülichでは2022年の365日すべてに製造番号403479の日別目録があり、年初と年末の設定に計測間隔・粒子数・製造番号・状態・エラーがある。次にUTC記録時刻と計測終了の関係を調べる。

简体中文　Voulund的NetCDF文件头定义了粒子数、采样间隔、状态及缺测值。ZIP将2019年4月与封存期5月的一部分放在同一成员中，暂缓获取。Jülich在2022年全年有365份逐日目录记录，均对应序列号403479。年初和年末的配置都列出采样间隔、粒子数、序列号、状态和错误码。下一步核实UTC时间戳与采样结束的关系。

### Julich logger timing and duplicate polls

🟢 [Done] Queried Cloudnet's public calibration **history** for Jülich serial 403479 and considered entries effective through 2022-12-31. There is one telegram entry, effective 2013-08-16 and entered and updated 2026-08-05. The API takes the latest effective value of each key as of the requested date. This establishes a single retrospective decoding configuration for all 365 development dates. It identifies a fractional-second logger timestamp and fields 09 (interval), 11 (count), 13 (serial), 18 (status) and 25 (error). It contains no sensor clock fields 19–21, timezone offset or timestamp-trigger setting. [Instrument configuration ledger](https://cloudnet.fmi.fi/api/calibration?instrumentPid=https://hdl.handle.net/21.12132/3.2a1ca46ed70c4929) · [Versioned API implementation](https://github.com/actris-cloudnet/dataportal/blob/965790577c13835dd4a2a33a792d9d9938b28ab6/backend/src/routes/calibration.ts#L36-L63)

| Question | Evidence and consequence |
| --- | --- |
| At what point was a count available? | The 2022 Cologne workshop gives the same field order, calls for a UTC PC clock, and allows manual or file-based logger configuration. The site SOP gives a one-minute cadence. Neither source identifies the active 2022 timestamp trigger or relates the stored instant to the completed exposure. The instrument supports automatic transmission and polling. Inferring a measurement endpoint from the timestamp format or a nominal 60-second interval would assign an unverified time to a prediction. [Cologne recording setup, pp. 8–13](https://actris.eu/sites/default/files/inline-files/Sess05-2022_CCRES_Dupont-DCRCC-DD-monitoring.pdf#page=8) · [Site SOP](https://obs.meteo.uni-koeln.de/doku.php?id=disdrometer) · [OTT manual, appendix A](https://ftp.cptec.inpe.br/chuva/relampago_sao_borja/OTT_Parsivel_disdrometer_Brazil/OTT_Parsivel_manual_EN.pdf#page=39) |
| Can a dry minute be distinguished from a gap? | Field 11 supports integer zero on a received telegram. A missing telegram supplies no count. A prospective raw audit could reject a reported interval other than 60 seconds, incomplete records, a wrong serial and invalid status/error, and break the history and outcome window across a gap. This does not establish the exposure of the first telegram after restart. The reviewed CloudnetPy reader skips malformed rows. Its Level 1 path estimates interval from timestamp differences when field 09 is absent. An estimated interval cannot establish a complete exposure here. [Reader and validation](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/disdronator/parsivel.py#L274-L340) · [Interval handling](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/disdronator/parsivel.py#L582-L609) |
| Would duplicates survive conversion? | The reviewed converter sorts unique timestamps, takes the first input row for each timestamp and then filters by date. The output therefore loses evidence of conflicting counts at exactly equal times. Two copies carrying different PC timestamps present a separate ambiguity. The published field list has no poll sequence number. Raw multiplicity, including across daily file boundaries, would matter for any future audit. The inspected converter revision establishes processing behavior only. [Duplicate and date handling](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/instruments/disdrometer.py#L195-L222) |

⭕️ [Pending] Defer registration of a Jülich acquisition run until a dated site logger profile or producer specification ties its timestamp to receipt of a completed measurement and explains restart/replay behavior. The 525,600-slot calendar ceiling still gives no measured support for 180 valid fit days, 70,212 arrivals or contrasting histories and both delayed classes. No raw telegrams or processed observations were retrieved. The 2023 test period stays sealed.

### Kolsass and Hyytiala inventory screen

The site-specific Kolsass reader recognizes both an outer timestamp and sensor time. For serial 452063 the bounded raw-file inventories contain 73 entries in 2024 and 90 in 2025, including two marked uploaded in 2024. Even crediting every daily entry as a distinct eligible day yields at most **163 listed dates**, below 180 before reserving any dates for confirmation. Close this two-year screen. [2024 directory](https://cloudnet.fmi.fi/api/raw-files?site=kolsass&instrument=parsivel&dateFrom=2024-01-01&dateTo=2024-12-31) · [2025 directory](https://cloudnet.fmi.fi/api/raw-files?site=kolsass&instrument=parsivel&dateFrom=2025-01-01&dateTo=2025-12-31) · [Reader field order](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/disdronator/parsivel.py#L240-L266)

🟠 [Next] Prioritize FMI's Hyytiälä Parsivel23 (serial 291923, commissioned 2014-02-01). Its 2022 directory has 365 processed text files on 365 distinct dates for that serial. For a metadata screen, assign January–September to fit (273 dates) and October–December to confirmation (92), and reserve 2023 as holdout. At a **conditional** one-minute cadence the ceilings are 393,120 and 132,480 windows. The site reader extracts an outer timestamp and a separate labelled instrument telegram; missing fields can be carried as absent. This permits an investigation of clock provenance, but the reader does not establish when the outer clock was sampled or which tags occur in every file. Seek the producer's Parsivel23 logger and acquisition specification for these dates. Check the time standard, interval endpoint, duration, serial, status and duplicate handling before budgeting any download. Existing negative results, comparison conditions and test seals stand. [Daily inventory](https://cloudnet.fmi.fi/api/raw-files?site=hyytiala&instrument=parsivel&dateFrom=2022-01-01&dateTo=2022-12-31) · [FMI instrument record](https://hdl.handle.net/api/handles/21.12132/3.69dddc0004b64b32) · [Site reader](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/disdronator/parsivel.py#L439-L470)

日本語　Jülichの設定台帳で2022年に適用される電文定義を確認した。現地で時刻を付けるタイミングは確定せず、公開変換器は同一時刻の先頭行だけを残すため取得を保留する。Kolsassは2年分を合わせても目録上限163日。次はHyytiäläの365日分について、ロガー時刻とセンサー電文の対応を確認する。

简体中文　Jülich的配置历史确认了适用于2022年的报文字段。当地记录器加时间戳的时点仍待核实，公开转换器仅保留相同时间戳的第一行，因此暂缓获取。Kolsass两年目录合计最多163天。下一步核查Hyytiälä全年365天的记录器时间与传感器报文之间的对应关系。

### Hyytiälä Parsivel23 catalogue and timing audit

🟢 [Done] Added an offline check of the Cloudnet raw-file catalogue for site `hyytiala`, instrument PID `21.12132/3.69dddc0004b64b32`, serial 291923 and the 2022 development dates. Each accepted row must identify a processed `YYYYMMDDparsi23.txt` file for its measurement date, with a distinct UUID, positive byte size and published MD5. Repeated dates or UUIDs, a different instrument and dates outside development fail the check. Missing dates reduce the reported ceiling and make the inventory incomplete. A SHA-256 digest covers the sorted date, filename, UUID, byte size and published checksum tuples. It detects catalogue revisions even when the number of files stays constant. The checker takes JSON on stdin and never follows the file URLs. [Inventory checker](../scripts/eval/hyytiala_inventory.py) · [Recorded result](../data/processed/benchmark_fixtures/hyytiala_inventory_result_v1.json)

| 2022 development split | Distinct listed dates | Listed bytes | Nominal windows at 60 s |
| --- | ---: | ---: | ---: |
| January–September fit | 273 | 2,021,417,898 | 393,120 |
| October–December confirmation | 92 | 681,201,876 | 132,480 |

Reproduce the receipt from the repository root using the development-only metadata endpoint. Verification exits unsuccessfully if the catalogue differs from the recorded result. [Cloudnet catalogue](https://cloudnet.fmi.fi/api/raw-files?site=hyytiala&instrument=parsivel&dateFrom=2022-01-01&dateTo=2022-12-31)

```sh
curl -fsSL --max-filesize 2097152 'https://cloudnet.fmi.fi/api/raw-files?site=hyytiala&instrument=parsivel&dateFrom=2022-01-01&dateTo=2022-12-31' |
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3.10 scripts/eval/hyytiala_inventory.py --verify
```

**Cadence and timing.** Aldana et al. cite this exact instrument PID and describe one-minute counts in summer observations from 2014–2019. That supports the nominal cadence used above. Their rainfall filter removes low counts, so their analysed sample cannot establish both classes or dry-minute support here. The FMI record also identifies another instrument, Parsivel60, at the site. The Parsivel23 calibration-history request returned HTTP 404. The reviewed evidence does not date a 2022 logger configuration or identify whether its outer time marks the start, completion or receipt of a measurement. [Study, section 2.1](https://amt.copernicus.org/articles/18/793/2025/) · [FMI instrument record](https://hdl.handle.net/api/handles/21.12132/3.69dddc0004b64b32) · [Calibration query](https://cloudnet.fmi.fi/api/calibration?instrumentPid=https://hdl.handle.net/21.12132/3.69dddc0004b64b32)

**Missing and duplicate evidence.** The site reader takes the outer bracket timestamp to whole seconds with no explicit offset. The embedded OP4A parser assigns values by tag ID; a later occurrence overwrites the earlier value. A missing tag can become absent in the aligned array, and frames with parse errors can be skipped. The downstream converter keeps the first row for equal timestamps. This distinguishes an explicit zero count from a missing field in the raw format, but the conversion loses evidence needed to audit replayed or conflicting polls. Field definitions in the instrument manual cannot establish which tags appeared in the 2022 logs or the time at which any one count became available. [OP4A parser and site reader](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/disdronator/parsivel.py#L349-L370) · [Outer timestamp and missing fields](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/disdronator/parsivel.py#L439-L470) · [Duplicate handling](https://github.com/actris-cloudnet/cloudnetpy/blob/3ddb45fedf33362a4ec143c28a0c7d62776c9e6d/cloudnetpy/instruments/disdrometer.py#L195-L222)

⭕️ [Pending] Hold acquisition. The 525,600 nominal slots do not establish 180 eligible fit days, 70,212 usable arrivals, repeated exact current states, contrasting histories or support for both delayed classes. Reopen on a dated Parsivel23 logger specification tying the outer timestamp to a completed count and documenting restart/duplicate behavior. No observation files, training runs or test-period records were accessed.

🟠 [Next] Screen the next independent count series for a producer-defined UTC interval end and a per-record way to identify partial, missing and repeated measurements **before** auditing a full file inventory. If these are documented, apply the existing development split and support gates and register a bounded development audit. Historical failures, scalar controls and test seals stand.

日本語　2022年のFMI Parsivel23目録を機械照合し、訓練273日・確認92日の掲載を確認した。目録にない日付、日付・UUIDの重複、別機器、期間外、件数が同じままの版変更を検出する。ロガー時刻と計測終了の対応は未確認で、取得は保留。次候補では計測終了と欠測の根拠を目録の網羅性より先に確認する。

简体中文　机器核查确认2022年FMI Parsivel23目录覆盖训练期273天和确认期92天。检查器可发现目录缺日、日期或UUID重复、仪器或时段不符，以及文件数不变的版本变化。记录器时间戳与采样结束的关系仍未核实，暂缓获取。对下一候选源，先查采样结束时刻和缺测规则，再审查全年目录。

### Chandrayaan-2 XSM frame timing

🟢 [Done] Screened the single onboard detector's Level 1 housekeeping field `EventDetected`. It stores an integer number of detected events. The separate trigger counter can include events for which no energy was digitized. A candidate series would use one stable open-filter configuration during valid solar viewing. Daily Level 1 packaging allows a development-only request in principle. The analysis guide shows selection by date. [Archive specification, §§3.2–3.4 and housekeeping dictionary](https://www.prl.res.in/ch2xsm/static/ch2_xsm_dp_archive_sis.pdf) · [Ground calibration](https://arxiv.org/abs/2007.07326) · [Producer's daily archive guide](https://www.prl.res.in/ch2xsm/data_analysis)

**When is a count available?** The FPGA accumulates a one-second spectrum in one memory bank while sending the previous bank to the spacecraft. The spacecraft tags each packet with its clock, which ground processing correlates with UTC. XSMDAS v1.2 puts the last science row inside a light-curve range extending to its timestamp plus 0.999 seconds. These facts establish the sampling cadence and the software bin convention. They leave the offset between the Level 1 timestamp and the physical end of that bank's integration unresolved. Assigning the count to the wrong second would change the information available at a prediction cutoff. [Instrument design](https://arxiv.org/abs/1910.09231) · [Archive specification, §3.3](https://www.prl.res.in/ch2xsm/static/ch2_xsm_dp_archive_sis.pdf) · [XSMDAS v1.2 source distribution](https://www.prl.res.in/ch2xsm/static/ch2_xsmdas_20210628_v1.2.zip)

**Which records are complete and unique?** The producer reports that Level 1 processing removes duplicate packets from overlapping downlinks and skips corrupt packets. Frame number, FPGA time and packet time are available. The reviewed specifications leave the identity rule across resets and the disposition of conflicting copies open. A missing frame carries no count. A present frame with zero detected events can be valid. The discard flag identifies movement of the filter wheel. Neither a clear flag nor adjacent packet timestamps certify a full integration during startup or shutdown. [Processing paper, §3.1](https://arxiv.org/pdf/2007.11371) · [Level 1 schema and flag definitions](https://www.prl.res.in/ch2xsm/static/ch2_xsm_dp_archive_sis.pdf)

**Offline gap check.** The checker verifies the SHA-256 of the released `xsmgtigen.cpp` and compiles lines 232–255 of its frame-gap pass. The loop checks adjacent timestamps up to the penultimate row. It then closes the interval using the final row. These synthetic results cover that pass alone, before intersection with the other good-time intervals (GTIs). They establish neither an error in a delivered daily product nor behavior in a later release. [Checker](../scripts/eval/xsm_frame_gap_audit.py) · [Software releases](https://www.prl.res.in/ch2xsm/data_analysis)

| Input frame times (seconds) | Returned intervals (seconds) |
| --- | --- |
| 0, 1, 2, 3 | −0.01 to 3.99 |
| 0, 1, 5, 6 | −0.01 to 1.99 and 4.99 to 6.99 |
| 0, 1, 2, 6 | −0.01 to 6.99 |
| 0, 1, 1, 2, 3 | −0.01 to 3.99 |

Reproduce with a C++11 compiler and the producer's v1.2 software ZIP in `workspace/`. The command reads one source member and uses only the synthetic timestamps above.

```sh
unzip -p workspace/ch2_xsmdas_20210628_v1.2.zip xsmdas/src/xsmgtigen/xsmgtigen.cpp |
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3.10 scripts/eval/xsm_frame_gap_audit.py
```

⭕️ [Pending] For the illustrative 2022 split, continuous one-second sampling gives ceilings of 23,587,200 frames over 273 January–September fit days and 7,948,800 over 92 October–December confirmation days. Solar viewing, filter position, missing frames and incomplete histories can reduce usable support. The calendar permits 180 fit days and 70,212 development arrivals in principle. Effective days, arrivals, repeated exact counts, contrasting histories and both delayed classes remain unverified. The audit stopped before an annual inventory or acquisition. The 2023 holdout and all previous seals, comparison conditions and negative results stand.

🟠 [Next] Give priority to an independent count archive with explicit acquisition start and stop times, per-record completeness and a documented replay policy. Revisit XSM if the producer's packet and merge specification identifies the completed bank in UTC, short boundary frames and conflicting copies. Only then inventory development dates and register a bounded support audit.

日本語　XSMの1秒整数カウントを調査した。合成時刻で公開コードの欠測判定を検証すると、同じ4秒の時刻差でも途中なら区切られ、末尾なら一続きになった。積算終了時刻・短い積算・再送の競合を判別する根拠がそろうまで、年間目録と取得を保留する。

简体中文　核查了XSM的一秒整数计数。用合成时间戳验证公开代码后发现，同样相差四秒，位于中间时会切分区间，位于末尾时则会连成一个区间。在明确积分结束时刻、短积分和冲突重传的识别规则之前，暂缓核查全年目录和获取观测数据。

### Swift/BAT survey integrations and GOES-16 GLM

🟢 [Done] Screened two independent instruments using producer documentation only. Kept the illustrative split at January–September 2022 for fit, October–December 2022 for confirmation and 2023 for sealed testing.

**GOES-16 GLM.** NOAA distributes filtered lightning events grouped into flashes in 20-second products, selectable by date. Its guide describes approximate product boundaries and about 20.5 seconds of input telemetry. Flash/group quality and the fraction of events navigated refer to detected items. Level 0 error statistics cover transmission losses. The performance guide also documents skipping a second under event overload and reports historical duplicate events. The reviewed guides provide no 2022 per-frame accounting that resolves both conditions. A file with no events cannot establish twenty fully observed seconds with zero detections. Close the Level 2 event-count screen before an inventory. [NOAA archive description](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01527) · [Product guide, §§4.6 and 5.32](https://www.ospo.noaa.gov/resources/documents/PUG/GS%20Series%20416-R-PUG-L2%20Plus-0349%20Vol%205%20v3.0%20final.pdf#page=694) · [Performance guide, §§3.3.5 and 3.4.8](https://www.ncei.noaa.gov/sites/default/files/2021-08/GOES16_GLM_FullValidation_ProductPerformanceGuide.pdf)

**Swift/BAT.** Prioritize one physical detector and one native energy channel from the onboard survey histogram at Level 1. A row has an exposure, a data-quality flag, gain and offset indices, block mask and telemetry product identifiers. Slews and entry into the South Atlantic Anomaly can end an integration early. The documented legacy reader constructs a stop from the row start plus its exposure. Check that convention in the applicable Level 1 converter and apply the Swift clock correction before assigning a UTC cutoff. An observation-ID file may contain several intervals. Development selection requires checking its full bounds. [Level 1 archive layout](https://swift.gsfc.nasa.gov/archive/archiveguide1/node5.html) · [BAT guide, §§3.3.1 and A.4](https://swift.gsfc.nasa.gov/analysis/bat_swguide_v6_3.pdf#page=84) · [Row timing convention](https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/batsumdph.html) · [Swift timing FAQ](https://swift.gsfc.nasa.gov/help/swiftfaq.html)

A zero in the detector image may mark a physical gap. The enable map can also be missing for a snapshot. BAT's survey screening checks for missing histogram bins. To accept a zero count, first establish that the physical detector was enabled and its native bin was delivered throughout the row. The early ground software manual lists integer histogram storage and the later guide describes a double-valued count array. Energy rebinning can produce fractional values or redistribute whole counts. Establish native count provenance from the dated converter before selecting a detector/bin. The roles of the LDP identifier, file revision and block flags in resolving retransmissions and conflicting copies also remain open. [Original format, §3](https://swift.gsfc.nasa.gov/analysis/BAT_GSW_Manual_v2.pdf#page=7) · [Detector enable maps](https://swift.gsfc.nasa.gov/analysis/threads/batqualmapthread.html) · [Survey quality screening](https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/batsurvey.html) · [Energy rebinning](https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/baterebin.html)

**Capacity.** For a series restricted to complete, nonoverlapping 300-second integrations, continuous operation permits at most 78,624 fit and 26,496 confirmation rows. Reaching 70,212 arrivals requires at least 21,063,600 seconds of eligible exposure, or 66.79% of the development year, even before history and delayed-outcome exclusions. This calculation applies only to that fixed-duration proposal. BAT also produces shorter and longer histograms. The number of complete rows and eligible dates is unknown.

The offline bound clips coverage to one split, unions touching or overlapping spans and divides the length of each connected span by the required duration, rounding down separately. Two 299-second runs separated by one second admit no full 300-second integration. Replaying a span adds no capacity. Use only coverage known to enclose all possible integrations when ruling a candidate out. An incomplete catalogue may understate capacity. [Implementation](../src/sara_engine/evaluation/calendar_slot_ceiling.py) · [Regression cases](../tests/test_calendar_slot_ceiling.py)

Reproduce the two calendar ceilings offline, substituting documented coverage spans when available.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3.10 - <<'PYTHON'
from sara_engine.evaluation.calendar_slot_ceiling import complete_interval_ceiling

year_end = 365 * 86400
confirmation_start = 273 * 86400
coverage = [(0, year_end)]
for start, stop in [(0, confirmation_start), (confirmation_start, year_end)]:
    print(complete_interval_ceiling(coverage, start, stop, 300))
PYTHON
```

⭕️ [Pending] Prioritize the BAT converter and archive revision specifications. Reopen the development inventory only after the row clock, physical detector/bin, complete telemetry, identity across copies and split-safe retrieval are established. No annual inventory or observation bodies were retrieved. The 180 eligible fit days, 70,212 arrivals, exact-state recurrence, contrasting histories and support for both delayed classes remain unverified. Prior negative results, controls and test seals stand.

日本語　GOES-16 GLMの20秒配信だけでは全区間の観測を保証できない。次は積算ごとの露出と品質欄があるSwift/BATを優先する。300秒の積算で70,212件に届くには、開発年の66.79%以上の有効露出が必要。短い区間や重複を除いた上限を計算できるようにした。実測の支持は未確認で、取得は保留する。

简体中文　GOES-16 GLM每20秒发布一个文件，无法据此确认整段观测完整。下一步优先核查Swift/BAT逐次积分的曝光时间与质量字段。若只采用完整的300秒积分，达到70,212条至少需要开发年份66.79%的有效曝光。已实现分段去重的容量上限计算。实际支持度仍待验证，暂缓获取观测数据。

### Swift/BAT 2022 converter and bad-time follow-up

🟢 [Done] Reviewed the public `Subs::BAT2FITS` source pages for versions 3.18.18, 3.18.19, 3.18.21 and 3.19.01. All four HTML bodies have SHA-256 `ca9fec01d8ebce841c0c5743082db1c75663ae525f0f84a2fab11c0c53fc16bc`. The separate 3.18.20 source URL returned HTTP 404. The wrapper sorts large telemetry products (LDPs) by time and calls `bat2fits6` with `ldpspan=no` and a sequence timeline when present. Its visible uniqueness logic handles event, rate, housekeeping or repository map products. The wrapper leaves survey histogram decoding to the separate executable. The archive documents reprocessing as more telemetry arrives, so the same observation can have multiple revisions. This does not establish how the decoder handles conflicting or incomplete survey LDPs. [Release index](https://swift.gsfc.nasa.gov/sdc/procdoc/) · [3.19.01 source](https://swift.gsfc.nasa.gov/sdc/procdoc/proc3.19.01/subs_bat2fits_code.html) · [Archive revision policy](https://swift.gsfc.nasa.gov/archive/archiveguide1/node2.html)

The Swift timing guide documents time-varying UTCF for converting spacecraft clock time. `UTCFINIT` gives the start-of-file correction. The clock documentation leaves the physical start/end convention for an individual survey row to the decoder. The provider's bad-time history also identifies gain/offset settling and identifies a known detector mapping problem in part of block 8 that persisted through 2022. The level 1 format exposes gain and offset indices, and the archived enable map may be the nearest available snapshot. Document continuous enablement, native channel identity and missing-block handling for one physical detector before counting complete windows. [Timing guide](https://swift.gsfc.nasa.gov/analysis/suppl_uguide/time_guide.html) · [BAT bad-time and mapping history](https://swift.gsfc.nasa.gov/caldb/docs/bat/SWIFT-BAT-CALDB-BTI-V9.pdf) · [Detector map documentation](https://swift.gsfc.nasa.gov/analysis/threads/batqualmapthread.html)

The dated 2022 table lists two intervals of quality 3 totaling 192,590 seconds and 19,500 seconds of intervening quality 2 gain/offset settling. Excluding all three in the illustrative confirmation split leaves three disjoint spans of 914,400, 1,278,588 and 5,543,722 seconds. The existing complete-interval bound gives **25,788** complete 300-second slots, down from 26,496. This is a conditional ceiling after the listed exclusions, and actual stable-detector coverage can be much smaller. The fit ceiling stays at 78,624 under this calculation. Neither actual eligible fit days nor 70,212 usable arrivals can be established from these spans. [2022 bad-time table](https://swift.gsfc.nasa.gov/caldb/docs/bat/SWIFT-BAT-CALDB-BTI-V9.pdf#page=11) · [Interval calculation](../src/sara_engine/evaluation/calendar_slot_ceiling.py)

⭕️ [Pending] Hold Swift/BAT acquisition and the annual inventory. Reopen on a release-specific survey LDP decoder or equivalent specification identifying the complete row boundary, native detector/bin, missing blocks and conflict handling within and across sequence revisions.

日本語　2022年前後の公開ラッパー4版が同じ変換器を呼ぶことを確認。10月の既知の不良・設定安定化区間を除くと、確認期間の上限は25,788積算。変換器内の行境界・欠測・競合再送の処理は未確認のため取得を保留する。

简体中文　确认2022年前后四个公开包装脚本调用同一个转换器。排除10月已知异常及增益偏置稳定区间后，确认期上限为25,788次积分。转换器的行边界、缺测和冲突重传处理仍待核实，暂缓获取。

### NALMA hospital station coverage screen

🟢 [Done] Selected the ground-based North Alabama Lightning Mapping Array's hospital receiver (`LJ`) as a fresh asynchronous candidate. Its trigger time is a station measurement, independent of the satellite GLM product. The LMA instrument design records the arrival time and amplitude of an above-threshold VHF peak in each configured short window, and puts time and diagnostic information at the start of each second. The exact station configuration matters. Receiver threshold, firmware, background interference and runtime gaps can change the observed stream. A trigger is a detection at this receiver and may be due to interference. [Instrument design, Appendix A](https://doi.org/10.1029/2004JD004549) · [NASA raw data guide](https://ghrc.nsstc.nasa.gov/pub/lma/nalmaraw/doc/nalma_dataset.pdf)

The fixed metadata probe used only 2022-01-01 and 2022-10-01, the start dates of the illustrative January–September fit and October–December confirmation splits. Query NASA CMR `/search/granules.json` for collection `C2023051335-GHRC_DAAC`, each day's UTC range through 23:59:59 and the matching `LJ_NALMA_hospital_YYMMDD_*` pattern in `readable_granule_name[]`, with the pattern option enabled and page size 200. Both responses returned `CMR-Hits: 144`. Each contained 144 distinct IDs, a filename and matching start at every ten-minute boundary, and a recorded end 599 seconds after the start. The end marks the last nominal second in CMR. Data-file links point to the protected archive and date-specific metadata queries do not require access to it. [Collection metadata](https://cmr.earthdata.nasa.gov/search/collections.json?doi=10.5067%2FNALMA%2FDATA301) · [Earthdata catalogue](https://search.earthdata.nasa.gov/search/granules?p=C2023051335-GHRC_DAAC)

| Sampled day | Distinct nominal ten-minute granules | SHA-256 of compact JSON sorted by title, ID, start and end |
| --- | ---: | --- |
| 2022-01-01 | 144 | `45c63baf2d1015ba0e47bf5b595c70f1ce41ffda19ed2229128b758871b91150` |
| 2022-10-01 | 144 | `0e0bd5165b189c21ac0cb1a023e27c97610e68085596b7c63583b8622257375f` |

The ground receiver data guide separates the per-station archive from the network solution files, whose header describes contributing stations. The producer's public health page showed a recent daily summaries heading and supplied no link to a dated 2022 station log. The documentation reviewed does not establish that the archived hospital stream retains each per-second diagnostic header when there are no triggers, the receiver's dated configuration and threshold history, or complete packet accounting within the ten-minute granule. Those records are necessary to separate zero detected pulses, threshold or hardware changes, and lost observations when constructing time histories and delayed outcomes. [NASA raw data guide](https://ghrc.nsstc.nasa.gov/pub/lma/nalmaraw/doc/nalma_dataset.pdf) · [Producer station health page](https://lightning.nsstc.nasa.gov/lma/nalma/overview/index.php?template=statusmain)

At one cutoff per minute, continuous coverage would permit **393,120 fit** and **132,480 confirmation** cutoffs in 2022. A file listing does not measure observed minutes, repeated exact current states, contrasting histories or support for both classes. The 180 eligible fit days and 70,212 development arrivals remain unverified. The audit used public metadata, source and technical documents. The 2023 candidate holdout, existing test seals, negative results and matched-control conditions remain in force.

🟠 [Next] Seek the producer's dated raw decoder or engineering logs for station J. Require the raw GPS/UTC and index contract, evidence of complete reception through quiet periods, checks for gaps/replay, and dated receiver/window/threshold changes. Use those to decide whether a delayed detection result is observable throughout its full window before budgeting an annual inventory or a development audit.

日本語　北アラバマのhospital受信局で、2022年の訓練・確認開始日に10分ファイルが各144件あることを目録で確認。GPS時刻と毎秒診断を持つ機器設計は確認できた。保存ファイルでの診断の保持、受信設定の履歴、無検出と欠測の区別を確認するまで取得は保留する。

简体中文　目录显示北阿拉巴马hospital接收站在2022年训练期和确认期的首日均有144个十分钟文件。设备设计包含GPS时间和每秒诊断。待核实档案是否保留诊断、接收机配置历史以及零触发与缺测的区分后，再评估获取。

### NALMA hospital diagnostic format follow-up

🟢 [Done] Checked the two previously sampled opening granules in NASA's detailed UMM catalogue. Each names one compressed observation file identified as ASCII, gives the same nominal ten-minute envelope as the basic catalogue and lists no separately archived station-health file or per-second diagnostics in the metadata. The NALMA guide gives field layouts for the processed network sources. Its raw subsection identifies station-separated files but leaves their record layout undocumented. [January UMM record](https://cmr.earthdata.nasa.gov/search/concepts/G2194882307-GHRC_DAAC.umm_json) · [October UMM record](https://cmr.earthdata.nasa.gov/search/concepts/G2495541065-GHRC_DAAC.umm_json) · [Raw data guide](https://ghrc.nsstc.nasa.gov/pub/lma/nalmaraw/doc/nalma_dataset.pdf#page=4)

The published LMA board design describes GPS timing, short peak-selection windows and a diagnostic header at the start of each second. A different deployment's operator documentation shows that firmware, threshold, trigger count and GPS status can also be saved through a separate trigger-log daemon. The sample catalogue entries do not show how the NASA export handles those records. Neither the station health index nor the reviewed format documents supply a dated station J decoder, runtime configuration or trigger journal for 2022. [LMA instrument design, Appendix A](https://doi.org/10.1029/2004JD004549) · [Houston LMA status field definitions](https://lightning.geos.tamu.edu/hlma/desc.html) · [NALMA health index](https://lightning.nsstc.nasa.gov/lma/nalma/overview/index.php?template=statusmain)

⭕️ [Pending] Hold the hospital series. Reopen when a dated station J specification or retained engineering log can demonstrate complete zero-trigger seconds and identify dropped records, clocks and receiver changes. Two listed dates do not establish the 180 eligible fit days or 70,212 arrivals. The 2023 holdout stays sealed.

日本語　NASAの詳細目録2件とLMAの運用資料を照合した。別のLMA局では観測と毎秒の診断を分けて記録している。hospital局の2022年版で診断が保持されるか不明のため取得を保留する。

简体中文　核对两份NASA详细目录和LMA运行文档。另一处LMA部署分别记录观测和每秒诊断。hospital站2022年的档案是否保留诊断仍待确认，暂缓获取。

### LIGO Hanford trigger coverage screen

🟢 [Done] Screened Hanford H1 as a fresh asynchronous source. Use O2 for illustrative fit, O3a for confirmation and O3b as a separate sealed test. Gravity Spy publishes run- and detector-specific CSVs that preserve native Omicron trigger timing fields, including GPS peak and start times to nanosecond fields, and describe the release selection as SNR greater than 7.5 and peak frequency 10–2048 Hz. The two development files are listed at 73.1 MB and 90.2 MB with separate checksums. A future candidate could form an exact integer count from accepted triggers and ask whether another trigger occurs in the fixed delayed outcome window. This would predict instrument trigger activity. Freeze the precise counting and timing rule only after complete trigger processing is established. [Trigger catalogue and schema](https://zenodo.org/records/5649212) · [Producer paper, §2](https://doi.org/10.1088/1361-6382/acb633)

**Development coverage.** Queried only `H1_DATA`, the published strain availability flag, over the documented run bounds. Each GPS span was treated as half-open. The checker counts UTC dates intersected by at least one span and includes the 2016 leap second in date boundaries. At 60-second minimum spacing, each span of length `n` seconds contributes at most `ceil(n/60)` cutoffs. Summing this can overcount where two spans are less than 60 seconds apart. Both ceilings are calculated before any history, delayed-outcome or quality exclusions. [GWOSC timeline definitions](https://gwosc.org/timeline/) · [O2 bounds](https://gwosc.org/api/v2/runs/O2) · [O3a bounds](https://gwosc.org/api/v2/runs/O3a) · [GPS/UTC leap-second documentation](https://www.cnmoc.usff.navy.mil/Our-Commands/United-States-Naval-Observatory/Precise-Time-Department/Global-Positioning-System/USNO-GPS-Time-Transfer/Leap-Seconds/)

| Run | Disjoint availability spans | Available seconds | UTC dates touched | 60-second cutoff ceiling |
| --- | ---: | ---: | ---: | ---: |
| O2 fit | 828 | 13,634,391 | 216 | 227,641 |
| O3a confirmation | 545 | 11,218,675 | 183 | 187,260 |

O2 has only about 157.8 full-day equivalents of available strain, spread across 216 UTC dates. The date count is an upper bound on eligible dates. Across development the cutoff ceiling is 414,901. These bounds allow the existing 180 eligible fit dates and 70,212 arrivals in principle, subject to history, coverage and labels. Repeat the metadata check from the repository root with the two bounded endpoints. The checker verifies the source identity, half-open bounds and strictly ordered disjoint spans, and returns a SHA-256 over the compact segment list. [Checker](../scripts/eval/gwosc_h1_coverage.py) · [Boundary tests](../tests/test_gwosc_h1_coverage.py)

```sh
curl -fsSL --max-filesize 1048576 'https://gwosc.org/timeline/segments/json/O2/H1_DATA/1164556817/23176801/' |
  PYTHONDONTWRITEBYTECODE=1 python3.10 scripts/eval/gwosc_h1_coverage.py O2
curl -fsSL --max-filesize 1048576 'https://gwosc.org/timeline/segments/json/O3a/H1_DATA/1238166018/15811200/' |
  PYTHONDONTWRITEBYTECODE=1 python3.10 scripts/eval/gwosc_h1_coverage.py O3a
```

The segment digests are `7edd1a13a5238dca2c9c500bbc37dbb5ee88c4aaaff0616ccccdcaaceec8e8b8` for O2 and `5aff3b2570fcc1a73128f1b5807e133eac9fdfeafd866394fefb3ee0310104ff` for O3a.

⭕️ [Pending] Hold the trigger CSV acquisition. Published strain availability cannot identify windows that Omicron actually analysed and exported. Omicron documentation distinguishes requested segments from saved trigger spans and documents an option to suppress a file when trigger rate exceeds a limit. The reviewed evidence does not establish the O2/O3a historical settings, successful processing and export for windows with zero rows, or a bound on when a trigger became available relative to its peak. Use dated job/segment receipts to resolve these questions and the cross-run configuration before preregistering a development support audit. Both delayed classes and exact-state recurrence remain unverified. Only coverage metadata and documentation were queried. Prior negative results, matched controls and all test seals remain in force. [Omicron segment handling](https://virgo.docs.ligo.org/virgoapp/Omicron/omicron_8cc.html) · [Omicron output documentation](https://virgo.docs.ligo.org/virgoapp/Omicron/classOmicron.html)

日本語　Hanfordの公開稼働区間から訓練216日・確認183日に波形の掲載を確認した。60秒間隔の開発上限は414,901件。無検出と解析・出力の欠測の区別、および予測時刻までの検出情報の到着が未確認のため、CSV取得を保留しO3bを封印する。

简体中文　Hanford公开区间显示训练期216天、确认期183天有波形覆盖。按60秒最小间隔，开发期上限为414,901条。零触发与分析或导出缺失的区分、触发可用时间仍待核实，暂缓获取CSV并封存O3b。

### Hanford Omicron processing and availability follow-up

🟢 [Done] Compared the published H1 O3a `ANALYSIS_READY` segment list for the auxiliary release against the previously checked `H1_DATA` public strain timeline. Both lists consist of disjoint, half-open GPS intervals within O3a. Every second of public strain falls within the supplied operating list. The operating list adds **35,879 seconds** (9 h 57 min 59 s) over the strain timeline. GWOSC also reports a **4,096-second** Hanford auxiliary-data outage due to a low-latency calibration failure. That entire interval falls inside both lists. It identifies an auxiliary-release gap and gives no determination of whether that same interval is present in the strain trigger export. [Auxiliary release and gap notice](https://gwosc.org/O3/auxiliary/) · [H1 O3a operating intervals](https://gwosc.org/static/data/O3/segs/H1-O3a-segments.csv) · [H1 O3a strain timeline](https://gwosc.org/timeline/segments/json/O3a/H1_DATA/1238166018/15811200/)

| O3a H1 metadata | Spans | Covered GPS seconds |
| --- | ---: | ---: |
| Auxiliary release operating list | 521 | 11,254,554 |
| Public strain availability | 545 | 11,218,675 |
| Intersection | 545 | 11,218,675 |

To reproduce the overlap check, save only the two metadata documents above as `workspace/gwosc_h1_o3a_analysis_ready.csv` and `workspace/gwosc_h1_o3a_coverage.json`. The checker in the previous section validates the strain timeline. The overlap below validates the known auxiliary gap against both lists. The downloaded operating CSV has SHA-256 `53f112fa454a7f4abd17dba1bd786535005369ef5122d028ab4fa17b8d366e81`.

```sh
PYTHONDONTWRITEBYTECODE=1 python3.10 - <<'PYTHON'
import csv
import json
from pathlib import Path

from scripts.eval.gwosc_h1_coverage import summarize

workspace = Path("workspace")
strain = json.loads((workspace / "gwosc_h1_o3a_coverage.json").read_text())
with (workspace / "gwosc_h1_o3a_analysis_ready.csv").open(newline="") as stream:
    operating = [list(map(int, row)) for row in csv.reader(stream)]
edge = strain["start"] - 1
for start, stop in operating:
    assert edge < start < stop <= strain["end"]
    edge = stop

intersection = [
    [max(begin, start), min(end, stop)]
    for begin, end in strain["segments"]
    for start, stop in operating
    if max(begin, start) < min(end, stop)
]
assert summarize("O3a", strain)["covered_seconds"] == 11_218_675
assert intersection == strain["segments"]
assert len(operating) == 521
assert sum(stop - start for start, stop in operating) == 11_254_554
assert any(start <= 1239130112 < 1239134208 <= stop for start, stop in intersection)
PYTHON
```

**Processing and export.** The public PyOmicron workflow intersects state periods with available input frames and can defer an active segment's tail. Its status tool derives expected trigger spans from padded frame/state intervals and compares them with archived files and pending files by channel and format. It checks interior gaps and overlaps separately from an unprocessed tail. The latency history records status snapshots. These source files describe how to audit the archive. They do not supply the historical H1 job or latency records. The public O2 status and O3a summary configuration describe detector state and sensitivity. The O3a glitch-rate supplement describes 2,048-second bins for a different threshold, SNR greater than 6.5. These products leave zero-trigger export coverage unresolved. [PyOmicron processing source blob](https://api.github.com/repos/gwpy/pyomicron/git/blobs/83bcffef3ad93818549a0f099d18dc62f115c0ad) · [Status source blob](https://api.github.com/repos/gwpy/pyomicron/git/blobs/05dd0d8607047e9c664daf5efe8bf431b290c477) · [O2 status](https://gwosc.org/summary_pages/detector_status/O2/) · [O3a status configuration](https://gwosc.org/detector_status/1238166018-1253977218/about/index.html) · [Glitch-rate supplement](https://dcc.ligo.org/ligo-t2000472/public) · [GWTC-2, Fig. 4](https://dcc.ligo.org/public/0166/P2000061/014/o3a_catalog.pdf#page=14)

**Timing and selection.** Gravity Spy's public reader queries a caller-selected quality flag and reads available trigger files. Its default filter keeps SNR greater than or equal to 7.5. The catalogue describes a strict greater-than-7.5 selection. The export configuration and behavior at equality are unverified. The published CSV schema reports GPS event times without per-trigger first-availability times. Omicron's algorithm paper describes disk output within seconds in low-latency applications. The LIGO characterization paper reports around one hour for most channels in the managed workflow. Neither report certifies an upper availability lag for the H1 O2/O3a records used by Gravity Spy. A missing row can arise from processing or export gaps. The peak time alone cannot establish when a row was usable at a prediction cutoff. [Gravity Spy trigger reader](https://gravity-spy.github.io/_modules/gravityspy/table/events.html#Events.get_triggers) · [CSV release description](https://zenodo.org/records/5649212) · [Omicron, §4](https://arxiv.org/pdf/2007.11374#page=6) · [LIGO characterization, §3.1.4](https://iris.uniroma1.it/bitstream/11573/1624128/1/Davis_LIGO%20detector%20characterization_2021.pdf#page=12)

⭕️ [Pending] Hold acquisition. Reopen with dated H1 O2/O3a processing and export records tied to the released files, with complete spans even when the trigger count is zero, input and filter versions, and first-availability times or a justified causal bound. The existing capacity ceiling of 414,901 cutoffs remains a strain-based upper bound. The 180 eligible fit dates, 70,212 usable arrivals, exact-state recurrence and paired histories with both delayed classes are unverified. Only public specifications, source code and development coverage metadata were inspected. O3b and earlier test periods remain sealed, and historical negative results and comparison conditions still apply.

🟠 [Next] Screen a fresh asynchronous candidate for independently documented observation and delivery through quiet intervals before auditing the full development inventory. Require original event times and enough evidence to distinguish a valid no-event interval from interruption or delayed export.

日本語　HanfordのO3aでは、観測可能フラグが公開波形より35,879秒長く、両方に含まれる4,096秒にも補助データの欠落があった。Omicronの処理・出力完了とトリガーの利用可能時刻をO2・O3aの実記録で照合できず、取得を保留する。

简体中文　Hanford O3a运行标志比公开应变多覆盖35,879秒，两者共同覆盖的区间仍有4,096秒辅助数据缺失。尚无可将Omicron处理、导出及触发可用时间与O2和O3a发布文件对应的记录，暂缓获取。

### DMI Bornholm lightning station heartbeat audit

🟢 [Done] Screened station 32249, sensor 2 (Bornholms Lufthavn), as an independent asynchronous source. DMI's `sensordata` collection describes detections at a single receiver and includes an integer stroke count, the observation time `observed` and database creation time `created`. A future task could count reported detections and predict whether a later window contains another detected stroke. That task requires evidence that the receiver and ingestion both covered the window. The specification gives the observation time format. Exact timing precision, event grouping and replay behavior for sensor 2 during development still need dated evidence. [Station and sensor definitions](https://www.dmi.dk/friedata/dokumentation/lightning-data) · [Sensor schema](https://www.dmi.dk/friedata/dokumentation/lightning-data-api)

**Two dated station queries.** Used the first days of the illustrative splits, January–September 2022 for fit and October–December for confirmation, and reserved 2023 as a sealed candidate test. Both `status=Active` queries returned the same Bornholm feature ID `3880aa24-a46e-905c-744d-ab3a41b58268`, with `operationFrom` and `validFrom` at 2000-06-01 UTC, and both end fields null. The replies came from the same current snapshot and gave `lastHeartbeat=2026-12-02T07:58:26Z` for both historical dates. The station guide defines `datetime` against operational periods, and validity fields apply to versions of station metadata. The machine-readable API lists the current `heartbeatMaxAge` filter and has no heartbeat history resource. Neither the current heartbeat nor the open-ended station metadata record establishes historical sensing or receipt continuity. [January query](https://opendataapi.dmi.dk/v2/lightningdata/collections/station/items?status=Active&datetime=2022-01-01T00%3A00%3A00Z&limit=100) · [October query](https://opendataapi.dmi.dk/v2/lightningdata/collections/station/items?status=Active&datetime=2022-10-01T00%3A00%3A00Z&limit=100) · [Station history semantics](https://www.dmi.dk/friedata/dokumentation/stations-lists-explained) · [API specification](https://opendataapi.dmi.dk/v2/lightningdata/api)

**Development access and release timing.** The official OpenAPI v2.0 document lists a date range and bounding box for `sensordata/items`, with no documented `sensorId` query parameter. A later audit could use a verified location filter and still check the sensor identity in each row. The date range includes both endpoints, so a future request must stop before the holdout boundary and pin the source precision. The 2022 bulk index lists the year and all 12 months. The index does not establish that the archives contain sensor 2 records or historical health logs. Use `created` to track database insertion. It carries no guarantee of first public availability, of timely delivery or of export completeness. DMI's documentation illustrates a triangulated record with creation more than 259 days after observation. That example describes a different collection and supplies no latency estimate for the single receiver. [API timing and filters](https://www.dmi.dk/friedata/dokumentation/lightning-data-api) · [2022 bulk index](https://opendataapi.dmi.dk/v2/lightningdata/bulk/2022/)

Repeat the bounded station check by saving the two linked station responses as `workspace/dmi_lightning_station_20220101.json` and `workspace/dmi_lightning_station_20221001.json`. The check uses the query time in each response's self link and does not pin the live heartbeat value.

```sh
PYTHONDONTWRITEBYTECODE=1 python3.10 - <<'PYTHON'
from datetime import datetime
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

station_ids = []
for day in ("20220101", "20221001"):
    pathname = Path("workspace") / f"dmi_lightning_station_{day}.json"
    response = json.loads(pathname.read_text())
    self_link, = (link["href"] for link in response["links"] if link["rel"] == "self")
    query_time, = parse_qs(urlsplit(self_link).query)["datetime"]
    assert query_time == datetime.strptime(day, "%Y%m%d").isoformat() + "Z"
    station, = (
        row for row in response["features"]
        if row["properties"]["stationId"] == "32249"
        and row["properties"]["sensorId"] == "2"
    )
    heartbeat = station["properties"]["lastHeartbeat"]
    assert datetime.fromisoformat(heartbeat.replace("Z", "+00:00")) > datetime.fromisoformat(
        query_time.replace("Z", "+00:00")
    )
    station_ids.append(station["id"])
    print(query_time, station["id"], heartbeat)
assert station_ids[0] == station_ids[1]
PYTHON
```

⭕️ [Pending] For this same split the 60-second calendar ceiling is **393,120 fit** and **132,480 confirmation** cutoffs. The actual 180 eligible fit dates, 70,212 eligible arrivals, recurring exact states, contrasting histories and both delayed classes remain unverified. Reopen Bornholm only on a dated receiver and ingestion log with evidence of quiet-window coverage and availability at the cutoff. The SVK rain-gauge network illustrates a possible archive design with separate outage reports, but its archive requires owner or subscriber access and publishes minute accumulations. Continue screening independent sources with publicly documented historical coverage. Only metadata and specifications were read. No observation files or test-period data were accessed. Prior negative results and test seals stand. [SVK provider access policy](https://spildevandskomiteen.dk/organisation/regnmaalersystemet/) · [SVK report types](https://svk.dmi.dk/svk-nedboersdata)

日本語　デンマークDMIのボーンホルム空港局を確認した。2022年の2照会は同じ2026年の最新ハートビートを返した。元の検出時刻とDB登録時刻は区別できるが、対象期間の無検出と欠測、予測時点までの配信を裏付ける履歴が未確認のため取得を保留する。

简体中文　核查了丹麦DMI的博恩霍尔姆机场接收站。两次2022年查询均返回同一条2026年最新心跳。检测时间与入库时间可区分，但尚未验证历史静默区间的接收和入库完整性或预测时点的可用性，因此暂缓获取。

### Kamech and NICER event coverage screen

🟢 [Done] Screened two independent event sources using specifications, the Kamech data dictionary and versioned file inventory, and the NICER observation catalogue. Both preserve event timestamps. The review tested whether development acquisition can be isolated and whether a quiet interval can be distinguished from loss in the sensor or the delivery chain.

**Kamech I1.** The Tunisia catchment added I1 in 2003. Its 0.5 mm tipping bucket records tip times with a logger. The V2 dictionary gives UTC to the second and describes each reported value as the rain since the previous record. Confirm one-to-one tip representation before interpreting rows as individual tips. The release removes calibration records, flags unreliable measurements `NF`, and brackets known complete outages with two `NA` records carrying `IND` in both code fields. The paper describes comparison with other gauges and field log checks. Those checks give evidence for identified outages. Continuous logger operation and complete export during dry intervals remain unverified. The homogenized series can switch gauges while retaining a `RAW` code. A later audit needs the single I1 series and dated sensor, logger and export evidence. [Data article §3.2](https://essd.copernicus.org/articles/18/4871/2026/#section3) · [DataSuds V2 catalogue](https://dataverse.ird.fr/dataset.xhtml?persistentId=doi%3A10.23708%2FPPPPDL&version=2.0) · [Dictionary file metadata](https://dataverse.ird.fr/file.xhtml?fileId=49325)

The native API for V2 lists 30 files. The `Rainfall` directory contains a single I1 text file, ID `49333` and 71,874 bytes. The 7,672-byte dictionary, ID `49325`, matched the catalogue MD5 `11519930e97b68c6685b86dc051c0560`. Neither the DataSuds listing nor the OMERE site catalogue exposed a documented date-bounded I1 export. Leave acquisition on hold. Use 2021 and 2022 only as illustrative fit and confirmation periods, and reserve 2023 as a sealed candidate holdout. The date-only ceiling is 525,600 cutoffs in each development year at 60-second spacing. No evidence establishes 180 eligible fit days or 70,212 eligible arrivals. [Versioned API inventory](https://dataverse.ird.fr/api/datasets/:persistentId/versions/2.0?persistentId=doi%3A10.23708%2FPPPPDL) · [OMERE catalogue](https://www.obs-omere.org/geonetwork/srv/search?orgName=IRD+-+OG)

**NICER X-ray Timing Instrument.** The mission guide defines one unfiltered FITS event file per measurement and power unit (MPU) and a `DET_ID` for each focal plane module (FPM). Calibrated `TIME` refers to aperture entry. NASA documents `FPM_ON` for enablement, `MPU_LOWMEM_FIFO_DELTA` for events lost before packetization, and good-time intervals (GTIs) that account for lost science packets. The latter omit FIFO losses. Both loss indicators and the chosen detector's active intervals would be required, with documented time alignment and handling of missing housekeeping. The commonly used filter can tolerate FIFO loss. Verify zero-loss coverage and record the processing version before using silent spans. Separate calibration and non-science events from detected science events. [Mission guide](https://heasarc.gsfc.nasa.gov/docs/nicer/mission_guide/) · [Detector housekeeping fields](https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/niprefilter.html) · [Loss modes](https://heasarc.gsfc.nasa.gov/docs/nicer/analysis_threads/light-leak-overview/) · [Filter version history](https://heasarc.gsfc.nasa.gov/docs/nicer/analysis_threads/filter-files/)

HEASARC packages observations by month and observation ID. Catalogue start and stop times make it possible to select development sequences without requesting an event file from an independent period. The scoped query below matched the exact archive target name `PSR_J0030+0451`. It uses 2019–2020 for illustrative fit and 2021–2022 for confirmation. No selected sequence crosses one of those boundaries. Leave 2023 unopened as a candidate holdout. The May 2023 light leak needs separate consideration before any holdout can be registered. [Archive layout](https://heasarc.gsfc.nasa.gov/docs/nicer/archive/nicer_archivestart.html) · [Catalogue fields](https://heasarc.gsfc.nasa.gov/W3Browse/nicer/nicermastr.html) · [Light leak start date](https://heasarc.gsfc.nasa.gov/docs/nicer/analysis_threads/light-leak-overview/)

| NICER development metadata | Sequence envelopes | Dates touched | 60-second cutoff ceiling |
| --- | ---: | ---: | ---: |
| 2019–2020 fit | 199 | 199 | 112,668 |
| 2021–2022 confirmation | 211 | 212 | 126,138 |

Dates count all days touched by the outer catalogue ranges. The ceiling rounds each sequence's bounds outward to whole seconds, counts possible spaced cutoffs and sums over envelopes, allowing double counting if they overlap. Gaps, pointing restrictions, detector status, reception losses and invalid history or outcome windows can only reduce the usable count. The numerical gates remain plausible, with eligible days and arrivals still unverified.

Repeat the bounded catalogue check using the public TAP endpoint. The response contains only start and stop metadata. [HEASARC TAP instructions](https://heasarc.gsfc.nasa.gov/docs/archive/vo/instructions.html)

```sh
set -o pipefail
curl -fsS --max-time 20 --max-filesize 120000 --get \
  'https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync' \
  --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
  --data-urlencode "QUERY=SELECT time, end_time FROM nicermastr WHERE time >= 58484 AND time < 59945 AND name = 'PSR_J0030+0451'" |
  PYTHONDONTWRITEBYTECODE=1 python3.10 -c '
import base64
import math
import struct
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.stdin).getroot()
statuses = [node.get("value") for node in root.findall(".//{*}INFO")
            if node.get("name") == "QUERY_STATUS"]
assert statuses == ["OK"]
fields = [(node.get("name"), node.get("datatype"))
          for node in root.findall(".//{*}FIELD")]
assert fields == [("time", "double"), ("end_time", "double")]
stream = root.find(".//{*}BINARY/{*}STREAM")
raw = base64.b64decode("".join(stream.text.split()), validate=True)
rows = list(struct.iter_unpack(">dd", raw))
assert all(math.isfinite(start) and math.isfinite(stop)
           and 58484 <= start <= stop < 59945 for start, stop in rows)
for low, high in ((58484, 59215), (59215, 59945)):
    spans = [(start, stop) for start, stop in rows if low <= start < high]
    assert all(stop < high for start, stop in spans)
    days = {day for start, stop in spans
            for day in range(math.floor(start), math.floor(stop) + 1)}
    ceiling = sum(1 + (math.ceil(stop * 86400) - math.floor(start * 86400)) // 60
                  for start, stop in spans)
    print(low, high, len(spans), len(days), ceiling)
'
```

⭕️ [Pending] For NICER, resolve capture-to-receipt timing first. `Public_Date` is the date of public release per sequence, and the archive describes a validation period after collection and processing. No per-event first-receipt timestamp or bound at the prediction cutoff was established. Reopen only with evidence that ties the telemetry timeline and loss masks to the archived sequence and bounds availability, followed by a dated inventory of one detector under one operating configuration. Recurring exact current states, contrasting histories and both delayed classes remain unverified. Keep the existing 180-day and 70,212-arrival gates, negative results and all test seals. This screen retrieved no event files and ran no learner. [Catalogue metadata](https://heasarc.gsfc.nasa.gov/W3Browse/nicer/nicermastr.html) · [Validation and release](https://heasarc.gsfc.nasa.gov/docs/nicer/nicer_archive.html)

日本語　Kamech I1の元の転倒時刻と既知の故障区間を確認した。開発期間だけの取得と乾燥時の配信の完全性は未確認。NICERの公開目録は学習候補199日、確認候補212日に及び、60秒間隔の到着上限はそれぞれ112,668件と126,138件。検出器の稼働・欠落を示す仕様はあるが、予測時点までの到着を裏づける資料が揃うまで取得を保留する。

简体中文　确认了Kamech I1的原始翻斗时刻与已知故障区间。仅下载开发期和无雨时的传输完整性尚未验证。NICER目录覆盖199个拟合候选日与212个确认候选日，按60秒间隔计算的上限分别为112,668和126,138条。待核实探测器运行、丢失记录和预测截止时的可用性后再获取观测数据。

### NICER receipt evidence and STEREO telemetry screen

🟢 [Done] Followed the `PSR_J0030+0451` development sequences from spacecraft telemetry through the public processing logs and catalogue. The mission design describes live transmission during contact, onboard buffering and retransmission. Its typical latency gives no upper bound for a particular packet. The pipeline describes ingress delivery times and APID coverage in its ingest database, with a separate delivery confirmation when processed products reach HEASARC. The Level 0 archive stays inside the pipeline. Public Level 1 FITS files contain time-ordered, deduplicated event data. `EVENT_FLAGS` bit 5 marks the first event within an MPU packet. `TIME` remains a detection timestamp. The documented public fields leave packet first-receipt time and the deadline for the archive version unresolved. [Mission design, telemetry section](https://heasarc.gsfc.nasa.gov/docs/nicer/papers/NICER-SPIE-July2014.pdf#page=8) · [Pipeline design and database tables](https://adass2018.astro.umd.edu/abstracts/P13-14.pdf) · [Public data levels](https://heasarc.gsfc.nasa.gov/docs/nicer/analysis_threads/level-0-1-2-3/) · [Event flags](https://heasarc.gsfc.nasa.gov/docs/nicer/mission_guide/)

**Public processing logs.** Read the job and error logs for the first fit sequence (`1060020424`) and a confirmation sequence reprocessed after its public date (`4060020520`). The job logs list Level 0 inputs from `QUERY_INGEST`, packet routing, filter construction and the sequence's processing commands. The fit log lists RT, QL1 and LZP1 filename references. The confirmation log lists CL0 references. Some filenames contain times. The publication gives no mapping from those filename times to a specific archived packet's first receipt. Neither sampled log yielded the ingest database delivery rows, the packet-to-file membership needed to join them, or dated zero-loss coverage at the cutoff. [Fit log directory](https://heasarc.gsfc.nasa.gov/FTP/nicer/data/obs/2019_01/1060020424/log/) · [Confirmation log directory](https://heasarc.gsfc.nasa.gov/FTP/nicer/data/obs/2021_08/4060020520/log/)

**Catalogue check.** `Public_Date` is integer MJD. The difference below uses the start of that day and the end of the observation envelope. Compare just the UTC dates to count last processing on a later day. One sequence, `4060020520`, lists observation end on 2021-08-18, public date on 2021-09-01 and latest processing on 2021-09-14. The day label alone cannot identify when a particular version was ready. The figures describe the public archive chronology. Ground receipt latency remains unknown. [Master catalogue](https://heasarc.gsfc.nasa.gov/W3Browse/nicer/nicermastr.html) · [TAP query interface](https://heasarc.gsfc.nasa.gov/docs/archive/vo/instructions.html)

| NICER split | Unique sequences | Public-date label after observation end (days, rounded) | Last processing day later than public date |
| --- | ---: | ---: | ---: |
| 2019–2020 fit | 199 | 13.001–14.000 | 1 |
| 2021–2022 confirmation | 211 | 13.002–14.000 | 25 |

```sh
set -o pipefail
curl -fsS --max-time 20 --max-filesize 150000 --get \
  'https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync' \
  --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
  --data-urlencode "QUERY=SELECT obsid, time, end_time, public_date, processing_date FROM nicermastr WHERE time >= 58484 AND time < 59945 AND name = 'PSR_J0030+0451'" |
  PYTHONDONTWRITEBYTECODE=1 python3.10 -c '
import base64
import struct
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.stdin).getroot()
assert [node.get("value") for node in root.findall(".//{*}INFO")
        if node.get("name") == "QUERY_STATUS"] == ["OK"]
assert [(node.get("name"), node.get("datatype")) for node in root.findall(".//{*}FIELD")] == [
    ("obsid", "char"), ("time", "double"), ("end_time", "double"),
    ("public_date", "int"), ("processing_date", "double"),
]
stream = root.find(".//{*}BINARY/{*}STREAM")
raw = base64.b64decode("".join(stream.text.split()), validate=True)
rows = list(struct.iter_unpack(">i10sddid", raw))
assert len({row[1] for row in rows}) == len(rows)
assert all(size == 10 and obsid.isdigit() and 58484 <= start <= stop < 59945
           and 58000 <= public < 70000 and 58000 <= processed < 70000
           for size, obsid, start, stop, public, processed in rows)
for low, high in ((58484, 59215), (59215, 59945)):
    spans = [row for row in rows if low <= row[2] < high]
    assert all(row[3] < high for row in spans)
    lags = [row[4] - row[3] for row in spans]
    later_days = sum(int(row[5]) > row[4] for row in spans)
    print(len(spans), f"{min(lags):.3f}", f"{max(lags):.3f}", later_days)
'
```

⭕️ [Pending] Hold NICER acquisition. Reopen with dated ingress evidence tied to the preserved science event and quality streams. It must establish time of availability and distinguish quiet observation from detector, packet or processing loss before the 300–600-second delayed-outcome comparison. The earlier fit and confirmation ceilings continue to bound possible observations. Eligible coverage, recurring exact current states, contrasting histories and both delayed classes remain unverified. Hold 2023 sealed.

**STEREO Ahead HET fallback.** The mission interface draft specifies a 26-byte ground receipt header on each Payload Telemetry Packet (PTP). It distinguishes receipt time and its validity from the spacecraft timestamp and frame quality. It also specifies duplicate removal using spacecraft time, APID, sequence count and frame quality. This leaves the receipt-copy selection rule unresolved. The mission data plan describes best-effort live delivery and a separate playback route for the final product. The archive can acquire packets after a gap. A final file name or valid packet header alone gives no live availability guarantee. [Mission interface draft, §§2.5.5 and 2.5.7](https://stereo-ssc.nascom.nasa.gov/instruments/documentation/impact/SEP/STEREO/docs/MOC-POC_ICD_Rev_B-15_-_new_Draft.pdf#page=35) · [Data management plan §5.2](https://stereo-ssc.nascom.nasa.gov/publications/stereo_pdmp.pdf#page=54)

The HET team documents sampling of individual pulse heights for downlink. The pulse-height stream therefore cannot distinguish zero detected hits from a minute with no sampled hit. The separately transmitted APID 590 rate packet is a possible minute-count source. For packets transferred in UTC minute `N`, the interface assigns the timestamp of minute `N−1`'s start. Science counts are compressed for telemetry. The instrument paper reports exact reconstruction for input counts through 4,096. Establish which wire values uniquely identify exact counts, including the boundary with the lossy range, before using one native counter as current state. Verify full-minute acquisition, any mode changes, duplicate selection and a usable receipt bound within the existing outcome window before inventory or acquisition. [HET science telemetry §3.7.1](https://izw1.caltech.edu/STEREO/docs/STEREO-HET-SSR.pdf#page=35) · [HET interface, transfer and timestamp rules](https://izw1.caltech.edu/STEREO2/docs/HET-SEP_Central_ICD.pdf#page=11)

The archive has separate 2021 and 2022 annual files listed as `357M` and `352M`, respectively. These could isolate illustrative fit and confirmation years from a sealed 2023 candidate holdout, subject to checking member dates. For each development year the 60-second calendar ceiling is 525,600. Directory listings establish neither daily packet coverage nor timely delivery. The screen read public catalogue metadata, specifications and NICER processing logs only. Observation payloads remain unopened. Existing negative results, 180 eligible fit days, 70,212 arrivals, exact-state and class/support conditions, and all test seals remain in force. [HET file format and archive policy](https://izw1.caltech.edu/STEREO/telemwww.html) · [Ahead annual index](https://izw1.caltech.edu/STEREO2/Level0/ahead/HETzipped/)

日本語　NICERの開発410シーケンスで公開日と最終処理日を照合し、公開ログ2件ではイベントの初回受信時刻を確定できなかった。STEREO Ahead HETは地上受信時刻を持つ形式だが、個別ヒットは抽出標本で、分計数も完全性・受信期限の根拠が揃うまで取得を保留する。

简体中文　核对了NICER开发期410个观测序列的公开日期与末次处理日期。两份公开处理日志无法确定事件的首次接收时间。STEREO Ahead HET的分组格式包含地面接收时间，但脉冲高度事件经过抽样，分钟计数仍待核实完整性与截止时间前的可用性。

### Access-time ceiling for delayed observations

**Contract before implementation.** Add a metadata-only upper bound for one named access path and one development split. Each input is a half-open envelope of possible observation times and an optional lower bound on when that envelope's records became accessible on that path. Unknown availability leaves the envelope possible. Observations from a different delivery path require their own metadata. Treat disconnected certified envelopes separately, support overlapping envelopes or copies and enforce the cutoff spacing across gaps. The caller must supply an outer envelope for all possible observations on that path. Omitted or truncated catalogues cannot support exclusion.

The original 60-second cutoff spacing, inclusive 300–600-second outcome range and 600-second expiry stay fixed. For a cutoff `c`, a current observation must be accessible by `c`. A possible delayed outcome must have an observation time in `[c+300, c+600]` and be accessible by `c+600`. Use the optimistic availability permitted by the metadata. Keep all other filters for later qualification, including eight-event history, exact current state, coverage in quiet intervals, 180 eligible fit days, 70,212 arrivals and both delayed classes with supported opposing histories. A positive ceiling leaves these gates unresolved. An upper bound below the target can exclude the named path under the supplied metadata.

Apply preflight to the existing NICER `PSR_J0030+0451` catalogue splits only. Use the start of `Public_Date` as the earliest possible public release on the HEASARC path. Compare with a scenario that leaves receipt timing unknown. Use one public catalogue response bounded to 150,000 bytes, with `name`, `obsid`, `time`, `end_time` and `public_date`. Validate the schema, target, unique IDs, dates, split bounds and previously verified counts (199 fit and 211 confirmation) before calculation. Tests exercise exact cutoffs, unknown timing, a late result, a timely alternate copy, a split boundary and global spacing. Keep sealed periods, prior negative results and matched event-driven controls. The screen runs without event payloads, learner execution, scoring or resource measurement. [NICER catalogue field definitions](https://heasarc.gsfc.nasa.gov/W3Browse/nicer/nicermastr.html) · [Archive release policy](https://heasarc.gsfc.nasa.gov/docs/nicer/nicer_archive.html)

🟢 [Done] Implemented the [ceiling](../src/sara_engine/evaluation/calendar_slot_ceiling.py) and a [bounded NICER catalogue runner](../scripts/eval/nicer_public_timing_ceiling.py). For an integer-second observation envelope `[start, stop)`, set `earliest = max(start, release_lower_bound)` or `start` if release is unknown. The envelope can supply a current observation in `[earliest, stop)` and an outcome for cutoffs in `[earliest−600, stop−300)`. Intersect the two unions. Taking the earliest feasible cutoff after each previous cutoff plus 60 seconds maximizes how many fit. The same spacing applies across gaps and overlapping copies. The NICER runner retains the seconds containing both catalogue endpoints, which also preserves the inclusive 300–600-second inequalities for possible sub-second observations. It refuses out-of-split observations, duplicate IDs and incomplete catalogue responses.

| NICER development split | Sequences | Ceiling with receipt timing unknown | Ceiling through the public HEASARC archive |
| --- | ---: | ---: | ---: |
| 2019–2020 fit | 199 | 111,661 | 0 |
| 2021–2022 confirmation | 211 | 125,078 | 0 |

The unknown-timing ceilings tighten the previous envelope-only bounds by requiring a possible future outcome and enforcing spacing across gaps. The public route fails before the arrival and support audit because the catalogue public dates follow the event-time cutoffs. The ground or onboard delivery timeline still needs evidence tied to the same detector and packet stream. Both clocks and any future receiver contract apply equally to the event-driven scalar control. None of these ceilings measures source support, learning effects or resource savings.

The 162 targeted tests passed. The interval algorithm matched an independent tick-by-tick calculation with exact scheduling in 200 synthetic scenarios. The command below reproduced both development rows from public catalogue metadata.

```sh
set -o pipefail
curl -fsS --max-time 20 --max-filesize 150000 --get \
  'https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync' \
  --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
  --data-urlencode "QUERY=SELECT name, obsid, time, end_time, public_date FROM nicermastr WHERE time >= 58484 AND time < 59945 AND name = 'PSR_J0030+0451'" |
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python3.10 scripts/eval/nicer_public_timing_ceiling.py
```

日本語　元の観測時刻と記録が公開され得る最も早い時刻から、期限内に利用可能な件数の上限を計算する検証を実装した。NICERの公開配信経路は学習・確認とも上限0件。地上での受信時刻は未確定で、独立課題、既存の負の結果、2023年を含むテスト封印を維持する。

简体中文　实现了按原始观测时刻与最早可用时刻计算的截止时限上限。NICER公开档案路径在拟合期和确认期的上限均为0条。地面接收时间仍待核实，保留独立任务门槛、既有负结果和包括2023年在内的测试封存。

### EarthScope receipt snapshots and partial catalogue screening

**Scope before implementation and queries.** Candidate `IU.ANMO.00.BHZ` is a single EarthScope channel. Use January–September 2022 as illustrative fit, October–December 2022 as confirmation and keep 2023 sealed. Check the channel metadata over 2022 and the `data_latency` and `percent_availability` metadata for the first UTC date of each split, 2022-01-01 and 2022-10-01. Limit the screen to those five metadata responses, each at most 16,384 bytes. Inspect whether the latency reports certify contiguous receipt or describe isolated samples, and whether archive coverage is tied to the same real-time receipts. Hold acquisition and full inventory if either is unresolved. [Station inventory](https://ngf.earthscope.org/mda/IU/ANMO/) · [Latency calculation](https://service.earthscope.org/mustang/metrics/docs/1/desc/data_latency/) · [MUSTANG query specification](https://service.earthscope.org/mustang/measurements/1/)

Add a deadline-ceiling entry point for partial catalogues. Accept explicit half-open intervals over which the catalogue exhaustively lists the observations on one named path. Outside their union, preserve the possibility of an observation and timely receipt at every tick. Within the documented scope, keep any observation whose receipt time is unknown. Reuse the existing 60-second spacing and 300–600-second result timing, including pairs that cross a catalogue-scope boundary within the same split. A polling instant, an archive percentage or a missing HTTP response cannot certify a catalogue interval. Validate no scope, full scope, overlapping scopes, a result crossing an unknown gap and invalid split boundaries. All existing support gates, negative results and test seals remain in force. The audit reads metadata only and performs no prediction, scoring or resource measurement.

🟢 [Done] EarthScope's development-only station query returned one channel epoch beginning `2018-07-09T20:45:00` for a Streckeisen STS-6A VBB seismometer at 40 Hz. The count series can be requested by channel and window. The station metadata describes the channel epoch. It supplies no proof of minute-by-minute observation or delivery. The two development probes and the station record totalled 1,854 bytes. [Channel metadata](https://ngf.earthscope.org/mda/IU/ANMO/) · [Window selection](https://service.earthscope.org/fdsnws/dataselect/docs/1/help/) · [Native instrument counts](https://ngf.earthscope.org/ds/support/faq/6/what-is-a-count-in-timeseries-data/)

| UTC date | `R` latency snapshots | Latency values (s) | Largest gap between snapshots (s) | `M` archive availability |
| --- | ---: | ---: | ---: | ---: |
| 2022-01-01 | 6 | 3–11 | 14,452 | 100.000% |
| 2022-10-01 | 6 | 3–12 | 14,464 | 100.000% |

**Receipt provenance.** The latency documentation defines the value using the latest sample's observation time and its availability at the data centre. `start` and `end` give the poll time. `lddate` belongs to loading the metric. The public rows carry neither a record ID for that latest sample nor a bound covering other records between polls. The archive availability is calculated on the merged `M` series. The API gives no link from complete retrospective coverage to initial live receipts in the `R` series. An on-time poll and a full archived day can coexist with a late or backfilled interval. These metadata give no exhaustive scope for timely receipt. [Latency fields](https://service.earthscope.org/mustang/metrics/docs/1/desc/data_latency/) · [Realtime versus merged archive quality](https://service.earthscope.org/mustang/metrics/docs/1/help/) · [EarthScope receipt and service latency](https://ds.iris.edu/ds/nodes/dmc/data/latency/)

🟢 [Done] The [partial-catalogue function](../src/sara_engine/evaluation/calendar_slot_ceiling.py) runs the existing solver with optimistic envelopes in each unverified gap. A single solver counts cutoffs across covered and uncovered intervals. The [NICER runner](../scripts/eval/nicer_public_timing_ceiling.py) now passes its confirmed catalogue scope explicitly and still yields zero through the public archive. EarthScope's empty certified scope leaves optimistic ceilings of **393,115 fit cutoffs** and **132,475 confirmation cutoffs**, given every second could be observed and timely and leaving room for a result before the split end. These bounds give no evidence for 180 eligible fit days, 70,212 arrivals, exact recurrence or paired history and class support. Hold acquisition until joined record-level evidence or a certified completeness timeline is available. Preserve the 2023 candidate holdout and earlier seals.

The 171 targeted tests passed. They include nine partial-catalogue counterexamples and the earlier deadline and full-catalogue checks. The bounded EarthScope probe and NICER public-route replay reproduced the reported values.

To reproduce, query [FDSN Station](https://service.earthscope.org/fdsnws/station/1/query?net=IU&sta=ANMO&loc=00&cha=BHZ&starttime=2022-01-01&endtime=2022-12-31T23%3A59%3A59&level=channel&format=text) and [MUSTANG Measurements](https://service.earthscope.org/mustang/measurements/1/). Use `net=IU&sta=ANMO&loc=00&cha=BHZ&format=csv` for the metrics, with `timewindow=2022-01-01,2022-01-02` or `timewindow=2022-10-01,2022-10-02` and one `metric` per response. Save the four responses as `workspace/earthscope_metadata_2022/{date}_{metric}.csv`. The check verifies recorded scope and keeps unknown seconds in the bound.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python3.10 - <<'PYTHON'
import csv
from datetime import date, datetime, timedelta
from pathlib import Path

from sara_engine.evaluation.calendar_slot_ceiling import catalogued_arrival_ceiling
from sara_engine.utils.project_paths import workspace_path

for first, last in (('2022-01-01', '2022-10-01'), ('2022-10-01', '2023-01-01')):
    begin = date.fromisoformat(first)
    rows = {}
    for metric in ('data_latency', 'percent_availability'):
        path = Path(workspace_path('earthscope_metadata_2022', f'{first}_{metric}.csv'))
        with path.open(newline='') as stream:
            next(stream)
            rows[metric] = list(csv.DictReader(stream))
    polls = rows['data_latency']
    assert len(polls) == 6 and all(r['target'] == 'IU.ANMO.00.BHZ.R' for r in polls)
    assert all(r['start'] == r['end'] for r in polls)
    times = sorted(datetime.strptime(r['start'], '%Y/%m/%d %H:%M:%S') for r in polls)
    assert len(set(times)) == len(times) and all(t.date() == begin for t in times)
    lags = [int(r['value']) for r in polls]
    archive, = rows['percent_availability']
    assert archive['target'] == 'IU.ANMO.00.BHZ.M'
    assert datetime.strptime(archive['start'], '%Y/%m/%d %H:%M:%S') == datetime.combine(begin, datetime.min.time())
    assert datetime.strptime(archive['end'], '%Y/%m/%d %H:%M:%S') == datetime.combine(begin, datetime.min.time()) + timedelta(seconds=86399)
    duration = (date.fromisoformat(last) - begin).days * 86400
    ceiling = catalogued_arrival_ceiling([], 0, duration, catalogue_scope=[])
    gap = max(int((b - a).total_seconds()) for a, b in zip(times, times[1:]))
    print(first, len(polls), min(lags), max(lags), gap, archive['value'], ceiling)
PYTHON
```

日本語　EarthScopeの2日を確認した。保存波形の可用率は両日100%だったが、実時間の遅延は各日6回の点測定であり、その間の受信は未確認。未照合の区間を残す上限判定を実装し、受信時刻と観測を結び付けられるデータ源を引き続き優先する。

简体中文　核查了EarthScope两天的元数据。归档可用率均为100%，实时延迟每天仅有六次快照，无法验证其间的接收。实现了保留未核查区间的上限计算，后续优先寻找可将原始观测与历史接收记录对应的独立数据源。

### SEPTA capture timing in the GTFS-RT archive

**Scope before implementation and probes.** Review one exact VehiclePositions feed, `https://www3.septa.org/gtfsrt/septa-pa-us/Vehicle/rtVehiclePosition.pb`, archived by gtfsrt.io. Use 2026-03-01 through 2026-08-31 as illustrative fit and 2026-09-01 through 2026-11-30 as confirmation. Leave December 2026 onward sealed. Query only the four boundary dates with HTTPS `HEAD` on the public daily Parquet objects, one request per date with a 15-second limit, no redirects and zero payload bytes. A valid object establishes partition presence. Proof of complete receipt needs the raw snapshot and receiver timeline, including empty or missed captures and repeated messages. Use the official GTFS specification and collector source for timing and field semantics. Stop before the full inventory if the provenance gate remains unresolved.

Implement a pure three-way check for a single receipt on the named collector path. Accept independently supported inclusive earliest and latest availability bounds in one integer clock. Completion by the inclusive deadline proves timeliness for that copy. An earliest bound strictly after the deadline proves lateness for that copy. Missing or straddling bounds leave timeliness unknown. A request-start timestamp is an earliest bound. A verified response completion bounds availability from above. Retain missing values and reject inverted bounds and invalid clock types. Verify the deadline boundary, missing values and a poll that begins before the deadline and completes after it. Apply no observations, scoring, learning, resource measurement or changes to the existing 60-second spacing, 300–600-second delayed-result contract, support criteria, prior results or test seals. [GTFS realtime](https://gtfs.org/documentation/realtime/reference/) · [Archive object and capture contract](https://github.com/JarvusInnovations/gtfs-realtime-archiver/blob/develop/specs/behaviors/published-artifacts.md)

🟢 [Done] The four development boundary `HEAD` responses were HTTP 200 with the following sizes and generation identifiers. Their listed sizes total 396,187,920 bytes. The probe transferred zero observation payload bytes. The provider partitions by UTC fetch date. A complete development review would still need to check every underlying observation's time against the split, since a fetch can carry an older or corrected report. [Storage rules](https://github.com/JarvusInnovations/gtfs-realtime-archiver/blob/develop/specs/behaviors/published-artifacts.md)

| UTC partition | Size from `Content-Length` (bytes) | Generation |
| --- | ---: | --- |
| 2026-03-01 | 59,050,471 | `1772419620521710` |
| 2026-08-31 | 93,084,688 | `1788234344330864` |
| 2026-09-01 | 95,718,708 | `1788320604242224` |
| 2026-11-30 | 148,334,053 | `1796099934263220` |

```sh
set -o pipefail
feed_key="$(python3.10 -c 'import base64; print(base64.urlsafe_b64encode(b"https://www3.septa.org/gtfsrt/septa-pa-us/Vehicle/rtVehiclePosition.pb").decode().rstrip("="))')"
for day in 2026-03-01 2026-08-31 2026-09-01 2026-11-30; do
  printf '%s\n' "$day"
  curl -sS --max-time 15 --head "https://storage.googleapis.com/parquet.gtfsrt.io/vehicle_positions/date=$day/base64url=$feed_key/data.parquet" |
    rg -i '^(HTTP/|content-length:|x-goog-generation:)'
done
```

**Clock and status provenance.** The current public compactor distinguishes `timestamp` (when the vehicle position was measured), `feed_timestamp` (when the feed was generated) and `fetch_timestamp` (start of the HTTP capture attempt). Its collector measures duration after it receives the response. The duration goes into a private raw sidecar. The public compactor reads only `fetch_timestamp` from that sidecar and emits null when the time cannot be read. Historical version and null rates remain unverified. A Parquet object's HTTP modification time belongs to that distributed object. The source code and partition headers give no per-copy receipt-completion bound in the public Parquet table. [GTFS reference](https://gtfs.org/documentation/realtime/reference/#message-vehicleposition) · [Collector fetch order](https://github.com/JarvusInnovations/gtfs-realtime-archiver/blob/develop/src/gtfs_rt_archiver/fetcher.py#L101-L155) · [Compactor reads and fields](https://github.com/JarvusInnovations/gtfs-realtime-archiver/blob/develop/src/dagster_pipeline/defs/assets/compaction.py#L274-L363) · [Raw sidecar and archive access](https://github.com/JarvusInnovations/gtfs-realtime-archiver/blob/develop/specs/behaviors/published-artifacts.md#retention-and-access)

Vehicle positions can carry explicit `STOPPED_AT` and `IN_TRANSIT_TO` statuses. The GTFS convention also supplies a default interpretation when `current_status` is missing. A future audit must require explicit status and a valid stop sequence for an observed result. Repeated snapshots can replicate one measurement. Missed captures, empty snapshots with no vehicle rows and skipped corrupt snapshots cannot be resolved from partition presence or vehicle disappearance. Trip-update predictions supply no observed stop outcome. The 184 fit and 91 confirmation calendar days allow optimistic ceilings of 264,955 and 131,035 cutoffs under the existing timing, respectively. These figures establish no eligible dates, arrivals or opposing histories. Hold acquisition and keep December 2026 onward sealed. [Explicit GTFS status fields](https://gtfs.org/documentation/realtime/reference/#message-vehicleposition) · [Compaction grain and missing-file rules](https://github.com/JarvusInnovations/gtfs-realtime-archiver/blob/develop/specs/behaviors/compaction.md)

**Implemented.** The [receipt deadline check](../src/sara_engine/evaluation/receipt_deadline.py) operates on one copy on one validated clock, independently of the arrival-capacity upper bound. A fetch started at `599000 ms` with a `600000 ms` deadline stays `unknown` when no completion is certified. A confirmed availability upper bound of `600000 ms` yields `on_time`. A lower bound of `600001 ms` yields `late`. A straddling interval stays `unknown`. All 188 targeted tests passed on Python 3.10.22, including 17 new clock and deadline checks. The same receipt evidence and deadlines apply to SNN and event-driven scalar arms. These checks use synthetic metadata and preserve all earlier failures and test seals.

#### Next source: Subway Data NYC

The public raw archives are dated by New York calendar day and keep feed IDs, UTC download times and payload hashes in member names. In the reviewed Hoard downloader, the time is taken after reading the entire body and calculating the hash. Byte-identical responses can be deduplicated. Hoard's upstream hourly archives have a manifest of original and missing downloads. The daily exporter repacks GTFS files and adds a README. Public access to dated hourly manifests, the relevant deployed revision and capture gaps for one stable feed remain to be verified. Those checks take priority over counting daily files or using inferred departure journals. [Raw archive specification](https://subwaydata.nyc/programmatic-access) · [Member names](https://github.com/jamespfennell/subwaydata.nyc/blob/main/etl/gtfsrt_readme.md) · [Hoard timestamp source](https://github.com/jamespfennell/hoard/blob/fc5806759eca9713e5d92b975f4990e007790f4b/internal/tasks/download/download.go#L75-L105) · [Hourly manifest source](https://github.com/jamespfennell/hoard/blob/fc5806759eca9713e5d92b975f4990e007790f4b/internal/archive/manifest/manifest.go) · [Daily export source](https://github.com/jamespfennell/subwaydata.nyc/blob/main/etl/pipeline.go#L305-L386)

日本語　SEPTAの開発境界4日のファイルを確認した。公開される取得時刻はHTTP要求の開始時刻で、完了時刻と欠落の証跡が不足しているため取得を保留する。期限内・期限外・不明の判定を実装した。次は応答本体の受信後に時刻を記録するSubway Data NYCの元アーカイブを優先する。

简体中文　确认了SEPTA开发期四个边界日的文件。公开采集时间对应HTTP请求开始时间，完成时间和缺失证据尚待核实，因此暂缓获取。实现了按时、超时与未知三种判定。下一步优先核查在读完响应正文后记录时间的Subway Data NYC原始归档。

### Subway Data NYC capture time and archive boundary audit

**Scope before implementation and retrieval.** Fix feed `L`, New York calendar year 2023 for illustrative fit, 2024 for confirmation and 2025 onward as sealed candidate test. Use the provider's published processed-day index (one metadata response of at most 2 MiB, retain only development entries when inspecting the index), and headers for the six development days `2023-01-01`, `2023-12-31`, `2024-01-01`, `2024-03-10`, `2024-11-03` and `2024-12-31`. Use HTTPS `HEAD` on the documented raw archive URL with a 15-second limit and at most one HTTPS redirect to the provider's storage. No observation archive bodies, previews, live feeds or test files. Trace the public exporter and referenced Hoard version to determine what receipt time survives and whether the capture or duplicate history is publicly auditable. Availability of a day file is only a publication fact.

Implement a pure check of the disclosed Hoard member name with hand-written metadata. Require the expected feed, exact filename syntax, valid UTC milliseconds and placement within the claimed New York day under half-open bounds. The member time is a rounded-down stamp taken after the response completed in the reviewed code. After independently confirming the collector version and file provenance, the next millisecond is a conservative inclusive upper bound for receipt of that copy. It supplies no lower bound on first receipt. Exercise normal, short and long civil days, repeated wall time with distinct UTC labels, the final millisecond and exact next midnight, invalid labels and foreign feeds. Keep the original 60-second spacing, 300–600-second outcome range, 180 eligible fit dates, 70,212 arrivals, exact state and history/class support, old negative results and all seals. The screen does not run learners or score observations. [Raw archive access](https://subwaydata.nyc/programmatic-access) · [Metadata and exporter source](https://github.com/jamespfennell/subwaydata.nyc) · [Hoard v0.1.2](https://github.com/jamespfennell/hoard/tree/v0.1.2)

**Index identifier follow-up.** The first index read found 365 and 366 processed days but zero literal `L` entries. That check used the member-name token against `Feeds`, which the exporter populates with Hoard configuration IDs. It did not retain those IDs. Permit one additional 2 MiB response from the same index to print the in-scope IDs and check the mapping to the same `L` feed. Only an unambiguous mapping can support a per-feed count. The original literal result is retained. The dates, observation access and holdout scope are identical. [Index field assignment](https://github.com/jamespfennell/subwaydata.nyc/blob/main/etl/pipeline.go#L149-L163) · [Member-name documentation](https://github.com/jamespfennell/subwaydata.nyc/blob/main/etl/gtfsrt_readme.md)

🟢 [Done] The second index check found the `nycsubway_L` configuration ID on all **365 fit** and **366 confirmation** dates. Every selected index row reports export software version 4. The archives bundle multiple feeds. Their listed totals are 17,859,722,264 bytes in 2023 and 18,054,648,184 bytes in 2024. At 60-second spacing and allowing at least 300 seconds for an in-split outcome, full calendar coverage would allow at most 525,595 fit and 527,035 confirmation cutoffs. The March and November offset changes cancel over each full year. These counts establish publication and an optimistic capacity only. Actual 180-day and 70,212-arrival eligibility, exact-state recurrence and class support remain open. [Processed-day index](https://data.subwaydata.nyc/subwaydatanyc_metadata.json) · [Index and archive generation](https://github.com/jamespfennell/subwaydata.nyc/blob/main/etl/pipeline.go#L205-L252)

| New York archive day | Index and HEAD size (bytes) | Filename checksum prefix |
| --- | ---: | --- |
| 2023-01-01 | 36,569,528 | `9991716f095f` |
| 2023-12-31 | 37,684,496 | `8aaf5d1c87fa` |
| 2024-01-01 | 37,049,668 | `1231a78dab8e` |
| 2024-03-10 | 33,152,548 | `e60a4e902475` |
| 2024-11-03 | 33,721,428 | `01f5b322f73b` |
| 2024-12-31 | 53,513,996 | `72cc1691b730` |

All six documented URLs redirected to `data.subwaydata.nyc`. Each target returned HTTP 200 to `HEAD`. The paths and header lengths matched the index. Checksum prefixes were compared as metadata, without reading the archive bodies. The capture attempt log and exact archive member names were unavailable from the scoped headers and day index. [Archive URLs](https://subwaydata.nyc/programmatic-access)

**Receiver and archive scope.** The exporter pins Hoard v0.1.2 for retrieval. That version also timestamps a successful capture after reading the complete HTTP body and hashing it. The stored name truncates to milliseconds and contains a 12-character base32 prefix of SHA-256. Digest format and stamp position provide a way to join a proven retained copy. The documented current source does not identify the deployed collector revision and clock validation for each 2023–2024 file. The legacy loop logs failures and suppresses consecutive identical hashes before storage. `MissingDownloads` in the hourly manifests describes file preservation during assembly. It is insufficient as a ledger of failed or suppressed HTTP polls. The public daily export writes a README and unpacked GTFS-RT members, leaving hourly manifests outside that export. No separate documented public route to the historical attempt log was identified. The inferred CSV journal uses predicted times and supplies no independent observation of the stop. [Pinned dependency](https://github.com/jamespfennell/subwaydata.nyc/blob/main/go.mod#L6-L10) · [Downloader](https://github.com/jamespfennell/hoard/blob/v0.1.2/internal/actions/download/download.go#L21-L102) · [Stamp encoding](https://github.com/jamespfennell/hoard/blob/v0.1.2/internal/storage/storage.go#L33-L53) · [Manifest fields](https://github.com/jamespfennell/hoard/blob/v0.1.2/internal/archive/manifest/manifest.go#L89-L141) · [Public exporter](https://github.com/jamespfennell/subwaydata.nyc/blob/main/etl/pipeline.go#L305-L382) · [CSV derivation](https://subwaydata.nyc/how-it-works)

**Boundary correction.** `Day.End` is the next local midnight. The export test excludes times strictly later than `End`. This means an exact `2025-01-01T05:00:00.000Z` member stamp could enter the `2024-12-31` file. This is a source-code finding and does not establish the contents of that archive. The [metadata check](../src/sara_engine/evaluation/subwaydata_capture.py) therefore exposes a conservative envelope through the boundary millisecond and validates a claimed member against the intended half-open calendar day separately. It accepts New York spring-forward and fall-back days of 23 and 25 hours. The last admissible label on December 31 is `2025-01-01T04:59:59.999Z`. Its receipt upper bound is the next millisecond, so an inclusive deadline at the label itself remains uncertain. Observed timestamps need a separate seal check. [Day boundaries](https://github.com/jamespfennell/subwaydata.nyc/blob/main/metadata/metadata.go#L87-L93) · [Export membership condition](https://github.com/jamespfennell/subwaydata.nyc/blob/main/etl/pipeline.go#L344-L357)

The yearly capacity and final-day boundary were reproduced with the existing cutoff ceiling and the new member-stamp envelope. **202 targeted tests passed** on Python 3.10.22, including 14 new checks for the daily export boundary, DST, label syntax, feed identity and the receipt deadline.

⭕️ [Pending] Hold acquisition and keep 2025 onward sealed. A date selector and processed-day list alone leave receipt completeness and member scope unresolved. Reopen if separate development-only evidence identifies the retained copies and capture attempts, including unchanged and failed polls, along with the deployed timing contract. Require observed outcomes and the existing matched event-driven controls. Existing negative results and earlier test seals remain in force.

日本語　Subway Data NYCのL系統は開発731日すべてが公開目録にあり、境界・夏時間を含む6ファイルのサイズを照合した。日別出力が翌日午前0時を含み得るため、半開区間でメンバーを確認し、受信完了時刻の丸めを考慮する検証を実装した。収集失敗や同一応答の履歴を証明する公開経路が未確認のため、観測データは取得を保留する。

简体中文　Subway Data NYC的L线路在公开目录中列出了全部731个开发日期，核对了包含夏令时边界的六个文件大小。日归档可能包含次日午夜的文件，已实现半开区间校验和保守的接收时间上界。尚缺少可核实的历史轮询记录，因此暂缓获取观测数据。

### Observation coverage and timely receipt evidence

**Scope before implementation.** Add a pure check for one half-open observation window and an inclusive receipt deadline. Accept independently verified observation spans and receipt-completeness spans in the observation clock. Each receipt span carries the latest time by which the entire span was received, or unknown. Only receipt spans with a usable bound at or before the deadline may cover a query. Require each layer to cover the entire window. Missing timestamps or one complete layer alone leave the window unverified. Receipt-completeness bounds must be at or after the end of their spans. Check adjacency, partial and overlapping spans, a late or missing witness, an archive with complete observation coverage and late delivery, and timely delivery during incomplete observation. This check uses synthetic metadata. Confirming coverage does not produce an outcome or a negative label.

Review public format, access and date metadata only for the NYC Subway Realtime Archive's `feed_snapshots` and OpenSky's one-day public Trino snapshot. For the NYC collector, screen from the producer's earliest claimed capture date through the audit date, 2026-12-03, inclusively. This deliberately optimistic outer window avoids treating a filename listing as complete coverage. Keep the fixed 270-day prerequisite for 180 fit days and the 70,212-arrival target. For OpenSky, distinguish the public static snapshot from the separate longer historical service and check whether receiver status applies during quiet intervals. Read no records, previews, private logs or sealed observations. Existing exact-state, history, class, 60-second cutoff spacing, 300–600-second delayed results, matched controls and previous negative results remain in force. [NYC archive documentation](https://huggingface.co/datasets/digitalhen/nyc-subway-realtime/blob/main/README.md) · [OpenSky scientific datasets](https://opensky-network.org/data/scientific)

#### Window coverage implementation

🟢 [Done] The [coverage check](../src/sara_engine/evaluation/capture_coverage.py) reuses the existing deadline and interval checks. It unions observation spans independently of receipt-completeness spans supported by the deadline. It reports each layer and verifies the window when both unions cover it. A receipt bound gives the latest time the completeness evidence was available and must be at or after the span's end. A bound after the deadline can still be consistent with earlier receipts. That span remains unverified at the queried deadline unless another bound supplies proof. A quiet window can be assessed only after checking completeness and then looking at the relevant observed outcome under a separate protocol.

With the same observation window `[300,600)`, a completeness bound of `600` verifies receipt by a deadline of `600`. A bound of `601` or an unknown bound leaves the receipt layer unverified. Timely receipt evidence on its own cannot fill a hole in observation coverage. Adjacent verified spans may join. A gap between them remains open. **221 targeted tests passed**, including 19 new cases. All run on synthetic metadata and leave prior source evidence in place.

#### NYC collector duration screen

🟢 [Done] The producer of `digitalhen/nyc-subway-realtime` describes `feed_snapshots` as a separate daily table of polling attempts, including errors, latency and entity counts. It distinguishes `fetched_at` from the MTA feed timestamp `feed_ts`. The public documentation reports a known collection gap and gated data access. The semantics of full response availability and continuous receipt still require verification. This is a different collector of the same MTA feeds used by Subway Data NYC. Existing sealed periods still apply. [Archive field and capture notes](https://huggingface.co/datasets/digitalhen/nyc-subway-realtime/blob/main/README.md?code=true) · [Access terms](https://huggingface.co/datasets/digitalhen/nyc-subway-realtime)

The claimed capture start of 2026-04-16 and the inclusive audit date of 2026-12-03 enclose **232 calendar days**. Even perfect coverage allows only **154 fit dates** under the existing two-thirds split. The earliest theoretical 270th calendar date from the reported start is 2027-01-10, before deducting gaps or reserving a test. This screen excludes the documented time range from acquisition. It leaves actual counts and receipt provenance unresolved. [Producer's start date](https://huggingface.co/datasets/digitalhen/nyc-subway-realtime/blob/main/README.md?code=true)

#### OpenSky public snapshot screen

🟢 [Done] The public static Trino release represents one day, 2026-03-01. With unrestricted arrivals inside that single day, the existing 60-second spacing and 300-second minimum outcome delay give an optimistic **1,435-cutoff ceiling**. The static release falls short of both numerical gates. The separate long-term Trino service requires approved access under the provider's terms. Its `flarm_decoded` schema distinguishes an optional receiver timestamp from server ingress. Those clocks describe recorded messages. The provider warns that ADS-B status can show a receiver offline when no aircraft messages arrive, and publishes no detailed per-receiver FLARM statistics in its current guidance. Independent observation and receipt coverage remain unresolved for quiet windows. No access request, account sign-in or data download was made. [Public release extent](https://opensky-network.org/data/scientific#d11) · [Historical access](https://opensky-network.org/data/) · [FLARM timing schema](https://openskynetwork.github.io/opensky-api/trino.html) · [ADS-B status notes](https://opensky-network.org/about/faq) · [FLARM statistics](https://opensky-network.org/feed/flarm)

日本語　観測の網羅性と期限内の受信を別々に検証し、両方が揃う区間だけを確認済みとする処理を実装した。NYCの取得履歴は文書上の上限232日、学習154日で、OpenSkyの公開版は1日。観測データは未取得で、既存の成立条件・負の結果・テスト封印を維持する。

简体中文　实现了分别验证完整观测与截止前接收的检查，只有两类证据都覆盖整个区间才通过。NYC采集记录的日历上限为232天，拟合期最多154天，OpenSky公开快照只有一天。未获取观测数据，保留既有条件、负结果和测试封存。

### RIPE Atlas single-probe ping timing and coverage

**Scope before metadata queries and implementation.** Screen one existing built-in IPv4 ping measurement (`1001`) on one public probe (`10001`). Limit the API inspection to the measurement and probe definition endpoints, with two responses and 16 KiB per response. Review the provider's public result format, probe connectivity, storage-clock and result-access documentation, and its published probe source for timestamp placement. Use January–September 2023 for an illustrative fit split and October–December 2023 for confirmation. Reserve 2024 onward as the candidate holdout. Read no result rows, probe history records, aggregates, previews or streams. Schedule no measurements. Use 240 seconds only for a nominal capacity scenario within complete calendar days. Keep the 60-second cutoff spacing, inclusive 300–600-second outcome range and 600-second expiry, 180 eligible fit days, 70,212 arrivals, eight-event history, exact state, opposing histories, both-class support and matched event-driven controls.

**Implementation contract.** Add a pure check of one current/outcome pair on one named path and one half-open development split. Use exact integer-second event times and optional independently supported receipt bounds. The current must be accessible at its event-time cutoff. The outcome must occur in the inclusive 300–600-second range and be accessible by expiry. Return the timing verdicts separately, preserving unknown and late receipt. Refuse pairs or expiry crossing a split and malformed or causally impossible bounds, including booleans. Keep this record-level check independent of window coverage. Two received rows alone do not establish a complete history or outcome window. Exercise both horizon endpoints, one second outside each, late current and outcome, receipt bounds spanning the deadline, split isolation and causality. No observations, learning or scoring enter the implementation check.

#### Public metadata result

🟢 [Done] The two definition responses were 859 and 1,753 bytes. Measurement `1001` is a public periodic IPv4 ping with three packets at a nominal 240-second interval. Its definition starts on 2010-10-29 UTC. Public probe `10001` first connected on 2013-02-01 UTC. These dates put 2023 inside the outer calendar. They give no dated schedule or completed-run inventory for the pair. [Measurement definition](https://atlas.ripe.net/api/v2/measurements/1001/) · [Probe definition](https://atlas.ripe.net/api/v2/probes/10001/) · [Built-in interval](https://atlas.ripe.net/docs/getting-started/built-in-measurements/#ping-1000-4999)

| Illustrative 2023 UTC split | Calendar days | Nominal positions at 240 seconds |
| --- | ---: | ---: |
| January–September fit | 273 | 98,280 |
| October–December confirmation | 92 | 33,120 |
| Combined development | 365 | 131,400 |

On this grid, 70,212 arrivals would require at least 196 complete-day equivalents before expiry, receipt, coverage and support exclusions. The API documents both the probe filter and date filtering, allowing a development-only query in principle. Boundary behavior and eligible dates remain unverified. The three-packet definition allows a recurring integer reply count. The result schema distinguishes a reply, explicit timeout and error. A missing row gives no evidence of packet loss. A future development audit would need to distinguish complete three-packet runs from partial attempts and establish opposing histories and both classes at exact repeated states. [Result filters](https://atlas.ripe.net/docs/apis/rest-api-reference/measurements/measurements_results) · [Ping result schema](https://atlas.ripe.net/docs/apis/measurement-result-format/version-5000/#version-5000-ping--v6-ping)

**Clock and coverage.** The REST result format names an integer `timestamp`. The reviewed probe source writes its `time` field while assembling a report and calls that writer on the completed-run path. The BigQuery dictionary describes its `start_time` column as the start. Each statement applies to its own representation. The deployed firmware and export mapping for this pair in 2023 remain unverified. `stored_timestamp` dates arrival at long-term storage. The provider describes streaming replay based on it as approximate. With no exact clock mapping or path-specific receipt bound at the cutoff, an equal pair of integer labels cannot verify that the complete current result was available. The probe's reconnect history is a separate signal. Published research found missing measurements even during connected spans. Neither connection state nor receipts attached to returned rows establish an exhaustive attempt timeline or receipt coverage. [Probe writer](https://github.com/RIPE-NCC/ripe-atlas-probe-measurements/blob/d72872cc6bb9ed5da47dcf1dc726fd8a36c6058f/eperd/ping.c#L222-L250) · [Completion call](https://github.com/RIPE-NCC/ripe-atlas-probe-measurements/blob/d72872cc6bb9ed5da47dcf1dc726fd8a36c6058f/eperd/ping.c#L478-L483) · [BigQuery dictionary](https://github.com/RIPE-NCC/ripe-atlas-bigquery/blob/main/docs/measurements_ping.md) · [Storage clock](https://labs.ripe.net/author/chris_amin/new-ripe-atlas-timestamps/) · [Connection metadata](https://atlas.ripe.net/docs/tools-and-code/probe-connectivity) · [Missing-measurement study](https://arxiv.org/abs/1701.00938)

⭕️ [Pending] Hold RIPE Atlas acquisition. Reopen with a dated deployed-firmware/export clock mapping, a complete attempt ledger for the exact probe and measurement, and a receipt witness or supported upper bound on the selected path. Pending such evidence, prioritize a source whose public contract covers every scheduled attempt and identifies when the complete result became usable. No observation or connectivity records were retrieved and no new measurements were scheduled. Existing negative results and test seals remain in force.

#### Record-level timing check

🟢 [Done] [The checker](../src/sara_engine/evaluation/receipt_deadline.py) validates the event pair and inclusive expiry against one half-open split. It reports event-delay membership and the two receipt verdicts. A receipt interval that straddles a deadline remains unknown. A latest receipt time earlier than its event is invalid. A result after expiry is necessarily late, even with no receipt bound. Passing this check verifies timing for one pair. History and outcome-window completeness still require independent evidence, and eventual comparisons must supply both arms with the same causal inputs. **211 targeted tests passed**, including 29 new synthetic cases, with no observation scoring or training.

日本語　RIPE Atlasの単一プローブは、公称240秒間隔で2023年の開発枠に131,400件を置ける。完全な試行台帳と、結果が予測時点までに利用可能だった根拠が不足しており、取得は保留。現在値と遅延結果の受信期限を別々に検証する処理を追加し、211テストが通過した。既存の負の結果とテスト封印を維持する。

简体中文　按240秒标称间隔，RIPE Atlas单探针在2023年开发期有131,400个名义位置。由于缺少完整尝试台账和证明结果在预测截止时可用的证据，暂缓获取。新增分别验证当前值和延迟结果接收期限的检查，211项测试通过。保留既有负面结果和测试封存。

### Endeavour pressure and inclusive outcome coverage

**Scope before follow-up and implementation.** Screen only Ocean Networks Canada Endeavour East RBR Quartz3 BPR serial `204484`, deployment `1210167`, and direct seafloor pressure. Use January–September 2023 for illustrative fit and October–December 2023 for confirmation. Keep 2024 onward sealed for this candidate. Read the deployment and reprocessing metadata, public instrument and product descriptions, API schema, and archive and driver documentation. Limit any direct catalogue checks to development months and metadata responses. Read zero pressure rows, file payloads or previews. Conditional capacity uses the published cadence only if it can be tied to the channel, and the fixed 60-second spacing always bounds arrival counts. Keep the 180 eligible fit days, 70,212 arrivals, exact current state, eight-event history, opposing histories, both-class support and existing test seals and negative results.

**Implementation contract.** Verify the inclusive outcome window `[cutoff+300, cutoff+600]` by expiry. Reuse the half-open coverage check for `[cutoff+300, cutoff+600)` and require independent observation and timely completeness evidence for the exact final instant. The endpoint receipt bound must prove that the selected path was complete through that instant, including the absence of any observation when appropriate. A single received row cannot supply it. Reject a receipt completeness bound earlier than expiry, unsafe types and cross-split windows. Leave the existing half-open check unchanged. Use only synthetic metadata. Exercise exact expiry, a missing or late endpoint witness, rounded stamps without exact evidence, interior gaps, an out-of-split expiry and the independence of observation and receipt. Treat coverage as a prerequisite for later labeling and matched event-driven comparisons.

**Bounded follow-up after the deployment mismatch.** The named East route's time coverage ends in 2022. Check one separately published candidate, Endeavour North's bottom pressure recorder deployed on 2022-05-22. Use the same 2023 fit and confirmation windows and keep 2024 onward sealed. Review its provider catalogue and one ERDDAP schema response (up to 64 KiB). Verify the new deployment identity, channel and time coverage independently. Do not transfer observation records or pool deployments, and keep the same acquisition stop if coverage or receipt provenance remains unresolved.

#### Deployment and path decisions

🟢 [Done] DataCite identifies the East DOI as a new version of `10.34943/6c49451c-dd98-4d0b-aadb-8933ef867ad7`. The ONC DOI landing page mentions a reprocessing batch spanning calendar 2023 for the added DART Pressure Residual sensor. The ERDDAP metadata for `scalar_1210167` gives UTC coverage from 2021-08-25 07:46:48 through **2022-06-05 19:03:40**, consistent with the provider record harvested by CIOOS. The verified endpoint exports `Pressure` in dbar and has **zero overlap** with the fixed 2023 development split. The reprocessing note gives the scope of a batch. No same-deployment 2023 direct-pressure route was verified. Exclude `scalar_1210167` for this split. [DataCite record](https://api.datacite.org/dois/10.34943/4090940a-9e80-4f38-9444-c40b3e42678c) · [ONC version history](https://doi.org/10.34943/4090940a-9e80-4f38-9444-c40b3e42678c) · [ERDDAP schema](https://dap.oceannetworks.ca/erddap/info/scalar_1210167/index.json) · [CIOOS deployment](https://catalogue.cioospacific.ca/en/dataset/ab7168c6-d0fb-4784-a850-880feb30bfe1)

🟢 [Done] The ONC ERDDAP catalogue identifies the North deployment as `scalar_1211672`. Its 8,752-byte schema identifies a different instrument, **NRCan Bottom Pressure Recorder B9**, on a fixed platform, with coverage starting 2022-05-22 18:08:38 UTC and a published time resolution of `PT1S`. It exposes `Pressure` and `Uncompensated_Seafloor_Pressure` separately. Neither column name establishes the measurement window, which values were directly observed during the split, or the native recurrence and both-class support. The schema has no global `time_coverage_end`. No dated 2023 inventory was verified. If the series covered both splits completely at the published resolution, the existing ceiling with unknown receipt time, 60-second cutoff spacing and the 300-second minimum delay permits **393,115 fit** and **132,475 confirmation** cutoffs. The fit calendar has 273 dates. Both numerical gates are possible in that ideal case. [ONC catalogue](https://dap.oceannetworks.ca/erddap/search/index.html?page=1&itemsPerPage=8&searchFor=Endeavour+North+Bottom+Pressure+Recorder) · [North deployment schema](https://dap.oceannetworks.ca/erddap/info/scalar_1211672/index.json)

The ONC architecture describes a shore timestamp, separate parser and archive queues, potential re-ingestion and one daily raw log built after UTC midnight. On that **daily-file access path**, give each UTC day's event envelope an earliest public-file availability of the following midnight. The existing arrival ceiling then returns **0 timely current cutoffs** in either 2023 split, even assuming all dates exist. The near-real-time service reads the database before daily file generation and is a separate path. Its date filters permit requesting a development-only interval in principle. Its public description gives no dated upper bound from the B9 observation to the time its complete row became usable, or exhaustive attempt and delivery coverage. The generic product QC documents averaging and gap-fill flags. The reviewed North scalar schema does not establish those flags and per-reading provenance for the target channel. [ONC acquisition and quality procedures](https://doi.org/10.3389/fmars.2022.806452) · [API path separation](https://oceannetworkscanada.github.io/Oceans3.0-API/API_Guide.html)

⭕️ [Pending] Hold North acquisition. Reopen only with the fixed B9 channel's dated coverage, actual integration window and original-value rules, and a path-specific bound on first usable delivery. Prioritize inspecting clock placement and completeness for this near-real-time path before any payload budget. No pressure rows, archive members or test data were obtained. The existing negative findings and all test seals remain in place.

#### Inclusive endpoint proof

🟢 [Done] [The check](../src/sara_engine/evaluation/capture_coverage.py) retains the half-open proof and adds independent observation and receipt-completeness evidence for the exact expiry instant. A witness available exactly at expiry verifies the time bound. A missing witness or an upper bound one second later leaves the receipt layer unverified. Complete endpoint evidence cannot fill a gap in the preceding interval. The check refuses a split ending at expiry because the split excludes that instant. **230 targeted tests passed**, including 19 new synthetic cases. No model, labels or source observations are used in this check.

日本語　Endeavour Eastの指定経路は2022年で終了し、2023年の開発枠と重ならない。別機器のEndeavour North B9は1秒の時刻分解能を公開しているが、2023年の運転・欠測と期限内受信の根拠が不足するため取得を保留。結果窓の600秒端点を独立に検証する処理を追加し、230件のテストが通過した。既存の負の結果とテスト封印を維持する。

简体中文　Endeavour East指定路径止于2022年，与2023年开发期无重叠。另一台仪器Endeavour North B9公布了1秒时间分辨率，但缺少2023年运行、缺测及按时接收的证据，暂缓获取。新增结果窗口600秒端点的独立校验，230项测试通过。保留既有负面结果和测试封存。

### Endeavour North capacity and receipt-clock follow-up

**Bounded scope before implementation and catalogue requests.** Keep only NRCan B9 at Endeavour North (`scalar_1211672`), the deployed seafloor pressure channel, and the fixed 2023 fit and confirmation splits. Review the operator's single-device and scalar API documentation, the instrument definition, and at most three direct deployment/channel metadata requests of 64 KiB each. The metadata may identify the deployment's date range; requests for records, archived logs, live values or data products are out of scope. Keep 2024 onward sealed. Interpret a nominal sample period, deployment interval or generic timestamp only within its documented scope. If completeness and earliest usable receipt remain unverified, keep acquisition on hold.

**Implementation contract.** Add a metadata-only upper bound for both possible arrivals and possible UTC fit days on one named access path. Reuse the existing catalogue scope and possible current/outcome intersection. Keep the full inclusive expiry inside each half-open split, as the record and coverage checks require. Count all UTC days containing a possible cutoff and cap this by the separate maximum number of cutoffs at 60-second spacing. Do not count dates from one chosen greedy schedule. Uninspected catalogue intervals and unknown receipt timing stay possible. Preserve the existing looser ceiling and its recorded outputs. Use synthetic metadata and an independent short-window oracle, including a midnight competition case, exact expiry, duplicates, late current receipts and partial catalogue scope. Retain the 180 eligible fit days, 70,212 arrivals, exact state, eight-event history, opposing histories, both classes, negative results and matched event-driven controls. Passing an upper bound never establishes support or authorizes data acquisition.

#### B9 identity, channel timing and coverage

🟢 [Done] The 8,752-byte ERDDAP schema ties deployment `1211672` to B9 device ID `74480` and DOI `10.34943/9eece237-d2b3-40aa-a35b-1bec1e71b18d`. The 7,601-byte DataCite record confirms the 2022-05-22 installation and the DOI's predecessor. The ONC site diagram independently locates the device at Endeavour North. The instrument vocabulary specifies one pressure sample per second when cabled and records the existence of battery-backed onboard storage. The ERDDAP timestamp format has millisecond precision and its time-range maximum is `NaN`. Neither the device specification nor the export's time format gives the B9 pressure integration boundaries, the dates or intervals with complete 2023 readings, or the lag of buffered data. [ERDDAP schema](https://dap.oceannetworks.ca/erddap/info/scalar_1211672/index.json) · [DataCite record](https://api.datacite.org/dois/10.34943/9eece237-d2b3-40aa-a35b-1bec1e71b18d) · [ONC deployment diagram](https://indico.oceannetworks.ca/event/5/attachments/11/34/Endeavour_RC-N_Overview.pdf) · [Instrument definition](https://vocab.nerc.ac.uk/collection/L22/current/TOOL1652/1/)

The third metadata query, ONC's device discovery for the exact B9 name and 2023 dates, redirected from the requested endpoint. The destination body was not read. The published scalar API example reports `sampleTimes` and `qaqcFlags` per reading. It gives no first-availability clock. The quality flags describe returned readings and cannot certify the completeness of the acquisition and receipt path during a quiet interval. This evidence does not yet distinguish the deployed B9 channel's direct values from corrected or recovered ones or certify either delayed-outcome class. [ONC device details](https://data.oceannetworks.ca/DeviceListing?DeviceId=74480) · [ONC scalar API example](https://oceannetworkscanada.github.io/api-python-client/Tutorial/Oceans_3.0_API_Tutorial.html#step-5-get-archived-scalar-data-for-the-bpr-at-nc89-for-a-given-time-range)

#### Split-safe arrival and day bounds

🟢 [Done] [The capacity checker](../src/sara_engine/evaluation/calendar_slot_ceiling.py) clips the possible cutoff spans before the last 600 seconds of each split. The expiry must be strictly before the split end. It computes the maximum number of spaced cutoffs separately from the upper bound on UTC dates. The synthetic 179-date exhaustive catalogue still permits more than 70,212 cutoffs. It fails the date gate. Removing the completeness claim for the uninspected part of that catalogue leaves all 270 dates possible. A midnight case confirms why dates from one earliest-fit schedule cannot provide a valid day bound. An independent tick-by-tick oracle matched 120 fragmented catalogue cases. **235 targeted tests passed**, including five new tests. The previous looser ceiling remains available for earlier results.

| B9 access-path scenario | Fit cutoff ceiling | Fit UTC day ceiling | Confirmation cutoff ceiling | Confirmation UTC day ceiling |
| --- | ---: | ---: | ---: | ---: |
| Near-real-time, no certified catalogue scope or receipt bound | 393,110 | 273 | 132,470 | 92 |
| Daily files assembled after the UTC date ends | 0 | 0 | 0 | 0 |

⭕️ [Pending] Hold B9 acquisition. The near-real-time row assumes every second could be usable and keeps the task open. The daily-file row rules out that access path under the existing event-time cutoff. No observations, sealed data, learning or scoring entered this check. Prioritize a separate source with published receipt evidence and dated acquisition or failure logs. OOI's cabled BOTPT `NANO` records and Digi-added raw file timestamps are a lead to screen. Whether the file timestamps bound receipt of individual records and whether the documented error records cover missed observations remain open. [OOI outgoing format](https://oceanobservatories.org/wp-content/uploads/2015/09/BOTPT-Outgoing-Data-Formats-v12.pdf) · [Raw archive clock documentation](https://oceanobservatories.org/knowledgebase/how-do-i-use-raw-formatted-data/)

日本語　B9の機器・配備・DOIと公称1秒周期を照合した。2023年の欠測区間と結果が期限内に利用可能だった根拠は未確認で、取得を保留。件数とUTC日数を別々に上限判定する処理を追加し、235テストが通過した。既存の負の結果とテスト封印を維持する。

简体中文　确认了B9的设备、部署、DOI和1秒标称采样周期。2023年的缺测区间及结果按时可用的证据仍未核实，暂缓获取。新增分别计算到达条数和UTC日期数上限的检查，235项测试通过。保留既有负面结果和测试封存。

### OOI Central Caldera BOTPT NANO receipt and coverage

**Scope before catalogue checks.** Use only Central Caldera `RS03CCAL-MJ03F-05-BOTPTA301`, one physical deployment and the `NANO` pressure stream. Fix the illustrative UTC split to January–September 2023 for fit and October–December 2023 for confirmation. Seal 2024 onward for this candidate and retain all previous seals. Read the OOI specification, published driver and metadata schema, deployment ledger, and development-only archive indexes. Allow one deployment roster, the instrument directory and at most 12 development-month index listings, with a 1 MiB response limit each. Download no observation values, archive members or live data. Keep the minimum 180 eligible fit dates, 70,212 arrivals, 60-second spacing, inclusive 300–600-second outcome range and expiry, eight-event history, exact current state, opposing histories, both classes and matched event-driven scalar control. Count possible arrivals and UTC days separately with the existing split-safe capacity checker. Only a verified exhaustive catalogue permits excluding time. Do not treat an absent error, a filename or a nominal cadence as proof of coverage or timely receipt.

The instrument index lists a `2023/` subdirectory. Permit one intermediate 2023 index to resolve the monthly catalogue links under the same byte cap. Leave other years and all members unopened.

#### Single deployment and 2023 file catalogue

🟢 [Done] OOI identifies `RS03CCAL-MJ03F-05-BOTPTA301` as the cabled Central Caldera BOTPT at 1,526 m. The pinned asset roster lists one matching row, deployment 1 and instrument UID `ATAPL-58316-00003`, starting 2014-07-25 21:05 UTC with no recorded end. This is a deployment envelope. It gives no daily uptime guarantee or pressure-transducer exchange ledger. [Instrument and site](https://oceanobservatories.org/site/rs03ccal/) · [Pinned deployment roster](https://github.com/oceanobservatories/asset-management/blob/052376c3c2c430c03b00fa8b948dd458739e6f04/deployment/RS03CCAL_Deploy.csv#L2)

All 12 2023 monthly HTML indexes returned under the byte cap, listing **326 distinct `.dat` names with 324 distinct UTC date labels**. There are 260 files and 259 labelled dates in fit, and 66 files and 65 labelled dates in confirmation. February and October each list one extra file on an already listed date. Some labels are after midnight, such as September 5 at 04:20 and October 1 at 14:42 UTC. The table counts filename labels. File boundaries, times of publication and completeness of NANO contents remain unverified. The month partition offers a way to select development-labelled files. A future acquisition would still need independent evidence that the selected files cannot include sealed observations. [2023 directory and monthly links](https://rawdata.oceanobservatories.org/files/RS03CCAL/MJ03F/BOTPTA301/2023/)

| UTC month in 2023 | Files | Distinct dates | Dates without a filename label |
| --- | ---: | ---: | --- |
| Jan | 30 | 30 | 12 |
| Feb | 29 | 28 | none |
| Mar | 31 | 31 | none |
| Apr | 30 | 30 | none |
| May | 31 | 31 | none |
| Jun | 29 | 29 | 19 |
| Jul | 28 | 28 | 23–25 |
| Aug | 28 | 28 | 29–31 |
| Sep | 24 | 24 | 1–4, 29–30 |
| Oct | 26 | 25 | 5–7, 29–31 |
| Nov | 23 | 23 | 12, 19–20, 27–30 |
| Dec | 17 | 17 | 1–14 |

#### Observation time, receipt and missingness

- **Observation time.** Each newline-terminated science row has a sensor-supplied date/time with millisecond resolution, pressure in psia, transducer temperature and a PPS flag. `P` reports clock synchronization and `V` reports no PPS lock. The pinned driver converts the embedded timestamp with UTC semantics, keeps the flag and prefers the internal timestamp. The v12 outgoing format gives a configurable rate of 20 Hz at publication, while the BOTPRES product spec describes a 40 Hz design. Neither verifies the actual 2023 settings, integration window, absolute clock error or how often the same native pressure state recurs with supported histories and both outcomes. [Outgoing format v12](https://oceanobservatories.org/wp-content/uploads/2015/09/BOTPT-Outgoing-Data-Formats-v12.pdf#page=1) · [BOTPRES specification, §§4.1–4.5](https://oceanobservatories.org/wp-content/uploads/2023/09/1341-00070_Data_Product_SPEC_BOTPRES_OOI.pdf#page=8) · [Sensor-time conversion](https://github.com/oceanobservatories/mi-instrument/blob/204ae75a62b27243b86b2dcc676df9acc927b1ed/mi/instrument/noaa/botpt/ooicore/particles.py#L102-L147)
- **Digi file and packet clocks.** OOI's `.dat` guide describes timestamps added by Digi and removes every 16-byte block beginning with the header marker. The public Port Agent code identifies that block as a packet header carrying NTP seconds and fractions. Its Digi adapter forwards parsed packets. The same codebase also provides a BOTPT-specific TCP adapter that creates packets on receive callbacks. The filename, the header clock and the driver clock need separate provenance. The reviewed code alone does not identify the deployed 2023 logger, the Digi stamp trigger within a packet's lifetime or the archive publication clock. [OOI raw format guide](https://oceanobservatories.org/knowledgebase/how-do-i-use-raw-formatted-data/) · [Binary header and packet creation](https://github.com/oceanobservatories/ooi_port_agent/blob/6cad9eb470d303fa32fdf9d5ef6b46a7f0b823ea/ooi_port_agent/packet.py#L22-L45) · [Digi adapter](https://github.com/oceanobservatories/ooi_port_agent/blob/6cad9eb470d303fa32fdf9d5ef6b46a7f0b823ea/ooi_port_agent/protocols.py#L104-L122) · [BOTPT adapter](https://github.com/oceanobservatories/ooi_port_agent/blob/6cad9eb470d303fa32fdf9d5ef6b46a7f0b823ea/ooi_port_agent/agents.py#L417-L442)
- **Individual complete-row receipt.** The driver passes the packet timestamp to its chunker. The chunker assigns the timestamp of the packet containing the start byte of a matched line. In an offline check using the pinned chunker and NANO pattern, a split line with packet times 100 and 120 produced a row only after the second fragment, with `port_timestamp` 100. Two complete lines in one packet shared its stamp despite distinct sensor times. The separate `driver_timestamp` is generated at particle construction, after a complete chunk reaches the driver. It could help bound row receipt at that processing stage only with evidence of the original live pass, a verified clock and preserved provenance. It cannot date original receipt from a replay. No public file-name, packet or processed-field contract inspected here certifies record-level availability by the original event-time cutoff. [Driver input](https://github.com/oceanobservatories/mi-instrument/blob/204ae75a62b27243b86b2dcc676df9acc927b1ed/mi/core/instrument/instrument_protocol.py#L1102-L1128) · [Chunker](https://github.com/oceanobservatories/mi-instrument/blob/204ae75a62b27243b86b2dcc676df9acc927b1ed/mi/core/instrument/chunker.py#L113-L152) · [Driver clock](https://github.com/oceanobservatories/mi-instrument/blob/204ae75a62b27243b86b2dcc676df9acc927b1ed/mi/core/instrument/data_particle.py#L81-L102)
- **Error records and gaps.** The instrument CPU can emit a sensor-tagged receive-stopped diagnostic after more than one minute without that sensor's output, repeating each minute while it remains stopped. This marks a detected local interruption. Short losses and failures of the CPU, cable, Port Agent or downstream parser are outside that guarantee. A command response also carries `*`. In the synthetic check, the documented outage line did not enter the NANO science stream, and a science row with `V` retained a sync flag. A monthly index or a quiet interval in parsed science data cannot certify that a NANO outcome was absent. OOI separately documents network, Port Agent and parser losses and the use of playback. The reviewed public materials give no exhaustive 2023 loss/completeness ledger tied to this path. [Outgoing diagnostics](https://oceanobservatories.org/wp-content/uploads/2015/09/BOTPT-Outgoing-Data-Formats-v12.pdf#page=1) · [NANO science pattern](https://github.com/oceanobservatories/mi-instrument/blob/204ae75a62b27243b86b2dcc676df9acc927b1ed/mi/instrument/noaa/botpt/ooicore/particles.py#L283-L310) · [RCA missing-data causes and playback](https://oceanobservatories.org/wp-content/uploads/2019/10/Data-QA-QC-Cabled.pdf#page=8)

#### Arrival and UTC day limits

🟢 [Done] Used the existing [split-safe calculator](../src/sara_engine/evaluation/calendar_slot_ceiling.py) at 60-second spacing with the full outcome window inside its split. The published sensor times have subsecond resolution. The outer calculation grants every second as possible and leaves receipt time unknown. The conditional calculation assigns one whole UTC day to each distinct filename date and treats the roster as exhaustive only for that scenario. It still grants immediate delivery, so both rows are optimistic. Only the outer row is justified as a source-wide bound from the inspected metadata. Missing labels cannot remove days from the outer envelope. Recomputed both rows from the monthly audit table and reran 235 repository timing, capacity and source-preflight tests successfully.

| UTC scenario | Fit arrivals | Fit dates | Confirmation arrivals | Confirmation dates | Combined arrivals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Outer calendar with unverified completeness and receipt | 393,110 | 273 | 132,470 | 92 | 525,580 |
| Conditional whole days under filename-date coverage | 372,935 | 259 | 93,565 | 65 | 466,500 |

⭕️ [Pending] Both scenarios allow the 180-fit-date and 70,212-arrival thresholds in principle. No eligible-day, actual-arrival or supported label count is verified. Hold acquisition and keep 2024 onward sealed. Reopen with the deployed logger/export mapping, dated NANO coverage and loss intervals, and an original receipt or causal availability bound for complete rows on one named path. Keep the existing thresholds, negative results, exact state, history and scalar control. The audit retrieved only public documentation, source and index metadata. No observations or live stream were opened.

日本語　Central Calderaの単一配備を確認。2023年の目録は学習259日・確認65日のファイル名を持つ。観測時刻はNANOセンサー由来。Digiのファイル名・パケット時刻から行の完全受信は確定できず、エラー記録も短時間や下流の欠測を網羅しない。保守的な上限は学習393,110件・273日、確認132,470件・92日。成立条件は未確認で、取得保留、負の結果とテスト封印を維持する。

简体中文　确认了Central Caldera的单设备部署。2023年索引有259个拟合期日期标签和65个确认期日期标签。NANO观测时间来自传感器。Digi文件名及分包时钟无法证实单条记录已完整接收，错误记录也无法覆盖短时及下游丢失。保守上限为拟合期393,110条、273天，确认期132,470条、92天。成立条件仍待验证，暂缓获取并保留既有负面结果和测试封存。

### OOI 2023 annotations and first-processing provenance

**Bounded review.** Keep the existing Central Caldera deployment and the two 2023 UTC splits. Compare the public operations and cruise documentation, exact instrument and NANO annotations where anonymously available, and the published playback, driver and provenance specifications. Use at most three date-bounded annotation API requests, 128 KiB each, for this instrument or its parent node only. Keep 2024 onward sealed. Verify whether an operational note applies to NANO observations, to a delivery or processing layer, or to unrelated equipment. Treat an empty or inaccessible annotation response as unresolved. Test the timestamp distinction with public source and synthetic metadata only. Keep 180 eligible fit days, 70,212 arrivals, the existing exact state and delayed outcome rules, negative results, controls and test seals. No raw, processed or live observations enter the screen.

If OOI still lacks evidence, prioritize one independent lead with a documented completed-message or complete-record receipt clock and dated operations evidence. Screen the R/V Sikuliaq CORIOLIX native ASCII receipt format and public sensor/operations catalogues first. Use documentation and metadata only. Retain the gates and avoid pooling devices or cruises as continuous coverage without evidence.

#### 2023 NANO gaps

- **Operations and annotations.** The 2023 VISIONS log records an MJ03D replacement on September 4 at International District 2 and CTD work at Axial Caldera on September 13 and 16. The September 14 electrical problems are reported as limiting dive opportunities. These entries do not isolate a gap on `RS03CCAL-MJ03F-05-BOTPTA301`. The operations calendar did not supply a dated NANO loss ledger. Three anonymous annotation queries for January 1 through December 31 UTC (exact NANO stream and method, instrument without a stream filter, parent node without a stream filter) each returned HTTP 401. The queries establish an access limit. Annotation content remains unknown. [VISIONS 2023 operations log](https://interactiveoceans.washington.edu/visions23-live-video/) · [Operations calendar](https://oceanobservatories.org/operations-calendar/) · [Annotation API](https://oceanobservatories.org/knowledgebase/accessing-annotations-via-the-ooi-api/)
- **Coverage.** The prior filename inventory leaves 14 fit and 27 confirmation date labels unlisted. The raw index gives no start and end times for lost NANO observations. Regional Cabled Array QA identifies losses at the network, port-agent, parser and downstream layers and calls for comparing the raw archive with Cassandra. A processed gap may be recoverable from the raw archive. The prior outer limits still apply (393,110 fit arrivals over at most 273 UTC dates). Verified eligible days and arrivals remain unknown. [RCA QA and recovery](https://oceanobservatories.org/wp-content/uploads/2019/10/Data-QA-QC-Cabled.pdf#page=8) · [2023 filename inventory and bounds](#ooi-central-caldera-botpt-nano-receipt-and-coverage)

#### First processing and replay

- **Published path.** The Playback guide maps BOTPT to the `CHUNKY` format and the same BOTPT driver module used in the source review. Playback job IDs and statuses are documented separately from the emitted particle. The extracted complete chunk is passed to the particle constructor before `generate()`. The constructor sets `driver_timestamp` from the processing host's current wall clock, converted to NTP time. It records neither a first-pass/replay flag nor a persistence or publication time. An optional `new_sequence` value describes sequence state and is not populated on this extraction path. The provenance export guide describes processing information, but the reviewed material gives no row-level mapping from this 2023 stream to the original live handling and later replay jobs. [Playback job endpoints](https://github.com/oceanobservatories/ooi-tools/blob/a081ad67e0df5c8a69bc0f1fb43943cc41ff404e/playback/README.md#L122-L146) · [BOTPT Playback mapping](https://github.com/oceanobservatories/ooi-tools/blob/a081ad67e0df5c8a69bc0f1fb43943cc41ff404e/playback/README.md#L188-L229) · [BOTPT extraction](https://github.com/oceanobservatories/mi-instrument/blob/204ae75a62b27243b86b2dcc676df9acc927b1ed/mi/instrument/noaa/botpt/ooicore/driver.py#L388-L405) · [Particle constructor](https://github.com/oceanobservatories/mi-instrument/blob/204ae75a62b27243b86b2dcc676df9acc927b1ed/mi/core/instrument/data_particle.py#L81-L107) · [Provenance export](https://oceanobservatories.org/knowledgebase/how-do-i-download-data-from-the-data-portal/)
- **Offline check.** Extracted just the pinned `DataParticle.__init__` with Python's AST and supplied synthetic row, sensor time, port time and clock values. Reconstructing the identical input one hour later changed only `driver_timestamp` by 3,600 seconds. Neither construction emitted a first-pass or replay marker. The clock value alone cannot distinguish a late first pass from reprocessing, and the check makes no determination about which rows were replayed in production. The 235 existing timing, coverage and source-preflight tests also passed.

⭕️ [Pending] Hold BOTPTA301 acquisition. Reopen with an instrument and stream-specific UTC coverage/loss ledger plus a traceable original complete-row receipt or verified first live processing time. Keep 2024 onward sealed for OOI. The screened material did not establish 180 eligible fit days or 70,212 arrivals. No observations were retrieved or scored.

#### Independent candidate priority

- **Receipt format.** Prioritize R/V Sikuliaq CORIOLIX's native ASCII archives. The provider describes one file per sensor per day with a UTC receipt timestamp on each sensor message and cruise-level delivery to R2R. This supplies a message-level receipt field. The historical logger configuration still needs to show when the stamp is taken relative to complete message framing, how it relates to the original observation UTC, and how duplicates and clock faults are screened. A 2023 SAMOS report documents a MET4A acquisition-clock fault and a scheduled interruption. It does not identify the exact serial for those entries. [Native format and cruise archive](https://www.unols.org/sites/default/files/202010anu_ap20.pdf#page=12) · [SAMOS 2023 operating notes](https://samos.coaps.fsu.edu/html/docs/2023SAMOSAnnualReport_final.pdf#page=179)
- **Named instruments and capacity.** The CORIOLIX metadata specify 0.5 Hz native pressure messages with a Digiquartz serial field. The shorter `metsta146582` configuration span runs from enabling on the forward mast at 2024-02-12 01:41:50 UTC to disabling for repair at 2024-08-30 18:08:57 UTC. The bounds are 201 UTC dates and 288,978 cutoffs. This span falls short of the existing 270-date calendar screen. Prioritize `metsta146581` from re-enabling on the forward mast at 2024-09-04 16:09:20 UTC through disabling for calibration at 2025-10-08 16:09:22 UTC. Start after the September 4 shutdown and keep the two instruments separate. The latter configuration span permits at most **574,551 cutoffs across 400 UTC dates** if used as one partition. Both bounds use the existing calculator, 60-second spacing and the full 600-second outcome window. An independent confirmation partition reduces fit capacity. These are configuration-change times. The native daily roster and interruptions still need verification. R2R lists MET4A data for individual cruises, including SKQ202506S, and warns that the inventory can be incomplete. Cruise metadata do not certify the source serial, coverage in port or development-only retrieval. This screen fixes no new split. [Shorter configuration history](https://coriolix.sikuliaq.alaska.edu/sensor/info/metsta146582/) · [Longer configuration history](https://coriolix.sikuliaq.alaska.edu/sensor/info/metsta146581/) · [UTC sensor log](https://coriolix.sikuliaq.alaska.edu/sensor/log/metsta146581/) · [R2R cruise catalogue](https://www.rvdata.us/search/cruise/SKQ202506S) · [Capacity calculator](../src/sara_engine/evaluation/calendar_slot_ceiling.py)

🟠 [Next] Use dated native manifests and logger documentation to check CORIOLIX `metsta146581`. Resolve complete-message framing, UTC clock validity and observation timing, serial continuity, missing intervals and development-only access before deciding whether to preregister a support audit. Keep the 270-date outer calendar screen, the exact current state, the existing delayed-outcome and scalar-control rules, 180 eligible fit days, 70,212 arrivals, the negative results and the existing test seals.

日本語　BOTPTA301の2023年NANO欠測は公開運用記録で範囲を確定できず、注記APIの3照会は認証を要求した。公開コードと合成レコードで、初回処理と再処理を示す情報を `driver_timestamp` 単独から得られないことを確認した。メッセージごとのUTC受信時刻と機器の有効化・停止の履歴を公開するCORIOLIXの `metsta146581` を次の候補とする。単一機器の設定期間を全て使う場合の条件付き上限は400日・574,551件で、有効日・受信件数は未確認。取得を保留し、既存の条件、負の結果、テスト封印を維持する。

简体中文　公开运行记录无法确定 BOTPTA301 在 2023 年的 NANO 缺测区间，三次注记 API 查询均要求认证。公开代码和合成记录验证了仅凭 `driver_timestamp` 无法区分首次处理与重放。优先检查提供逐消息 UTC 接收时间以及仪器启停日志的独立来源 CORIOLIX 的 `metsta146581`。若使用单台仪器的整段配置区间，条件上限为 400 天及 574,551 条，实际有效天数与到达数仍待确认。暂缓获取，保留原有门槛、负面结果和测试封存。

### CORIOLIX metsta146581 daily inventory and clock path

**Bounded review.** Keep R/V Sikuliaq `metsta146581` and the configuration interval from 2024-09-04 16:09:20 UTC through 2025-10-08 16:09:22 UTC. Use the R2R vessel roster and up to 24 intersecting cruise manifests, with at most 4 MiB per manifest and 64 MiB total. Retain only file names, dates, archive identifiers and sizes when present. Read the provider's metadata, hardware manual, logging specification and published source. Exclude observations, live streams, archive payloads and previews. Keep existing test seals and negative results. This metadata screen fixes no fit, confirmation or test split. An inventory label establishes a file listing. Dated loss and clock evidence must be tied to the single instrument and logger path before certifying coverage. Keep at least 270 calendar dates at screening, 180 eligible fit days, 70,212 arrivals, and the prior current-state, timing, support and scalar-control conditions.

#### Complete receipt and original observation time

- The sensor schema identifies the native time field as an LDS logger UTC timestamp. The WIXDR payload lists pressure, pressure-transducer serial, temperature, humidity, probe serial and fan status. Its schema has no independent timestamp for the pressure integration or per-message sequence counter. The MET4A manual distinguishes measured integration time, sequential or simultaneous integration, and the serial output rate. The listed 0.5 Hz rate does not give the configured integration window or a bound between measurement end and delivery. Using the LDS timestamp as the observation cutoff would change the registered rule. [Sensor schema](https://coriolix.sikuliaq.alaska.edu/sensor/info/metsta146581/) · [Native archive receipt specification](https://coriolix.sikuliaq.alaska.edu/data/format/) · [MET4A integration commands](https://paroscientific.com/pdf/8008-001_Manual_for_MET4_and_MET4A_Meteorological_Measurement_Systems.pdf#page=43) · [MET4A sampling-rate example](https://paroscientific.com/pdf/8008-001_Manual_for_MET4_and_MET4A_Meteorological_Measurement_Systems.pdf#page=82)
- CORIOLIX's public setup describes separate sensor-to-network and central loggers. The reviewed OpenRVDAS source stamps a text record with the host clock unless an upstream timestamp is supplied. Its serial reader can read to a delimiter or a configured byte limit and passes the returned string to decoding without checking that a delimiter arrived. Its UDP reader reconstructs its own marked fragments. This gives conditional meanings for a timestamp taken after a reader returns. It does not specify the stamp's origin or whole-message validation for the deployed Sikuliaq path. An offline check extracted the two pinned methods. A synthetic serial return with and without its terminator produced the same timestamped string, and a supplied time replaced the host clock. This check ran without the deployed logger or data. [CORIOLIX setup](https://github.com/R-DESC/CORIOLIX_docs/blob/1398bb8fdcb7c1c2f984b014594f10d528dec1aa/docs/HT_sensor_onboard.md#L58-L76) · [Serial reader](https://github.com/OceanDataTools/openrvdas/blob/1b5a1171f92ed1b5f8737f6c15196ff4c04ec88f/logger/readers/serial_reader.py#L107-L124) · [UDP reader](https://github.com/OceanDataTools/openrvdas/blob/1b5a1171f92ed1b5f8737f6c15196ff4c04ec88f/logger/readers/udp_reader.py#L191-L230) · [Timestamp transform](https://github.com/OceanDataTools/openrvdas/blob/1b5a1171f92ed1b5f8737f6c15196ff4c04ec88f/logger/transforms/timestamp_transform.py#L12-L42)

#### Instrument continuity and losses

- The CORIOLIX inventory associates this source with Digiquartz pressure transducer 146581 and T/RH probe 20268722. The UTC change log records a disable and re-enable on September 4, 2024 and removal for calibration on October 8, 2025. No dated replacement of the pressure transducer in the selected interval was found in the inspected sensor change log. The manifest for SKQ202506S also lists a calibration document named for 146581. This is consistency at the metadata level. An uninterrupted power, clock-lock or capture record is unavailable, and the serial inside each row and correspondence between the CORIOLIX and LDS copies remain unverified. [Sensor list](https://coriolix.sikuliaq.alaska.edu/sensor/list/serial_number/) · [UTC changes](https://coriolix.sikuliaq.alaska.edu/sensor/log/metsta146581/) · [SKQ202506S manifest](https://www.rvdata.us/search/cruise/file-manifest/SKQ202506S)
- The ship operator warns of possible gaps as CORIOLIX is introduced. The 2024 SAMOS operator notes in the overlapping period concern water-temperature channels. They do not establish pressure outages or pressure continuity for this source. Unlisted dates, inaccessible metadata pages and intraday observation losses are distinct. In particular, even a nonempty daily file supplies neither its internal gaps nor proof of clock synchronization. [Ship operator's data information](https://ops.sikuliaq.alaska.edu/data) · [SAMOS operating notes](https://samos.coaps.fsu.edu/html/docs/2024SAMOSAnnualReport_final.pdf#page=178)

#### Daily manifests and development-only access

- The R2R roster reports 19 cruises intersecting the configuration dates. The bounded HTML and JSON checks confirmed native names of the form `<cruise>/coriolix/raw/metsta146581/raw/metsta146581-YYYY-MM-DD` in three cruise manifests. The documented `file_manifest` API permits filtering by cruise and `fileset_id=null`. For SKQ202506S, the unclassified manifest contains six exact-sensor entries. The public MET4A fileset 163769 instead lists nine files on the LDS path and contains zero of those native entries. Keep the paths separate. Of the remaining 16 cruise manifests, 13 hit the per-response or remaining transfer limit on the API route and three timed out. The fixed 64 MiB total budget also covers the HTML spot checks. [R2R roster](https://www.rvdata.us/search/vessel/Sikuliaq) · [R2R OpenAPI manifest specification](https://service.rvdata.us/api.php) · [SKQ202506S native manifest](https://service.rvdata.us/api/file_manifest/?cruise_id=SKQ202506S&fileset_id=null) · [SKQ202506S MET4A fileset manifest](https://service.rvdata.us/api/file_manifest/?cruise_id=SKQ202506S&fileset_id=163769)

The API queries for SKQ202413S, SKQ202415S and SKQ202417S timed out. A smaller, sensor-filtered index would let the other manifests be compared without increasing the transfer budget.

| R2R manifest | Native files | Date labels |
| --- | ---: | --- |
| [SKQ202503S](https://service.rvdata.us/api/file_manifest/?cruise_id=SKQ202503S&fileset_id=null) | 6 | 2025-02-02 to 2025-02-07 |
| [SKQ202504S](https://service.rvdata.us/api/file_manifest/?cruise_id=SKQ202504S&fileset_id=null) | 8 | 2025-02-07 to 2025-02-14 |
| [SKQ202506S](https://service.rvdata.us/api/file_manifest/?cruise_id=SKQ202506S&fileset_id=null) | 6 | 2025-03-10 to 2025-03-15 |
| Combined | 20 | 19 distinct dates |

February 7 appears in both February manifests with different checksums. This proves a file-level difference. The time spans, overlaps, and possible replays inside the copies are unresolved. The other 381 dates in the configuration envelope were not confirmed by this review. No observation-loss interval within that envelope can be inferred from the roster gaps, and the September 4 disabled interval (16:00:17–16:09:20 UTC) precedes the envelope. [Instrument change history](https://coriolix.sikuliaq.alaska.edu/sensor/info/metsta146581/)

R2R documents a named-file subset request for published cruise distros, with follow-up by email. This could isolate whole development days if the provider releases the exact daily files and their actual intervals stay inside the development split. Neither an anonymous direct download path for those native files throughout the interval nor delivery of the development subset was verified. CORIOLIX's documented date filters expand access to parsed, full-resolution or binned values. They do not establish access to the historical native receipt lines. No request was submitted and no pressure records or archives were opened. [R2R subset workflow](https://www.rvdata.us/how_to_use_this_website) · [CORIOLIX formats](https://coriolix.sikuliaq.alaska.edu/data/format/) · [CORIOLIX public retention settings](https://coriolix.sikuliaq.alaska.edu/settings/data/)

#### Capacity and decision

The existing calculator gives **27,350 cutoffs across 19 dates** if only the listed dates are usable, each supplies a whole UTC day and all records arrive immediately. It uses 60-second minimum cutoff spacing and keeps the full outcome window inside the configuration interval. This scenario falls below both thresholds before excluding any history, delivery or support failures. The earlier **574,551 / 400 UTC-date** outer bound applies while coverage outside the confirmed inventory remains unknown. It shows calendar room for a viable split, with no evidence of 180 eligible fit days or 70,212 timely arrivals. The 235 existing timing, coverage and source-preflight tests passed.

⭕️ [Pending] Hold acquisition and split registration. Reopen with a narrow native day/checksum inventory or equivalent dated capture/loss ledger, executable rules linking the deployed serial and logger's clock and completeness checks to the pressure measurement interval, and verified development-only member access. Keep 180 eligible fit days, 70,212 arrivals and the existing 270-date screen, exact current-state and delayed-outcome rules, scalar control, negative results and all test seals.

日本語　公開目録から20ファイル・19日を確認した。2025年2月7日はチェックサムの異なる2ファイルがあり、未確認の381日は欠測扱いしない。ロガー時刻を観測時刻や完全受信時刻に結び付ける実配備仕様と、開発限定の取得経路は確認できなかった。確認済みの日付だけを全日・即時到着と仮定した上限は27,350件・19日。取得を保留し、180有効日・70,212件の条件、既存の負の結果、テスト封印を維持する。

简体中文　公开清单确认了 20 个文件和 19 个日期。2025 年 2 月 7 日有两个校验和不同的文件。其余 381 天尚未确认，不能据此判定缺测。仍缺少实船配置证明记录器时间与测量时间、完整接收时间的对应关系，也未验证仅获取开发期文件的通道。假定已列出的日期全天可用且到达无延迟，上限为 27,350 条及 19 天。暂缓获取，保留 180 个有效拟合日、70,212 条到达、既有负面结果和测试封存。

### Safecast Iitate and two LoRaWAN source screens

**Review scope.** Screen the fixed Safecast Iitate Pointcast channel `100171`, the single OTHU Django Reinhardt LevelWAN deployment, and the University of Virginia LoRaWAN release for a separate node and gateway. Use only public documentation, source code and archive/file catalogue metadata. For Safecast, use 2018-01-01 through 2018-09-30 UTC for an illustrative fit envelope and 2018-10-01 through 2018-12-31 for confirmation. Keep 2019 onward closed to observation access for this candidate. Limit S3 checks to anonymous object listings, four UTC boundary dates, and no requests for objects. The other two screens use their published extent and do not select acquisition splits. Keep source identity, 270 calendar-date screening, 180 eligible fit days, 70,212 arrivals, exact state, history and support, 60-second spacing, a 300–600-second outcome, the original observation cutoff, and matched scalar controls. Preserve prior negative results and test seals.

#### Safecast Iitate detector identity and clocks

- Safecast's July 2016 installation article links Iitate Farms, Nodegami directly to Pointcast `100171`. The 2018 public reformatter maps this legacy ID to normalized device `10017` and tube type `U7318`. The adjacent channel `100172` maps to a separate tube field within that normalized ID. A V2 device ID alone therefore cannot define the series. The installation record and logical IDs do not certify unchanged hardware or uptime in 2018. The tube's count integration window and export cadence also lack a dated configuration for this unit. [Installation and channel link](https://safecast.org/pointcast-rollout-part-2-iitate-village/) · [2018 ID and tube mapping](https://github.com/Safecast/TTServe/blob/77cd5e8a164bd51a19f70c7be5d60d7e0deee1ca/reformat.go#L54-L65) · [Tube field selection](https://github.com/Safecast/TTServe/blob/77cd5e8a164bd51a19f70c7be5d60d7e0deee1ca/reformat.go#L112-L148)
- The pinned 2018 TTServe handler captures `UploadedAt` at entry, before it reads a non-GET request body to EOF. It also supports a Pointcast GET transport that encodes the message in the URI. After decoding, missing `captured_at` is filled with the server's current UTC time, and the normalized record carries the entry time as `service_uploaded`. The file's documentation example for `100171` shows an input without `captured_at`. The export can therefore contain a server fill in the measurement-time field, and the upload field alone provides no body-completion bound for POST. The sample format and pinned source establish this capability. They do not establish which firmware, transport and branch ran for this station on each day of 2018. [Handler entry and body read](https://github.com/Safecast/TTServe/blob/77cd5e8a164bd51a19f70c7be5d60d7e0deee1ca/http-redirect.go#L24-L92) · [Missing-time fallback](https://github.com/Safecast/TTServe/blob/77cd5e8a164bd51a19f70c7be5d60d7e0deee1ca/http-redirect.go#L130-L149) · [Upload time retained](https://github.com/Safecast/TTServe/blob/77cd5e8a164bd51a19f70c7be5d60d7e0deee1ca/http-redirect.go#L194-L221) · [Repository format example](https://github.com/Safecast/TTServe/blob/77cd5e8a164bd51a19f70c7be5d60d7e0deee1ca/pointcast.txt#L18-L22)

#### Safecast day listings and development-only access

Four anonymous S3 `ListObjectsV2` requests with `max-keys=1` found a timestamped raw-export object on each boundary. The historical worker derives the path from its own UTC clock when starting a queue-drain batch. That path has neither a detector key nor an observation-time bound for all its records. The provider's documented objects may contain observations from another date. These listings establish four global export dates and zero confirmed device-day spans. TTServe's public source describes per-device monthly logs and a latest-status mechanism. The review found no public daily ledger of power, measurement, successful receipt and losses for `10017/U7318`. January and October partition presence cannot distinguish an outage from an inactive channel or export loss. [Archive specification](https://github.com/Safecast/safecastapi/wiki/Data-Sets) · [2018 batch writer](https://github.com/Safecast/ingest/blob/c51f9dc00717deae2161deae5845068a72107e8f/app/workers/s3_raw.rb#L25-L50) · [Device logging](https://github.com/Safecast/TTServe/blob/77cd5e8a164bd51a19f70c7be5d60d7e0deee1ca/dlog.go#L15-L39)

| Development date UTC | First listed key suffix | Listing status |
| --- | --- | ---: |
| 2018-01-01 | `00/55` | 200 |
| 2018-09-30 | `00/10` | 200 |
| 2018-10-01 | `00/14` | 200 |
| 2018-12-31 | `00/27` | 200 |

The public measurement API supports device ID and strict UTC capture bounds. It can select records by their stored label. It does not restore an original observation time when the ingress substituted one or return the original receiver's complete-message journal. To certify a development-only route, the archive would need both trustworthy measurement-time provenance and an independently bounded member or query path for the same rows. No S3 observation object or measurement API response was requested. The existing calculator permits at most **393,110 cutoffs across 273 fit UTC dates** and **132,470 across 92 confirmation UTC dates** under the full-window, 60-second-spacing, immediate-delivery envelope. This leaves calendar room for both gates and establishes no actual eligible days or timely arrivals. [Public access terms](https://safecast.org/frequently-asked-questions/openness-and-data-access/) · [API filters](https://github.com/Safecast/safecastapi/blob/6cf3612427b8d05c4855d491646f40da74a16987/app/controllers/measurements_controller.rb#L21-L38) · [UTC bounds](https://github.com/Safecast/safecastapi/blob/6cf3612427b8d05c4855d491646f40da74a16987/app/models/measurement.rb#L56-L74)

#### Other independent sources

| Candidate | Timing, availability and result |
| --- | --- |
| LevelWAN at Django Reinhardt, Chassieu | The published deployment pairs an SD-card RTC measurement timestamp with a server-receipt timestamp and reports RTC drift and two clock adjustments. The authors identify gateway deactivation on April 2–29, 2023, as well as other delivery losses, but supply no daily completion ledger. The deployment touches 368 dates. Its reported total of **35,275 local records and 27,479 online receipts** bounds every split below 70,212 even if all were timely. The deployed sampling interval was about 15 minutes. The site's two-minute reference radar is a different instrument. The paper offers data on request, with no public date-partitioned native route verified. Exclude this deployment by count. [Deployment, loss, timing and data availability report](https://pmc.ncbi.nlm.nih.gov/articles/PMC12363581/) |
| University of Virginia `sensor01/gatewayA` | The 489 dates are for the release as a whole. Version 1 lists 30 pair-specific Parquet files, with one member of 2,810,027 bytes for this pair. The checksummed README calls the sole UTC time field a reception timestamp. It does not identify the packet-framing/validation stage, a second sensor measurement timestamp, or a dated transmitter/gateway loss ledger for the pair. Packet counters on received rows alone do not distinguish sensor downtime from lost transmissions. An alias and gateway model do not establish uninterrupted hardware history. No date-partitioned or date-filtered provider path was verified. The source can inform reception analysis, and 180 eligible fit days or 70,212 arrivals for this pair remain unverified. [Versioned catalogue](https://dataverse.lib.virginia.edu/dataset.xhtml?persistentId=doi%3A10.18130%2FV3%2FRFTICK) · [Publisher README](https://dataverse.lib.virginia.edu/file.xhtml?fileId=102383) |

⭕️ [Pending] No source qualifies for acquisition. Reopen the Safecast path with verifiable native integration and observation clocks, a complete-receipt bound, a channel-specific daily capture/loss ledger and a proven development-only path. Prefer a new deployment with both a device-side attempt log and a receiver-side completion log, date-partitioned access, and sufficient cadence before spending budget on a full inventory. No acquisition, training or scoring ran. The 235 existing timing, coverage and source-preflight tests passed. Keep the 270-date screen, 180 eligible fit days, 70,212 arrivals, exact state and event-driven scalar conditions, all prior negative evidence and all test seals.

日本語　Safecast飯舘 `100171` の設置と2018年の開発境界4日分の全体目録を確認した。観測時刻の欠落をサーバー時刻で補う経路があり、観測と完全受信の照合、機器別の日次欠測、開発期間だけの完全な証跡の取得は未確認。仮の学習側の上限は273日・393,110件。LevelWANは全期間で27,479件のオンライン受信に留まり、UVAは機器・受信機の組ごとのファイルを確認したが、日付分離と二つの時刻の対応は未確認。観測アーカイブの取得は保留し、従来の条件・負の結果・テスト封印を維持した。

简体中文　核实了 Safecast 饭馆村 `100171` 的安装记录和 2018 年四个开发边界日的全网清单。历史服务器可能补写观测时间，尚未证实测量与完整接收的对应、单设备逐日缺测和仅获取开发期证据的路径。拟合期日历上限为 273 天、393,110 条。LevelWAN 全期在线接收仅有 27,479 条。UVA 有设备与网关配对文件，时间来源和按日隔离仍待验证。暂缓获取，保留原有门槛、负面结果及测试封存。

### Paired attempt and reception log screen

**Review scope.** Examine Southampton's named LoRaWAN nodes and Zenodo version 3572514, the retired RIPE NCC TTM example path `tt01 → tt02`, and the OSG/WLCG perfSONAR public archival schema. Use papers, publisher documentation, file metadata and published analysis source only. The inclusion of a file in this review does not authorize observation access. Do not open archive bodies, observation tables, plots or notebooks containing data output, and do not submit archive requests. Keep 270 calendar dates at screening, 180 eligible fit days, 70,212 arrivals, 60-second spacing, the original observation-time cutoff, the 300–600-second delayed outcome, exact state, history support, matched event-driven scalar controls, negative results and existing test seals.

#### Southampton LoRaWAN

- The authors describe transmit logs from named devices, server-arrival logs and NTP or GPS pulse-per-second synchronization. The published invocation uses a 90-second forward matching window. The analysis code reads the device alias and transmit/receive times, and writes `device,transmit,recieve`. A common packet sequence, the original measurement time and the completed-message validation stage are absent from that export schema. On node `nesta-1`, the radio module failed even though software called the send function. For particulate measurements, the published processing assigns an observation interval using the receive time rounded to a quarter hour. That reconstructed time cannot establish original observation timing and complete availability at the cutoff. [Study §§3–3.3](https://www.mdpi.com/1424-8220/20/3/648#sec3-sensors-20-00648) · [Public analysis source and invocation](https://zenodo.org/records/3572514)
- The authors separate days without sender logs from a failure of the server receiver. The figure caption reports the receiver/logger incident spanning 14 May–5 June 2019. The text describes its affected band on five hourly devices as 15 May–4 June. These are reported dates with no exact UTC edges or exhaustive per-device clock and loss ledger. The versioned catalogue lists the matching output as a single `txrx_data.csv` of 7,033,879 bytes with MD5 `4ba29a1c01b95fc537bf82ddf78dd175`. The reviewed public release supplies no separate development-date route for the two native ledgers. [Outage description](https://www.mdpi.com/1424-8220/20/3/648#sec3dot1-sensors-20-00648) · [Versioned file manifest](https://zenodo.org/api/records/3572514)
- A full 365-day scenario at the documented nominal rate gives at most 8,760 hourly reports for one `s1/s3/s5/s6/s7` node or 35,040 quarter-hourly reports for one `nesta/aurn/b2-lanchester` node. Even before losses, 70,212 reports at those rates need at least 2,926 or 732 reporting dates, respectively. These are cadence calculations for one hypothetical complete year, with no claim of complete annual coverage or a bound on the entire release. The published deployment does not substantiate the necessary run of paired reports for a single named node. The one-minute `rh-1` has enough nominal frequency but has no transmitter log in the study. Network-wide receipt totals cannot certify any single source. [Node configurations and attempt-log availability](https://www.mdpi.com/1424-8220/20/3/648#sec3-sensors-20-00648)

#### Paired network probes and archive access

| Candidate | Paired record and daily coverage | Development-only retrieval and capacity |
| --- | --- | --- |
| RIPE NCC TTM, `tt01 → tt02` example path | The local-port specification defines sender `SNDP` records with send time, destination and packet sequence. Receiver `RCDP` version 2 carries arrival time, endpoint fields, the packet sequence and clock-status/error fields. Version 1 lacks the receive-side sequence. The public path example distinguishes valid clocks. Its no-receipt category combines network loss and receiver downtime. This documents a plausible join for paired version-2 logs on a fixed path with known session/reset boundaries. Published material does not certify the log version, both endpoints' active/missing UTC dates, or the first full receipt at the learning boundary for this example path. [Local-port formats](https://www.ripe.net/analyse/archived-projects/ttm/current-hosts/accessing-data-on-your-test-box/#interpreting-the-strings) · [Result categories](https://www.ripe.net/analyse/archived-projects/ttm/current-hosts/test-traffic-project-results/) | The historic operator offered one ROOT export per requested day for a named box. Its documented fields include an arrival timestamp and the endpoints. The public export description does not establish retention of both native logs, and the public top-level, `ROOT/` and `config/` indexes did not show a dated ledger for the example pair. The 2015 operator notice describes access by request. No request was made. The default rate of two probes per minute permits sufficient volume in principle. On a hypothetical 270-day partition, the existing 60-second spacing and 600-second expiry give at most **388,790 cutoffs on 270 UTC dates**. No actual split, eligible day or timely arrival is certified. [Daily export procedure](https://www.ripe.net/analyse/archived-projects/ttm/current-hosts/analyzing-test-box-data/) · [Public index](https://ftp.ripe.net/test-traffic/) · [Access notice](https://mailman.ripe.net/archives/list/dns-wg%40ripe.net/thread/5NNJMLYQ4MX4ACIETZIPFJNVKMUTY2DC/?sort=thread) · [Default cadence](https://www.ripe.net/analyse/archived-projects/ttm/test-traffic-measurements/) |
| OSG/WLCG perfSONAR, OWAMP archive | OWAMP defines a session ID and sequence, sender skip ranges, and per-packet send/receive timestamps with error estimates. The deployment reports a default 10 Hz probe cadence and minute-level packet summaries. In the reviewed archival schema the public one-way-delay results are histograms, and packet loss is a count or rate. Different orders and receipt times can have identical summaries. The native two-sided records and dated uptime, capture gaps and complete receipt evidence for one endpoint pair were not established. [OWAMP §§3.8–3.9](https://datatracker.ietf.org/doc/html/rfc4656#section-3.8) · [Deployment paper §2](https://cds.cern.ch/record/2919703/files/document.pdf#page=2) | The documented archive API supports inclusive date/time bounds on the aggregate series. The documented aggregates do not provide a development-only route to the native packet ledgers. The nominal probe cadence has numerical headroom. No eligible-day or timely-arrival count follows from it. [Archive date filters and data types](https://docs.perfsonar.net/esmond_api_rest.html) |

The TTM `Delay` source confirms that the ROOT row preserves the paired packet and endpoint identifiers, arrival time and clock fields. It has no separate stored send-attempt timestamp. Its `GetPacketTime` derives the **scheduled** send time from `PacketId` and a caller-supplied start time. In the newer ID format the counter cycles every 20,000,000 seconds, about 231.48 days, shorter than the 270-date screening span. A unique join needs the cycle or a corresponding epoch as well as the endpoint identifiers. A reconstructed schedule does not establish that the sender executed the attempt. [ROOT row definition](https://ftp.ripe.net/test-traffic/ROOT/libDelay/Delay.h) · [Row copy and scheduled time calculation](https://ftp.ripe.net/test-traffic/ROOT/libDelay/Delay.cxx)

⭕️ [Pending] No reviewed source establishes both 180 eligible fit days and 70,212 timely arrivals or qualifies for acquisition. Prioritize a fixed physical deployment that publishes the native attempt and complete-receipt schemas with a shared record ID and restart epoch, a scoped UTC day roster with both sides' health and gaps, and a development-only native route. The receive time must establish availability of the same observation at the original cutoff. Keep period selection and window support behind those checks. No observation archive, data preview or result response was retrieved. The existing calendar helpers reproduced the nominal counts and the 235 existing timing, coverage and source-preflight tests passed.

日本語　Southamptonは送信・受信ログを90秒の時刻窓で照合する。公開出力に共通パケットIDがなく、15分間隔の単一機器では、欠損なしの365日を仮定しても35,040件。旧RIPE TTMは送受信双方に連番がある形式を公開するが、対象ペアの日別稼働・欠測と開発期間のみの現行取得経路は未確認。perfSONARの公開履歴は集計粒度で、個々の完全受信を確定できない。180有効日と70,212件の双方を確認できた候補はなく、観測データ取得を保留し、既存条件・負の結果・テスト封印を維持した。

简体中文　Southampton 以 90 秒时间窗匹配发送与接收日志。公开导出没有共用数据包编号，即使假设单台 15 分钟间隔仪器全年无缺测，365 天也只有 35,040 条。旧 RIPE TTM 的第二版接收日志支持序号匹配，指定设备对的逐日运行与缺测以及仅获取开发期的现行路径仍待确认。perfSONAR 公开归档提供汇总，无法核实单包完整接收。暂无候选满足 180 个有效日与 70,212 条及时到达的双重证据要求。暂缓获取观测数据，保留原有条件、负面结果及测试封存。
