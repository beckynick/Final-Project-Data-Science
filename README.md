# Vélo’v Station Usage Patterns in Lyon

## Data preparation, quality assessment and temporal feature engineering

This university Data Science project investigates how Vélo’v stations in Lyon differ in their usage over time and in the direction of recorded trips.

> Can we identify distinct and interpretable patterns of Vélo’v station usage in Lyon and relate them to temporal and directional demand?

This README documents the preparation of the source data and the exploratory analysis used to construct station features. It explains how to reproduce these stages, where the generated files are stored, and how to interpret the resulting tables. Documentation of subsequent modeling stages belongs in their corresponding project sections.

The primary analysis period is **2019**. The **2020** data are processed separately for supplementary comparisons because both station coverage and recorded activity differ between years.

## Contents

- [Repository organization](#repository-organization)
- [Environment and execution](#environment-and-execution)
- [Source data and version control](#source-data-and-version-control)
- [Manual download fallback](#manual-download-fallback)
- [Data preparation and quality assessment](#data-preparation-and-quality-assessment)
- [Station coverage and inclusion recommendations](#station-coverage-and-inclusion-recommendations)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Temporal feature engineering](#temporal-feature-engineering)
- [Generated files](#generated-files)
- [Reference results and verification](#reference-results-and-verification)
- [Troubleshooting](#troubleshooting)
- [Interpretation limits](#interpretation-limits)

## Repository organization

Open the repository root in VS Code. Keep the supplied modules in the folder named **`scr`**, which is the package name used by the current notebook imports.

| Path | Purpose |
| --- | --- |
| `notebook/Data_science_project.ipynb` | Main notebook with methodological explanations, figures and calls to the reusable modules. |
| `scr/__init__.py` | Defines the Python package. |
| `scr/velov_data.py` | Project paths, versioned archive download, checksum verification, station-reference loading and CSV I/O. |
| `scr/velov_quality.py` | Station-key normalization, time checks, quality flags and endpoint eligibility rules. |
| `scr/velov_preparation.py` | Quarterly processing, annual integration, coverage assessment, analytical exports and methodology documentation. |
| `scr/velov_features.py` | Compact temporal aggregates, exposure proxies, feature matrices and alternative hourly representations. |
| `scr/velov_plots.py` | The original Q1 figures and the exploratory figures used to interpret temporal and directional patterns. |
| `datas/raw/` | Local copy of the original Release archive. |
| `datas/01_prepared/` | Cleaned quarterly trips, station/date/hour counts and quality reports. |
| `datas/02_features/` | Compact count tables, temporal features, metadata and feature diagnostics. |
| `datas/02_features/figures/` | Exploratory figures saved during execution. |
| `.gitignore` | Rules controlling which locally generated files enter Git commits. |

The notebook creates the data directories automatically. Paths are resolved from the project root, so execution does not depend on a specific user's desktop or home directory.

### Local data and Git

The supplied ignore rules exclude the contents of `datas/`, with an exception for a possible `datas/README.md`. This covers the downloaded archive and the outputs of both stages. The notebook, Python modules and this README can be committed to the repository.

Generated files remain available locally for later stages. Another user can regenerate them from the same Release and code. Ignore rules apply to untracked files. Files already tracked by Git require a separate untracking operation if they should become local-only files.

## Environment and execution

Use a **Python 3.11 or newer** notebook kernel. The environment used for the reference execution had the following package versions.

| Package | Reference version | Role in the shared environment |
| --- | --- | --- |
| NumPy | `2.3.5` | Numerical arrays and feature calculations. |
| pandas | `2.2.3` | Loading, cleaning, grouping and exporting tables. |
| Matplotlib | `3.10.8` | Figures. |
| Seaborn | `0.13.2` | Statistical plots and heatmaps. |
| SciPy | `1.17.0` | Distances and rank-correlation diagnostics. |
| scikit-learn | `1.8.0` | Dependency of the shared project environment. |

The first cell checks the required packages and installs missing ones into the selected kernel using the reference versions. It retains packages that are already installed and displays their versions. For closer numerical reproduction, use an environment matching the reference table. A Python notebook kernel also requires `ipykernel`.

### Execution in VS Code

1. Clone the repository or download and extract its source archive.
2. Open the repository root folder in VS Code.
3. Open `notebook/Data_science_project.ipynb`.
4. Select the intended Python environment using **Select Kernel**. Install the Python/Jupyter extensions and kernel support if VS Code requests them.
5. Restart the kernel to begin with a clean session.
6. Execute the cells in order. To reproduce the scope of this README, run through the final feature-export checks at the end of **Exploratory Data Analysis and Feature Engineering**.
7. Save the notebook to retain its displayed results.

A full first preparation processes more than 15 million records and writes over 2 GB of output. Execution time depends on internet speed, memory and disk performance. The pipeline processes one quarter at a time and reads large hourly tables in chunks when constructing compact feature inputs.

### Repeated executions

The archive is reused after its checksum has been verified. Prepared outputs are reused when the source checksum, processing settings, module code, recorded NumPy/pandas versions and output checksums match the saved receipt. The compact feature-input tables have a separate receipt.

Set `FORCE_PREPARATION = True` in the setup cell to request a full preparation rebuild. Under normal use, leave it as `False`. Changes to relevant inputs or processing rules invalidate the preparation cache. Small feature exports and figures are recreated by their notebook cells.

## Source data and version control

The fixed input archive is attached to the repository's **`data-v1` Release**. The ZIP is approximately **200 MB**, or **191 MiB**.

- [Release page](https://github.com/beckynick/Final-Project-Data-Science/releases/tag/data-v1)
- [Download VELO-LYON.zip](https://github.com/beckynick/Final-Project-Data-Science/releases/download/data-v1/VELO-LYON.zip)

The expected SHA-256 is pinned in `scr/velov_data.py`.

```text
398597c739bc27d222d957891f30b57fd05b9b6d482ad3cde945428757c50d23
```

The archive contains eight quarterly trip CSVs covering Q1–Q4 of 2019 and 2020, plus `pvo_patrimoine_voirie.pvostationvelov.json`, the station GeoJSON reference. The workflow reads the quarterly files directly from the ZIP and stores the original archive intact at `datas/raw/VELO-LYON.zip`.

The trip CSVs use a **semicolon delimiter** and **`latin1` encoding**. Prepared CSVs use **UTF-8**, a comma delimiter and ISO-formatted timestamps.

### Original trip schema

| Source column | Meaning | Analytical type |
| --- | --- | --- |
| `Code borne sortie` | Departure station identifier. | Categorical identifier, handled as a string. |
| `Borne sortie` | Departure station label. | String. |
| `Date sortie CNIL (sans secondes)` | Recorded departure date and time. | Datetime with minute precision and no UTC offset. |
| `Code borne retour` | Return station identifier. | Categorical identifier, handled as a string. |
| `retour` | Return station label. | String. |
| `Date retour CNIL (sans secondes)` | Recorded return date and time. | Datetime with minute precision and no UTC offset. |

The station reference uses `properties.idstation` as its key. Point coordinates are ordered as longitude and latitude. Its snapshot date and historical station opening intervals are unknown.

## Manual download fallback

If the automatic download in the first cell fails, the same source data can be obtained manually.

1. Interrupt the running cell before moving files.
2. Download **`VELO-LYON.zip`** from the `data-v1` Release linked above.
3. Keep the archive as a ZIP and place it at **`datas/raw/VELO-LYON.zip`**, relative to the repository root.
4. Remove any remaining `VELO-LYON.zip.part` temporary file after the interrupted execution has stopped.
5. Rerun the first cell.

The notebook checks the local file against the pinned SHA-256 and validates the expected archive members. A valid local copy produces the message `Using the verified local copy of Release data-v1.` and is reused.

The current downloader prints its completion status without a continuous progress bar. The first cell can also spend time installing missing dependencies. If a local archive fails its checksum check, download the exact Release asset again. Archives recompressed or obtained from another version can have a different checksum.

## Data preparation and quality assessment

### Audit before aggregation

Each quarterly file is examined for schema consistency, record count, missing fields, timestamp range, calendar coverage, station-key validity, station-label inconsistencies and correspondence with the GeoJSON. The audit also identifies exact six-field repetitions, zero or negative timestamp differences, long recorded durations and trips that start and end at the same station.

All **15,586,007 source records** remain in the eight prepared trip CSVs. A `source_row` field identifies the original 1-based data-row number. Together with the source partition and source manifest, it allows a prepared record to be traced to its input file.

### Standardization and processing decisions

| Condition | Processing decision |
| --- | --- |
| Numeric station ID formatting | Strip external whitespace and leading zeros from positive integer codes. Preserve unusable source values in the review export. |
| Missing return station ID | Keep the trip row. Count its departure if eligible and leave its return station unassigned. |
| Repeated six-field records | Flag and retain them because the source provides minute precision and no unique trip ID. |
| Zero-minute or long recorded duration | Retain and flag where applicable. The duration histogram limits its plotting range only. |
| Same-station departure and return | Retain both endpoints. |
| Station ID absent from the reference | Retain the numeric code in counts and flag it for geographic review. |
| Operational station label | Retain the row and all-valid endpoint counts. Exclude the corresponding endpoint from public-use counts when its label contains `TEST`, `DEMO`, `DÉMO`, `ATELIER`, `DEPOT` or `DÉPÔT`. |
| Negative recorded duration | Assess compatibility with the repeated local hour under the documented Europe/Paris assumption. Preserve the clock readings and wall-clock difference. |

Quality issues are independent and can overlap. The endpoint reconciliation table applies exclusion reasons sequentially, so its totals can be added without double counting.

### Local time and daylight saving

The source timestamps contain no UTC offsets. The pipeline assumes **Europe/Paris** when identifying ambiguous or nonexistent local hours, while preserving the original naive timestamps.

The reference audit found **110 negative wall-clock durations**. All were compatible with the autumn clock rollback. These records remain eligible for local-hour counts when their endpoints meet the other rules. The pipeline does not assign an inferred UTC fold or a corrected elapsed duration.

Hourly tables contain 24 wall-clock bins per date. Under the local-time assumption, the spring skipped hour has zero occurrences and the autumn repeated hour has two. Both occurrences of the repeated hour share one recorded-hour bin.

### Integration by event time

The eight cleaned trip files retain their source-quarter partitions. Annual station tables count each endpoint in its own event year. For example, a departure in December 2019 and a return in January 2020 contribute to different annual event tables.

The departure ranges are checked for overlaps and missing calendar dates. Returns after 2020 are documented separately. Trips starting before 2019 are unavailable, so some returns near the beginning of 2019 cannot be recovered from the supplied files.

## Station coverage and inclusion recommendations

The station summary reports first and last observed dates, dates with recorded activity, departure-day counts and the fraction of calendar dates with observed station events. These are **observation measures** and provisional exposure proxies. They do not establish verified station uptime.

The default recommendation for station-level temporal features requires all of the following.

- A station ID matched to the GeoJSON.
- No operational source label for that station in the source year.
- At least **100 eligible departures**.
- Departures on at least **30 distinct dates**.
- At least **10 weekday dates** and **4 weekend dates** with eligible departures.

The thresholds are passed as `min_departures`, `min_departure_days`, `min_weekday_days` and `min_weekend_days` in the notebook call to `prepare_dataset`. Regenerate the feature tables after changing them. These editable thresholds provide a minimum-information rule. Every station remains in the prepared exports, with its recommendation and review reasons. A sensitivity table compares 50/100/200 departures and 14/30/60 departure dates while keeping the day-type thresholds fixed.

The recommendation can set aside legitimate newly observed, low-volume or weekday-only stations. Its effect should therefore be considered when interpreting the resulting station set.

### Meaning of counts and zeroes

- `departures` and `arrivals` count endpoints meeting the public-use eligibility rules.
- `departures_all_valid` and `arrivals_all_valid` count endpoints with numeric station IDs and parseable timestamps, including operational endpoints.
- `station_observed_on_date` indicates a date with at least one valid event for the station.
- `within_observed_span` indicates dates between the first and last valid observed events in that year.
- `system_has_departure_records_on_date` indicates network-wide departure records on that date.
- `clock_hour_occurrences_if_local_time` records 0, 1 or 2 occurrences under the local-time assumption.

An exported zero means zero recorded eligible events in that bin. It does not prove that the station was open or that the data feed was complete. Weekdays mean Monday–Friday and include public holidays that fall on those dates. Weekends mean Saturday–Sunday.

## Exploratory data analysis

The notebook retains the initial Q1 2019 figures showing departures by hour, the duration histogram for recorded durations greater than zero and up to 60 minutes, and the ten stations with the most departures.

The subsequent exploration uses the prepared annual tables to examine the following aspects.

| Analysis | Purpose |
| --- | --- |
| Weekday and weekend hourly averages | Account for unequal numbers of weekday and weekend calendar dates. |
| Hourly shares within each day type | Compare the shape of demand independently of overall volume. |
| Named-weekday averages | Identify differences across Monday–Sunday. |
| Monthly mean departures per calendar day | Account for unequal month lengths when comparing seasonality and years. |
| Selected station profiles and heatmaps | Show station-specific timing differences. |
| Hourly arrivals minus departures | Describe directional imbalances at selected stations. |
| Unusual-profile review | Flag high night shares, large volumes and profiles far from the network shape for interpretation. |

Network totals use all eligible public-use station records. The inclusion recommendation defines the station set for feature engineering. Descriptive outlier flags do not automatically remove additional stations.

Peaks may suggest hypotheses about commuting or other activities. The trip export does not identify the purpose of individual journeys.

## Temporal feature engineering

### Main 48-variable representation

Each recommended station receives **24 weekday features** and **24 weekend features**, named `wd_h00`–`wd_h23` and `we_h00`–`we_h23`.

Let $c_{s,t,h}$ be the eligible departure count for station $s$, day type $t$ and hour $h$. Let $n_{s,t}$ be the number of eligible observed-span dates of that day type. The hourly average and normalized share are

$$
a_{s,t,h}=\frac{c_{s,t,h}}{n_{s,t}},
\qquad
p_{s,t,h}=\frac{a_{s,t,h}}{\sum_{j=0}^{23} a_{s,t,j}}.
$$

Because the exposure denominator is constant across the 24 hours of a station/day-type block, the same shares can be calculated directly from that block's counts.

The **24 weekday shares sum to 1** and the **24 weekend shares sum to 1**. The complete vector therefore sums to 2. This gives the two day types equal weight in the representation. It is a within-station, within-day-type L1 normalization.

The station ID remains an identifier. Names, coordinates, volume, exposure proxies and directional indicators are exported separately as metadata. The matrices contain one row per recommended station and 48 numeric feature columns, plus the ID column.

### Alternative hourly representations

| Representation | Variables | Definition |
| --- | --- | --- |
| Full hourly profile | 48 | Separate values for all 24 hours of each day type. |
| Overnight grouping | 38 | Aggregate 00:00–05:59 and retain separate hours 06–23 for each day type. |
| Selected grouping | 28 | Group overnight and selected daytime/evening pairs while retaining individual peak-period hours. |
| Peaks plus off-peak | 18 | Retain hours 06–09 and 16–19 individually and aggregate the remaining hours into one bin per day type. |
| Peak-only profile | 16 | Retain hours 06–09 and 16–19 and renormalize within the retained subset. |

The comparison measures pairwise-distance Spearman correlation, top-five nearest-station overlap, and reconstruction error for representations retaining the full day. Peak-only profiles additionally report the omitted full-day share. A within-station/day-type z-score representation is examined as a normalization diagnostic.

The feature-engineering stage exports the **48-variable representation as its main matrix** and provides the grouped alternatives for subsequent comparison. Peak-only profiles describe the selected hours after renormalization, so their values need to be interpreted with the discarded share in mind.

## Generated files

### Preparation outputs

All paths in this table are relative to `datas/01_prepared/`.

| File or folder | Contents |
| --- | --- |
| `clean_quarters/clean_trips_2019_Q1.csv` through `clean_trips_2020_Q4.csv` | Eight standardized trip partitions with provenance, quality flags and endpoint eligibility indicators. |
| `station_hourly_counts.csv` | Dense station/hour recorded counts for event year 2019. |
| `station_daily_counts.csv` | Station/date counts for 2019. |
| `station_summary.csv` | Station totals, reference matching, coverage and inclusion recommendations for 2019. |
| `station_hourly_counts_2020.csv`, `station_daily_counts_2020.csv`, `station_summary_2020.csv` | Corresponding supplementary event-year tables. |
| `station_reference.csv` | Prepared station-reference attributes and coordinates. |
| `data_dictionary.csv` | Definitions of the prepared columns. |
| `Data_Quality_and_Methodology.md` | Measured audit findings, processing decisions, reproduction guidance and limitations. |
| `preparation_receipt.json` | Source/rule fingerprints and output checksums used for cache verification. |
| `quality/` | Detailed audit and traceability tables. |

The `quality/` folder includes the file audit, missing-value counts, issue counts, station-label inventory, unmatched labels, inclusion recommendations, threshold sensitivity, quarter-boundary checks, source manifests, endpoint reconciliation, export reconciliation and out-of-year events. `quality_flag_dictionary.csv` explains the integer bit mask. A condition can be inspected with `(quality_flags & bit) != 0`.

### Feature-engineering outputs

All paths below are relative to `datas/02_features/`. Files with a year suffix are created separately for 2019 and 2020 where indicated.

| File | Contents |
| --- | --- |
| `station_summary_2019.csv`, `station_summary_2020.csv` | Annual station summaries used by the exploratory stage. |
| `station_daily_2019.csv`, `station_daily_2020.csv` | Daily recorded counts and coverage flags. |
| `station_hourly_aggregate_2019.csv`, `station_hourly_aggregate_2020.csv` | Station/day-type/hour totals. |
| `station_weekday_hourly_2019.csv`, `station_weekday_hourly_2020.csv` | Station/named-weekday/hour totals. |
| `station_monthly_hourly_2019.csv`, `station_monthly_hourly_2020.csv` | Station/month/day-type/hour totals. |
| `station_exposure_2019.csv`, `station_exposure_2020.csv` | Weekday and weekend date counts within the observed-span proxy. |
| `station_features.csv` | Main 2019 matrix with a station ID and 48 hourly shares. |
| `station_features_2020_supplement.csv` | Corresponding supplementary 2020 matrix. |
| `station_features_38_night_00_05.csv` | The 38-variable 2019 alternative. |
| `station_features_28_selected.csv` | The 28-variable 2019 alternative. |
| `station_features_18_peak_plus_offpeak.csv` | The 18-variable 2019 alternative. |
| `station_features_16_peak_only.csv` | The 16-variable, renormalized peak-only 2019 alternative. |
| `station_feature_metadata_2019.csv`, `station_feature_metadata_2020.csv` | Station context, coverage, intensity and directional indicators. |
| `station_outlier_review_2019.csv` | Descriptive unusual-station flags. |
| `binning_comparison_2019.csv` | Diagnostics comparing alternative hourly representations. |
| `execution_environment.csv` | Reference and actual package versions displayed during execution. |
| `compact_inputs_receipt.json` | Input fingerprints and checksums for the compact count tables. |
| `figures/` | Saved exploratory figures. |

These files connect the notebook stages. Their locations and column meanings should remain documented if the project structure changes.

## Reference results and verification

The results below were obtained with the pinned Release and default preparation settings.

| Measure | 2019 | 2020 |
| --- | ---: | ---: |
| Input trip records | 8,448,330 | 7,137,677 |
| Retained trip records | 8,448,330 | 7,137,677 |
| Deleted trip records | 0 | 0 |
| Calendar dates with departure records | 365 | 366 |
| Observed station IDs in annual tables | 409 | 431 |
| Observed IDs matched to the GeoJSON | 400 | 424 |
| Recommended stations for temporal features | 384 | 424 |
| Eligible departure events | 8,414,301 | 7,121,723 |
| Eligible arrival events in the event year | 8,398,830 | 7,116,083 |
| Main feature-matrix rows | 384 | 424 |
| Numeric columns per main feature matrix | 48 | 48 |

Across both years, **20,664 records have a missing return station ID**, and **293,721 exact repeated rows occur after the first record in their six-field groups**. Those trip rows remain exported. All **110 negative wall-clock durations** are compatible with the documented autumn rollback assessment.

Departure and arrival totals need to be interpreted alongside missing return IDs, endpoint exclusions and year-boundary effects. The early Q1 departure-cohort return table has a different scope from these final calendar-year event tables.

The preparation verifies that eligible source events reconcile with annual counts and recorded spillovers. Hourly totals reconcile with daily and station totals. Feature checks verify unique station IDs, aligned alternatives, finite nonnegative main shares and separate weekday/weekend sums of 1. The reference run also reproduced the supplied compact tables and feature exports after modularization.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| First cell spends time on dependency installation | Inspect the package-installation output and allow it to finish. Confirm that the intended kernel is selected. |
| Download remains slow or a temporary ZIP does not grow | Interrupt the cell and use the manual download procedure above. |
| Local ZIP fails its checksum | Obtain the exact `data-v1` Release asset and place it at the documented path. |
| Notebook cannot find the project root or import `scr` | Open the repository root in VS Code and retain `notebook/` and `scr/` at their documented locations. |
| A later step reports missing prepared tables | Run the preparation cells before the exploratory and feature-export cells. |
| A full preparation runs again | Check whether the source, processing rules, module code, relevant versions or saved output checksums changed. |
| Large data files appear in Source Control | Check the root `.gitignore` and whether those files were already tracked. |
| An output directory appears empty on GitHub | Generate the data locally. The data-directory contents are excluded by the supplied ignore rules. |

## Interpretation limits

The records describe observed trips. They do not measure station stock, unmet demand, service interruptions or individual trip purposes. Minute precision, unresolved duplicate transaction identities, missing return IDs and incomplete historical station metadata remain relevant to interpretation.

Observed-span exposure and the station inclusion thresholds are documented assumptions. Zero recorded counts can reflect low activity, station availability or incomplete observation. The source cannot distinguish these explanations. Local clock changes and the absence of pre-2019 departure records create additional timing and boundary limitations.

The feature matrices describe when recorded departures occur. Their normalization separates temporal shape from absolute activity volume. Use the separately exported metadata when interpreting volume, location, coverage and directional differences.
