# Vélo’v Station Usage Patterns in Lyon

Data Science: Principles and Applications — ENTPE, 2026–2027

Rebeca Nicolle da Silva, Yasmin Matos de Castro, Daniel Ferreira Vanderlei and Martina Barcovich.

Our project investigates how Vélo’v stations differ in their usage throughout the day and week, and whether these differences can be related to directional demand and geographical context. We use 2019 as the main study period and 2020 for supplementary comparisons.

## Repository structure

```text
notebook/Data_science_project.ipynb  # Main analysis
scr/
    __init__.py
    velov_data.py                    # Data download and loading
    velov_quality.py                 # Quality checks
    velov_preparation.py             # Cleaning and aggregation
    velov_features.py                # Temporal features
    velov_plots.py                   # Exploratory plots
datas/                               # Generated locally
    raw/
    01_prepared/
    02_features/
outputs/velov_clustering/            # Clustering and validation results
```

Keep the `scr` directory name unchanged, as the notebook imports its modules directly.

## Running the project

1. Clone or download the [repository](https://github.com/beckynick/Final-Project-Data-Science) and open its root folder in VS Code.
2. Open `notebook/Data_science_project.ipynb` and select a compatible Python kernel (Python 3.12 or 3.13 is a practical choice).
3. Run the notebook from top to bottom: setup, preparation, exploratory analysis, feature engineering, clustering, spatial analysis and temporal stability.
4. Save the notebook with its outputs.

The setup cell installs missing packages using the reference versions below. Install `ipykernel` if required by the notebook environment. Folium is needed for the interactive map and can be installed with `%pip install folium` in a notebook cell.

| Package | Reference version |
| --- | --- |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| Matplotlib | 3.10.8 |
| Seaborn | 0.13.2 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| Folium | Not pinned |

The first run processes over 15 million records and generates over 2 GB of prepared data. Subsequent runs reuse verified cached files. Leave `FORCE_PREPARATION = False` unless a full rebuild is needed.

### Data download

The notebook downloads [VELO-LYON.zip](https://github.com/beckynick/Final-Project-Data-Science/releases/download/data-v1/VELO-LYON.zip) from the repository's [data-v1 Release](https://github.com/beckynick/Final-Project-Data-Science/releases/tag/data-v1). The archive contains eight quarterly trip CSVs (2019–2020) and the station GeoJSON.

If the automatic download fails, download the ZIP manually, place it in `datas/raw/VELO-LYON.zip` without extracting it, and rerun the setup cell. Remove an incomplete `.part` file only after stopping the download. The archive is verified against the SHA-256 stored in `scr/velov_data.py`.

## Methodology

### 1. Data preparation

The original CSV files use semicolon separators and `latin1` encoding. Each trip contains departure and return station IDs, station names and timestamps. Station IDs are standardized and matched to `properties.idstation` in the GeoJSON.

We check missing values, station identifiers, timestamp consistency, repeated records and temporal coverage. All original trip rows are retained; potentially problematic records are flagged rather than automatically removed. Operational endpoints (test, depot and workshop stations, for example) are excluded from public-use counts. Negative wall-clock durations are examined in relation to daylight saving time without inventing corrected trip durations.

Departures and arrivals are counted independently in their respective event years. The resulting station, daily and hourly tables distinguish 2019 from 2020. A station is selected for annual temporal profiling if it matches the geographic reference, has no operational label and records at least 100 departures on at least 30 dates, including 10 weekday and four weekend dates.

| Measure | 2019 | 2020 |
| --- | ---: | ---: |
| Trip records | 8,448,330 | 7,137,677 |
| Observed station IDs | 409 | 431 |
| Stations selected for profiling | 384 | 424 |
| Eligible departures | 8,414,301 | 7,121,723 |
| Eligible arrivals | 8,398,830 | 7,116,083 |

### 2. Exploratory analysis and feature engineering

We compare hourly, weekly and monthly activity, weekday and weekend profiles, station-level heatmaps and arrival–departure balances. Absolute trip volume is kept separate from temporal shape.

The initial feature matrix contains 48 departure shares per station: 24 for weekdays (Monday–Friday) and 24 for weekends. Each block is L1-normalized separately so that it sums to one. This makes it possible to compare stations with different volumes and gives both day types equal total weight.

We also test alternative representations with 38, 28, 18 and 16 features. Distance rank correlation and nearest-neighbour overlap are used to assess how well they preserve the original station relationships. The 38-feature representation combines hours 00:00–05:59 into one overnight bin per day type and retains the remaining hours individually.

### 3. Clustering and model selection

K-Means is first tested for K = 2 to 7 on the 48-feature matrix using L1 shares, L2 row normalization and column-wise standardization. We compare inertia, Silhouette Score, Davies–Bouldin Index and cluster sizes.

For K = 3 and K = 4, we also compare the 38-feature representation with the 48-feature baseline and Ward hierarchical clustering. ARI is used to compare partitions and assess sensitivity to the removal of five extreme profiles in the 48-feature representation.

The final model is K-Means with three clusters and 38 L1-normalized features:

```python
KMeans(n_clusters=3, init="k-means++", n_init=50, random_state=42)
```

| Model (K = 3) | Features | Silhouette | Davies–Bouldin |
| --- | ---: | ---: | ---: |
| K-Means (L1) | 48 | 0.1507 | 1.8308 |
| K-Means (overnight grouped) | 38 | 0.2215 | 1.5420 |
| Ward | 48 | 0.1360 | 1.9967 |

Although K = 2 on the original L1 matrix achieves a higher Silhouette (0.2625), three groups provide a more informative typology. The selected model is a compromise between internal metrics and interpretability.

Final cluster IDs are ordered by decreasing weekday morning departure share. The notebook plots the original 24-hour profiles, identifies representative and boundary stations, and exports station-level assignments and diagnostics. Coordinates, trip volumes and arrivals are used for interpretation, not as clustering features.

| Cluster | Stations | Median annual departures | Mean annual net arrivals |
| --- | ---: | ---: | ---: |
| 0 — Morning-Origin Commuter | 204 | 12,074 | -679.9 |
| 1 — Central Mixed-Use & Nightlife | 113 | 27,304 | +636.0 |
| 2 — Evening-Peak Employment & Campus | 67 | 14,008 | +766.1 |

### 4. Spatial analysis

The final assignments are mapped using station coordinates and Folium. The map uses the French IGN Plan IGN V2 basemap through the Géoplateforme WMTS service, with blue, green and red markers for clusters 0, 1 and 2 respectively. Station names appear in tooltips and each cluster can be displayed separately.

Open `outputs/velov_clustering/lyon_clusters_IGN.html` in a browser to explore the map. The IGN configuration in the notebook does not require a personal API key, but the live basemap requires internet access.

Cluster 0 is broadly distributed across the urban area, Cluster 1 is concentrated in central Lyon, and Cluster 2 includes concentrations near Part-Dieu, La Doua and Gerland. These are descriptive geographical associations rather than proven land-use relationships.

### 5. Temporal stability

Using `station_monthly_hourly_2019.csv`, we reconstruct the same 38 normalized departure features for each quarter. Only stations from the annual sample with at least 100 departures per day type in every quarter are retained. The same station IDs and feature order are used across all four periods.

K-Means is fitted independently to each quarter using the final model settings. The six pairwise comparisons are evaluated using the Adjusted Rand Index (ARI), which measures partition agreement independently of cluster label numbering.

| Comparison | ARI |
| --- | ---: |
| Q1–Q2 | 0.597 |
| Q1–Q3 | 0.686 |
| Q1–Q4 | 0.525 |
| Q2–Q3 | 0.551 |
| Q2–Q4 | 0.434 |
| Q3–Q4 | 0.456 |

The mean ARI is approximately 0.542, indicating moderate temporal agreement. Q4 is less consistent with the other quarters. The number of comparable stations is printed by the notebook (`len(common_stations)`); it is not necessarily 384. The results are presented as an ARI heatmap.

## Main generated files

| Directory | Files |
| --- | --- |
| `datas/raw/` | `VELO-LYON.zip` |
| `datas/01_prepared/` | `clean_quarters/`, `station_hourly_counts.csv`, `station_daily_counts.csv`, `station_summary.csv`, corresponding 2020 tables, `station_reference.csv`, `data_dictionary.csv`, `Data_Quality_and_Methodology.md`, quality reports and preparation receipt |
| `datas/02_features/` | Annual summaries, daily counts, hourly/day-type, weekday-hourly and monthly-hourly aggregates, station exposure tables, `station_features.csv`, `station_features_2020_supplement.csv`, alternative feature matrices, metadata, outlier and binning diagnostics, environment and cache receipts, `figures/` |
| `outputs/velov_clustering/` | `kmeans_scaling_k_sweep.csv`, `model_alternatives_comparison.csv`, `station_clusters.csv`, `lyon_clusters_IGN.html`, `temporal_stability.csv`, `temporal_stability.png` |

The final 38-feature matrix is also available as `datas/02_features/station_features_38_night_00_05.csv`. Optional plotting cells may generate `cluster_spatial_distribution.png` and `temporal_stability_bars.png`.

The large data files are generated locally and excluded by the supplied `datas/` ignore rules. Check `.gitignore` before committing other generated outputs. The notebook and reusable Python modules should remain in the repository.

## Interpretation and limitations

The three groups provide a useful starting point for monitoring morning departures, weekend nighttime activity and evening departure peaks. However, the limited Silhouette Score and moderate quarterly ARI show that the groups overlap and should not be treated as permanent categories.

Recorded trips do not measure bicycle availability, unmet demand, redistribution operations or trip purposes. Missing return IDs, possible repeated transactions, uncertain historical station coverage and calendar-boundary effects also limit the interpretation of net arrivals. The results support exploratory monitoring priorities, not direct redistribution decisions.

## Troubleshooting

- **Missing dependencies:** check that the notebook uses the intended Python kernel and that the package versions are compatible with it.
- **Cannot import `scr` or find files:** open the repository root and run the preceding preparation and feature cells first.
- **Download or checksum failure:** use the exact Release ZIP and the manual procedure above.
- **Undefined model variables or quarterly feature mismatch:** rerun the clustering cells in order and check station IDs, day types and feature ordering.
- **Map not displayed or notebook trust warning:** open the saved HTML in a browser. If tiles fail, check the IGN layer and internet connection; the static coordinate plot can still be used.

## Sources

- [Project repository and dataset release](https://github.com/beckynick/Final-Project-Data-Science/releases/tag/data-v1)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Folium documentation](https://python-visualization.github.io/folium/)
- Cartographic source: IGN – Géoplateforme, Plan IGN V2.
