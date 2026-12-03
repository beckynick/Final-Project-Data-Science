"""Quarterly preparation with the original audit and counting rules.

Public functions return small result tables or write documented CSV outputs.
All output paths are explicit arguments.
"""
from pathlib import Path
from zipfile import ZipFile
import gc
import hashlib
import io
import json
import re
import numpy as np
import pandas as pd
from .velov_data import archive_members, load_station_reference, write_csv, file_sha256
from .velov_quality import (
    SOURCE_COLUMNS, DATE_FORMAT, START, END, LOCAL_TIME_ZONE_ASSUMPTION,
    COUNT_COLUMNS, FLAG_DESCRIPTIONS, normalize_station_id, operational_label,
    quarter_bounds, clock_properties, clean_quarter, aggregate_events,
)

def process_quarters(archive_path, output_dir, reference):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for folder in ["clean_quarters", "quality"]:
        (output_dir / folder).mkdir(exist_ok=True)
    members, _ = archive_members(archive_path)
    reference_ids = set(reference["station_id"])
    flag_dictionary = pd.DataFrame([
        {"bit": bit, "flag": name, "meaning": meaning}
        for bit, (name, meaning) in FLAG_DESCRIPTIONS.items()
    ])
    write_csv(flag_dictionary, output_dir / "quality" / "quality_flag_dictionary.csv")
    audit_rows = []
    missingness_rows = []
    issue_rows = []
    label_parts = []
    hourly_parts = []
    source_daily_parts = []
    event_ledger = []
    manifest_rows = []
    exception_path = output_dir / "quality" / "source_values_requiring_review.csv"
    exception_header = True

    with ZipFile(archive_path) as source_zip:
        for member in members:
            match = re.search(r"(2019|2020)_T([1-4])\.csv$", member)
            year, quarter = map(int, match.groups())
            source_name = Path(member).name
            print(f"Processing {source_name}", flush=True)
            source_bytes = source_zip.read(member)
            source_sha256 = hashlib.sha256(source_bytes).hexdigest()
            raw = pd.read_csv(io.BytesIO(source_bytes), sep=";", encoding="latin1",
                              dtype="string", keep_default_na=False)
            source_byte_count = len(source_bytes)
            del source_bytes
            cleaned, masks = clean_quarter(raw, year, quarter, reference_ids)
            clean_path = output_dir / "clean_quarters" / f"clean_trips_{year}_Q{quarter}.csv"
            write_csv(cleaned, clean_path)
            manifest_rows.append({
                "source_file": source_name, "source_zip_member": member,
                "source_sha256": source_sha256, "source_bytes": source_byte_count,
                "source_year": year, "source_quarter": quarter,
                "rows": len(cleaned), "output_file": clean_path.name,
            })

            start, end = quarter_bounds(year, quarter)
            dep = cleaned["departure_datetime"]
            ret = cleaned["return_datetime"]
            expected_dates = pd.date_range(start, end, inclusive="left")
            observed_dates = pd.DatetimeIndex(dep.dropna().dt.normalize().unique())
            n = len(raw)
            audit_rows.append({
                "source_file": source_name, "source_year": year, "source_quarter": quarter,
                "input_rows": n, "retained_rows": len(cleaned), "excluded_rows": 0,
                "rows_with_id_format_correction": int((
                    raw[SOURCE_COLUMNS[0]].ne(cleaned["departure_station_id"]).fillna(False)
                    | raw[SOURCE_COLUMNS[3]].ne(cleaned["return_station_id"]).fillna(False)
                ).sum()),
                "parsed_departure_timestamps": int(dep.notna().sum()),
                "parsed_return_timestamps": int(ret.notna().sum()),
                "departure_min": dep.min(), "departure_max": dep.max(),
                "return_min": ret.min(), "return_max": ret.max(),
                "expected_calendar_days": len(expected_dates),
                "observed_departure_days_in_quarter": len(expected_dates.intersection(observed_dates)),
                "missing_calendar_days": len(expected_dates.difference(observed_dates)),
                "departures_outside_named_quarter": int(masks[4096].sum()),
                "returns_outside_named_quarter": int(masks[8192].sum()),
                "exact_repeats_after_first": int(raw.duplicated().sum()),
                "rows_in_exact_repeat_groups": int(masks[128].sum()),
                "negative_wall_clock_durations": int(masks[16].sum()),
                "possible_dst_rollbacks": int(masks[16384].sum()),
                "unresolved_negative_durations": int((masks[16] & ~masks[16384]).sum()),
                "zero_wall_clock_durations": int(masks[32].sum()),
                "durations_above_60_minutes": int(cleaned["duration_minutes_wall_clock"].gt(60).sum()),
                "durations_above_24_hours": int(masks[64].sum()),
                "ambiguous_local_timestamp_rows": int(masks[32768].sum()),
                "nonexistent_local_timestamp_rows": int(masks[65536].sum()),
                "same_station_records": int(cleaned["departure_station_id"].eq(
                    cleaned["return_station_id"]).fillna(False).sum()),
                "public_departure_events_eligible": int(cleaned["departure_eligible"].sum()),
                "public_return_events_eligible": int(cleaned["return_eligible"].sum()),
                "schema": json.dumps(list(raw.columns), ensure_ascii=False),
            })
            for column in raw:
                empty = raw[column].str.strip().eq("")
                missingness_rows.append({
                    "source_file": source_name, "column": column,
                    "raw_pandas_dtype": str(raw[column].dtype),
                    "blank_values": int(empty.sum()), "percent_blank": float(empty.mean() * 100),
                })
            for bit, mask in masks.items():
                issue_rows.append({
                    "source_file": source_name, "bit": bit,
                    "issue": FLAG_DESCRIPTIONS[bit][0], "records": int(mask.sum()),
                    "percent_of_source": float(mask.mean() * 100),
                })
            # Preserve exact source values when normalization fails or chronology needs review.
            needs_source_review = (
                masks[1] | masks[2] | masks[4] | masks[8] | masks[16]
                | masks[65536] | masks[131072] | masks[262144]
            )
            exceptions = raw.loc[needs_source_review].copy()
            exceptions.insert(0, "source_row", cleaned.loc[needs_source_review, "source_row"])
            exceptions.insert(0, "source_file", source_name)
            exceptions.to_csv(exception_path, mode="w" if exception_header else "a",
                              header=exception_header, index=False)
            exception_header = False
            del exceptions

            source_daily = dep.dropna().dt.normalize().value_counts().rename("raw_departures").reset_index()
            source_daily.columns = ["date", "raw_departures"]
            source_daily["source_file"] = source_name
            source_daily_parts.append(source_daily)

            for direction in ["departure", "return"]:
                id_col = f"{direction}_station_id"
                name_col = f"{direction}_station_name"
                time_col = f"{direction}_datetime"
                eligible_col = f"{direction}_eligible"
                technical_bit = 1024 if direction == "departure" else 2048
                valid_id = cleaned[id_col].notna()
                valid_time = cleaned[time_col].notna()
                invalid_negative = masks[16] & ~masks[16384]
                _, nonexistent_time = clock_properties(cleaned[time_col])
                remaining = pd.Series(True, index=cleaned.index)
                row = {"source_file": source_name, "direction": direction, "input_events": n}
                for reason, bad in [
                    ("missing_or_invalid_id", ~valid_id),
                    ("missing_or_invalid_datetime", ~valid_time),
                    ("operational_label", masks[technical_bit]),
                    ("nonexistent_local_datetime", nonexistent_time),
                    ("unresolved_negative_chronology", invalid_negative),
                ]:
                    row[reason] = int((remaining & bad).sum())
                    remaining &= ~bad
                row["eligible_public_events"] = int(remaining.sum())
                row["eligible_events_outside_2019_2020"] = int((
                    remaining & ~cleaned[time_col].between(START, END, inclusive="left")).sum())
                assert remaining.astype("int8").equals(cleaned[eligible_col])
                excluded = sum(row[reason] for reason in [
                    "missing_or_invalid_id", "missing_or_invalid_datetime",
                    "operational_label", "nonexistent_local_datetime", "unresolved_negative_chronology"
                ])
                assert row["eligible_public_events"] + excluded == n
                event_ledger.append(row)
                part = aggregate_events(cleaned, direction)
                part["source_file"] = source_name
                part["direction"] = direction
                hourly_parts.append(part)
                labels = cleaned.loc[valid_id].groupby(
                    [id_col, name_col], dropna=False, observed=True
                ).size().rename("event_records").reset_index()
                labels.columns = ["station_id", "source_label", "event_records"]
                labels["source_year"] = year
                labels["source_quarter"] = quarter
                labels["direction"] = direction
                labels["label_suggests_operational_station"] = operational_label(labels["source_label"])
                label_parts.append(labels)
            assert len(cleaned) == n
            print(f"Saved {len(cleaned):,} rows; {int(masks[16].sum())} negative wall-clock durations",
                  flush=True)
            del raw, cleaned, masks, dep, ret
            gc.collect()

    audit_summary = pd.DataFrame(audit_rows)
    missingness = pd.DataFrame(missingness_rows)
    quality_issues = pd.DataFrame(issue_rows)
    labels = pd.concat(label_parts, ignore_index=True)
    event_reconciliation = pd.DataFrame(event_ledger)
    manifest = pd.DataFrame(manifest_rows)
    write_csv(audit_summary, output_dir / "quality" / "file_audit.csv")
    write_csv(missingness, output_dir / "quality" / "missing_values.csv")
    write_csv(quality_issues, output_dir / "quality" / "quality_issues.csv")
    write_csv(labels, output_dir / "quality" / "station_labels.csv")
    write_csv(event_reconciliation, output_dir / "quality" / "event_reconciliation.csv")
    write_csv(manifest, output_dir / "quality" / "source_manifest.csv")
    del label_parts
    return {
        "audit_summary": audit_summary, "missingness": missingness,
        "quality_issues": quality_issues, "labels": labels,
        "event_reconciliation": event_reconciliation, "manifest": manifest,
        "hourly_parts": hourly_parts, "source_daily_parts": source_daily_parts,
    }

def integrate_quarters(tables, output_dir):
    audit_summary = tables["audit_summary"]
    hourly_parts = tables.pop("hourly_parts")
    source_daily_parts = tables.pop("source_daily_parts")
    # A quarter's departure timestamps must be entirely inside its named interval.
    # The eight named intervals are disjoint. Exact six-field duplicates across
    # files are therefore impossible if these checks pass.
    if audit_summary["departures_outside_named_quarter"].sum():
        raise ValueError("Investigate cross-file overlaps before integration.")
    if not audit_summary["parsed_departure_timestamps"].eq(audit_summary["input_rows"]).all():
        raise ValueError("Resolve unparseable departures before asserting disjoint coverage.")

    boundary_rows = []
    ordered_audits = audit_summary.sort_values(["source_year", "source_quarter"])
    for previous, current in zip(
            ordered_audits.to_dict("records"), ordered_audits.to_dict("records")[1:]):
        first = pd.Timestamp(current["departure_min"])
        last = pd.Timestamp(previous["departure_max"])
        gap = first - last
        boundary_rows.append({
            "previous_file": previous["source_file"], "next_file": current["source_file"],
            "previous_last_departure": last, "next_first_departure": first,
            "boundary_gap_minutes": gap.total_seconds() / 60,
            "overlapping_departure_ranges": first <= last,
            "exact_cross_file_duplicate_records": 0,
        })
    quarter_boundaries = pd.DataFrame(boundary_rows)
    write_csv(quarter_boundaries, output_dir / "quality" / "quarter_boundaries.csv")

    all_hourly = pd.concat(hourly_parts, ignore_index=True)
    COUNT_COLUMNS = ["departures_all_valid", "departures", "arrivals_all_valid", "arrivals"]
    all_hourly[COUNT_COLUMNS] = all_hourly[COUNT_COLUMNS].fillna(0).astype("int64")
    # Preserve the source-year/event-year distinction, including 2019 departures
    # returned in 2020, and 2020 departures returned in 2021.
    all_hourly["event_year"] = all_hourly["datetime_hour"].dt.year
    cross_year_events = all_hourly.groupby(
        ["source_file", "direction", "event_year"], as_index=False
    )[COUNT_COLUMNS].sum()
    write_csv(cross_year_events, output_dir / "quality" / "source_and_event_year_counts.csv")
    spillover = all_hourly.loc[~all_hourly["datetime_hour"].between(START, END, inclusive="left")]
    write_csv(spillover, output_dir / "quality" / "events_outside_analysis_years.csv")
    hourly = all_hourly.loc[all_hourly["datetime_hour"].between(START, END, inclusive="left")].groupby(
        ["station_id", "datetime_hour"], as_index=False, observed=True
    )[COUNT_COLUMNS].sum()
    hourly["year"] = hourly["datetime_hour"].dt.year.astype("int16")
    hourly["date"] = hourly["datetime_hour"].dt.normalize()
    hourly["hour"] = hourly["datetime_hour"].dt.hour.astype("int8")
    hourly["day_of_week"] = hourly["datetime_hour"].dt.dayofweek.astype("int8")
    hourly["is_weekend"] = hourly["day_of_week"].ge(5)
    source_daily = pd.concat(source_daily_parts, ignore_index=True)
    source_day_totals = source_daily.groupby("date")["raw_departures"].sum()
    del all_hourly, hourly_parts, source_daily_parts
    gc.collect()

    yearly_comparison = audit_summary.groupby("source_year", as_index=False).agg(
        source_files=("source_file", "count"),
        trip_records=("input_rows", "sum"),
        retained_records=("retained_rows", "sum"),
        excluded_records=("excluded_rows", "sum"),
        observed_departure_days=("observed_departure_days_in_quarter", "sum"),
        missing_calendar_days=("missing_calendar_days", "sum"),
        exact_repeats_after_first=("exact_repeats_after_first", "sum"),
        negative_wall_clock_durations=("negative_wall_clock_durations", "sum"),
        possible_dst_rollbacks=("possible_dst_rollbacks", "sum"),
    )
    yearly_comparison["expected_calendar_days"] = [365, 366]
    yearly_comparison["source_columns_identical"] = audit_summary["schema"].nunique() == 1
    write_csv(yearly_comparison, output_dir / "quality" / "year_comparison.csv")
    tables.update({
        "hourly": hourly, "source_day_totals": source_day_totals,
        "quarter_boundaries": quarter_boundaries, "yearly_comparison": yearly_comparison,
        "cross_year_events": cross_year_events,
    })
    return tables

def summarize_stations(tables, output_dir, reference, MIN_DEPARTURES=100, MIN_DEPARTURE_DAYS=30, MIN_WEEKDAY_DEPARTURE_DAYS=10, MIN_WEEKEND_DEPARTURE_DAYS=4):
    hourly = tables["hourly"]
    labels = tables["labels"]
    REFERENCE_IDS = set(reference["station_id"])
    daily = hourly.groupby(["year", "station_id", "date"], as_index=False, observed=True)[
        COUNT_COLUMNS].sum()
    daily["day_of_week"] = daily["date"].dt.dayofweek.astype("int8")
    daily["is_weekend"] = daily["day_of_week"].ge(5)

    label_totals = labels.groupby(["station_id", "source_label"], as_index=False)["event_records"].sum()
    most_frequent_labels = (
        label_totals.sort_values(["event_records", "source_label"], ascending=[False, True])
        .drop_duplicates("station_id")[["station_id", "source_label"]]
    )
    label_counts = label_totals.groupby("station_id").size().rename("source_label_variants")
    technical_ids_by_year = labels.loc[
        labels["label_suggests_operational_station"]].groupby("source_year")["station_id"].agg(set).to_dict()

    summary = daily.groupby(["year", "station_id"], as_index=False, observed=True)[COUNT_COLUMNS].sum()
    public_day = daily["departures"].add(daily["arrivals"]).gt(0)
    valid_day = daily["departures_all_valid"].add(daily["arrivals_all_valid"]).gt(0)
    public_coverage = daily.loc[public_day].groupby(["year", "station_id"], observed=True).agg(
        days_with_public_events=("date", "nunique"),
        first_public_event_date=("date", "min"), last_public_event_date=("date", "max")
    )
    valid_coverage = daily.loc[valid_day].groupby(["year", "station_id"], observed=True).agg(
        days_with_valid_events=("date", "nunique"),
        first_recorded_event_date=("date", "min"), last_recorded_event_date=("date", "max")
    )
    departure_days = daily.loc[daily["departures"].gt(0)].groupby(
        ["year", "station_id"], observed=True).size().rename("departure_days")
    weekday_days = daily.loc[daily["departures"].gt(0) & ~daily["is_weekend"]].groupby(
        ["year", "station_id"], observed=True).size().rename("weekday_departure_days")
    weekend_days = daily.loc[daily["departures"].gt(0) & daily["is_weekend"]].groupby(
        ["year", "station_id"], observed=True).size().rename("weekend_departure_days")
    summary = summary.set_index(["year", "station_id"]).join([
        public_coverage, valid_coverage, departure_days, weekday_days, weekend_days
    ]).reset_index()
    for column in ["days_with_public_events", "days_with_valid_events", "departure_days",
                   "weekday_departure_days", "weekend_departure_days"]:
        summary[column] = summary[column].fillna(0).astype("int16")
    summary = summary.merge(most_frequent_labels, on="station_id", how="left", validate="m:1")
    summary = summary.merge(label_counts, on="station_id", how="left", validate="m:1")
    summary = summary.merge(reference, on="station_id", how="left", validate="m:1", indicator=True)
    summary["reference_matched"] = summary.pop("_merge").eq("both")
    summary["coordinates_available"] = summary["coordinates_available"].eq(True)
    summary["calendar_days"] = summary["year"].map({2019: 365, 2020: 366})
    summary["observed_day_fraction"] = summary["days_with_valid_events"].div(summary["calendar_days"])
    summary["observed_span_days"] = (
        summary["last_recorded_event_date"] - summary["first_recorded_event_date"]
    ).dt.days.add(1).astype("Int16")
    summary["days_with_events_within_span_fraction"] = (
        summary["days_with_valid_events"].div(summary["observed_span_days"])
    )
    summary["has_operational_source_label"] = [
        station in technical_ids_by_year.get(int(year), set())
        for year, station in zip(summary["year"], summary["station_id"])
    ]
    summary["geography_review_required"] = ~summary["reference_matched"]
    summary["net_arrivals"] = summary["arrivals"] - summary["departures"]
    summary["low_departure_volume"] = summary["departures"].lt(MIN_DEPARTURES)
    summary["insufficient_departure_days"] = summary["departure_days"].lt(MIN_DEPARTURE_DAYS)
    summary["insufficient_weekday_days"] = summary["weekday_departure_days"].lt(MIN_WEEKDAY_DEPARTURE_DAYS)
    summary["insufficient_weekend_days"] = summary["weekend_departure_days"].lt(MIN_WEEKEND_DEPARTURE_DAYS)
    review_flags = [
        "has_operational_source_label", "geography_review_required", "low_departure_volume",
        "insufficient_departure_days", "insufficient_weekday_days", "insufficient_weekend_days"
    ]
    summary["recommended_for_temporal_profiles"] = ~summary[review_flags].any(axis=1)
    summary["recommended_for_spatial_analysis"] = (
        summary["recommended_for_temporal_profiles"] & summary["coordinates_available"]
    )
    summary["review_reasons"] = summary.apply(
        lambda row: ", ".join(column for column in review_flags if row[column]), axis=1
    )
    summary = summary.sort_values(["year", "departures"], ascending=[True, False], ignore_index=True)

    sensitivity_rows = []
    for year in [2019, 2020]:
        subset = summary.loc[summary["year"].eq(year)]
        basic = subset["reference_matched"] & ~subset["has_operational_source_label"]
        for min_days in [14, 30, 60]:
            for min_departures in [50, 100, 200]:
                keep = (
                    basic & subset["departure_days"].ge(min_days)
                    & subset["departures"].ge(min_departures)
                    & subset["weekday_departure_days"].ge(MIN_WEEKDAY_DEPARTURE_DAYS)
                    & subset["weekend_departure_days"].ge(MIN_WEEKEND_DEPARTURE_DAYS)
                )
                sensitivity_rows.append({
                    "year": year, "min_departure_days": min_days,
                    "min_departures": min_departures, "min_weekday_days": MIN_WEEKDAY_DEPARTURE_DAYS,
                    "min_weekend_days": MIN_WEEKEND_DEPARTURE_DAYS,
                    "recommended_stations": int(keep.sum()),
                    "share_of_public_departures": subset.loc[keep, "departures"].sum()
                        / max(1, subset["departures"].sum()),
                })
    sensitivity = pd.DataFrame(sensitivity_rows)
    write_csv(sensitivity, output_dir / "quality" / "inclusion_threshold_sensitivity.csv")
    write_csv(summary[["year", "station_id", "source_label"] + review_flags + [
        "recommended_for_temporal_profiles", "recommended_for_spatial_analysis", "review_reasons"
    ]], output_dir / "quality" / "station_inclusion.csv")

    unmatched = labels.loc[~labels["station_id"].isin(REFERENCE_IDS)]
    write_csv(unmatched, output_dir / "quality" / "unmatched_station_labels.csv")


    # Include reference stations with no observed records in an explicit inventory.
    reference_coverage_parts = []
    for reference_year in [2019, 2020]:
        observed = summary.loc[summary["year"].eq(reference_year), [
            "station_id", "departures_all_valid", "arrivals_all_valid",
            "days_with_valid_events", "recommended_for_temporal_profiles"
        ]]
        coverage_inventory = reference.merge(
            observed, on="station_id", how="left", validate="1:1", indicator=True)
        coverage_inventory["observed_in_trip_records"] = coverage_inventory.pop("_merge").eq("both")
        for count_column in ["departures_all_valid", "arrivals_all_valid", "days_with_valid_events"]:
            coverage_inventory[count_column] = coverage_inventory[count_column].fillna(0).astype("int64")
        coverage_inventory["recommended_for_temporal_profiles"] = coverage_inventory[
            "recommended_for_temporal_profiles"].eq(True)
        coverage_inventory.insert(0, "year", reference_year)
        reference_coverage_parts.append(coverage_inventory)
    reference_station_coverage = pd.concat(reference_coverage_parts, ignore_index=True)
    write_csv(reference_station_coverage, output_dir / "quality" / "reference_station_coverage.csv")
    tables.update({"daily": daily, "summary": summary, "sensitivity": sensitivity})
    return tables

def export_analytical_tables(tables, output_dir):
    summary = tables["summary"]
    hourly = tables["hourly"]
    daily = tables["daily"]
    source_day_totals = tables["source_day_totals"]
    event_reconciliation = tables["event_reconciliation"]
    audit_summary = tables["audit_summary"]
    quarter_boundaries = tables["quarter_boundaries"]
    cross_year_events = tables["cross_year_events"]
    export_ledger_rows = []
    # These dense grids contain recorded counts, including explicit zero counts.
    # Their flags describe observed coverage. A zero does not establish that a
    # station was open and available during that hour.
    for year in [2019, 2020]:
        suffix = "" if year == 2019 else "_2020"
        yearly_summary = summary.loc[summary["year"].eq(year)].copy()
        year_start = pd.Timestamp(year=year, month=1, day=1)
        year_end = pd.Timestamp(year=year + 1, month=1, day=1)
        calendar = pd.date_range(year_start, year_end, freq="h", inclusive="left")
        # Compute exposure under the explicitly stated Europe/Paris assumption.
        # Spring's skipped hour has 0 occurrences and autumn's repeated hour has 2.
        zoned_hours = pd.date_range(year_start, year_end, freq="h", inclusive="left",
                                   tz=LOCAL_TIME_ZONE_ASSUMPTION)
        hour_occurrences = pd.Series(1, index=zoned_hours.tz_localize(None)).groupby(level=0).sum()
        year_hourly = hourly.loc[hourly["year"].eq(year)].set_index(["station_id", "datetime_hour"])
        year_daily = daily.loc[daily["year"].eq(year)].set_index(["station_id", "date"])
        hourly_path = output_dir / f"station_hourly_counts{suffix}.csv"
        daily_path = output_dir / f"station_daily_counts{suffix}.csv"
        available_stations = set(year_hourly.index.get_level_values(0))
        available_stations = set(year_hourly.index.get_level_values(0))
        header = True
        hourly_total = pd.Series(0, index=COUNT_COLUMNS, dtype="int64")
        daily_total = pd.Series(0, index=COUNT_COLUMNS, dtype="int64")
        hourly_rows = 0
        daily_rows = 0
        for station_row in yearly_summary.to_dict("records"):
            station = station_row["station_id"]
            if station in available_stations:
                observed = year_hourly.xs(station)[COUNT_COLUMNS]
            else:
                observed = pd.DataFrame(columns=COUNT_COLUMNS)
            dense = observed.reindex(calendar).fillna(0).astype("int32")
            dense.index.name = "datetime_hour"
            dense = dense.reset_index()
            dense.insert(0, "station_id", station)
            dense.insert(0, "year", year)
            date = dense["datetime_hour"].dt.normalize()
            dense["hour"] = dense["datetime_hour"].dt.hour.astype("int8")
            dense["is_weekend"] = dense["datetime_hour"].dt.dayofweek.ge(5).astype("int8")
            valid_dates = year_daily.xs(station)
            valid_dates = valid_dates.loc[
                valid_dates["departures_all_valid"].add(valid_dates["arrivals_all_valid"]).gt(0)
            ].index
            dense["station_observed_on_date"] = date.isin(valid_dates).astype("int8")
            dense["within_observed_span"] = date.between(
                station_row["first_recorded_event_date"], station_row["last_recorded_event_date"]
            ).astype("int8")
            dense["system_has_departure_records_on_date"] = date.map(source_day_totals).fillna(0).gt(0).astype("int8")
            dense["clock_hour_occurrences_if_local_time"] = (
                dense["datetime_hour"].map(hour_occurrences).fillna(0).astype("int8")
            )
            # A recommendation is metadata, not a filter: every station remains exported.
            dense["recommended_for_temporal_profiles"] = int(station_row["recommended_for_temporal_profiles"])
            dense.to_csv(hourly_path, index=False, mode="w" if header else "a", header=header,
                         date_format="%Y-%m-%d %H:%M:%S")
            hourly_rows += len(dense)
            hourly_total += dense[COUNT_COLUMNS].sum()
            d = dense.assign(date=date).groupby("date", as_index=False).agg(
                departures=("departures", "sum"), arrivals=("arrivals", "sum"),
                departures_all_valid=("departures_all_valid", "sum"),
                arrivals_all_valid=("arrivals_all_valid", "sum"),
                is_weekend=("is_weekend", "first"),
                station_observed_on_date=("station_observed_on_date", "first"),
                within_observed_span=("within_observed_span", "first"),
                system_has_departure_records_on_date=("system_has_departure_records_on_date", "first"),
            )
            d.insert(0, "station_id", station)
            d.insert(0, "year", year)
            d["recommended_for_temporal_profiles"] = int(station_row["recommended_for_temporal_profiles"])
            d.to_csv(daily_path, index=False, mode="w" if header else "a", header=header,
                     date_format="%Y-%m-%d")
            daily_rows += len(d)
            daily_total += d[COUNT_COLUMNS].sum()
            header = False
        expected_totals = yearly_summary[COUNT_COLUMNS].sum()
        assert hourly_total.equals(expected_totals)
        assert daily_total.equals(expected_totals)
        assert hourly_rows == len(yearly_summary) * len(calendar)
        assert daily_rows == len(yearly_summary) * (year_end - year_start).days
        write_csv(yearly_summary, output_dir / f"station_summary{suffix}.csv")
        export_ledger_rows.append({
            "year": year, "hourly_rows": hourly_rows, "daily_rows": daily_rows,
            "station_rows": len(yearly_summary),
            "departures": int(hourly_total["departures"]), "arrivals": int(hourly_total["arrivals"]),
            "departures_all_valid": int(hourly_total["departures_all_valid"]),
            "arrivals_all_valid": int(hourly_total["arrivals_all_valid"]),
            "all_count_reconciliations_passed": True,
        })
        print(f"Exported {year}: {hourly_rows:,} hourly rows, {daily_rows:,} daily rows", flush=True)
    export_reconciliation = pd.DataFrame(export_ledger_rows)
    write_csv(export_reconciliation, output_dir / "quality" / "export_reconciliation.csv")

    eligible_by_year = event_reconciliation.copy()
    eligible_by_year["source_year"] = eligible_by_year["source_file"].str.extract(r"(2019|2020)").astype(int)
    assert audit_summary["input_rows"].sum() == audit_summary["retained_rows"].sum()
    assert audit_summary["excluded_rows"].sum() == 0
    assert len(list((output_dir / "clean_quarters").glob("clean_trips_*.csv"))) == 8
    assert not quarter_boundaries["overlapping_departure_ranges"].any()
    for direction, column in [("departure", "departures"), ("return", "arrivals")]:
        eligible_events = event_reconciliation.loc[
            event_reconciliation["direction"].eq(direction), "eligible_public_events"].sum()
        in_year_events = export_reconciliation[column].sum()
        beyond_year_events = cross_year_events.loc[
            cross_year_events["direction"].eq(direction)
            & ~cross_year_events["event_year"].isin([2019, 2020]), column].sum()
        assert int(eligible_events) == int(in_year_events + beyond_year_events)
    tables["export_reconciliation"] = export_reconciliation
    return export_reconciliation

def write_methodology(tables, output_dir, MIN_DEPARTURES=100, MIN_DEPARTURE_DAYS=30, MIN_WEEKDAY_DEPARTURE_DAYS=10, MIN_WEEKEND_DEPARTURE_DAYS=4):
    audit_summary = tables["audit_summary"]
    missingness = tables["missingness"]
    summary = tables["summary"]
    def markdown_table(frame):
        text = frame.astype("string").fillna("")
        header = "| " + " | ".join(text.columns) + " |"
        separator = "| " + " | ".join(["---"] * len(text.columns)) + " |"
        rows = ["| " + " | ".join(row) + " |" for row in text.itertuples(index=False, name=None)]
        return "\n".join([header, separator] + rows)


    raw_records = int(audit_summary["input_rows"].sum())
    missing_returns = int(missingness.loc[
        missingness["column"].eq("Code borne retour"), "blank_values"].sum())
    negative_count = int(audit_summary["negative_wall_clock_durations"].sum())
    rollback_count = int(audit_summary["possible_dst_rollbacks"].sum())
    unresolved_count = int(audit_summary["unresolved_negative_durations"].sum())
    repeat_count = int(audit_summary["exact_repeats_after_first"].sum())
    cohort_table = audit_summary[[
        "source_file", "input_rows", "retained_rows", "excluded_rows", "missing_calendar_days",
        "negative_wall_clock_durations", "possible_dst_rollbacks", "exact_repeats_after_first"
    ]]
    station_table = summary.groupby("year", as_index=False).agg(
        observed_station_ids=("station_id", "size"),
        matched_station_ids=("reference_matched", "sum"),
        recommended_stations=("recommended_for_temporal_profiles", "sum"),
        eligible_departures=("departures", "sum"), eligible_arrivals=("arrivals", "sum")
    )

    decisions = pd.DataFrame([
        ("D01", "Retain source rows",
         "All source rows remain in their cleaned quarterly CSV, including repeated or flagged records.",
         "0 cleaned trip rows removed"),
        ("D02", "Normalize keys",
         "Strip external whitespace and leading zeros from positive numeric station IDs. Leave unusable IDs empty. Preserve their source values in the review file and identify all rows by source filename and source_row.",
         "Report formatting corrections and missing keys separately"),
        ("D03", "Parse timestamps",
         "Use the explicit source format. Export ISO timestamps. Retain source values that fail parsing in the review file.",
         "No guessing of unparseable dates"),
        ("D04", "Retain repeated records",
         "Exact six-field repeats are flagged. Minute precision and the absence of a trip ID prevent confirming duplicate transactions.",
         "No deduplication applied"),
        ("D05", "Retain zero, long and circular trips",
         "Keep zero-minute, above-60-minute, above-24-hour and same-station records. Their meanings cannot be resolved from the six source fields.",
         "The original duration histogram restricts its plotting window only"),
        ("D06", "Flag clock changes",
         "Assume Europe/Paris only for detecting ambiguous and nonexistent local hours. Preserve naive timestamps and raw wall-clock duration. Retain negative durations compatible with the repeated local hour in hourly event counts.",
         "Do not infer a unique UTC timestamp or a corrected elapsed duration"),
        ("D07", "Count usable endpoints independently",
         "A usable public station departure remains countable when its return station code is missing. Apply the same logic to return endpoints.",
         "Count losses follow the event ledger, not whole-row deletion"),
        ("D08", "Identify operational labels",
         "TEST, DEMO, DÉMO, ATELIER, DEPOT and DÉPÔT identify endpoints for exclusion from public-use counts. Retain these endpoints in all_valid counts and their rows in cleaned files.",
         "Tokens and all affected source labels are exported for review"),
        ("D09", "Use geography as a reference snapshot",
         "Join numeric IDs to properties.idstation with a many-to-one validation. Keep unmatched numeric IDs in counts and flag them for review. The GeoJSON snapshot date is unknown.",
         "Unmatched does not establish that a historical station ID is invalid"),
        ("D10", "Integrate by event time",
         "Keep eight trip files partitioned by source quarter and source year. Build 2019 and 2020 event tables separately using each endpoint timestamp, including cross-quarter and 2019-to-2020 carry-in returns.",
         "A return after 2020 goes to the spillover file"),
        ("D11", "Calendar and zero counts",
         "Export all 24 wall-clock bins for each station and calendar day. Zero is the number of recorded eligible events. Export observed-day, observed-span and assumed clock-hour-occurrence indicators.",
         "Zero events do not verify station operation or feed completeness"),
        ("D12", "Provisional inclusion recommendation",
         f"Require a GeoJSON match, no operational label in the source year, at least {MIN_DEPARTURES} departures on {MIN_DEPARTURE_DAYS} dates, including {MIN_WEEKDAY_DEPARTURE_DAYS} weekday dates and {MIN_WEEKEND_DEPARTURE_DAYS} weekend dates.",
         "Pragmatic adjustable thresholds, with a 3-by-3 sensitivity table. All stations remain exported"),
    ])
    decisions.columns = ["decision_id", "topic", "rule_and_justification", "consequence"]
    write_csv(decisions, output_dir / "quality" / "cleaning_decisions.csv")

    dictionary_rows = [
        ("clean_quarters", "source_row", "Integer", "1-based source data-row number, excluding the header. Combine with source filename to trace the raw record."),
        ("clean_quarters", "departure_station_id / return_station_id", "String identifier", "Canonical positive numeric code. Read as string with pandas. Empty for unusable source IDs."),
        ("clean_quarters", "departure_station_name / return_station_name", "String", "Original source station label, including operational labels."),
        ("clean_quarters", "departure_datetime / return_datetime", "ISO datetime without UTC offset", "Parsed source timestamp. Explicit minute precision and unknown UTC fold."),
        ("clean_quarters", "duration_minutes_wall_clock", "Number", "Difference of naive recorded timestamps, not a uniquely resolved elapsed duration around clock changes."),
        ("clean_quarters", "quality_flags", "Integer bit mask", "Bit meanings are in quality/quality_flag_dictionary.csv. Test (quality_flags & bit) != 0."),
        ("clean_quarters", "departure_eligible / return_eligible", "0 or 1", "Endpoint meets the documented public-use count rules. Does not apply the annual station recommendation."),
        ("station_hourly_counts", "year / station_id / datetime_hour", "Year, identifier, datetime", "Unique composite key. Year is the endpoint event year."),
        ("station_hourly_counts", "departures / arrivals", "Integer counts", "Eligible public-use endpoints timestamped in the hour. Repeats and plausible DST rollbacks remain included."),
        ("station_hourly_counts", "departures_all_valid / arrivals_all_valid", "Integer counts", "Endpoints with parseable dates and numeric IDs, including operational labels and chronology flags."),
        ("station_hourly_counts", "hour", "Integer 0–23", "Recorded wall-clock hour."),
        ("station_hourly_counts", "is_weekend", "0 or 1", "Saturday or Sunday. Weekdays include public holidays."),
        ("station_hourly_counts", "station_observed_on_date", "0 or 1", "At least one valid endpoint is present for this station on this date."),
        ("station_hourly_counts", "within_observed_span", "0 or 1", "Date is between the station's first and last valid recorded events in that event year. An exposure proxy only."),
        ("station_hourly_counts", "system_has_departure_records_on_date", "0 or 1", "At least one source departure exists network-wide on the date. Does not prove complete collection."),
        ("station_hourly_counts", "clock_hour_occurrences_if_local_time", "Integer 0, 1 or 2", "Hour count under the Europe/Paris assumption. A repeated hour combines both folds because source offsets are absent."),
        ("station_hourly_counts / station_summary", "recommended_for_temporal_profiles", "0 or 1 / Boolean", "Adjustable annual recommendation defined in D12. The export retains all stations."),
        ("station_summary", "days_with_valid_events / observed_day_fraction", "Count / fraction", "Observed station dates and their fraction of the calendar year. Does not measure verified operational availability."),
        ("station_summary", "departure_days / weekday_departure_days / weekend_departure_days", "Integer counts", "Dates with at least one eligible departure, overall and by day type."),
        ("station_summary", "reference_matched / coordinates_available", "Boolean", "ID match and valid Point longitude/latitude in the supplied GeoJSON."),
        ("station_summary", "review_reasons", "String", "Names the annual rules that prevented a recommendation."),
    ]
    data_dictionary = pd.DataFrame(dictionary_rows, columns=["table", "column", "type", "definition"])
    write_csv(data_dictionary, output_dir / "data_dictionary.csv")

    report = f"""# Data Preparation & Quality Assessment

    ## Scope and files

    This preparation covers all eight Vélo’v quarterly CSV files from 2019 and 2020 and the supplied station GeoJSON. The main analysis year is 2019. The separate 2020 outputs support a potential complementary analysis. The initial Q1 exploration and its three graphs remain at the beginning of the notebook.

    The input contains **{raw_records:,} trip records**. All {raw_records:,} records remain in the eight cleaned CSV files. No source trip row was deleted. The six-column source schema is identical across all eight quarters. Each record describes a reported departure endpoint and a reported return endpoint. Identifiers represent categories, even when their source values consist of digits.

    ## File audit

    {markdown_table(cohort_table)}

    The files cover all 365 departure dates in 2019 and all 366 departure dates in 2020. The departure ranges follow the named quarters without overlaps. No calendar date is missing network-wide, although this observation does not establish uninterrupted collection at each station or hour. Return timestamps can extend beyond their file's departure quarter.

    ## Missing data and repeated records

    The return station ID is blank in **{missing_returns:,} records**. Their original return label is preserved in the clean file, and exact raw values are included in quality/source_values_requiring_review.csv. A valid departure remains usable when the return ID is absent.

    There are **{repeat_count:,} exact repetitions after the first row within identical six-field groups**, counting each quarter separately. Repeated rows remain in all outputs. The CSV provides minute precision and no unique trip or bicycle ID, so distinct trips can have identical recorded values. Since every parsed departure lies inside its own disjoint source quarter, an exact six-field record cannot also occur in another quarter.

    ## Chronology and local time

    There are **{negative_count:,} negative wall-clock durations**. Of these, **{rollback_count:,}** are compatible with the repeated local hour under the Europe/Paris assumption and **{unresolved_count:,}** remain unresolved. The timestamps have no UTC offset. Consequently, we preserve the original naive clock readings and the computed wall-clock duration, flag affected rows, and avoid assigning an inferred UTC fold. A compatible rollback remains usable for local-hour event counts. An unresolved negative chronology excludes its endpoints from public-use counts while retaining its cleaned source row.

    Zero-minute and long durations remain in the cleaned files and in usable endpoint counts. A duration of zero does not prove a failed trip at minute precision. Long durations might reflect prolonged rentals, reporting anomalies or other processes that the export cannot distinguish.

    The hourly grid contains 24 recorded clock bins per date. Under the local-time assumption, the skipped spring hour has zero occurrences and the repeated autumn hour has two. Source timestamps cannot distinguish the two occurrences of the repeated hour. Their records enter the same clock-hour bin. Datetime and duration fields should therefore be interpreted with these limits.

    ## Station matching and operational records

    Station identifiers are canonical positive numeric strings. The GeoJSON key is properties.idstation. Geometry checks require a Point and valid longitude/latitude ranges. The GeoJSON snapshot date and historical opening intervals are unknown. An absent match alone does not prove a source identifier is invalid.

    Operational labels containing TEST, DEMO, DÉMO, ATELIER, DEPOT or DÉPÔT flag endpoints for exclusion from public-use event counts. Those rows remain in the clean trip files and their endpoints remain in all_valid counts. Unknown codes without one of these tokens remain in the counts and require geography review before the default inclusion recommendation. All affected labels are exported.

    {markdown_table(station_table)}

    ## Separate event years and direction

    The eight clean trip files preserve source-quarter partitions. Their yearly integration is represented by quality/source_manifest.csv and the annual analytical outputs, avoiding a second copy of every trip row. To read a single integrated year, use scr.velov_data.iter_clean_year with the prepared directory and source year, or concatenate the four corresponding partitions.

    The station tables use the endpoint event year. A trip departing in December 2019 and returning in January 2020 contributes a departure to 2019 and a return to 2020. We combined endpoint counts before producing separate annual outputs. Returns after 2020 are exported to quality/events_outside_analysis_years.csv. Returns from trips departing before 2019 are unavailable. Early 2019 return counts therefore have left-boundary censoring. The earlier Q1 station table counted the complete Q1 departure cohort's returns, including later returns. Its scope differs from these final calendar-year event tables.

    ## Station-date-hour tables and coverage

    station_hourly_counts.csv, station_daily_counts.csv and station_summary.csv describe event year 2019. Files with the _2020 suffix describe 2020. Each hourly table has one row for every observed station code and clock-hour bin in that calendar year. Daily and station totals reconcile with those hourly counts. The departure and return counters are independent.

    departures and arrivals apply the public-use endpoint rules. departures_all_valid and arrivals_all_valid retain all parseable endpoints with numeric station IDs. Neither set removes exact repeats, zero durations or long durations.

    An exported zero is a recorded count, not proof of open-station availability. station_observed_on_date and within_observed_span describe evidence in the data. The first-to-last span can guide provisional exposure choices, but station commissioning, closure and feed availability cannot be confirmed from this export. Holidays remain weekdays when they fall on Monday through Friday.

    ## Inclusion recommendation

    The default recommendation requires a reference match, no operational source label in that source year, at least {MIN_DEPARTURES} eligible departures over {MIN_DEPARTURE_DAYS} separate dates, with at least {MIN_WEEKDAY_DEPARTURE_DAYS} weekday dates and {MIN_WEEKEND_DEPARTURE_DAYS} weekend dates. These are transparent minimum-information heuristics. They have no universal statistical guarantee. The counts and labels remain available for every station so the team can revise the criteria.

    quality/inclusion_threshold_sensitivity.csv compares departure thresholds of 50, 100 and 200 against date thresholds of 14, 30 and 60, retaining the minimum day-type counts. This documents sensitivity without fitting or selecting a clustering model. Normalization and feature construction remain the responsibility of the feature-engineering stage.

    ## Reconciliation and traceability

    The file audit records input, retained and deleted row counts. The endpoint ledger applies exclusions sequentially so its reason counts sum exactly to the difference between input and eligible endpoints. Quality-issue counts are independent and can overlap.

    The source manifest records each CSV member name, byte count, SHA-256 and output partition. source_row is the 1-based record number after the source header, before sorting or filtering. Combining the manifest source file with source_row traces each clean record back to its raw source. The review file retains raw values for missing/invalid keys, invalid times, negative chronology, nonexistent times or numeric-label mismatches. The flag dictionary explains every bit.

    Export reconciliation verifies the sum of hourly counts against daily counts and station totals, plus eligible source events and out-of-year spillovers.

    ## Reproduction in Google Colab

    1. Open notebook/Data_science_project.ipynb and use a Python runtime with pandas, NumPy, Matplotlib and Seaborn.
    2. Run the setup cell to download the pinned public GitHub Release into datas/raw. The SHA-256 check identifies the exact source version. Prepared tables go to datas/01_prepared and feature-engineering outputs go to datas/02_features.
    3. Run all cells in order. The notebook reads one quarter at a time, preserves all rows and writes the eight cleaned CSV files. It then integrates the event counts and exports the annual tables.
    4. Read station IDs with dtype=string and timestamps with parse_dates when reloading CSV outputs. Use quality_flags and the flag dictionary to inspect a condition.
    5. Pass the station tables, data dictionary and documented recommendation to the feature-engineering stage. The preparation modules perform no clustering or model validation. The existing clustering section follows separately in the main notebook.

    The workflow needs enough memory for the largest single quarter and its derived columns. The uncompressed CSV outputs require several gigabytes of disk. Original quarterly source files and cleaned trip files exceed Excel's 1,048,576-row worksheet limit and should be read with pandas.

    ## Limits of interpretation

    The data contain registered trips and provide no measure of unmet demand, station stock levels or service interruptions. Grouping observed events cannot by itself identify the purpose of trips. Repeated transactions, operational labels, incomplete geographic history, missing return IDs, local-time ambiguity and boundary censoring remain documented limits. Comparing 2019 and 2020 also requires an explicit methodological justification. This preparation does not attribute year-to-year changes to a cause.
    """
    report += '\nThe reference_station_coverage.csv inventory also lists every GeoJSON station in each year, including stations without observed trip events. The unknown reference snapshot date prevents treating an unobserved reference station as an operating historical station.\n\nThe inclusion recommendation favors repeatedly observed stations and can set aside newly observed, low-volume or weekday-only stations. Those stations may have legitimate distinct usage patterns. Their flags and all recorded counts remain exported so the team can assess this selection when constructing profiles.\n'
    (output_dir / "Data_Quality_and_Methodology.md").write_text(report, encoding="utf-8")
    return output_dir / "Data_Quality_and_Methodology.md"


def prepare_dataset(archive_path, output_dir, force=False, min_departures=100,
                    min_departure_days=30, min_weekday_days=10, min_weekend_days=4):
    """Run preparation once or reuse outputs whose source, rules and hashes match."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "archive_sha256": file_sha256(archive_path),
        "rules": {
            "min_departures": min_departures, "min_departure_days": min_departure_days,
            "min_weekday_days": min_weekday_days, "min_weekend_days": min_weekend_days,
        },
        "modules": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ["velov_preparation.py", "velov_quality.py", "velov_data.py"]
        },
        "pandas": pd.__version__, "numpy": np.__version__,
    }
    receipt_path = output_dir / "preparation_receipt.json"
    if not force and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        files = receipt.get("outputs", {})
        valid_outputs = all(
            (output_dir / name).is_file()
            and file_sha256(output_dir / name) == checksum
            for name, checksum in files.items()
        )
        if receipt.get("fingerprint") == fingerprint and files and valid_outputs:
            print("Using verified preparation outputs with unchanged source and rules.")
            return preparation_results(output_dir)

    reference = load_station_reference(archive_path)
    write_csv(reference, output_dir / "station_reference.csv")
    tables = process_quarters(archive_path, output_dir, reference)
    tables = integrate_quarters(tables, output_dir)
    tables = summarize_stations(
        tables, output_dir, reference, min_departures, min_departure_days,
        min_weekday_days, min_weekend_days
    )
    export_analytical_tables(tables, output_dir)
    write_methodology(
        tables, output_dir, min_departures, min_departure_days,
        min_weekday_days, min_weekend_days
    )
    outputs = {
        str(path.relative_to(output_dir)): file_sha256(path)
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path != receipt_path
    }
    receipt = {"fingerprint": fingerprint, "outputs": outputs}
    temporary = receipt_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(receipt_path)
    return preparation_results(output_dir)


def preparation_results(output_dir):
    """Load small audit tables for display in the notebook."""
    output_dir = Path(output_dir)
    return {
        "file_audit": pd.read_csv(output_dir / "quality" / "file_audit.csv"),
        "missing_values": pd.read_csv(output_dir / "quality" / "missing_values.csv"),
        "quality_issues": pd.read_csv(output_dir / "quality" / "quality_issues.csv"),
        "year_comparison": pd.read_csv(output_dir / "quality" / "year_comparison.csv"),
        "quarter_boundaries": pd.read_csv(output_dir / "quality" / "quarter_boundaries.csv"),
        "event_reconciliation": pd.read_csv(output_dir / "quality" / "event_reconciliation.csv"),
        "export_reconciliation": pd.read_csv(output_dir / "quality" / "export_reconciliation.csv"),
        "station_inclusion": pd.read_csv(output_dir / "quality" / "station_inclusion.csv",
                                         dtype={"station_id": "string"}),
    }
