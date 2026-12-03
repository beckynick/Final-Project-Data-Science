"""Station keys, chronology checks and endpoint eligibility rules."""
from pathlib import Path
import numpy as np
import pandas as pd

SOURCE_COLUMNS = [
    "Code borne sortie", "Borne sortie", "Date sortie CNIL (sans secondes)",
    "Code borne retour", "retour", "Date retour CNIL (sans secondes)",
]
DATE_FORMAT = "%Y/%m/%d %H:%M:%S"
START = pd.Timestamp("2019-01-01")
END = pd.Timestamp("2021-01-01")
LOCAL_TIME_ZONE_ASSUMPTION = "Europe/Paris"
COUNT_COLUMNS = ["departures_all_valid", "departures", "arrivals_all_valid", "arrivals"]
def normalize_station_id(values):
    stripped = values.astype("string").str.strip()
    digits = stripped.str.fullmatch(r"[0-9]+", na=False)
    canonical = stripped.str.lstrip("0")
    return canonical.where(digits & canonical.ne("").fillna(False))


def operational_label(values):
    return values.astype("string").str.contains(
        r"\b(?:TEST|DEMO|DÉMO|ATELIER|DEPOT|DÉPÔT)\b", case=False, regex=True, na=False
    )


FLAG_DESCRIPTIONS = {
    1: ("missing_or_invalid_departure_id", "Departure ID cannot be canonicalized"),
    2: ("missing_or_invalid_return_id", "Return ID cannot be canonicalized"),
    4: ("missing_or_invalid_departure_datetime", "Departure timestamp cannot be parsed"),
    8: ("missing_or_invalid_return_datetime", "Return timestamp cannot be parsed"),
    16: ("negative_wall_clock_duration", "Recorded return precedes departure in wall-clock time"),
    32: ("zero_wall_clock_duration", "Both timestamps fall in the same recorded minute"),
    64: ("duration_above_24_hours", "Recorded duration exceeds 1,440 minutes"),
    128: ("exact_repeat_group", "Row belongs to a group of identical six-field source records"),
    256: ("unmatched_departure_station", "Canonical departure ID is absent from the GeoJSON"),
    512: ("unmatched_return_station", "Canonical return ID is absent from the GeoJSON"),
    1024: ("operational_departure_label", "Departure label contains a test/demo/workshop/depot token"),
    2048: ("operational_return_label", "Return label contains a test/demo/workshop/depot token"),
    4096: ("departure_outside_named_quarter", "Departure falls outside the quarter in its filename"),
    8192: ("return_outside_named_quarter", "Return falls outside the quarter in its filename"),
    16384: ("possible_dst_clock_rollback", "Negative duration is compatible with the repeated local hour"),
    32768: ("ambiguous_local_timestamp", "At least one timestamp lies in a repeated local hour"),
    65536: ("nonexistent_local_timestamp", "At least one timestamp lies in a skipped local hour"),
    131072: ("departure_label_id_mismatch", "Parsed numeric label prefix differs from the departure ID"),
    262144: ("return_label_id_mismatch", "Parsed numeric label prefix differs from the return ID"),
}

def quarter_bounds(year, quarter):
    start = pd.Timestamp(year=year, month=3 * quarter - 2, day=1)
    return start, start + pd.offsets.QuarterBegin(startingMonth=start.month)

def clock_properties(times):
    # Local time is an assumption because the CSV has no UTC offset.
    summer = times.dt.tz_localize(LOCAL_TIME_ZONE_ASSUMPTION, ambiguous=True, nonexistent="NaT")
    winter = times.dt.tz_localize(LOCAL_TIME_ZONE_ASSUMPTION, ambiguous=False, nonexistent="NaT")
    exists = summer.notna() & winter.notna()
    ambiguous = exists & summer.ne(winter)
    nonexistent = times.notna() & ~exists
    return ambiguous, nonexistent

def label_id_mismatch(labels, canonical_ids):
    prefixes = normalize_station_id(labels.str.extract(r"^\s*([0-9]+)\s*-", expand=False))
    return (prefixes.notna() & canonical_ids.notna() & prefixes.ne(canonical_ids)).fillna(False)

def clean_quarter(raw, year, quarter, reference_ids):
    if list(raw.columns) != SOURCE_COLUMNS:
        raise ValueError(f"Unexpected schema in {year} Q{quarter}: {list(raw.columns)}")
    departure_id = normalize_station_id(raw[SOURCE_COLUMNS[0]])
    return_id = normalize_station_id(raw[SOURCE_COLUMNS[3]])
    departed = pd.to_datetime(raw[SOURCE_COLUMNS[2]], format=DATE_FORMAT, errors="coerce")
    returned = pd.to_datetime(raw[SOURCE_COLUMNS[5]], format=DATE_FORMAT, errors="coerce")
    duration = (returned - departed).dt.total_seconds().div(60)
    departure_ambiguous, departure_nonexistent = clock_properties(departed)
    return_ambiguous, return_nonexistent = clock_properties(returned)
    negative = duration.lt(0)
    possible_rollback = (
        negative & departure_ambiguous & return_ambiguous
        & departed.dt.normalize().eq(returned.dt.normalize()) & duration.ge(-60)
    )
    start, end = quarter_bounds(year, quarter)
    departure_outside = departed.notna() & ~(departed.ge(start) & departed.lt(end))
    return_outside = returned.notna() & ~(returned.ge(start) & returned.lt(end))
    technical_departure = operational_label(raw[SOURCE_COLUMNS[1]])
    technical_return = operational_label(raw[SOURCE_COLUMNS[4]])
    duplicate_group = raw.duplicated(keep=False)
    masks = {
        1: departure_id.isna(), 2: return_id.isna(),
        4: departed.isna(), 8: returned.isna(), 16: negative,
        32: duration.eq(0), 64: duration.gt(1440), 128: duplicate_group,
        256: departure_id.notna() & ~departure_id.isin(reference_ids),
        512: return_id.notna() & ~return_id.isin(reference_ids),
        1024: technical_departure, 2048: technical_return,
        4096: departure_outside, 8192: return_outside,
        16384: possible_rollback,
        32768: departure_ambiguous | return_ambiguous,
        65536: departure_nonexistent | return_nonexistent,
        131072: label_id_mismatch(raw[SOURCE_COLUMNS[1]], departure_id),
        262144: label_id_mismatch(raw[SOURCE_COLUMNS[4]], return_id),
    }
    flags = np.zeros(len(raw), dtype=np.int32)
    for bit, mask in masks.items():
        flags |= mask.fillna(False).to_numpy(dtype=np.int32) * bit
    # Retain zero/long trips, repeats, same-station trips and unmatched numeric codes.
    # Exclude an endpoint from public-use counts if it has no usable key/time,
    # carries an operational label, or belongs to unresolved negative chronology.
    unresolved_negative = negative & ~possible_rollback
    departure_eligible = (
        departure_id.notna() & departed.notna() & ~technical_departure
        & ~departure_nonexistent & ~unresolved_negative
    )
    return_eligible = (
        return_id.notna() & returned.notna() & ~technical_return
        & ~return_nonexistent & ~unresolved_negative
    )
    cleaned = pd.DataFrame({
        "source_row": np.arange(1, len(raw) + 1, dtype=np.int32),
        "departure_station_id": departure_id,
        "departure_station_name": raw[SOURCE_COLUMNS[1]],
        "departure_datetime": departed,
        "return_station_id": return_id,
        "return_station_name": raw[SOURCE_COLUMNS[4]],
        "return_datetime": returned,
        "duration_minutes_wall_clock": duration.astype("float32"),
        "quality_flags": flags,
        "departure_eligible": departure_eligible.astype("int8"),
        "return_eligible": return_eligible.astype("int8"),
    })
    return cleaned, masks

def aggregate_events(cleaned, direction):
    if direction == "departure":
        id_column, time_column, eligible_column = (
            "departure_station_id", "departure_datetime", "departure_eligible")
    else:
        id_column, time_column, eligible_column = (
            "return_station_id", "return_datetime", "return_eligible")
    valid = cleaned[id_column].notna() & cleaned[time_column].notna()
    events = pd.DataFrame({
        "station_id": cleaned.loc[valid, id_column],
        "datetime_hour": cleaned.loc[valid, time_column].dt.floor("h"),
        "eligible": cleaned.loc[valid, eligible_column],
    })
    events["all_valid"] = 1
    grouped = events.groupby(["station_id", "datetime_hour"], observed=True)[
        ["all_valid", "eligible"]].sum()
    grouped.columns = [
        "departures_all_valid" if direction == "departure" else "arrivals_all_valid",
        "departures" if direction == "departure" else "arrivals",
    ]
    return grouped.reset_index()
