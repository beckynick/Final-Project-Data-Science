"""Project paths, versioned source download and CSV I/O."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

import pandas as pd

from .velov_quality import normalize_station_id

RELEASE_URL = "https://github.com/beckynick/Final-Project-Data-Science/releases/download/data-v1/VELO-LYON.zip"
RELEASE_SHA256 = "398597c739bc27d222d957891f30b57fd05b9b6d482ad3cde945428757c50d23"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_paths(project_root):
    root = Path(project_root).resolve()
    paths = {
        "root": root,
        "raw": root / "datas" / "raw",
        "prepared": root / "datas" / "01_prepared",
        "features": root / "datas" / "02_features",
    }
    for name in ["raw", "prepared", "features"]:
        paths[name].mkdir(parents=True, exist_ok=True)
    return paths


def archive_members(archive_path):
    with ZipFile(archive_path) as archive:
        members = sorted(
            name for name in archive.namelist()
            if re.search(r"VELOV_TRAJETS_(2019|2020)_T[1-4]\.csv$", name)
        )
        geo = [
            name for name in archive.namelist()
            if Path(name).name == "pvo_patrimoine_voirie.pvostationvelov.json"
        ]
    expected = {f"VELOV_TRAJETS_{year}_T{quarter}.csv"
                for year in [2019, 2020] for quarter in range(1, 5)}
    if len(members) != 8 or {Path(name).name for name in members} != expected or len(geo) != 1:
        raise ValueError("The archive must contain the eight original quarterly CSVs and station JSON.")
    return members, geo[0]


def download_original_data(raw_dir, url=RELEASE_URL, expected_sha256=RELEASE_SHA256):
    """Download the fixed public Release once, validating its SHA-256.

    Interrupted transfers stay in a temporary file. An existing validated
    archive is reused on later executions.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / "VELO-LYON.zip"
    if destination.is_file():
        if file_sha256(destination) == expected_sha256:
            archive_members(destination)
            print("Using the verified local copy of Release data-v1.")
            return destination
        raise ValueError(
            "The local VELO-LYON.zip differs from the pinned Release checksum. "
            "Rename or remove that local copy before downloading the documented version."
        )
    temporary = destination.with_suffix(".zip.part")
    headers = {"User-Agent": "VeloV-Lyon-Reproducible-Project"}
    try:
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers=headers)
                digest = hashlib.sha256()
                with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        digest.update(block)
                        output.write(block)
                break
            except urllib.error.HTTPError as error:
                if error.code in [401, 403, 404]:
                    raise RuntimeError(
                        "The pinned GitHub Release is inaccessible. Verify that the "
                        "repository and data-v1 Release remain public and the asset exists."
                    ) from error
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("The downloaded archive does not match the documented Release SHA-256.")
        archive_members(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    receipt = {"url": url, "sha256": expected_sha256, "bytes": destination.stat().st_size}
    (raw_dir / "download_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Downloaded and verified {destination.stat().st_size / 1e6:.1f} MB from Release data-v1.")
    return destination


def load_station_reference(archive_path):
    _, member = archive_members(archive_path)
    with ZipFile(archive_path) as archive:
        geo = json.loads(archive.read(member))
    features = pd.json_normalize(geo["features"])
    reference = pd.DataFrame({
        "station_id": normalize_station_id(features["properties.idstation"]),
        "reference_name": features["properties.nom"],
        "municipality": features["properties.commune"],
        "longitude": features["geometry.coordinates"].str[0],
        "latitude": features["geometry.coordinates"].str[1],
    })
    if reference["station_id"].isna().any() or reference["station_id"].duplicated().any():
        raise ValueError("The geographic reference has missing or repeated station keys.")
    reference["coordinates_available"] = (
        features["geometry.type"].eq("Point")
        & reference["longitude"].between(-180, 180)
        & reference["latitude"].between(-90, 90)
    )
    reference.loc[~reference["coordinates_available"], ["longitude", "latitude"]] = float("nan")
    return reference


def read_q1_2019(archive_path):
    members, _ = archive_members(archive_path)
    member = next(name for name in members if name.endswith("2019_T1.csv"))
    with ZipFile(archive_path) as archive:
        with archive.open(member) as stream:
            return pd.read_csv(stream, sep=";", encoding="latin1")


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S", chunksize=50000)


def iter_clean_year(prepared_dir, year, chunksize=250000):
    """Read the four source-year trip partitions without loading a whole year."""
    for quarter in range(1, 5):
        path = Path(prepared_dir) / "clean_quarters" / f"clean_trips_{year}_Q{quarter}.csv"
        for chunk in pd.read_csv(
            path, dtype={"departure_station_id": "string", "return_station_id": "string"},
            parse_dates=["departure_datetime", "return_datetime"], chunksize=chunksize
        ):
            chunk.insert(0, "source_quarter", quarter)
            chunk.insert(0, "source_year", year)
            yield chunk
