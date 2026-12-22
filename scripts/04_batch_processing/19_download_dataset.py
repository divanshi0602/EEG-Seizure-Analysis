
import re
import time
import shutil
import urllib.request
import pandas as pd
import mne

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

base = Path(__file__).resolve().parents[2]

raw_dir = base / "data" / "raw"
results_dir = base / "results" / "dataset_expansion"

raw_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"

PATIENTS = [
    f"chb{i:02d}" for i in range(1, 11)
]

SEIZURE_FILES_PER_PATIENT = 3
NONSEIZURE_FILES_PER_PATIENT = 3

MAX_RETRIES = 3

mne.set_log_level("ERROR")

print("=" * 60)
print("CHB-MIT DATASET EXPANSION")
print("=" * 60)

free_gib = shutil.disk_usage(raw_dir).free / 1024**3

print(f"Available disk space: {free_gib:.2f} GiB")

if free_gib < 15:
    print("Warning: Available storage is below 15 GiB.")


# ==========================================
# 2. DOWNLOAD FUNCTION
# ==========================================

def download_file(url, destination):

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already exists: {destination.name}")
        return

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(f"\nDownloading: {destination.name}")

            request = urllib.request.Request(
                url,
                headers={"User-Agent": "EEG-Research-Project/1.0"}
            )

            with urllib.request.urlopen(
                request, timeout=60
            ) as response:

                total = int(
                    response.headers.get("Content-Length", 0)
                )

                downloaded = 0
                last_percent = -10

                with open(temporary, "wb") as file:

                    while True:

                        chunk = response.read(1024 * 1024)

                        if not chunk:
                            break

                        file.write(chunk)
                        downloaded += len(chunk)

                        if total > 0:

                            percent = int(
                                100 * downloaded / total
                            )

                            if percent >= last_percent + 10:

                                print(f"Progress: {percent}%")
                                last_percent = percent

                if total > 0 and downloaded != total:

                    raise IOError(
                        "Incomplete download."
                    )

                if downloaded == 0:

                    raise IOError(
                        "Downloaded file is empty."
                    )

            temporary.replace(destination)

            print(
                f"Saved: {destination.name} "
                f"({downloaded / 1024**2:.2f} MiB)"
            )

            return

        except Exception as error:

            print(f"Attempt {attempt} failed: {error}")

            temporary.unlink(missing_ok=True)

            if attempt == MAX_RETRIES:
                raise

            time.sleep(3)


# ==========================================
# 3. PARSE PATIENT SUMMARY
# ==========================================

def parse_summary(summary_path):

    text = summary_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    blocks = re.split(
        r"(?im)^\s*File Name:\s*",
        text
    )

    recordings = []

    for block in blocks[1:]:

        lines = block.strip().splitlines()

        if not lines:
            continue

        filename = lines[0].strip()

        if not filename.lower().endswith(".edf"):
            continue

        match = re.search(
            r"Number of Seizures in File:\s*(\d+)",
            block,
            flags=re.IGNORECASE
        )

        if match is None:

            raise ValueError(
                f"Missing seizure count: {filename}"
            )

        seizure_count = int(match.group(1))

        recordings.append({

            "Filename": filename,
            "Seizure_Count": seizure_count

        })

    if not recordings:

        raise ValueError(
            f"No recordings found in {summary_path.name}"
        )

    return pd.DataFrame(recordings)


# ==========================================
# 4. VERIFY EDF FILE
# ==========================================

def verify_edf(path):

    raw = mne.io.read_raw_edf(
        path,
        preload=False,
        verbose=False
    )

    try:

        fs = float(raw.info["sfreq"])
        channels = len(raw.ch_names)
        samples = raw.n_times
        duration = samples / fs

        if fs != 256:

            raise ValueError(
                f"Unexpected sampling frequency: {fs}"
            )

        if samples <= 0 or channels <= 0:

            raise ValueError(
                "Empty EEG recording."
            )

        # Read the first and last samples
        # to check basic data accessibility.

        raw.get_data(start=0, stop=1)

        raw.get_data(
            start=samples - 1,
            stop=samples
        )

        return {

            "Sampling_Frequency": fs,
            "Original_Channels": channels,
            "Samples": samples,
            "Duration_Seconds": duration

        }

    finally:

        raw.close()


# ==========================================
# 5. FIND EXISTING FILES
# ==========================================

def find_existing_file(filename):

    matches = list(
        raw_dir.rglob(filename)
    )

    if len(matches) > 1:

        raise ValueError(
            f"Multiple copies found: {filename}"
        )

    if matches:
        return matches[0]

    return None


# ==========================================
# 6. PROCESS EACH PATIENT
# ==========================================

manifest_rows = []
failed_rows = []

for patient in PATIENTS:

    print("\n" + "=" * 60)
    print(f"PROCESSING PATIENT: {patient}")
    print("=" * 60)

    patient_dir = raw_dir / patient

    patient_dir.mkdir(
        parents=True, exist_ok=True
    )

    summary_name = f"{patient}-summary.txt"

    try:

        summary_path = find_existing_file(
            summary_name
        )

        if summary_path is None:

            summary_path = patient_dir / summary_name

            summary_url = (
                f"{BASE_URL}/{patient}/{summary_name}"
            )

            download_file(
                summary_url,
                summary_path
            )

        recordings = parse_summary(summary_path)

    except Exception as error:

        failed_rows.append({

            "Patient_ID": patient,
            "Filename": summary_name,
            "Reason": str(error)

        })

        continue

    seizure_files = recordings[
        recordings["Seizure_Count"] > 0
    ].copy()

    nonseizure_files = recordings[
        recordings["Seizure_Count"] == 0
    ].copy()

    print(
        "Available seizure recordings:",
        len(seizure_files)
    )

    print(
        "Available non-seizure recordings:",
        len(nonseizure_files)
    )

    # Prioritize recordings already downloaded.

    for dataframe in [
        seizure_files,
        nonseizure_files
    ]:

        dataframe["Already_Downloaded"] = (
            dataframe["Filename"].apply(
                lambda name: find_existing_file(name) is not None
            )
        )

    seizure_files = seizure_files.sort_values(
        "Already_Downloaded",
        ascending=False,
        kind="stable"
    )

    nonseizure_files = nonseizure_files.sort_values(
        "Already_Downloaded",
        ascending=False,
        kind="stable"
    )

    selected = pd.concat([

        seizure_files.head(
            SEIZURE_FILES_PER_PATIENT
        ),

        nonseizure_files.head(
            NONSEIZURE_FILES_PER_PATIENT
        )

    ], ignore_index=True)

    print("\nSelected recordings:")

    print(
        selected[
            ["Filename", "Seizure_Count"]
        ].to_string(index=False)
    )

    # ======================================
    # 7. DOWNLOAD SELECTED RECORDINGS
    # ======================================

    for row in selected.to_dict("records"):

        filename = row["Filename"]

        seizure_count = int(
            row["Seizure_Count"]
        )

        try:

            destination = find_existing_file(
                filename
            )

            if destination is None:

                destination = patient_dir / filename

                url = (
                    f"{BASE_URL}/{patient}/{filename}"
                )

                download_file(
                    url,
                    destination
                )

            else:

                print(f"Reusing: {filename}")

            info = verify_edf(destination)

            manifest_rows.append({

                "Patient_ID": patient,

                "Subject_Group": (
                    "chb01"
                    if patient == "chb21"
                    else patient
                ),

                "Filename": filename,

                "Recording_ID": Path(filename).stem,

                "Seizure_Count": seizure_count,

                "Contains_Seizure": int(
                    seizure_count > 0
                ),

                "Sampling_Frequency":
                    info["Sampling_Frequency"],

                "Original_Channels":
                    info["Original_Channels"],

                "Samples":
                    info["Samples"],

                "Duration_Seconds":
                    info["Duration_Seconds"],

                "File_Size_MiB":
                    destination.stat().st_size / 1024**2,

                "File_Path":
                    str(destination.relative_to(base)),

                "Status": "Success"

            })

            print(f"EDF verification passed: {filename}")

        except Exception as error:

            print(f"Failed: {filename}")
            print(error)

            failed_rows.append({

                "Patient_ID": patient,
                "Filename": filename,
                "Reason": str(error)

            })


# ==========================================
# 8. SAVE MANIFEST AND FAILED FILES
# ==========================================

manifest = pd.DataFrame(manifest_rows)

failed = pd.DataFrame(

    failed_rows,

    columns=[
        "Patient_ID",
        "Filename",
        "Reason"
    ]
)

failed.to_csv(

    results_dir / "failed_downloads.csv",

    index=False
)

if manifest.empty:

    raise RuntimeError(
        "No recordings successfully verified. "
        "Inspect failed_downloads.csv."
    )

manifest.to_csv(

    raw_dir / "download_manifest.csv",

    index=False
)


# ==========================================
# 9. PATIENT SUMMARY
# ==========================================

patient_summary = manifest.groupby(

    "Patient_ID"

).agg(

    Total_Recordings=("Filename", "count"),

    Seizure_Recordings=("Contains_Seizure", "sum"),

    Annotated_Seizures=("Seizure_Count", "sum"),

    Duration_Seconds=("Duration_Seconds", "sum"),

    Storage_MiB=("File_Size_MiB", "sum")

).reset_index()

patient_summary["Nonseizure_Recordings"] = (

    patient_summary["Total_Recordings"]

    - patient_summary["Seizure_Recordings"]
)

patient_summary["Duration_Hours"] = (

    patient_summary["Duration_Seconds"] / 3600
)

patient_summary.to_csv(

    results_dir / "patient_download_summary.csv",

    index=False
)


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DATASET EXPANSION SUMMARY")
print("=" * 60)

print(
    "Independent patients:",
    manifest["Subject_Group"].nunique()
)

print(
    "Successful recordings:",
    len(manifest)
)

print(
    "Seizure recordings:",
    manifest["Contains_Seizure"].sum()
)

print(
    "Non-seizure recordings:",
    (manifest["Contains_Seizure"] == 0).sum()
)

print(
    "Annotated seizure events:",
    manifest["Seizure_Count"].sum()
)

print(
    "Total recording hours:",
    round(manifest["Duration_Seconds"].sum() / 3600, 2)
)

print(
    "Total raw storage (GiB):",
    round(manifest["File_Size_MiB"].sum() / 1024, 2)
)

print(
    "Failed downloads or verifications:",
    len(failed)
)

print("\nPatient summary:")

print(patient_summary.to_string(index=False))

print("\nManifest saved to:")

print(raw_dir / "download_manifest.csv")

if failed.empty:

    print("\nDataset acquisition completed!")

else:

    print(
        "\nDataset acquisition partially completed. "
        "Inspect failed_downloads.csv."
    )
