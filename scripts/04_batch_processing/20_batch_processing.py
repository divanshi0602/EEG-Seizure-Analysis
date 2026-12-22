
import os
import sys
import json
import re
import shutil
import subprocess
import numpy as np
import pandas as pd
import mne

from pathlib import Path
from datetime import datetime
from time import perf_counter


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

base = Path(__file__).resolve().parents[2]

raw_dir = base / "data" / "raw"

manifest_path = raw_dir / "download_manifest.csv"

workspace = base / "batch_workspace"

batch_raw = workspace / "data" / "raw"

logs_dir = workspace / "logs"

results_dir = workspace / "results" / "batch_processing"

# Start with two patients.
# Change to None after the pilot succeeds.

PILOT_PATIENTS = ["chb01", "chb02"]

WINDOW_SECONDS = 5
OVERLAP_PERCENT = 0
EDGE_MARGIN_SECONDS = 10

EXPECTED_FS = 256
EXPECTED_FEATURES = 522

config_name = (
    f"window_{WINDOW_SECONDS:g}s"
    f"_overlap_{OVERLAP_PERCENT:g}"
    f"_edge_{EDGE_MARGIN_SECONDS:g}s"
)

STANDARD_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ"
]

SCRIPTS = [
    "12_save_processed_eeg.py",
    "13_parse_annotations.py",
    "14_eeg_segmentation.py",
    "15_window_labelling.py",
    "16_time_domain_features.py",
    "17_frequency_domain_features.py",
    "18_build_feature_dataset.py"
]

# Locate source scripts in the organized repository.
SCRIPT_PATHS = {
    script: base / "scripts" / (
        "02_preprocessing" if script == SCRIPTS[0]
        else "03_feature_extraction"
    ) / script
    for script in SCRIPTS
}

mne.set_log_level("ERROR")

pipeline_start = perf_counter()

print("=" * 60)
print("AUTOMATED EEG BATCH PROCESSING")
print("=" * 60)


# ==========================================
# 2. VERIFY INPUT FILES
# ==========================================

if not manifest_path.exists():

    raise FileNotFoundError(
        "Run Experiment 19 first."
    )

for script in SCRIPTS:

    if not SCRIPT_PATHS[script].is_file():

        raise FileNotFoundError(
            f"Missing script: {SCRIPT_PATHS[script]}"
        )

manifest = pd.read_csv(manifest_path)

required_columns = [
    "Patient_ID",
    "Subject_Group",
    "Recording_ID",
    "Filename",
    "File_Path",
    "Samples",
    "Status"
]

missing_columns = [
    col for col in required_columns
    if col not in manifest.columns
]

if missing_columns:

    raise ValueError(
        f"Missing manifest columns: {missing_columns}"
    )

manifest = manifest[
    manifest["Status"] == "Success"
].copy()

if PILOT_PATIENTS is not None:

    manifest = manifest[
        manifest["Patient_ID"].isin(PILOT_PATIENTS)
    ].copy()

if manifest.empty:

    raise ValueError(
        "No recordings selected for processing."
    )

if not manifest["Recording_ID"].is_unique:

    raise ValueError(
        "Duplicate recording IDs in manifest."
    )

print("\nSelected recordings:", len(manifest))

print(
    "Selected patients:",
    manifest["Subject_Group"].nunique()
)


# ==========================================
# 3. CREATE A CLEAN WORKSPACE
# ==========================================

# Preserve earlier runs instead of mixing
# new outputs with stale outputs.

if workspace.exists():

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    archive = base / (
        f"batch_workspace_archive_{timestamp}"
    )

    workspace.rename(archive)

    print("\nPrevious workspace archived:")
    print(archive)

batch_raw.mkdir(parents=True)
logs_dir.mkdir(parents=True)
results_dir.mkdir(parents=True)

for script in SCRIPTS:

    shutil.copy2(
        SCRIPT_PATHS[script],
        workspace / script
    )

print("\nBatch workspace created.")


# ==========================================
# 4. NORMALIZE CHANNEL NAMES
# ==========================================

def normalize_channel_name(name):

    name = name.strip().upper()

    name = re.sub(r"\s+", "", name)

    # Remove MNE duplicate-channel suffixes.

    name = re.sub(r"-\d+$", "", name)

    return name


# ==========================================
# 5. INSPECT CHANNEL COMPATIBILITY
# ==========================================

def inspect_recording(path):

    raw = mne.io.read_raw_edf(
        path,
        preload=False,
        verbose=False
    )

    try:

        fs = float(raw.info["sfreq"])

        channel_map = {}

        for name in raw.ch_names:

            normalized = normalize_channel_name(name)

            channel_map.setdefault(
                normalized, []
            ).append(name)

        missing = [
            name for name in STANDARD_CHANNELS
            if name not in channel_map
        ]

        duplicates = [
            name for name in STANDARD_CHANNELS
            if len(channel_map.get(name, [])) > 1
        ]

        reasons = []

        if fs != EXPECTED_FS:

            reasons.append(
                f"Unexpected sampling frequency: {fs}"
            )

        if missing:

            reasons.append(
                "Missing channels: " + ", ".join(missing)
            )

        # Check whether duplicate required channels
        # contain equivalent signals.

        conflicting_duplicates = []

        for name in duplicates:

            original_names = channel_map[name]

            first = raw.get_data(
                picks=[original_names[0]]
            )

            for other_name in original_names[1:]:

                other = raw.get_data(
                    picks=[other_name]
                )

                if not np.allclose(
                    first,
                    other,
                    rtol=1e-5,
                    atol=1e-9
                ):

                    conflicting_duplicates.append(name)
                    break

        if conflicting_duplicates:

            reasons.append(
                "Non-equivalent duplicate channels: "
                + ", ".join(conflicting_duplicates)
            )

        return {
            "Sampling_Frequency": fs,
            "Original_Channels": len(raw.ch_names),
            "Samples": raw.n_times,
            "Missing_Channels": ", ".join(missing),
            "Duplicate_Channels": ", ".join(duplicates),
            "Compatible": len(reasons) == 0,
            "Reason": "; ".join(reasons)
        }

    finally:

        raw.close()


# ==========================================
# 6. CHECK ALL SELECTED RECORDINGS
# ==========================================

compatible_rows = []
inspection_rows = []

for row in manifest.to_dict("records"):

    source = base / row["File_Path"]

    print("\nInspecting:", row["Filename"])

    try:

        if not source.is_file():

            raise FileNotFoundError(source)

        info = inspect_recording(source)

        if info["Samples"] != int(row["Samples"]):

            info["Compatible"] = False

            info["Reason"] += (
                "; Sample count differs from manifest"
            )

        inspection_rows.append({
            "Patient_ID": row["Patient_ID"],
            "Recording_ID": row["Recording_ID"],
            **info
        })

        if info["Compatible"]:

            compatible_rows.append(row)

            print("Compatible recording.")

        else:

            print("Excluded:", info["Reason"])

    except Exception as error:

        inspection_rows.append({
            "Patient_ID": row["Patient_ID"],
            "Recording_ID": row["Recording_ID"],
            "Compatible": False,
            "Reason": str(error)
        })

        print("Inspection failed:", error)

inspection = pd.DataFrame(inspection_rows)

inspection.to_csv(
    results_dir / "channel_compatibility.csv",
    index=False
)

compatible = pd.DataFrame(compatible_rows)

if compatible.empty:

    raise RuntimeError(
        "No compatible EEG recordings found."
    )

print("\nCompatibility inspection completed.")

print("Compatible recordings:", len(compatible))

print(
    "Excluded recordings:",
    len(manifest) - len(compatible)
)


# ==========================================
# 7. CHECK AVAILABLE STORAGE
# ==========================================

# Processed EEG arrays will contain
# 18 channels of float32 values.

estimated_processed_bytes = (
    int(compatible["Samples"].sum())
    * len(STANDARD_CHANNELS)
    * 4
)

raw_bytes = sum(
    (base / path).stat().st_size
    for path in compatible["File_Path"]
)

# Conservative allowance for copied EDF files,
# processed arrays, CSV files and temporary data.

estimated_required_bytes = (
    raw_bytes
    + 2 * estimated_processed_bytes
    + 2 * 1024**3
)

free_bytes = shutil.disk_usage(workspace).free

print(
    "\nEstimated storage requirement:",
    round(estimated_required_bytes / 1024**3, 2),
    "GiB"
)

print(
    "Available storage:",
    round(free_bytes / 1024**3, 2),
    "GiB"
)

if free_bytes < estimated_required_bytes:

    raise RuntimeError(
        "Insufficient estimated disk space."
    )


# ==========================================
# 8. PREPARE SELECTED RAW FILES
# ==========================================

def stage_file(source, destination):

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Use a hard link when supported.
    # This avoids duplicating large EDF files.
    # Fall back to copying when necessary.

    try:

        os.link(source, destination)

    except OSError:

        shutil.copy2(source, destination)


for row in compatible.to_dict("records"):

    patient = row["Patient_ID"]

    source = base / row["File_Path"]

    destination = (
        batch_raw / patient / row["Filename"]
    )

    stage_file(source, destination)

    print("Prepared:", row["Filename"])


# Copy the corresponding patient summary files.

for patient in compatible["Patient_ID"].unique():

    summary_name = f"{patient}-summary.txt"

    matches = list(
        raw_dir.rglob(summary_name)
    )

    if len(matches) != 1:

        raise RuntimeError(
            f"Expected one summary for {patient}; "
            f"found {len(matches)}."
        )

    destination = (
        batch_raw / patient / summary_name
    )

    shutil.copy2(matches[0], destination)

compatible.to_csv(
    results_dir / "selected_recordings.csv",
    index=False
)

print("\nRaw dataset preparation completed.")


# ==========================================
# 9. EXPECTED OUTPUT FILES
# ==========================================

data = workspace / "data"

features = data / "features" / config_name

final_dir = data / "final_dataset" / config_name

STAGES = [

    (
        SCRIPTS[0],
        "EEG preprocessing",
        [
            data / "processed" / "dataset_index.csv"
        ]
    ),

    (
        SCRIPTS[1],
        "Annotation extraction",
        [
            data / "annotations" / "annotations.json",
            data / "annotations" / "seizure_intervals.csv"
        ]
    ),

    (
        SCRIPTS[2],
        "EEG segmentation",
        [
            data / "segmentation" / config_name
            / "window_index.csv"
        ]
    ),

    (
        SCRIPTS[3],
        "Window labelling",
        [
            data / "labelled" / config_name
            / "labelled_windows.csv"
        ]
    ),

    (
        SCRIPTS[4],
        "Time-domain features",
        [
            features / "time_domain_features.csv",
            features / "time_domain_metadata.json"
        ]
    ),

    (
        SCRIPTS[5],
        "Frequency-domain features",
        [
            features / "frequency_domain_features.csv",
            features / "frequency_domain_metadata.json"
        ]
    ),

    (
        SCRIPTS[6],
        "Final dataset construction",
        [
            final_dir / "X.npy",
            final_dir / "y.npy",
            final_dir / "groups.npy",
            final_dir / "feature_names.json",
            final_dir / "sample_metadata.csv",
            final_dir / "dataset_metadata.json",
            final_dir / "combined_features_all.csv"
        ]
    )
]


# ==========================================
# 10. PREPARE SUBPROCESS ENVIRONMENT
# ==========================================

environment = os.environ.copy()

# Disable interactive plot windows.
# Existing scripts will still save figures.

environment["MPLBACKEND"] = "Agg"

# Display output without buffering.

environment["PYTHONUNBUFFERED"] = "1"

environment["PYTHONIOENCODING"] = "utf-8"

stage_reports = []


# ==========================================
# 11. EXECUTE A PROCESSING STAGE
# ==========================================

def run_stage(script, description, outputs):

    print("\n" + "=" * 60)
    print("RUNNING:", description)
    print("=" * 60)

    started = datetime.now()

    timer = perf_counter()

    log_path = logs_dir / (
        Path(script).stem + ".log"
    )

    returncode = None
    status = "Failed"
    reason = ""

    try:

        command = [
            sys.executable,
            "-u",
            str(workspace / script)
        ]

        with open(
            log_path,
            "w",
            encoding="utf-8"
        ) as log:

            log.write(
                f"Stage: {description}\n"
                f"Started: {started}\n\n"
            )

            log.flush()

            with subprocess.Popen(
                command,
                cwd=workspace,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            ) as process:

                for line in process.stdout:

                    print(line, end="")

                    log.write(line)

                    log.flush()

                returncode = process.wait()

        if returncode != 0:

            raise subprocess.CalledProcessError(
                returncode,
                command
            )

        for output in outputs:

            if (
                not output.is_file()
                or output.stat().st_size == 0
            ):

                raise RuntimeError(
                    f"Missing or empty output: {output}"
                )

        status = "Success"

    except Exception as error:

        reason = str(error)

        print("\nStage failed:", reason)

    finally:

        elapsed = perf_counter() - timer

        stage_reports.append({

            "Script": script,

            "Description": description,

            "Start_Time": started.isoformat(),

            "End_Time": datetime.now().isoformat(),

            "Execution_Time_Seconds": elapsed,

            "Return_Code": returncode,

            "Status": status,

            "Reason": reason,

            "Log_File": str(
                log_path.relative_to(workspace)
            )
        })

        pd.DataFrame(stage_reports).to_csv(
            results_dir / "pipeline_execution_report.csv",
            index=False
        )

    if status != "Success":

        raise RuntimeError(
            f"Pipeline stopped at {script}. "
            f"Inspect {log_path}"
        )

    print(
        f"\nStage completed in {elapsed:.2f} seconds."
    )


# ==========================================
# 12. RUN ALL PROCESSING STAGES
# ==========================================

for script, description, outputs in STAGES:

    run_stage(
        script,
        description,
        outputs
    )

    # Review recording-level preprocessing failures.

    if script == SCRIPTS[0]:

        processed_index = pd.read_csv(
            data / "processed" / "dataset_index.csv"
        )

        successful = processed_index[
            processed_index["Status"] == "Success"
        ]

        selected_ids = set(
            compatible["Recording_ID"]
        )

        processed_ids = set(
            successful["Recording_ID"]
        )

        if not processed_ids:

            raise RuntimeError(
                "No recordings successfully processed."
            )

        if not processed_ids.issubset(selected_ids):

            raise RuntimeError(
                "Unexpected recordings in processed dataset."
            )

        missing_ids = selected_ids - processed_ids

        pd.DataFrame({
            "Recording_ID": sorted(missing_ids)
        }).to_csv(
            results_dir / "preprocessing_exclusions.csv",
            index=False
        )

        print(
            "\nSuccessfully processed recordings:",
            len(processed_ids)
        )

        print(
            "Preprocessing exclusions:",
            len(missing_ids)
        )


# ==========================================
# 13. LOAD THE FINAL DATASET
# ==========================================

X = np.load(
    final_dir / "X.npy",
    allow_pickle=False
)

y = np.load(
    final_dir / "y.npy",
    allow_pickle=False
)

groups = np.load(
    final_dir / "groups.npy",
    allow_pickle=False
)

sample_metadata = pd.read_csv(
    final_dir / "sample_metadata.csv"
)

all_windows = pd.read_csv(
    final_dir / "combined_features_all.csv"
)

with open(
    final_dir / "feature_names.json",
    encoding="utf-8"
) as file:

    feature_names = json.load(file)


# ==========================================
# 14. VERIFY FINAL FEATURE MATRIX
# ==========================================

if X.ndim != 2:

    raise ValueError(
        "Feature matrix must be two-dimensional."
    )

if X.shape[1] != EXPECTED_FEATURES:

    raise ValueError(
        f"Expected {EXPECTED_FEATURES} features."
    )

if y.ndim != 1 or groups.ndim != 1:

    raise ValueError(
        "Labels and groups must be one-dimensional."
    )

if not (
    len(X) == len(y)
    == len(groups)
    == len(sample_metadata)
):

    raise ValueError(
        "Dataset row counts do not match."
    )

if not np.isfinite(X).all():

    raise ValueError(
        "Invalid feature values detected."
    )

if not np.isin(y, [0, 1]).all():

    raise ValueError(
        "Invalid binary labels."
    )

if len(feature_names) != X.shape[1]:

    raise ValueError(
        "Feature name count mismatch."
    )

if len(set(feature_names)) != len(feature_names):

    raise ValueError(
        "Duplicate feature names."
    )

if not np.array_equal(
    y,
    sample_metadata["Label"].to_numpy()
):

    raise ValueError(
        "Label alignment verification failed."
    )

if not np.array_equal(
    groups,
    sample_metadata["Subject_Group"].to_numpy(dtype=str)
):

    raise ValueError(
        "Patient group alignment failed."
    )

if not sample_metadata["Window_ID"].is_unique:

    raise ValueError(
        "Duplicate window IDs."
    )

if set(all_windows["Recording_ID"]) != processed_ids:

    raise ValueError(
        "Some processed recordings are missing "
        "from the final dataset."
    )

if not all_windows["Window_ID"].is_unique:

    raise ValueError(
        "Duplicate IDs in complete dataset."
    )

# Verify the saved matrix against its CSV source.

binary_windows = all_windows[
    all_windows["Label_Strict"].isin([0, 1])
].set_index("Window_ID")

aligned = binary_windows.loc[
    sample_metadata["Window_ID"]
]

if not np.allclose(
    X,
    aligned[feature_names].to_numpy(dtype=float),
    rtol=1e-10,
    atol=1e-12
):

    raise ValueError(
        "Feature matrix alignment failed."
    )

print("\nFinal numerical dataset verification passed.")


# ==========================================
# 15. PATIENT-WISE CLASS DISTRIBUTION
# ==========================================

distribution = pd.crosstab(

    sample_metadata["Subject_Group"],

    sample_metadata["Label"]

).reindex(columns=[0, 1], fill_value=0)

distribution.columns = [
    "Nonseizure_Windows",
    "Seizure_Windows"
]

distribution["Total_Windows"] = (
    distribution.sum(axis=1)
)

distribution.to_csv(
    results_dir / "final_patient_distribution.csv"
)

negative_count = int(np.sum(y == 0))

positive_count = int(np.sum(y == 1))

subject_count = len(np.unique(groups))

positive_subject_count = len(
    np.unique(groups[y == 1])
)

negative_subject_count = len(
    np.unique(groups[y == 0])
)

imbalance_ratio = (

    max(negative_count, positive_count)
    / min(negative_count, positive_count)

    if min(negative_count, positive_count) > 0

    else None
)


# ==========================================
# 16. DATASET READINESS REVIEW
# ==========================================

warnings = []

if subject_count < 3:

    warnings.append(
        "Insufficient independent patients "
        "for three-way patient splitting."
    )

if positive_subject_count < 3:

    warnings.append(
        "Insufficient seizure-positive patients "
        "for three-way patient splitting."
    )

if negative_subject_count < 3:

    warnings.append(
        "Insufficient patients with negative windows."
    )

if len(manifest) != len(compatible):

    warnings.append(
        "Some recordings failed channel inspection."
    )

if len(compatible) != len(processed_ids):

    warnings.append(
        "Some compatible recordings failed preprocessing."
    )

if PILOT_PATIENTS is not None:

    warnings.append(
        "This is a pilot run, not the complete dataset."
    )


# ==========================================
# 17. SAVE FINAL BATCH SUMMARY
# ==========================================

total_time = perf_counter() - pipeline_start

summary = {

    "configuration": config_name,

    "pilot_patients": PILOT_PATIENTS,

    "selected_recordings": len(manifest),

    "compatible_recordings": len(compatible),

    "processed_recordings": len(processed_ids),

    "subject_groups": subject_count,

    "seizure_positive_subjects": positive_subject_count,

    "nonseizure_subjects": negative_subject_count,

    "total_windows": len(all_windows),

    "binary_windows": len(X),

    "mixed_windows": int(
        (all_windows["Label_Strict"] == -1).sum()
    ),

    "features_per_window": X.shape[1],

    "X_shape": list(X.shape),

    "y_shape": list(y.shape),

    "nonseizure_windows": negative_count,

    "seizure_windows": positive_count,

    "imbalance_ratio": imbalance_ratio,

    "feature_scaling_applied": False,

    "class_balancing_applied": False,

    "patient_split_applied": False,

    "execution_time_seconds": total_time,

    "warnings": warnings
}

with open(
    results_dir / "batch_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        allow_nan=False
    )


# ==========================================
# 18. FINAL CONSOLE OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("BATCH PROCESSING SUMMARY")
print("=" * 60)

print("Selected recordings:", len(manifest))

print("Compatible recordings:", len(compatible))

print("Processed recordings:", len(processed_ids))

print("Independent patients:", subject_count)

print("Seizure-positive patients:", positive_subject_count)

print("Total windows:", len(all_windows))

print("Binary windows:", len(X))

print("Non-seizure windows:", negative_count)

print("Seizure windows:", positive_count)

print("Features per window:", X.shape[1])

print("X shape:", X.shape)

print("y shape:", y.shape)

print("Imbalance ratio:", imbalance_ratio)

print("\nPatient distribution:")

print(distribution)

print("\nWarnings:")

for warning in warnings:

    print("-", warning)

print(
    "\nTotal execution time:",
    round(total_time / 60, 2),
    "minutes"
)

print("\nFinal dataset location:")

print(final_dir)

print("\nExecution logs:")

print(logs_dir)

print("\nBATCH PROCESSING COMPLETED!")
