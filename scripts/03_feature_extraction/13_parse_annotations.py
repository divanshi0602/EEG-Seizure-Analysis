
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================


script_dir = Path(__file__).resolve().parent

if script_dir.name == "batch_workspace":
    base = script_dir
else:
    base = script_dir.parents[1]


raw_dir = base / "data" / "raw"

processed_dir = base / "data" / "processed"

annotation_dir = base / "data" / "annotations"

results_dir = base / "results" / "annotations"

annotation_dir.mkdir(parents=True, exist_ok=True)

results_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD PROCESSED DATASET INDEX
# ==========================================

index_path = processed_dir / "dataset_index.csv"

if not index_path.exists():

    raise FileNotFoundError(
        "Run 12_save_processed_eeg.py first."
    )

dataset_index = pd.read_csv(index_path)

dataset_index = dataset_index[
    dataset_index["Status"] == "Success"
].copy()

if dataset_index.empty:

    raise ValueError(
        "No successfully processed recordings found."
    )

print("=" * 55)

print("AUTOMATIC SEIZURE ANNOTATION EXTRACTION")

print("=" * 55)

print(
    "\nProcessed recordings:",
    len(dataset_index)
)


# ==========================================
# 3. FIND PATIENT SUMMARY FILES
# ==========================================

summary_files = sorted(
    raw_dir.rglob("*-summary.txt")
)

if not summary_files:

    raise FileNotFoundError(
        "No patient summary files found in data/raw."
    )

print("\nSummary files found:", len(summary_files))

for file in summary_files:

    print(file.name)


# ==========================================
# 4. PARSE ONE SUMMARY FILE
# ==========================================

def parse_summary_file(summary_path):

    text = summary_path.read_text(
        encoding="utf-8",
        errors="replace"

    )


    # Correct known annotation numbering typo in CHB-MIT.
    # Preserve the original seizure timings.

    if summary_path.name == "chb09-summary.txt":

        incorrect = "Seizure 1 End Time: 9267 seconds"
        corrected = "Seizure 2 End Time: 9267 seconds"

        if incorrect in text:

            text = text.replace(
                incorrect,
                corrected,
                1
            )

            print(
                "Annotation correction applied: "
                "chb09_08.edf, seizure 2 end number."
            )


    # Divide the summary into recording blocks.
    blocks = re.split(
        r"(?im)^\s*File Name:\s*",
        text
    )

    records = {}

    # Ignore text before the first filename.
    for block in blocks[1:]:

        lines = block.strip().splitlines()

        if not lines:
            continue

        filename = lines[0].strip()

        recording_id = Path(filename).stem

        # Extract declared seizure count.
        count_match = re.search(

            r"Number of Seizures in File:\s*(\d+)",

            block,

            flags=re.IGNORECASE
        )

        if count_match is None:

            raise ValueError(
                f"Missing seizure count: {filename}"
            )

        seizure_count = int(
            count_match.group(1)
        )

        # Extract numbered or unnumbered starts.
        starts = re.findall(

            r"Seizure(?:\s+(\d+))?\s+Start Time:"
            r"\s*(\d+)\s*seconds",

            block,

            flags=re.IGNORECASE
        )

        # Extract numbered or unnumbered ends.
        ends = re.findall(

            r"Seizure(?:\s+(\d+))?\s+End Time:"
            r"\s*(\d+)\s*seconds",

            block,

            flags=re.IGNORECASE
        )

        # Verify the declared number of seizures.
        if (
            len(starts) != seizure_count
            or len(ends) != seizure_count
        ):

            raise ValueError(
                f"Annotation count mismatch: {filename}"
            )

        intervals = []

        # Pair seizure start and end times.
        for i, (start, end) in enumerate(
            zip(starts, ends),
            start=1
        ):

            start_number, start_seconds = start

            end_number, end_seconds = end

            # Verify numbered annotations.
            if start_number != end_number:

                raise ValueError(
                    f"Seizure number mismatch: {filename}"
                )

            if start_number and int(start_number) != i:

                raise ValueError(
                    f"Unexpected seizure order: {filename}"
                )

            if seizure_count > 1 and not start_number:

                raise ValueError(
                    f"Unnumbered multiple seizures: {filename}"
                )

            start_seconds = int(start_seconds)

            end_seconds = int(end_seconds)

            if end_seconds <= start_seconds:

                raise ValueError(
                    f"Invalid seizure interval: {filename}"
                )

            intervals.append({

                "seizure_id": i,

                "start_seconds": start_seconds,

                "end_seconds": end_seconds,

                "duration_seconds": (
                    end_seconds - start_seconds
                )
            })

        # Check chronological order and overlap.
        for previous, current in zip(
            intervals,
            intervals[1:]
        ):

            if (
                current["start_seconds"]
                < previous["end_seconds"]
            ):

                raise ValueError(
                    f"Overlapping or unordered seizures: {filename}"
                )

        if recording_id in records:

            raise ValueError(
                f"Duplicate recording: {recording_id}"
            )

        records[recording_id] = {

            "filename": filename,

            "seizure_count": seizure_count,

            "seizures": intervals
        }

    if not records:

        raise ValueError(
            f"No recording entries found: {summary_path.name}"
        )

    return records


# ==========================================
# 5. PARSE ALL SUMMARY FILES
# ==========================================

all_annotations = {}

for summary_path in summary_files:

    records = parse_summary_file(summary_path)

    for recording_id, annotation in records.items():

        if recording_id in all_annotations:

            raise ValueError(
                f"Duplicate annotation: {recording_id}"
            )

        all_annotations[recording_id] = annotation

    print(
        f"\n{summary_path.name}:",
        len(records),
        "recording entries extracted"
    )


# ==========================================
# 6. MATCH ANNOTATIONS TO PROCESSED EEG
# ==========================================

recording_rows = []

seizure_rows = []

structured_annotations = {}

missing_annotations = []

for _, row in dataset_index.iterrows():

    recording_id = row["Recording_ID"]

    patient_id = row["Patient_ID"]

    subject_group = row["Subject_Group"]

    fs = float(row["Sampling_Frequency"])

    n_samples = int(row["Samples"])

    duration = n_samples / fs

    print("\n" + "-" * 55)

    print("Recording:", recording_id)

    # Missing annotation is NOT non-seizure.
    if recording_id not in all_annotations:

        missing_annotations.append(recording_id)

        print("ERROR: Annotation entry missing.")

        continue

    annotation = all_annotations[recording_id]

    seizure_count = annotation["seizure_count"]

    total_seizure_duration = 0

    intervals = []

    for seizure in annotation["seizures"]:

        start = seizure["start_seconds"]

        end = seizure["end_seconds"]

        # Check timestamp bounds.
        if not 0 <= start < end <= duration:

            raise ValueError(
                f"Seizure outside recording: {recording_id}"
            )

        # Convert timestamps to sample indices.
        start_sample = int(round(start * fs))

        end_sample = int(round(end * fs))

        if not 0 <= start_sample < end_sample <= n_samples:

            raise ValueError(
                f"Invalid sample indices: {recording_id}"
            )

        seizure_samples = (
            end_sample - start_sample
        )

        seizure_duration = (
            seizure_samples / fs
        )

        total_seizure_duration += seizure_duration

        interval = {

            "seizure_id": seizure["seizure_id"],

            "start_seconds": start,

            "end_seconds": end,

            "start_sample": start_sample,

            "end_sample": end_sample,

            "duration_seconds": seizure_duration,

            "number_of_samples": seizure_samples
        }

        intervals.append(interval)

        seizure_rows.append({

            "Patient_ID": patient_id,

            "Subject_Group": subject_group,

            "Recording_ID": recording_id,

            "Seizure_ID": seizure["seizure_id"],

            "Start_Seconds": start,

            "End_Seconds": end,

            "Start_Sample": start_sample,

            "End_Sample": end_sample,

            "Duration_Seconds": seizure_duration,

            "Seizure_Samples": seizure_samples
        })

        print(
            f"Seizure {seizure['seizure_id']}: "
            f"{start} to {end} seconds"
        )

    non_seizure_duration = (
        duration - total_seizure_duration
    )

    seizure_percentage = (
        100 * total_seizure_duration / duration
    )

    recording_rows.append({

        "Patient_ID": patient_id,

        "Subject_Group": subject_group,

        "Recording_ID": recording_id,

        "Sampling_Frequency": fs,

        "Total_Samples": n_samples,

        "Duration_Seconds": duration,

        "Seizure_Count": seizure_count,

        "Seizure_Duration_Seconds":
            total_seizure_duration,

        "Non_Seizure_Duration_Seconds":
            non_seizure_duration,

        "Seizure_Percentage":
            seizure_percentage
    })

    structured_annotations[recording_id] = {

        "patient_id": patient_id,

        "subject_group": subject_group,

        "sampling_frequency": fs,

        "number_of_samples": n_samples,

        "duration_seconds": duration,

        "seizure_count": seizure_count,

        "seizures": intervals
    }

    print("Number of seizures:", seizure_count)

    print(
        "Total seizure duration:",
        total_seizure_duration,
        "seconds"
    )

    print(
        "Seizure percentage:",
        round(seizure_percentage, 4)
    )


# ==========================================
# 7. VALIDATE ANNOTATION COVERAGE
# ==========================================

if missing_annotations:

    raise ValueError(
        "Missing annotations for: "
        + ", ".join(missing_annotations)
    )


# ==========================================
# 8. CREATE DATAFRAMES
# ==========================================

recordings_df = pd.DataFrame(recording_rows)

seizure_columns = [

    "Patient_ID",
    "Subject_Group",
    "Recording_ID",
    "Seizure_ID",
    "Start_Seconds",
    "End_Seconds",
    "Start_Sample",
    "End_Sample",
    "Duration_Seconds",
    "Seizure_Samples"
]

seizures_df = pd.DataFrame(

    seizure_rows,

    columns=seizure_columns
)


# ==========================================
# 9. SAVE ANNOTATION FILES
# ==========================================

recordings_df.to_csv(

    annotation_dir / "recording_annotations.csv",

    index=False
)

seizures_df.to_csv(

    annotation_dir / "seizure_intervals.csv",

    index=False
)

with open(

    annotation_dir / "annotations.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        structured_annotations,

        file,

        indent=4
    )


# ==========================================
# 10. CALCULATE DATASET STATISTICS
# ==========================================

total_duration = (
    recordings_df["Duration_Seconds"].sum()
)

total_seizure_duration = (
    recordings_df["Seizure_Duration_Seconds"].sum()
)

total_non_seizure_duration = (
    total_duration - total_seizure_duration
)

total_seizures = (
    recordings_df["Seizure_Count"].sum()
)

seizure_percentage = (
    100 * total_seizure_duration / total_duration
)

print("\n" + "=" * 55)

print("DATASET ANNOTATION SUMMARY")

print("=" * 55)

print("Total recordings:", len(recordings_df))

print("Total seizures:", total_seizures)

print("Total EEG hours:", total_duration / 3600)

print(
    "Total seizure duration:",
    total_seizure_duration,
    "seconds"
)

print(
    "Total non-seizure duration:",
    total_non_seizure_duration,
    "seconds"
)

print(
    "Seizure percentage:",
    round(seizure_percentage, 4)
)

if total_seizure_duration > 0:

    imbalance_ratio = (
        total_non_seizure_duration
        / total_seizure_duration
    )

    print(
        "Class imbalance ratio:",
        round(imbalance_ratio, 2),
        ": 1"
    )

print("\nRECORDING ANNOTATIONS")

print(
    recordings_df.round(4).to_string(index=False)
)

print("\nSEIZURE INTERVALS")

print(
    seizures_df.to_string(index=False)
)


# ==========================================
# 11. PLOT RECORDING TIMELINES
# ==========================================

fig, ax = plt.subplots(

    figsize=(13, max(3, len(recordings_df) * 0.7))
)

for i, (_, row) in enumerate(
    recordings_df.iterrows()
):

    recording_id = row["Recording_ID"]

    duration = row["Duration_Seconds"]

    # Entire recording shown in blue.
    ax.barh(

        i,

        duration,

        color="steelblue",

        height=0.45
    )

    # Annotated seizure intervals shown in red.
    intervals = structured_annotations[
        recording_id
    ]["seizures"]

    for seizure in intervals:

        ax.barh(

            i,

            seizure["duration_seconds"],

            left=seizure["start_seconds"],

            color="red",

            height=0.45
        )

ax.set_yticks(
    np.arange(len(recordings_df))
)

ax.set_yticklabels(
    recordings_df["Recording_ID"]
)

ax.set_xlabel("Recording time (seconds)")

ax.set_title("EEG Recording Seizure Annotations")

ax.invert_yaxis()

ax.grid(axis="x", alpha=0.3)

from matplotlib.patches import Patch

ax.legend(handles=[

    Patch(
        color="steelblue",
        label="Non-seizure"
    ),

    Patch(
        color="red",
        label="Seizure"
    )
])

fig.tight_layout()

fig.savefig(

    results_dir / "seizure_timelines.png",

    dpi=200
)


# ==========================================
# 12. PLOT CLASS DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(figsize=(7, 6))

ax.pie(

    [
        total_non_seizure_duration,
        total_seizure_duration
    ],

    labels=[
        "Non-seizure",
        "Seizure"
    ],

    colors=[
        "steelblue",
        "red"
    ],

    autopct="%1.2f%%",

    startangle=90
)

ax.set_title(
    "EEG Class Distribution by Duration"
)

fig.tight_layout()

fig.savefig(

    results_dir / "class_distribution.png",

    dpi=200
)

print("\nAnnotation files saved to:")

print(annotation_dir)

print("\nAnnotation extraction completed!")

plt.show()
