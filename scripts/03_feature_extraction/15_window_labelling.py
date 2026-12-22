
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==========================================


script_dir = Path(__file__).resolve().parent

if script_dir.name == "batch_workspace":
    base = script_dir
else:
    base = script_dir.parents[1]


WINDOW_SECONDS = 5
OVERLAP_PERCENT = 0
EDGE_MARGIN_SECONDS = 10

CUSTOM_THRESHOLD = 0.75

config_name = (
    f"window_{WINDOW_SECONDS:g}s"
    f"_overlap_{OVERLAP_PERCENT:g}"
    f"_edge_{EDGE_MARGIN_SECONDS:g}s"
)

annotation_path = (
    base / "data" / "annotations"
    / "annotations.json"
)

window_path = (
    base / "data" / "segmentation"
    / config_name / "window_index.csv"
)

output_dir = (
    base / "data" / "labelled"
    / config_name
)

results_dir = (
    base / "results" / "labelling"
    / config_name
)

output_dir.mkdir(
    parents=True, exist_ok=True
)

results_dir.mkdir(
    parents=True, exist_ok=True
)

if not 0 < CUSTOM_THRESHOLD <= 1:
    raise ValueError(
        "Threshold must be greater than 0 "
        "and at most 1."
    )


# ==========================================
# 2. LOAD INPUT FILES
# ==========================================

if not annotation_path.exists():
    raise FileNotFoundError(
        "Run 13_parse_annotations.py first."
    )

if not window_path.exists():
    raise FileNotFoundError(
        "Run 14_eeg_segmentation.py "
        "with the selected configuration."
    )

with open(
    annotation_path,
    "r",
    encoding="utf-8"
) as file:

    annotations = json.load(file)

windows_df = pd.read_csv(window_path)

if windows_df.empty:
    raise ValueError("Window index is empty.")

required_columns = [
    "Window_ID",
    "Local_Window_ID",
    "Patient_ID",
    "Subject_Group",
    "Recording_ID",
    "NPY_Path",
    "Start_Sample",
    "End_Sample",
    "Start_Seconds",
    "End_Seconds",
    "Window_Samples",
    "Sampling_Frequency"
]

missing = [
    col for col in required_columns
    if col not in windows_df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

if not windows_df["Window_ID"].is_unique:
    raise ValueError(
        "Duplicate window IDs found."
    )

print("=" * 60)
print("EEG WINDOW LABELLING PIPELINE")
print("=" * 60)

print("Total windows:", len(windows_df))
print("Configuration:", config_name)
print("Custom threshold:", CUSTOM_THRESHOLD)


# ==========================================
# 3. INTERVAL INTERSECTION FUNCTION
# ==========================================

def calculate_intersection(
    window_start,
    window_end,
    seizure_start,
    seizure_end
):

    intersection_start = max(
        window_start,
        seizure_start
    )

    intersection_end = min(
        window_end,
        seizure_end
    )

    return max(
        0,
        intersection_end - intersection_start
    )


# ==========================================
# 4. MERGE OVERLAPPING SEIZURE INTERVALS
# ==========================================

def merge_intervals(intervals):

    if not intervals:
        return []

    intervals = sorted(intervals)

    merged = [list(intervals[0])]

    for start, end in intervals[1:]:

        previous_end = merged[-1][1]

        if start <= previous_end:

            merged[-1][1] = max(
                previous_end,
                end
            )

        else:

            merged.append([start, end])

    return [
        tuple(interval)
        for interval in merged
    ]


# ==========================================
# 5. BASIC MATHEMATICAL UNIT TESTS
# ==========================================

assert calculate_intersection(
    0, 10, 20, 30
) == 0

assert calculate_intersection(
    0, 10, 10, 20
) == 0

assert calculate_intersection(
    0, 10, 5, 20
) == 5

assert calculate_intersection(
    5, 10, 0, 20
) == 5

assert calculate_intersection(
    0, 20, 5, 10
) == 5

assert merge_intervals(
    [(10, 20), (15, 30), (40, 50)]
) == [(10, 30), (40, 50)]

print("\nInterval mathematics tests passed.")


# ==========================================
# 6. PREPARE SEIZURE SAMPLE INTERVALS
# ==========================================

seizure_intervals = {}

recording_metadata = {}

for recording_id, metadata in annotations.items():

    fs = float(
        metadata["sampling_frequency"]
    )

    n_samples = int(
        metadata["number_of_samples"]
    )

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(
            f"Invalid sampling rate: {recording_id}"
        )

    if n_samples <= 0:
        raise ValueError(
            f"Invalid sample count: {recording_id}"
        )

    # Never assume missing annotations
    # mean that a recording has no seizures.

    if "seizures" not in metadata:

        raise ValueError(
            f"Missing seizure annotations: "
            f"{recording_id}"
        )

    seizures = metadata["seizures"]

    if not isinstance(seizures, list):

        raise ValueError(
            f"Invalid seizure list: {recording_id}"
        )

    intervals = []

    for seizure in seizures:

        start_seconds = float(
            seizure["start_seconds"]
        )

        end_seconds = float(
            seizure["end_seconds"]
        )

        if not (
            np.isfinite(start_seconds)
            and np.isfinite(end_seconds)
        ):

            raise ValueError(
                "Non-finite seizure timestamps."
            )

        start_sample = int(
            round(start_seconds * fs)
        )

        end_sample = int(
            round(end_seconds * fs)
        )

        if not (
            0 <= start_sample
            < end_sample <= n_samples
        ):

            raise ValueError(
                f"Invalid seizure interval "
                f"in {recording_id}"
            )

        intervals.append(
            (start_sample, end_sample)
        )

    merged = merge_intervals(intervals)

    seizure_intervals[recording_id] = merged

    recording_metadata[recording_id] = {
        "fs": fs,
        "n_samples": n_samples
    }

    print("\nRecording:", recording_id)

    print(
        "Annotated seizures:",
        len(seizures)
    )

    print(
        "Seizure sample intervals:",
        merged
    )


# ==========================================
# 7. CALCULATE SEIZURE OVERLAP
# ==========================================

def calculate_seizure_overlap(
    window_start,
    window_end,
    intervals
):

    total_overlap = 0

    for seizure_start, seizure_end in intervals:

        overlap = calculate_intersection(
            window_start,
            window_end,
            seizure_start,
            seizure_end
        )

        total_overlap += overlap

    window_length = (
        window_end - window_start
    )

    if not 0 <= total_overlap <= window_length:

        raise ValueError(
            "Invalid seizure overlap."
        )

    return total_overlap


# ==========================================
# 8. GENERATE DIFFERENT LABELS
# ==========================================

def generate_labels(
    overlap_samples,
    window_samples,
    threshold
):

    ratio = (
        overlap_samples / window_samples
    )

    # Strict labelling.

    if overlap_samples == 0:

        strict_label = 0
        window_type = "Non-seizure"

    elif overlap_samples == window_samples:

        strict_label = 1
        window_type = "Seizure"

    else:

        strict_label = -1
        window_type = "Mixed"

    # Alternative strategies.

    any_overlap_label = int(
        overlap_samples > 0
    )

    majority_label = int(
        ratio >= 0.5
    )

    threshold_label = int(
        ratio >= threshold
    )

    soft_label = ratio

    return {
        "Window_Type": window_type,
        "Label_Strict": strict_label,
        "Label_Any_Overlap": any_overlap_label,
        "Label_Majority": majority_label,
        "Label_Threshold": threshold_label,
        "Label_Soft": soft_label
    }


# Test our labelling function.

assert generate_labels(
    0, 1280, 0.75
)["Label_Strict"] == 0

assert generate_labels(
    1280, 1280, 0.75
)["Label_Strict"] == 1

assert generate_labels(
    1024, 1280, 0.75
)["Label_Strict"] == -1

assert generate_labels(
    1024, 1280, 0.75
)["Label_Majority"] == 1

print("\nLabelling tests passed.")


# ==========================================
# 9. LABEL EVERY EEG WINDOW
# ==========================================

labelled_rows = []

for row in windows_df.to_dict("records"):

    recording_id = row["Recording_ID"]

    if recording_id not in seizure_intervals:

        raise ValueError(
            f"No annotations for {recording_id}"
        )

    fs = float(
        row["Sampling_Frequency"]
    )

    metadata = recording_metadata[
        recording_id
    ]

    if fs != metadata["fs"]:

        raise ValueError(
            "Sampling frequency mismatch."
        )

    start = int(row["Start_Sample"])

    end = int(row["End_Sample"])

    window_samples = end - start

    if not (
        0 <= start < end
        <= metadata["n_samples"]
    ):

        raise ValueError(
            "Window outside recording."
        )

    if window_samples != int(
        row["Window_Samples"]
    ):

        raise ValueError(
            "Window length mismatch."
        )

    if window_samples != round(
        WINDOW_SECONDS * fs
    ):

        raise ValueError(
            "Unexpected window duration."
        )

    intervals = seizure_intervals[
        recording_id
    ]

    overlap_samples = calculate_seizure_overlap(
        start,
        end,
        intervals
    )

    overlap_ratio = (
        overlap_samples / window_samples
    )

    labels = generate_labels(
        overlap_samples,
        window_samples,
        CUSTOM_THRESHOLD
    )

    row.update({

        "Seizure_Overlap_Samples":
            overlap_samples,

        "Seizure_Overlap_Seconds":
            overlap_samples / fs,

        "Seizure_Overlap_Ratio":
            overlap_ratio,

        "Seizure_Overlap_Percent":
            100 * overlap_ratio,

        "Nonseizure_Samples":
            window_samples - overlap_samples,

        "Is_Mixed":
            0 < overlap_samples < window_samples
    })

    row.update(labels)

    labelled_rows.append(row)

labelled_df = pd.DataFrame(
    labelled_rows
)

if len(labelled_df) != len(windows_df):

    raise ValueError(
        "Window count changed during labelling."
    )

if not labelled_df[
    "Seizure_Overlap_Ratio"
].between(0, 1).all():

    raise ValueError(
        "Invalid overlap ratios."
    )


# ==========================================
# 10. CREATE STRICT BINARY DATASET
# ==========================================

binary_df = labelled_df[

    labelled_df["Label_Strict"].isin([0, 1])

].copy()

# Main target column for future training.

binary_df["Label"] = (
    binary_df["Label_Strict"].astype(int)
)

mixed_df = labelled_df[

    labelled_df["Label_Strict"] == -1

].copy()

n_negative = int(
    (binary_df["Label"] == 0).sum()
)

n_positive = int(
    (binary_df["Label"] == 1).sum()
)

n_mixed = len(mixed_df)

n_binary = len(binary_df)

if n_binary + n_mixed != len(labelled_df):

    raise ValueError(
        "Dataset count verification failed."
    )


# ==========================================
# 11. PER-RECORDING CLASS DISTRIBUTION
# ==========================================

recording_summary = []

for recording_id, group in labelled_df.groupby(
    "Recording_ID"
):

    negative = int(
        (group["Label_Strict"] == 0).sum()
    )

    positive = int(
        (group["Label_Strict"] == 1).sum()
    )

    mixed = int(
        (group["Label_Strict"] == -1).sum()
    )

    recording_summary.append({

        "Recording_ID": recording_id,

        "Total_Windows": len(group),

        "Nonseizure_Windows": negative,

        "Seizure_Windows": positive,

        "Mixed_Windows": mixed,

        "Binary_Windows": negative + positive,

        "Positive_Percent":
            100 * positive / len(group)
    })

recording_summary_df = pd.DataFrame(
    recording_summary
)


# ==========================================
# 12. COMPARE LABELLING STRATEGIES
# ==========================================

strategies = {

    "Strict": "Label_Strict",

    "Any Overlap": "Label_Any_Overlap",

    "Majority": "Label_Majority",

    f"Threshold {CUSTOM_THRESHOLD:g}":
        "Label_Threshold"
}

strategy_rows = []

for name, column in strategies.items():

    negative = int(
        (labelled_df[column] == 0).sum()
    )

    positive = int(
        (labelled_df[column] == 1).sum()
    )

    excluded = int(
        (labelled_df[column] == -1).sum()
    )

    strategy_rows.append({

        "Strategy": name,

        "Nonseizure_Windows": negative,

        "Seizure_Windows": positive,

        "Excluded_Windows": excluded,

        "Binary_Windows": negative + positive,

        "Imbalance_Ratio": (
            negative / positive
            if positive > 0
            else np.nan
        )
    })

strategy_df = pd.DataFrame(
    strategy_rows
)


# ==========================================
# 13. CLASS IMBALANCE ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("STRICT CLASS DISTRIBUTION")
print("=" * 60)

print("Total windows:", len(labelled_df))

print("Non-seizure:", n_negative)

print("Seizure:", n_positive)

print("Mixed:", n_mixed)

print("Binary windows:", n_binary)

imbalance_ratio = None

majority_accuracy = None

balanced_weights = None

if n_positive > 0 and n_negative > 0:

    imbalance_ratio = (
        max(n_negative, n_positive)
        / min(n_negative, n_positive)
    )

    majority_accuracy = (
        max(n_negative, n_positive)
        / n_binary
    )

    weight_0 = (
        n_binary / (2 * n_negative)
    )

    weight_1 = (
        n_binary / (2 * n_positive)
    )

    balanced_weights = {
        "0": weight_0,
        "1": weight_1
    }

    print(
        f"Imbalance ratio: "
        f"{imbalance_ratio:.2f}:1"
    )

    print(
        f"Majority-class baseline accuracy: "
        f"{majority_accuracy * 100:.2f}%"
    )

    print("\nIllustrative class weights:")

    print(f"Class 0: {weight_0:.4f}")

    print(f"Class 1: {weight_1:.4f}")

    print(
        "These weights are for analysis only. "
        "Recalculate using training data."
    )

else:

    print(
        "Warning: Both binary classes "
        "are not represented."
    )


# ==========================================
# 14. SAVE LABELLED DATASETS
# ==========================================

labelled_df.to_csv(

    output_dir / "labelled_windows.csv",

    index=False
)

binary_df.to_csv(

    output_dir / "binary_windows.csv",

    index=False
)

mixed_df.to_csv(

    output_dir / "mixed_windows.csv",

    index=False
)

recording_summary_df.to_csv(

    output_dir / "recording_label_summary.csv",

    index=False
)

strategy_df.to_csv(

    output_dir / "labelling_strategy_comparison.csv",

    index=False
)

summary = {

    "configuration": config_name,

    "baseline_strategy": "strict",

    "custom_threshold": CUSTOM_THRESHOLD,

    "total_windows": len(labelled_df),

    "nonseizure_windows": n_negative,

    "seizure_windows": n_positive,

    "mixed_windows": n_mixed,

    "binary_windows": n_binary,

    "imbalance_ratio": imbalance_ratio,

    "majority_baseline_accuracy":
        majority_accuracy,

    "illustrative_class_weights":
        balanced_weights,

    "class_weights_for_training": False,

    "interval_convention":
        "start_inclusive_end_exclusive"
}

with open(

    output_dir / "labelling_summary.json",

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
# 15. VISUALIZE CLASS IMBALANCE
# ==========================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

class_names = [
    "Non-seizure",
    "Seizure",
    "Mixed"
]

counts = [
    n_negative,
    n_positive,
    n_mixed
]

bars = ax.bar(

    class_names,

    counts,

    color=[
        "steelblue",
        "indianred",
        "orange"
    ]
)

ax.bar_label(bars, padding=4)

ax.set_ylabel("Number of windows")

ax.set_title(
    "Strict EEG Window Class Distribution"
)

ax.set_ylim(
    0, max(counts) * 1.15
)

ax.grid(
    axis="y", alpha=0.3
)

fig.tight_layout()

fig.savefig(

    results_dir / "class_distribution.png",

    dpi=200
)


# ==========================================
# 16. LOG-SCALE CLASS DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

nonzero_classes = [

    (name, count, color)

    for name, count, color in zip(
        class_names,
        counts,
        ["steelblue", "indianred", "orange"]
    )

    if count > 0
]

if nonzero_classes:

    names, values, colors = zip(
        *nonzero_classes
    )

    bars = ax.bar(
        names,
        values,
        color=colors
    )

    ax.set_yscale("log")

    ax.bar_label(
        bars, padding=4
    )

    ax.set_ylabel(
        "Number of windows (log scale)"
    )

    ax.set_title(
        "EEG Class Imbalance"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

fig.tight_layout()

fig.savefig(

    results_dir / "class_distribution_log.png",

    dpi=200
)


# ==========================================
# 17. COMPARE POSITIVE WINDOW COUNTS
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

bars = ax.bar(

    strategy_df["Strategy"],

    strategy_df["Seizure_Windows"],

    color="indianred"
)

ax.bar_label(bars, padding=4)

ax.set_ylabel(
    "Positive seizure windows"
)

ax.set_title(
    "Comparison of Labelling Strategies"
)

ax.grid(
    axis="y",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(

    results_dir / "strategy_comparison.png",

    dpi=200
)


# ==========================================
# 18. VISUALIZE SEIZURE OVERLAP
# ==========================================

positive_overlap_df = labelled_df[

    labelled_df["Seizure_Overlap_Samples"] > 0

]

if not positive_overlap_df.empty:

    recording_id = positive_overlap_df.iloc[0][
        "Recording_ID"
    ]

    first_seizure = seizure_intervals[
        recording_id
    ][0]

    fs = recording_metadata[
        recording_id
    ]["fs"]

    seizure_start = first_seizure[0] / fs

    seizure_end = first_seizure[1] / fs

    nearby = labelled_df[

        (labelled_df["Recording_ID"] == recording_id)

        &

        (
            labelled_df["End_Seconds"]
            > seizure_start - 10
        )

        &

        (
            labelled_df["Start_Seconds"]
            < seizure_end + 10
        )

    ].sort_values("Start_Sample")

    colors = [

        "steelblue" if label == 0

        else "indianred" if label == 1

        else "orange"

        for label in nearby["Label_Strict"]
    ]

    fig, ax = plt.subplots(
        figsize=(14, 5)
    )

    widths = (

        nearby["End_Seconds"]

        - nearby["Start_Seconds"]

    )

    bars = ax.bar(

        nearby["Start_Seconds"],

        nearby["Seizure_Overlap_Percent"],

        width=widths * 0.85,

        align="edge",

        color=colors
    )

    ax.bar_label(

        bars,

        fmt="%.0f%%",

        padding=3,

        fontsize=8
    )

    ax.axvline(

        seizure_start,

        color="red",

        linestyle="--",

        label="Seizure onset"
    )

    ax.axvline(

        seizure_end,

        color="black",

        linestyle="--",

        label="Seizure termination"
    )

    ax.axhline(

        50,

        color="gray",

        linestyle=":",

        label="Majority threshold"
    )

    ax.set_xlabel(
        "Recording time (seconds)"
    )

    ax.set_ylabel(
        "Seizure overlap (%)"
    )

    ax.set_ylim(0, 115)

    ax.set_title(
        f"Window Labelling - {recording_id}"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        results_dir / "seizure_overlap.png",

        dpi=200
    )


# ==========================================
# 19. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("PER-RECORDING SUMMARY")
print("=" * 60)

print(
    recording_summary_df.to_string(
        index=False
    )
)

print("\nLABELLING STRATEGY COMPARISON")

print(
    strategy_df.round(3).to_string(
        index=False
    )
)

print("\nMIXED WINDOWS")

print(

    mixed_df[

        [
            "Recording_ID",
            "Start_Seconds",
            "End_Seconds",
            "Seizure_Overlap_Percent",
            "Label_Strict",
            "Label_Majority"
        ]

    ].to_string(index=False)
)

print("\nLabelled datasets saved to:")

print(output_dir)

print("\nPlots saved to:")

print(results_dir)

print("\nEEG window labelling completed!")

plt.show()
