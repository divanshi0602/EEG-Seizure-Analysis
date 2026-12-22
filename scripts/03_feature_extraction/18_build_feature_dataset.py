
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================


script_dir = Path(__file__).resolve().parent

if script_dir.name == "batch_workspace":
    base = script_dir
else:
    base = script_dir.parents[1]


WINDOW_SECONDS = 5
OVERLAP_PERCENT = 0
EDGE_MARGIN_SECONDS = 10

CORRELATION_THRESHOLD = 0.95

config_name = (
    f"window_{WINDOW_SECONDS:g}s"
    f"_overlap_{OVERLAP_PERCENT:g}"
    f"_edge_{EDGE_MARGIN_SECONDS:g}s"
)

input_dir = (
    base / "data" / "features"
    / config_name
)

output_dir = (
    base / "data" / "final_dataset"
    / config_name
)

results_dir = (
    base / "results"
    / "dataset_quality"
    / config_name
)

output_dir.mkdir(
    parents=True, exist_ok=True
)

results_dir.mkdir(
    parents=True, exist_ok=True
)

start_time = perf_counter()

print("=" * 60)
print("FINAL EEG FEATURE DATASET CONSTRUCTION")
print("=" * 60)


# ==========================================
# 2. LOAD FEATURE DATASETS
# ==========================================

time_path = (
    input_dir / "time_domain_features.csv"
)

frequency_path = (
    input_dir / "frequency_domain_features.csv"
)

time_metadata_path = (
    input_dir / "time_domain_metadata.json"
)

frequency_metadata_path = (
    input_dir / "frequency_domain_metadata.json"
)

required_files = [
    time_path,
    frequency_path,
    time_metadata_path,
    frequency_metadata_path
]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

time_df = pd.read_csv(time_path)

frequency_df = pd.read_csv(frequency_path)

with open(
    time_metadata_path,
    "r",
    encoding="utf-8"
) as file:

    time_metadata = json.load(file)

with open(
    frequency_metadata_path,
    "r",
    encoding="utf-8"
) as file:

    frequency_metadata = json.load(file)

print("\nTime-domain dataset shape:")
print(time_df.shape)

print("\nFrequency-domain dataset shape:")
print(frequency_df.shape)


# ==========================================
# 3. IDENTIFY EEG FEATURE COLUMNS
# ==========================================

def get_feature_columns(metadata, dataframe):

    # Prefer explicitly stored feature names.

    if "feature_columns" in metadata:

        columns = metadata["feature_columns"]

    else:

        # Fallback for metadata without
        # a feature_columns field.

        columns = [
            column
            for column in dataframe.columns
            if "__" in column
        ]

    if not columns:

        raise ValueError(
            "No feature columns identified."
        )

    if len(columns) != len(set(columns)):

        raise ValueError(
            "Duplicate feature names."
        )

    missing = [
        column
        for column in columns
        if column not in dataframe.columns
    ]

    if missing:

        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    return columns


time_columns = get_feature_columns(
    time_metadata,
    time_df
)

frequency_columns = get_feature_columns(
    frequency_metadata,
    frequency_df
)

if len(time_columns) != 234:

    raise ValueError(
        f"Expected 234 time features, "
        f"found {len(time_columns)}."
    )

if len(frequency_columns) != 288:

    raise ValueError(
        f"Expected 288 frequency features, "
        f"found {len(frequency_columns)}."
    )

overlapping_features = (
    set(time_columns)
    & set(frequency_columns)
)

if overlapping_features:

    raise ValueError(
        f"Overlapping feature names: "
        f"{overlapping_features}"
    )

feature_columns = (
    time_columns + frequency_columns
)

assert len(feature_columns) == 522

print("\nTime-domain features:", len(time_columns))

print(
    "Frequency-domain features:",
    len(frequency_columns)
)

print(
    "Combined features:",
    len(feature_columns)
)


# ==========================================
# 4. VERIFY FEATURE CONFIGURATION
# ==========================================

for metadata in [
    time_metadata,
    frequency_metadata
]:

    if "configuration" in metadata:

        if metadata["configuration"] != config_name:

            raise ValueError(
                "Feature configuration mismatch."
            )

    if metadata.get(
        "feature_scaling_applied", False
    ):

        raise ValueError(
            "Expected unscaled features."
        )

    if metadata.get(
        "class_balancing_applied", False
    ):

        raise ValueError(
            "Expected original class distribution."
        )

channels = frequency_metadata["channel_names"]

if len(channels) != 18:

    raise ValueError(
        "Expected 18 standardized channels."
    )

if "channel_names" in time_metadata:

    if time_metadata["channel_names"] != channels:

        raise ValueError(
            "Channel ordering mismatch."
        )

for column in feature_columns:

    channel = column.split("__", 1)[0]

    if channel not in channels:

        raise ValueError(
            f"Unexpected feature name: {column}"
        )

for channel in channels:

    time_count = sum(
        col.startswith(channel + "__")
        for col in time_columns
    )

    frequency_count = sum(
        col.startswith(channel + "__")
        for col in frequency_columns
    )

    if time_count != 13 or frequency_count != 16:

        raise ValueError(
            f"Incorrect feature count for {channel}"
        )


# ==========================================
# 5. VERIFY WINDOW IDENTITIES
# ==========================================

metadata_columns = [

    "Window_ID",
    "Patient_ID",
    "Subject_Group",
    "Recording_ID",
    "NPY_Path",
    "Start_Sample",
    "End_Sample",
    "Start_Seconds",
    "End_Seconds",
    "Window_Samples",
    "Sampling_Frequency",
    "Label_Strict",
    "Seizure_Overlap_Ratio"
]

for name, dataframe in [

    ("Time-domain", time_df),

    ("Frequency-domain", frequency_df)
]:

    if dataframe.empty:

        raise ValueError(
            f"{name} dataset is empty."
        )

    missing = [

        col for col in metadata_columns

        if col not in dataframe.columns
    ]

    if missing:

        raise ValueError(
            f"{name}: missing columns {missing}"
        )

    if dataframe[metadata_columns].isna().any().any():

        raise ValueError(
            f"{name}: missing window metadata."
        )

    if not dataframe["Window_ID"].is_unique:

        raise ValueError(
            f"{name}: duplicate Window_ID."
        )

    if not dataframe["Label_Strict"].isin(
        [-1, 0, 1]
    ).all():

        raise ValueError(
            f"{name}: invalid strict labels."
        )

time_ids = set(time_df["Window_ID"])

frequency_ids = set(
    frequency_df["Window_ID"]
)

if time_ids != frequency_ids:

    only_time = time_ids - frequency_ids

    only_frequency = frequency_ids - time_ids

    raise ValueError(

        "Window ID mismatch. "

        f"Only time-domain: {len(only_time)}. "

        f"Only frequency-domain: "
        f"{len(only_frequency)}."
    )

print("\nWindow ID verification passed.")


# ==========================================
# 6. ALIGN DATASETS AND COMPARE METADATA
# ==========================================

time_aligned = time_df.set_index(
    "Window_ID"
).sort_index()

frequency_aligned = frequency_df.set_index(
    "Window_ID"
).sort_index()

numeric_metadata = [

    "Start_Sample",
    "End_Sample",
    "Start_Seconds",
    "End_Seconds",
    "Window_Samples",
    "Sampling_Frequency",
    "Label_Strict",
    "Seizure_Overlap_Ratio"
]

for column in metadata_columns:

    if column == "Window_ID":
        continue

    left = time_aligned[column]

    right = frequency_aligned[column]

    if column in numeric_metadata:

        matches = np.allclose(

            left.to_numpy(dtype=float),

            right.to_numpy(dtype=float),

            rtol=0,

            atol=1e-9
        )

    else:

        matches = np.array_equal(

            left.astype(str).to_numpy(),

            right.astype(str).to_numpy()
        )

    if not matches:

        raise ValueError(
            f"Metadata mismatch: {column}"
        )

print("Window metadata verification passed.")


# ==========================================
# 7. MERGE FEATURE DATASETS
# ==========================================

combined_df = pd.merge(

    time_df[
        metadata_columns + time_columns
    ],

    frequency_df[
        ["Window_ID"] + frequency_columns
    ],

    on="Window_ID",

    how="inner",

    validate="one_to_one"
)

if len(combined_df) != len(time_df):

    raise ValueError(
        "Windows were lost during merging."
    )

if len(combined_df) != len(frequency_df):

    raise ValueError(
        "Frequency windows were lost."
    )

combined_df = combined_df.sort_values(

    [
        "Subject_Group",
        "Recording_ID",
        "Start_Sample"
    ]

).reset_index(drop=True)

print("\nFeature fusion successful.")

print("Combined rows:", len(combined_df))

print(
    "EEG feature columns:",
    len(feature_columns)
)


# ==========================================
# 8. VERIFY WINDOW BOUNDARIES AND LABELS
# ==========================================

fs = combined_df[
    "Sampling_Frequency"
].to_numpy(dtype=float)

starts = combined_df[
    "Start_Sample"
].to_numpy(dtype=float)

ends = combined_df[
    "End_Sample"
].to_numpy(dtype=float)

samples = combined_df[
    "Window_Samples"
].to_numpy(dtype=float)

ratios = combined_df[
    "Seizure_Overlap_Ratio"
].to_numpy(dtype=float)

labels = combined_df[
    "Label_Strict"
].to_numpy(dtype=int)

if not np.all(np.isfinite(
    np.column_stack(
        [fs, starts, ends, samples, ratios]
    )
)):

    raise ValueError(
        "Non-finite window metadata."
    )

if not np.allclose(fs, 256):

    raise ValueError(
        "Unexpected sampling frequency."
    )

if np.any(starts < 0) or np.any(ends <= starts):

    raise ValueError(
        "Invalid window boundaries."
    )

if not np.all(starts == np.floor(starts)):

    raise ValueError(
        "Non-integer start sample."
    )

if not np.all(ends == np.floor(ends)):

    raise ValueError(
        "Non-integer end sample."
    )

if not np.all(ends - starts == samples):

    raise ValueError(
        "Window sample count mismatch."
    )

if not np.all(samples == WINDOW_SECONDS * fs):

    raise ValueError(
        "Incorrect window duration."
    )

if not np.allclose(

    starts / fs,

    combined_df["Start_Seconds"],

    rtol=0,

    atol=1e-8
):

    raise ValueError(
        "Start time mismatch."
    )

if not np.allclose(

    ends / fs,

    combined_df["End_Seconds"],

    rtol=0,

    atol=1e-8
):

    raise ValueError(
        "End time mismatch."
    )

if np.any((ratios < 0) | (ratios > 1)):

    raise ValueError(
        "Invalid seizure overlap ratios."
    )

expected_labels = np.where(

    np.isclose(ratios, 0, rtol=0, atol=1e-9),

    0,

    np.where(

        np.isclose(ratios, 1, rtol=0, atol=1e-9),

        1,

        -1
    )
)

if not np.array_equal(labels, expected_labels):

    raise ValueError(
        "Strict labels contradict overlap ratios."
    )

if combined_df.duplicated(

    subset=[
        "Recording_ID",
        "Start_Sample",
        "End_Sample"
    ]

).any():

    raise ValueError(
        "Duplicate EEG intervals."
    )

expected_groups = combined_df[
    "Patient_ID"
].replace({"chb21": "chb01"})

if not np.array_equal(

    expected_groups.to_numpy(),

    combined_df["Subject_Group"].to_numpy()
):

    raise ValueError(
        "Subject grouping mismatch."
    )

print("Window boundary and label checks passed.")


# ==========================================
# 9. VERIFY NUMERICAL FEATURES
# ==========================================

for column in feature_columns:

    combined_df[column] = pd.to_numeric(

        combined_df[column],

        errors="raise"
    )

all_features = combined_df[
    feature_columns
].to_numpy(dtype=np.float64)

nan_count = int(
    np.isnan(all_features).sum()
)

infinite_count = int(
    np.isinf(all_features).sum()
)

print("\nMissing feature values:", nan_count)

print("Infinite feature values:", infinite_count)

if not np.all(np.isfinite(all_features)):

    raise ValueError(
        "Invalid numerical features detected."
    )


# ==========================================
# 10. SEPARATE BINARY AND MIXED WINDOWS
# ==========================================

binary_df = combined_df[

    combined_df["Label_Strict"].isin([0, 1])

].copy().reset_index(drop=True)

binary_df["Label"] = (
    binary_df["Label_Strict"].astype(int)
)

mixed_df = combined_df[

    combined_df["Label_Strict"] == -1

].copy().reset_index(drop=True)

if binary_df.empty:

    raise ValueError(
        "No strict binary windows."
    )

X = binary_df[
    feature_columns
].to_numpy(dtype=np.float64)

y = binary_df[
    "Label"
].to_numpy(dtype=np.int64)

groups = binary_df[
    "Subject_Group"
].to_numpy(dtype=str)

if len(X) != len(y) or len(y) != len(groups):

    raise ValueError(
        "Feature, label and group count mismatch."
    )

print("\nComplete feature matrix:")

print(all_features.shape)

print("\nBinary feature matrix X:")

print(X.shape)

print("\nTarget vector y:")

print(y.shape)


# ==========================================
# 11. CLASS DISTRIBUTION
# ==========================================

class_counts = (

    binary_df["Label"]

    .value_counts()

    .reindex([0, 1], fill_value=0)
)

negative_count = int(class_counts[0])

positive_count = int(class_counts[1])

total_binary = len(binary_df)

class_distribution = pd.DataFrame({

    "Label": [0, 1],

    "Class": [
        "Non-seizure",
        "Seizure"
    ],

    "Count": [
        negative_count,
        positive_count
    ],

    "Percentage": [

        100 * negative_count / total_binary,

        100 * positive_count / total_binary
    ]
})

if min(negative_count, positive_count) > 0:

    imbalance_ratio = (

        max(negative_count, positive_count)

        / min(negative_count, positive_count)
    )

else:

    imbalance_ratio = None

print("\nClass distribution:")

print(
    class_distribution.to_string(index=False)
)

print("\nImbalance ratio:", imbalance_ratio)

class_distribution.to_csv(

    results_dir / "class_distribution.csv",

    index=False
)


# ==========================================
# 12. PATIENT AND RECORDING DISTRIBUTION
# ==========================================

patient_distribution = pd.crosstab(

    binary_df["Subject_Group"],

    binary_df["Label"]

).reindex(columns=[0, 1], fill_value=0)

patient_distribution.columns = [

    "Nonseizure_Windows",

    "Seizure_Windows"
]

patient_distribution["Total_Windows"] = (

    patient_distribution.sum(axis=1)
)

patient_distribution.to_csv(

    results_dir / "patient_distribution.csv"
)

recording_distribution = pd.crosstab(

    binary_df["Recording_ID"],

    binary_df["Label"]

).reindex(columns=[0, 1], fill_value=0)

recording_distribution.columns = [

    "Nonseizure_Windows",

    "Seizure_Windows"
]

recording_distribution["Total_Windows"] = (

    recording_distribution.sum(axis=1)
)

recording_distribution.to_csv(

    results_dir / "recording_distribution.csv"
)

number_of_subjects = int(

    binary_df["Subject_Group"].nunique()
)

positive_subjects = int(

    binary_df.loc[

        binary_df["Label"] == 1,

        "Subject_Group"

    ].nunique()
)

negative_subjects = int(

    binary_df.loc[

        binary_df["Label"] == 0,

        "Subject_Group"

    ].nunique()
)

print("\nPatient distribution:")

print(patient_distribution)

print("\nIndependent subject groups:")

print(number_of_subjects)


# ==========================================
# 13. FEATURE QUALITY STATISTICS
# ==========================================

feature_df = binary_df[feature_columns]

feature_stats = pd.DataFrame({

    "Feature": feature_columns,

    "Mean": feature_df.mean().to_numpy(),

    "Std": feature_df.std(ddof=0).to_numpy(),

    "Variance": feature_df.var(ddof=0).to_numpy(),

    "Minimum": feature_df.min().to_numpy(),

    "Maximum": feature_df.max().to_numpy(),

    "Median": feature_df.median().to_numpy(),

    "Q1": feature_df.quantile(0.25).to_numpy(),

    "Q3": feature_df.quantile(0.75).to_numpy(),

    "Unique_Values": feature_df.nunique().to_numpy()
})

feature_stats["IQR"] = (

    feature_stats["Q3"]

    - feature_stats["Q1"]
)

feature_stats["Constant"] = (

    feature_stats["Unique_Values"] <= 1
)

constant_features = feature_stats.loc[

    feature_stats["Constant"],

    "Feature"

].tolist()

# Count potential IQR outliers.
# Do not remove these observations.

outlier_counts = []

for row in feature_stats.to_dict("records"):

    values = feature_df[row["Feature"]]

    lower = row["Q1"] - 1.5 * row["IQR"]

    upper = row["Q3"] + 1.5 * row["IQR"]

    count = int(

        ((values < lower) | (values > upper)).sum()
    )

    outlier_counts.append(count)

feature_stats["IQR_Outlier_Count"] = (

    outlier_counts
)

feature_stats.to_csv(

    results_dir / "feature_quality_statistics.csv",

    index=False
)

pd.DataFrame({

    "Feature": constant_features

}).to_csv(

    results_dir / "constant_features.csv",

    index=False
)

print("\nConstant features:")

print(len(constant_features))


# ==========================================
# 14. EXACT DUPLICATE FEATURES
# ==========================================

duplicate_feature_pairs = []

# Hash each feature to identify candidates.
# Confirm equality before reporting.

seen_features = {}

for column in feature_columns:

    values = feature_df[
        column
    ].to_numpy(dtype=np.float64)

    # Canonicalize signed zero.

    values = np.where(values == 0, 0.0, values)

    key = values.tobytes()

    if key in seen_features:

        duplicate_feature_pairs.append({

            "Feature_1": seen_features[key],

            "Feature_2": column
        })

    else:

        seen_features[key] = column

duplicate_features_df = pd.DataFrame(

    duplicate_feature_pairs,

    columns=["Feature_1", "Feature_2"]
)

duplicate_features_df.to_csv(

    results_dir / "duplicate_features.csv",

    index=False
)

print(

    "Exact duplicate feature columns:",

    len(duplicate_features_df)
)


# ==========================================
# 15. DUPLICATE FEATURE ROWS
# ==========================================

duplicate_row_mask = feature_df.duplicated(

    keep=False
)

duplicate_rows = binary_df.loc[

    duplicate_row_mask,

    [
        "Window_ID",
        "Subject_Group",
        "Recording_ID",
        "Start_Sample",
        "End_Sample",
        "Label"
    ]
]

duplicate_rows.to_csv(

    results_dir / "duplicate_feature_rows.csv",

    index=False
)

print(

    "Rows with identical feature vectors:",

    len(duplicate_rows)
)

# Detect identical feature vectors
# associated with conflicting labels.

if duplicate_row_mask.any():

    duplicate_data = binary_df.loc[
        duplicate_row_mask
    ]

    conflicts = (

        duplicate_data.groupby(

            feature_columns,

            sort=False,

            dropna=False

        )["Label"]

        .transform("nunique") > 1
    )

    conflicting_rows = duplicate_data.loc[

        conflicts,

        [
            "Window_ID",
            "Recording_ID",
            "Start_Sample",
            "Label"
        ]
    ]

else:

    conflicting_rows = pd.DataFrame(

        columns=[
            "Window_ID",
            "Recording_ID",
            "Start_Sample",
            "Label"
        ]
    )

conflicting_rows.to_csv(

    results_dir / "conflicting_feature_rows.csv",

    index=False
)


# ==========================================
# 16. PEARSON CORRELATION ANALYSIS
# ==========================================

print("\nCalculating correlation matrix...")

correlation = feature_df.corr(

    method="pearson"
)

correlation.to_csv(

    results_dir / "correlation_matrix.csv"
)

correlation_values = correlation.to_numpy()

upper_i, upper_j = np.triu_indices(

    len(feature_columns),

    k=1
)

pair_values = correlation_values[
    upper_i, upper_j
]

high_mask = (

    np.isfinite(pair_values)

    &

    (
        np.abs(pair_values)

        >= CORRELATION_THRESHOLD
    )
)

high_correlation_df = pd.DataFrame({

    "Feature_1": [

        feature_columns[i]

        for i in upper_i[high_mask]
    ],

    "Feature_2": [

        feature_columns[j]

        for j in upper_j[high_mask]
    ],

    "Correlation": pair_values[high_mask],

    "Absolute_Correlation": np.abs(

        pair_values[high_mask]
    )
})

high_correlation_df = (

    high_correlation_df.sort_values(

        "Absolute_Correlation",

        ascending=False
    )
)

high_correlation_df.to_csv(

    results_dir
    / "highly_correlated_features.csv",

    index=False
)

print("\nCorrelation matrix shape:")

print(correlation.shape)

print(

    "Highly correlated feature pairs:",

    len(high_correlation_df)
)

print("\nTop 10 correlated pairs:")

print(

    high_correlation_df.head(10)

    .to_string(index=False)
)


# ==========================================
# 17. IMPORT EXISTING QUALITY FLAGS
# ==========================================

quality_files = [

    input_dir / "time_domain_quality_flags.csv",

    input_dir / "frequency_domain_quality_flags.csv"
]

quality_flagged_ids = set()

available_quality_files = []

for path in quality_files:

    if path.exists():

        available_quality_files.append(path.name)

        try:

            quality = pd.read_csv(path)

        except pd.errors.EmptyDataError:

            continue

        if not quality.empty:

            if "Window_ID" not in quality.columns:

                raise ValueError(
                    f"Missing Window_ID in {path}"
                )

            ids = set(
                quality["Window_ID"].dropna()
            )

            if not ids.issubset(time_ids):

                raise ValueError(
                    f"Unknown quality-flagged IDs "
                    f"in {path}"
                )

            quality_flagged_ids.update(ids)

quality_flagged_windows = combined_df[

    combined_df["Window_ID"].isin(

        quality_flagged_ids
    )
][metadata_columns]

quality_flagged_windows.to_csv(

    results_dir / "quality_flagged_windows.csv",

    index=False
)

print(

    "\nPreviously quality-flagged windows:",

    len(quality_flagged_windows)
)


# ==========================================
# 18. SAVE FINAL DATASETS
# ==========================================

combined_df.to_csv(

    output_dir / "combined_features_all.csv",

    index=False
)

binary_df.to_csv(

    output_dir / "combined_features_binary.csv",

    index=False
)

mixed_df.to_csv(

    output_dir / "combined_features_mixed.csv",

    index=False
)

# Save numerical machine learning inputs.

np.save(

    output_dir / "X.npy",

    X,

    allow_pickle=False
)

np.save(

    output_dir / "y.npy",

    y,

    allow_pickle=False
)

np.save(

    output_dir / "groups.npy",

    groups,

    allow_pickle=False
)

# Row metadata must remain aligned with X and y.

binary_df[

    metadata_columns + ["Label"]

].to_csv(

    output_dir / "sample_metadata.csv",

    index=False
)

with open(

    output_dir / "feature_names.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        feature_columns,

        file,

        indent=4
    )

print("\nFinal feature datasets saved.")


# ==========================================
# 19. VERIFY SAVED NUMPY ARRAYS
# ==========================================

saved_X = np.load(

    output_dir / "X.npy",

    allow_pickle=False
)

saved_y = np.load(

    output_dir / "y.npy",

    allow_pickle=False
)

saved_groups = np.load(

    output_dir / "groups.npy",

    allow_pickle=False
)

assert np.array_equal(saved_X, X)

assert np.array_equal(saved_y, y)

assert np.array_equal(saved_groups, groups)

saved_metadata = pd.read_csv(

    output_dir / "sample_metadata.csv"
)

assert np.array_equal(

    saved_metadata["Window_ID"].to_numpy(),

    binary_df["Window_ID"].to_numpy()
)

assert np.array_equal(

    saved_metadata["Label"].to_numpy(),

    saved_y
)

print("Saved dataset verification passed.")


# ==========================================
# 20. CLASS DISTRIBUTION PLOT
# ==========================================

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(

    ["Non-seizure", "Seizure"],

    [negative_count, positive_count],

    color=["royalblue", "indianred"]
)

ax.bar_label(bars)

ax.set_ylabel("Number of windows")

ax.set_title("EEG Dataset Class Distribution")

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(

    results_dir / "class_distribution.png",

    dpi=200
)


# ==========================================
# 21. COMPLETE CORRELATION HEATMAP
# ==========================================

fig, ax = plt.subplots(figsize=(12, 10))

image = ax.imshow(

    np.ma.masked_invalid(correlation_values),

    cmap="coolwarm",

    vmin=-1,

    vmax=1,

    interpolation="nearest",

    aspect="auto"
)

ax.axhline(

    len(time_columns) - 0.5,

    color="black",

    linewidth=1
)

ax.axvline(

    len(time_columns) - 0.5,

    color="black",

    linewidth=1
)

time_center = (len(time_columns) - 1) / 2

frequency_center = (

    len(time_columns)

    + (len(frequency_columns) - 1) / 2
)

ax.set_xticks(

    [time_center, frequency_center],

    ["Time-domain", "Frequency-domain"]
)

ax.set_yticks(

    [time_center, frequency_center],

    ["Time-domain", "Frequency-domain"]
)

ax.set_title("Complete EEG Feature Correlation")

fig.colorbar(

    image,

    ax=ax,

    label="Pearson correlation"
)

fig.tight_layout()

fig.savefig(

    results_dir / "full_correlation_heatmap.png",

    dpi=200
)


# ==========================================
# 22. SINGLE-CHANNEL CORRELATION HEATMAP
# ==========================================

selected_channel = "FP1-F7"

channel_columns = [

    column

    for column in feature_columns

    if column.startswith(
        selected_channel + "__"
    )
]

channel_correlation = correlation.loc[

    channel_columns,

    channel_columns
]

short_names = [

    column.split("__", 1)[1]

    for column in channel_columns
]

fig, ax = plt.subplots(figsize=(15, 13))

image = ax.imshow(

    np.ma.masked_invalid(

        channel_correlation.to_numpy()
    ),

    cmap="coolwarm",

    vmin=-1,

    vmax=1
)

ax.set_xticks(

    range(len(short_names)),

    short_names,

    rotation=90,

    fontsize=8
)

ax.set_yticks(

    range(len(short_names)),

    short_names,

    fontsize=8
)

ax.set_title(

    f"Feature Correlation: {selected_channel}"
)

fig.colorbar(image, ax=ax)

fig.tight_layout()

fig.savefig(

    results_dir
    / "single_channel_correlation.png",

    dpi=200
)


# ==========================================
# 23. CORRELATION DISTRIBUTION
# ==========================================

valid_correlations = pair_values[

    np.isfinite(pair_values)
]

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(

    np.abs(valid_correlations),

    bins=50,

    color="royalblue",

    edgecolor="white"
)

ax.axvline(

    CORRELATION_THRESHOLD,

    color="red",

    linestyle="--",

    label="Redundancy threshold"
)

ax.set_xlabel("Absolute Pearson correlation")

ax.set_ylabel("Number of feature pairs")

ax.set_title("Feature Correlation Distribution")

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(

    results_dir / "correlation_distribution.png",

    dpi=200
)


# ==========================================
# 24. FEATURE SCALE COMPARISON
# ==========================================

positive_std = feature_stats[

    feature_stats["Std"] > 0
].copy()

if not positive_std.empty:

    ordered_std = np.sort(

        positive_std["Std"].to_numpy()
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.semilogy(

        np.arange(1, len(ordered_std) + 1),

        ordered_std
    )

    ax.set_xlabel("Features sorted by standard deviation")

    ax.set_ylabel("Standard deviation (original units)")

    ax.set_title("Numerical Feature Scale Differences")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(

        results_dir / "feature_scale_comparison.png",

        dpi=200
    )


# ==========================================
# 25. DATASET READINESS AND METADATA
# ==========================================

blockers = []

if number_of_subjects < 3:

    blockers.append(

        "Insufficient independent subjects "
        "for train-validation-test splitting."
    )

if positive_subjects < 3:

    blockers.append(

        "Insufficient seizure-positive subjects "
        "for three patient-independent splits."
    )

if negative_subjects < 3:

    blockers.append(

        "Insufficient subjects containing "
        "non-seizure windows."
    )

if len(conflicting_rows) > 0:

    blockers.append(

        "Identical feature vectors with "
        "conflicting labels require review."
    )

if quality_flagged_ids:

    blockers.append(

        "Previously flagged EEG windows "
        "require quality review."
    )

if not available_quality_files:

    blockers.append(

        "Previous quality flag files "
        "were not available for review."
    )

elapsed = perf_counter() - start_time

dataset_metadata = {

    "configuration": config_name,

    "total_windows": int(len(combined_df)),

    "binary_windows": int(len(binary_df)),

    "mixed_windows": int(len(mixed_df)),

    "time_domain_features": len(time_columns),

    "frequency_domain_features": len(
        frequency_columns
    ),

    "total_features": len(feature_columns),

    "X_shape": list(X.shape),

    "y_shape": list(y.shape),

    "number_of_subject_groups":
        number_of_subjects,

    "seizure_positive_subjects":
        positive_subjects,

    "nonseizure_subjects":
        negative_subjects,

    "nonseizure_windows": negative_count,

    "seizure_windows": positive_count,

    "imbalance_ratio": imbalance_ratio,

    "missing_values": nan_count,

    "infinite_values": infinite_count,

    "constant_features":
        len(constant_features),

    "duplicate_feature_columns":
        len(duplicate_features_df),

    "duplicate_feature_rows":
        len(duplicate_rows),

    "conflicting_feature_rows":
        len(conflicting_rows),

    "correlation_threshold":
        CORRELATION_THRESHOLD,

    "high_correlation_pairs":
        len(high_correlation_df),

    "quality_flagged_windows":
        len(quality_flagged_windows),

    "quality_flag_files":
        available_quality_files,

    "feature_scaling_applied": False,

    "feature_selection_applied": False,

    "class_balancing_applied": False,

    "patient_split_applied": False,

    "correlation_scope":
        "Exploratory full binary dataset",

    "patient_independent_training_ready": False,

    "readiness_blockers": blockers,

    "processing_time_seconds": elapsed
}

with open(

    output_dir / "dataset_metadata.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        dataset_metadata,

        file,

        indent=4,

        allow_nan=False
    )


# ==========================================
# 26. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)

print("FINAL DATASET SUMMARY")

print("=" * 60)

print("Total windows:", len(combined_df))

print("Binary windows:", len(binary_df))

print("Mixed windows:", len(mixed_df))

print("Total EEG features:", len(feature_columns))

print("X shape:", X.shape)

print("y shape:", y.shape)

print("Subject groups:", number_of_subjects)

print("Seizure windows:", positive_count)

print("Non-seizure windows:", negative_count)

print("Missing values:", nan_count)

print("Infinite values:", infinite_count)

print("Constant features:", len(constant_features))

print("Feature scaling applied: No")

print("Feature selection applied: No")

print("Class balancing applied: No")

print("\nReadiness review:")

for blocker in blockers:

    print("-", blocker)

print(

    "\nPatient-independent training "

    "readiness: Not established"
)

print("\nDataset saved to:")

print(output_dir)

print("\nQuality reports saved to:")

print(results_dir)

print(

    "\nProcessing time:",

    round(elapsed, 2),

    "seconds"
)

print("\nFeature dataset construction completed!")

plt.show()
