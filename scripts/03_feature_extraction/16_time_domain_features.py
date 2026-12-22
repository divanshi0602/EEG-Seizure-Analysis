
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

EPS = 1e-12

config_name = (
    f"window_{WINDOW_SECONDS:g}s"
    f"_overlap_{OVERLAP_PERCENT:g}"
    f"_edge_{EDGE_MARGIN_SECONDS:g}s"
)

input_path = (
    base / "data" / "labelled"
    / config_name / "labelled_windows.csv"
)

output_dir = (
    base / "data" / "features"
    / config_name
)

results_dir = (
    base / "results" / "time_domain_features"
    / config_name
)

output_dir.mkdir(
    parents=True, exist_ok=True
)

results_dir.mkdir(
    parents=True, exist_ok=True
)

STANDARD_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ"
]

FEATURE_NAMES = [
    "Mean",
    "Variance",
    "STD",
    "RMS",
    "Peak_to_Peak",
    "Skewness",
    "Kurtosis",
    "Energy",
    "Line_Length",
    "Zero_Crossing_Rate",
    "Hjorth_Activity",
    "Hjorth_Mobility",
    "Hjorth_Complexity"
]

print("=" * 60)
print("EEG TIME-DOMAIN FEATURE EXTRACTION")
print("=" * 60)


# ==========================================
# 2. LOAD LABELLED WINDOW INDEX
# ==========================================

if not input_path.exists():

    raise FileNotFoundError(
        "Run 15_window_labelling.py first."
    )

windows_df = pd.read_csv(input_path)

required_columns = [
    "Window_ID",
    "Patient_ID",
    "Subject_Group",
    "Recording_ID",
    "NPY_Path",
    "Start_Sample",
    "End_Sample",
    "Window_Samples",
    "Sampling_Frequency",
    "Label_Strict"
]

missing = [
    col for col in required_columns
    if col not in windows_df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

if windows_df.empty:
    raise ValueError(
        "Labelled window index is empty."
    )

if not windows_df["Window_ID"].is_unique:
    raise ValueError(
        "Duplicate window IDs found."
    )

if not windows_df["Label_Strict"].isin(
    [-1, 0, 1]
).all():

    raise ValueError("Invalid strict labels.")

print("Configuration:", config_name)
print("Total windows:", len(windows_df))
print("Features per channel:", len(FEATURE_NAMES))

print(
    "Features per window:",
    len(STANDARD_CHANNELS) * len(FEATURE_NAMES)
)


# ==========================================
# 3. ZERO CROSSING RATE
# ==========================================

def calculate_zcr(signal, fs):

    signal = np.asarray(
        signal, dtype=np.float64
    )

    if len(signal) < 2:
        return 0.0

    # Remove exact zeros to handle
    # transitions such as [-1, 0, 1].

    nonzero = signal[signal != 0]

    if len(nonzero) < 2:
        return 0.0

    crossings = np.count_nonzero(

        np.signbit(nonzero[1:])

        !=

        np.signbit(nonzero[:-1])
    )

    duration = (
        len(signal) - 1
    ) / fs

    return float(
        crossings / duration
    )


# ==========================================
# 4. HJORTH PARAMETERS
# ==========================================

def calculate_hjorth(signal, fs):

    activity = np.var(signal)

    dx = np.diff(signal) * fs

    ddx = np.diff(dx) * fs

    var_dx = np.var(dx)

    var_ddx = np.var(ddx)

    if activity <= EPS:

        mobility = 0.0
        complexity = 0.0

    else:

        mobility = np.sqrt(
            var_dx / activity
        )

        if var_dx <= EPS:

            complexity = 0.0

        else:

            mobility_dx = np.sqrt(
                var_ddx / var_dx
            )

            complexity = (
                mobility_dx / mobility
            )

    return (
        float(activity),
        float(mobility),
        float(complexity)
    )


# ==========================================
# 5. SINGLE-CHANNEL FEATURE EXTRACTION
# ==========================================

def extract_time_features(signal, fs):

    # Convert float32 stored EEG to float64
    # for numerical calculations.

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    if signal.ndim != 1:
        raise ValueError(
            "Expected a single-channel signal."
        )

    if len(signal) < 3:
        raise ValueError(
            "Signal is too short."
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            "Non-finite EEG samples found."
        )

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(
            "Invalid sampling frequency."
        )

    # --------------------------------------
    # Basic statistical features
    # --------------------------------------

    mean = np.mean(signal)

    centered = signal - mean

    variance = np.mean(
        centered ** 2
    )

    std = np.sqrt(variance)

    rms = np.sqrt(
        np.mean(signal ** 2)
    )

    peak_to_peak = np.ptp(signal)

    energy = np.sum(signal ** 2)

    # --------------------------------------
    # Higher-order statistical features
    # --------------------------------------

    if variance <= EPS:

        # Skewness and kurtosis are undefined
        # for a constant signal.
        # Use a documented zero sentinel.

        skewness = 0.0
        excess_kurtosis = 0.0

    else:

        standardized = centered / std

        skewness = np.mean(
            standardized ** 3
        )

        excess_kurtosis = (

            np.mean(standardized ** 4)

            - 3.0
        )

    # --------------------------------------
    # Temporal features
    # --------------------------------------

    line_length = np.sum(
        np.abs(np.diff(signal))
    )

    zcr = calculate_zcr(
        signal, fs
    )

    # --------------------------------------
    # Hjorth parameters
    # --------------------------------------

    activity, mobility, complexity = (
        calculate_hjorth(signal, fs)
    )

    features = {

        "Mean": float(mean),

        "Variance": float(variance),

        "STD": float(std),

        "RMS": float(rms),

        "Peak_to_Peak": float(peak_to_peak),

        "Skewness": float(skewness),

        "Kurtosis": float(excess_kurtosis),

        "Energy": float(energy),

        "Line_Length": float(line_length),

        "Zero_Crossing_Rate": float(zcr),

        "Hjorth_Activity": activity,

        "Hjorth_Mobility": mobility,

        "Hjorth_Complexity": complexity
    }

    if not np.all(
        np.isfinite(list(features.values()))
    ):

        raise ValueError(
            "Invalid feature values."
        )

    return features


# ==========================================
# 6. MULTICHANNEL FEATURE EXTRACTION
# ==========================================

def extract_multichannel_features(
    window,
    fs,
    channel_names
):

    if window.ndim != 2:

        raise ValueError(
            "Expected a 2D EEG window."
        )

    if window.shape[0] != len(channel_names):

        raise ValueError(
            "Channel count mismatch."
        )

    all_features = {}

    for channel_index, channel_name in enumerate(
        channel_names
    ):

        signal = window[channel_index]

        channel_features = extract_time_features(
            signal, fs
        )

        for feature_name, value in (
            channel_features.items()
        ):

            column_name = (
                f"{channel_name}__{feature_name}"
            )

            all_features[column_name] = value

    return all_features


# ==========================================
# 7. MATHEMATICAL UNIT TESTS
# ==========================================

def run_unit_tests():

    fs = 256

    test_signal = np.array(
        [-20, -10, 0, 10, 20],
        dtype=np.float64
    )

    f = extract_time_features(
        test_signal, fs
    )

    assert np.isclose(
        f["Mean"], 0
    )

    assert np.isclose(
        f["Variance"], 200
    )

    assert np.isclose(
        f["STD"], np.sqrt(200)
    )

    assert np.isclose(
        f["RMS"], np.sqrt(200)
    )

    assert np.isclose(
        f["Peak_to_Peak"], 40
    )

    assert np.isclose(
        f["Energy"], 1000
    )

    assert np.isclose(
        f["Line_Length"], 40
    )

    assert np.isclose(
        f["Skewness"], 0
    )

    assert np.isclose(
        f["Kurtosis"], -1.3
    )

    # RMS identity.

    assert np.isclose(

        f["RMS"] ** 2,

        f["Variance"] + f["Mean"] ** 2
    )

    # Constant signal test.

    constant = np.ones(1280) * 10

    c = extract_time_features(
        constant, fs
    )

    assert np.isclose(
        c["Variance"], 0
    )

    assert np.isclose(
        c["RMS"], 10
    )

    assert np.isclose(
        c["Line_Length"], 0
    )

    assert np.isclose(
        c["Hjorth_Mobility"], 0
    )

    # Zero crossing test.

    z = np.array([-1, 0, 0, 1])

    assert np.isclose(
        calculate_zcr(z, fs),
        fs / 3
    )

    # Sinusoidal signal test.

    t = np.arange(5 * fs) / fs

    amplitude = 30

    frequency = 10

    sine = amplitude * np.sin(
        2 * np.pi * frequency * t
    )

    s = extract_time_features(
        sine, fs
    )

    expected_rms = (
        amplitude / np.sqrt(2)
    )

    expected_mobility = (
        2 * fs * np.sin(
            np.pi * frequency / fs
        )
    )

    assert np.isclose(

        s["RMS"],

        expected_rms
    )

    assert np.isclose(

        s["Hjorth_Mobility"],

        expected_mobility,

        rtol=0.01
    )

    assert np.isclose(

        s["Hjorth_Complexity"],

        1.0,

        rtol=0.01
    )

    print("\nAll mathematical tests passed.")

    print("\nSynthetic 10 Hz sinusoid:")

    for name, value in s.items():

        print(
            f"{name:25s}: {value:.6f}"
        )


run_unit_tests()


# ==========================================
# 8. PREPARE FEATURE COLUMN NAMES
# ==========================================

feature_columns = [

    f"{channel}__{feature}"

    for channel in STANDARD_CHANNELS

    for feature in FEATURE_NAMES
]

expected_features = len(
    feature_columns
)

assert expected_features == 234


# ==========================================
# 9. PROCESS RECORDINGS
# ==========================================

start_time = perf_counter()

feature_rows = []

quality_rows = []

for npy_relative_path, group in (
    windows_df.groupby(
        "NPY_Path",
        sort=False
    )
):

    npy_path = base / str(
        npy_relative_path
    )

    metadata_path = npy_path.with_suffix(
        ".json"
    )

    if not npy_path.exists():

        raise FileNotFoundError(
            npy_path
        )

    if not metadata_path.exists():

        raise FileNotFoundError(
            metadata_path
        )

    with open(

        metadata_path,

        "r",

        encoding="utf-8"

    ) as file:

        metadata = json.load(file)

    channel_names = metadata[
        "channel_names"
    ]

    fs = float(
        metadata["sampling_frequency"]
    )

    if channel_names != STANDARD_CHANNELS:

        raise ValueError(
            "Unexpected channel order."
        )

    if metadata["unit"] != "microvolts":

        raise ValueError(
            "Expected EEG in microvolts."
        )

    if not np.isfinite(fs) or fs <= 0:

        raise ValueError(
            "Invalid sampling frequency."
        )

    # Memory-mapped loading.

    data = np.load(

        npy_path,

        mmap_mode="r",

        allow_pickle=False
    )

    expected_shape = (

        len(STANDARD_CHANNELS),

        int(metadata["number_of_samples"])
    )

    if data.shape != expected_shape:

        raise ValueError(
            "EEG array shape mismatch."
        )

    print("\n" + "-" * 60)

    print(
        "Processing:",
        npy_path.stem
    )

    print("EEG shape:", data.shape)

    print("Windows:", len(group))

    for row in group.to_dict("records"):

        if str(row["Recording_ID"]) != str(
            metadata["recording_id"]
        ):

            raise ValueError(
                "Recording ID mismatch."
            )

        if str(row["Patient_ID"]) != str(
            metadata["patient_id"]
        ):

            raise ValueError(
                "Patient ID mismatch."
            )

        if not np.isclose(

            float(row["Sampling_Frequency"]),

            fs
        ):

            raise ValueError(
                "Sampling rate mismatch."
            )

        start = int(
            row["Start_Sample"]
        )

        end = int(
            row["End_Sample"]
        )

        if not (
            0 <= start < end <= data.shape[1]
        ):

            raise ValueError(
                "Window outside recording."
            )

        window = data[:, start:end]

        expected_samples = int(
            round(WINDOW_SECONDS * fs)
        )

        if window.shape != (
            len(STANDARD_CHANNELS),
            expected_samples
        ):

            raise ValueError(
                "Incorrect window shape."
            )

        if window.shape[1] != int(
            row["Window_Samples"]
        ):

            raise ValueError(
                "Window metadata mismatch."
            )

        # Extract all 234 features.

        features = (
            extract_multichannel_features(
                window,
                fs,
                channel_names
            )
        )

        if len(features) != expected_features:

            raise ValueError(
                "Unexpected feature count."
            )

        # Keep original window metadata
        # and append the numerical features.

        feature_row = dict(row)

        feature_row.update(features)

        feature_rows.append(
            feature_row
        )

        # Flag constant or nearly constant
        # channels for quality analysis.

        flat_channels = [

            channel

            for channel in STANDARD_CHANNELS

            if features[
                f"{channel}__Variance"
            ] <= EPS
        ]

        if flat_channels:

            quality_rows.append({

                "Window_ID": row["Window_ID"],

                "Recording_ID":
                    row["Recording_ID"],

                "Flat_Channel_Count":
                    len(flat_channels),

                "Flat_Channels":
                    ", ".join(flat_channels)
            })

    del data

    print(
        "Total windows processed so far:",
        len(feature_rows)
    )


# ==========================================
# 10. BUILD AND VALIDATE FEATURE DATASET
# ==========================================

features_df = pd.DataFrame(
    feature_rows
)

if len(features_df) != len(windows_df):

    raise ValueError(
        "Feature extraction lost windows."
    )

if not features_df["Window_ID"].is_unique:

    raise ValueError(
        "Duplicate feature rows."
    )

feature_matrix = features_df[
    feature_columns
].to_numpy(dtype=np.float64)

if not np.all(
    np.isfinite(feature_matrix)
):

    raise ValueError(
        "NaN or infinite features detected."
    )

print("\n" + "=" * 60)
print("FEATURE MATRIX")
print("=" * 60)

print(
    "Complete feature matrix shape:",
    feature_matrix.shape
)

print(
    "Number of feature columns:",
    len(feature_columns)
)

print(
    "Windows with flat-channel flags:",
    len(quality_rows)
)


# ==========================================
# 11. CREATE BINARY FEATURE DATASET
# ==========================================

binary_df = features_df[

    features_df["Label_Strict"].isin([0, 1])

].copy()

binary_df["Label"] = (

    binary_df["Label_Strict"].astype(int)
)

mixed_df = features_df[

    features_df["Label_Strict"] == -1

].copy()

print(
    "Binary feature matrix shape:",
    binary_df[feature_columns].shape
)

print(
    "Mixed windows:",
    len(mixed_df)
)

print("\nBinary class distribution:")

print(
    binary_df["Label"].value_counts()
)


# ==========================================
# 12. SAVE FEATURE DATASETS
# ==========================================

features_df.to_csv(

    output_dir / "time_domain_features.csv",

    index=False
)

binary_df.to_csv(

    output_dir / "time_domain_binary.csv",

    index=False
)

mixed_df.to_csv(

    output_dir / "time_domain_mixed.csv",

    index=False
)

pd.DataFrame(

    quality_rows,

    columns=[
        "Window_ID",
        "Recording_ID",
        "Flat_Channel_Count",
        "Flat_Channels"
    ]

).to_csv(

    output_dir / "time_domain_quality_flags.csv",

    index=False
)

elapsed = perf_counter() - start_time

feature_metadata = {

    "configuration": config_name,

    "feature_type": "time_domain",

    "channel_names": STANDARD_CHANNELS,

    "features_per_channel": FEATURE_NAMES,

    "number_of_features": expected_features,

    "feature_columns": feature_columns,

    "total_windows": len(features_df),

    "binary_windows": len(binary_df),

    "mixed_windows": len(mixed_df),

    "variance_ddof": 0,

    "kurtosis_type": "Fisher excess",

    "derivative_scaling": "per_second",

    "zcr_unit": "crossings_per_second",

    "near_constant_variance_threshold_uV2":
        EPS,

    "undefined_feature_policy":
        "zero sentinel with quality flag",

    "class_balancing_applied": False,

    "feature_scaling_applied": False,

    "extraction_time_seconds": elapsed
}

with open(

    output_dir / "time_domain_metadata.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        feature_metadata,
        file,
        indent=4,
        allow_nan=False
    )


# ==========================================
# 13. FEATURE STATISTICS BY CLASS
# ==========================================

if not binary_df.empty:

    summary_df = (

        binary_df.groupby("Label")[
            feature_columns
        ]

        .agg(["mean", "median", "std"])
    )

    summary_df.columns = [

        f"{feature}__{statistic}"

        for feature, statistic
        in summary_df.columns
    ]

    summary_df.to_csv(

        results_dir / "class_feature_statistics.csv"
    )


# ==========================================
# 14. VISUALIZE SELECTED FEATURES
# ==========================================

selected_channel = STANDARD_CHANNELS[0]

selected_features = [

    "RMS",

    "Variance",

    "Kurtosis",

    "Line_Length",

    "Zero_Crossing_Rate",

    "Hjorth_Mobility",

    "Hjorth_Complexity"
]

negative_df = binary_df[
    binary_df["Label"] == 0
]

positive_df = binary_df[
    binary_df["Label"] == 1
]

if (
    not negative_df.empty
    and not positive_df.empty
):

    fig, axes = plt.subplots(

        2, 4,

        figsize=(17, 8)
    )

    axes = axes.ravel()

    for ax, feature in zip(
        axes, selected_features
    ):

        column = (
            f"{selected_channel}__{feature}"
        )

        negative_values = negative_df[
            column
        ].to_numpy()

        positive_values = positive_df[
            column
        ].to_numpy()

        ax.boxplot(

            [
                negative_values,
                positive_values
            ],

            showfliers=False
        )

        # Display all positive observations.

        ax.scatter(

            np.full(
                len(positive_values), 2
            ),

            positive_values,

            color="indianred",

            s=18,

            alpha=0.8
        )

        ax.set_xticks(
            [1, 2],
            ["Non-seizure", "Seizure"]
        )

        ax.set_title(feature)

        ax.grid(alpha=0.25)

    for ax in axes[len(selected_features):]:

        ax.set_visible(False)

    fig.suptitle(

        f"Time-Domain Features: "
        f"{selected_channel}"
    )

    fig.tight_layout()

    fig.savefig(

        results_dir / "feature_boxplots.png",

        dpi=200
    )


# ==========================================
# 15. FEATURE EVOLUTION DURING SEIZURE
# ==========================================

seizure_windows = features_df[

    features_df["Seizure_Overlap_Ratio"] > 0

]

if not seizure_windows.empty:

    recording_id = seizure_windows.iloc[0][
        "Recording_ID"
    ]

    recording_df = features_df[

        features_df["Recording_ID"]
        == recording_id

    ].sort_values("Start_Sample")

    seizure_recording_windows = (

        seizure_windows[

            seizure_windows["Recording_ID"]
            == recording_id
        ]
    )

    left = (

        seizure_recording_windows[
            "Start_Seconds"
        ].min() - 30
    )

    right = (

        seizure_recording_windows[
            "End_Seconds"
        ].max() + 30
    )

    nearby = recording_df[

        (recording_df["End_Seconds"] > left)

        &

        (recording_df["Start_Seconds"] < right)
    ]

    midpoint = (

        nearby["Start_Seconds"]

        + nearby["End_Seconds"]

    ) / 2

    plot_features = [

        "RMS",

        "Line_Length",

        "Kurtosis",

        "Hjorth_Mobility",

        "Hjorth_Complexity"
    ]

    fig, axes = plt.subplots(

        len(plot_features) + 1,

        1,

        figsize=(14, 12),

        sharex=True
    )

    for ax, feature in zip(
        axes, plot_features
    ):

        column = (
            f"{selected_channel}__{feature}"
        )

        ax.plot(

            midpoint,

            nearby[column],

            marker="o",

            markersize=3
        )

        ax.set_ylabel(feature)

        ax.grid(alpha=0.3)

        # Shade positive and mixed windows.

        for row in nearby.to_dict("records"):

            if row["Label_Strict"] != 0:

                color = (

                    "red"

                    if row["Label_Strict"] == 1

                    else "orange"
                )

                ax.axvspan(

                    row["Start_Seconds"],

                    row["End_Seconds"],

                    color=color,

                    alpha=0.12
                )

    axes[-1].plot(

        midpoint,

        nearby["Seizure_Overlap_Ratio"] * 100,

        color="indianred",

        marker="o"
    )

    axes[-1].set_ylabel("Overlap (%)")

    axes[-1].set_xlabel(
        "Recording time (seconds)"
    )

    axes[-1].set_ylim(-5, 105)

    axes[-1].grid(alpha=0.3)

    fig.suptitle(

        f"Feature Evolution: "
        f"{recording_id} - {selected_channel}"
    )

    fig.tight_layout()

    fig.savefig(

        results_dir / "seizure_feature_evolution.png",

        dpi=200
    )


# ==========================================
# 16. FEATURE CORRELATION
# ==========================================

channel_columns = [

    f"{selected_channel}__{feature}"

    for feature in FEATURE_NAMES
]

correlation = features_df[
    channel_columns
].corr()

correlation.index = FEATURE_NAMES

correlation.columns = FEATURE_NAMES

correlation.to_csv(

    results_dir / "feature_correlation.csv"
)

fig, ax = plt.subplots(
    figsize=(11, 9)
)

image = ax.imshow(

    correlation.to_numpy(),

    cmap="coolwarm",

    vmin=-1,

    vmax=1
)

ax.set_xticks(

    range(len(FEATURE_NAMES)),

    FEATURE_NAMES,

    rotation=90
)

ax.set_yticks(

    range(len(FEATURE_NAMES)),

    FEATURE_NAMES
)

for i in range(len(FEATURE_NAMES)):

    for j in range(len(FEATURE_NAMES)):

        value = correlation.iloc[i, j]

        ax.text(

            j, i,

            f"{value:.2f}",

            ha="center",

            va="center",

            fontsize=7,

            color=(
                "white"
                if np.isfinite(value)
                and abs(value) > 0.6
                else "black"
            )
        )

fig.colorbar(
    image, ax=ax,
    label="Pearson correlation"
)

ax.set_title(

    f"Time-Domain Feature Correlation: "
    f"{selected_channel}"
)

fig.tight_layout()

fig.savefig(

    results_dir / "feature_correlation.png",

    dpi=200
)


# ==========================================
# 17. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("FINAL FEATURE EXTRACTION SUMMARY")
print("=" * 60)

print("Total windows:", len(features_df))

print("Binary windows:", len(binary_df))

print("Mixed windows:", len(mixed_df))

print("Channels:", len(STANDARD_CHANNELS))

print("Features per channel:", len(FEATURE_NAMES))

print("Total features per window:", expected_features)

print(
    "Extraction time:",
    round(elapsed, 2),
    "seconds"
)

print("\nFeature datasets saved to:")

print(output_dir)

print("\nPlots saved to:")

print(results_dir)

print("\nTime-domain feature extraction completed!")

plt.show()
