
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter
from scipy.signal import welch
from scipy.integrate import (
    trapezoid,
    cumulative_trapezoid
)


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

EXPECTED_FS = 256

NPERSEG = 512
NOVERLAP = 256
NFFT = 512

LOW_FREQ = 0.5
HIGH_FREQ = 40.0

EPS = 1e-20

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
    base / "results"
    / "frequency_domain_features"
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

BANDS = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 40)
}

FEATURE_NAMES = [

    f"Absolute_{band}_Power"
    for band in BANDS

] + [

    f"Relative_{band}_Power"
    for band in BANDS

] + [

    "Total_Band_Power",
    "Spectral_Entropy",
    "Dominant_Frequency",
    "SEF50",
    "SEF95",
    "Spectral_Centroid"
]

print("=" * 60)
print("EEG FREQUENCY-DOMAIN FEATURE EXTRACTION")
print("=" * 60)


# ==========================================
# 2. CALCULATE WELCH PSD
# ==========================================

def calculate_psd(signal, fs):

    signal = np.asarray(
        signal, dtype=np.float64
    )

    if signal.ndim not in (1, 2):

        raise ValueError(
            "Expected 1D or 2D EEG data."
        )

    if not np.all(np.isfinite(signal)):

        raise ValueError(
            "Invalid EEG samples."
        )

    if not np.isclose(fs, EXPECTED_FS):

        raise ValueError(
            "Unexpected sampling frequency."
        )

    if signal.shape[-1] < NPERSEG:

        raise ValueError(
            "EEG window is too short."
        )

    frequencies, psd = welch(

        signal,

        fs=fs,

        window="hann",

        nperseg=NPERSEG,

        noverlap=NOVERLAP,

        nfft=NFFT,

        detrend="constant",

        return_onesided=True,

        scaling="density",

        axis=-1,

        average="mean"
    )

    return frequencies, psd


# ==========================================
# 3. ABSOLUTE BAND POWER
# ==========================================

def band_power(
    frequencies, psd, low, high
):

    mask = (

        (frequencies >= low)

        &

        (frequencies <= high)
    )

    if np.count_nonzero(mask) < 2:

        raise ValueError(
            "Insufficient frequency bins."
        )

    f = frequencies[mask]

    if not (
        np.isclose(f[0], low)
        and np.isclose(f[-1], high)
    ):

        raise ValueError(
            "Band boundaries do not align "
            "with the frequency grid."
        )

    power = trapezoid(

        psd[..., mask],

        x=f,

        axis=-1
    )

    return power


# ==========================================
# 4. NORMALIZED SPECTRAL ENTROPY
# ==========================================

def calculate_spectral_entropy(psd):

    psd = np.asarray(
        psd, dtype=np.float64
    )

    total = np.sum(psd)

    if total <= EPS:
        return 0.0

    if len(psd) < 2:
        return 0.0

    probabilities = psd / total

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(

        probabilities

        * np.log2(probabilities)
    )

    normalized = (
        entropy / np.log2(len(psd))
    )

    return float(
        np.clip(normalized, 0, 1)
    )


# ==========================================
# 5. SPECTRAL EDGE FREQUENCY
# ==========================================

def calculate_sef(
    frequencies, psd, threshold
):

    if not 0 < threshold < 1:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    cumulative = cumulative_trapezoid(

        psd,

        x=frequencies,

        initial=0
    )

    total = cumulative[-1]

    if total <= EPS:
        return 0.0

    target = threshold * total

    index = np.searchsorted(

        cumulative,

        target,

        side="left"
    )

    if index == 0:
        return float(frequencies[0])

    # Interpolate between neighbouring
    # cumulative power samples.

    c1 = cumulative[index - 1]
    c2 = cumulative[index]

    f1 = frequencies[index - 1]
    f2 = frequencies[index]

    if c2 <= c1:
        return float(f2)

    fraction = (
        (target - c1) / (c2 - c1)
    )

    return float(
        f1 + fraction * (f2 - f1)
    )


# ==========================================
# 6. EXTRACT SINGLE-CHANNEL FEATURES
# ==========================================

def extract_spectral_features(
    frequencies, psd
):

    if psd.ndim != 1:

        raise ValueError(
            "Expected a single-channel PSD."
        )

    if not np.all(np.isfinite(psd)):

        raise ValueError(
            "Invalid PSD values."
        )

    if np.any(psd < 0):

        raise ValueError(
            "Negative PSD values."
        )

    # Restrict analysis to 0.5-40 Hz.

    mask = (

        (frequencies >= LOW_FREQ)

        &

        (frequencies <= HIGH_FREQ)
    )

    f_band = frequencies[mask]

    psd_band = psd[mask]

    total_power = float(

        band_power(

            frequencies,

            psd,

            LOW_FREQ,

            HIGH_FREQ
        )
    )

    features = {}

    absolute_powers = {}

    # --------------------------------------
    # Absolute band powers
    # --------------------------------------

    for band_name, (low, high) in (
        BANDS.items()
    ):

        power = float(

            band_power(

                frequencies,

                psd,

                low,

                high
            )
        )

        absolute_powers[band_name] = power

        features[
            f"Absolute_{band_name}_Power"
        ] = power

    # --------------------------------------
    # Relative band powers
    # --------------------------------------

    for band_name, power in (
        absolute_powers.items()
    ):

        if total_power > EPS:

            relative_power = (
                power / total_power
            )

        else:

            relative_power = 0.0

        features[
            f"Relative_{band_name}_Power"
        ] = float(relative_power)

    # --------------------------------------
    # Remaining spectral features
    # --------------------------------------

    features["Total_Band_Power"] = (
        total_power
    )

    if total_power <= EPS:

        # Frequency features are undefined
        # for a zero-power spectrum.
        # Use zero sentinels and quality flags.

        features["Spectral_Entropy"] = 0.0
        features["Dominant_Frequency"] = 0.0
        features["SEF50"] = 0.0
        features["SEF95"] = 0.0
        features["Spectral_Centroid"] = 0.0

    else:

        features["Spectral_Entropy"] = (

            calculate_spectral_entropy(
                psd_band
            )
        )

        features["Dominant_Frequency"] = (

            float(

                f_band[np.argmax(psd_band)]
            )
        )

        features["SEF50"] = (

            calculate_sef(

                f_band,

                psd_band,

                0.50
            )
        )

        features["SEF95"] = (

            calculate_sef(

                f_band,

                psd_band,

                0.95
            )
        )

        features["Spectral_Centroid"] = (

            float(

                trapezoid(

                    f_band * psd_band,

                    x=f_band

                ) / total_power
            )
        )

        # Verify relative band powers sum to 1.

        relative_sum = sum(

            features[
                f"Relative_{band}_Power"
            ]

            for band in BANDS
        )

        if not np.isclose(
            relative_sum, 1.0
        ):

            raise ValueError(
                "Relative band powers "
                "do not sum to one."
            )

        if features["SEF50"] > (
            features["SEF95"]
        ):

            raise ValueError(
                "Invalid spectral edge frequencies."
            )

    if not np.all(

        np.isfinite(
            list(features.values())
        )
    ):

        raise ValueError(
            "Invalid spectral features."
        )

    return features


# ==========================================
# 7. MULTICHANNEL FEATURE EXTRACTION
# ==========================================

def extract_multichannel_features(
    window, fs, channel_names
):

    if window.ndim != 2:

        raise ValueError(
            "Expected a multichannel EEG window."
        )

    if window.shape[0] != len(channel_names):

        raise ValueError(
            "Channel count mismatch."
        )

    # Calculate PSD for all channels
    # simultaneously along the time axis.

    frequencies, psd = calculate_psd(
        window, fs
    )

    all_features = {}

    for i, channel in enumerate(
        channel_names
    ):

        features = extract_spectral_features(

            frequencies,

            psd[i]
        )

        for name, value in features.items():

            column = (
                f"{channel}__{name}"
            )

            all_features[column] = value

    return all_features, frequencies, psd


# ==========================================
# 8. MATHEMATICAL UNIT TESTS
# ==========================================

def run_unit_tests():

    fs = EXPECTED_FS

    t = np.arange(
        int(WINDOW_SECONDS * fs)
    ) / fs

    # --------------------------------------
    # Parseval's theorem
    # --------------------------------------

    x = (

        30 * np.sin(2 * np.pi * 10 * t)

        +

        20 * np.sin(2 * np.pi * 20 * t)
    )

    X = np.fft.fft(x)

    energy_time = np.sum(x ** 2)

    energy_frequency = (

        np.sum(np.abs(X) ** 2)

        / len(x)
    )

    assert np.isclose(

        energy_time,

        energy_frequency
    )

    # --------------------------------------
    # Welch PSD and band power
    # --------------------------------------

    frequencies, psd = calculate_psd(
        x, fs
    )

    f = extract_spectral_features(

        frequencies,

        psd
    )

    assert np.isclose(

        f["Absolute_Alpha_Power"],

        450,

        rtol=0.01
    )

    assert np.isclose(

        f["Absolute_Beta_Power"],

        200,

        rtol=0.01
    )

    assert np.isclose(

        f["Total_Band_Power"],

        650,

        rtol=0.01
    )

    assert np.isclose(

        f["Relative_Alpha_Power"],

        450 / 650,

        rtol=0.01
    )

    assert np.isclose(

        f["Dominant_Frequency"],

        10
    )

    assert np.isclose(

        f["Spectral_Centroid"],

        8500 / 650,

        rtol=0.01
    )

    # --------------------------------------
    # Entropy tests
    # --------------------------------------

    concentrated = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )

    uniform = np.ones(4)

    assert np.isclose(

        calculate_spectral_entropy(
            concentrated
        ),

        0
    )

    assert np.isclose(

        calculate_spectral_entropy(
            uniform
        ),

        1
    )

    # --------------------------------------
    # Spectral edge test
    # --------------------------------------

    test_frequencies = np.arange(
        0, 11, dtype=float
    )

    uniform_psd = np.ones(11)

    assert np.isclose(

        calculate_sef(

            test_frequencies,

            uniform_psd,

            0.50
        ),

        5
    )

    assert np.isclose(

        calculate_sef(

            test_frequencies,

            uniform_psd,

            0.95
        ),

        9.5
    )

    # --------------------------------------
    # Zero signal test
    # --------------------------------------

    zero_signal = np.zeros_like(t)

    zf, zp = calculate_psd(
        zero_signal, fs
    )

    z = extract_spectral_features(
        zf, zp
    )

    assert z["Total_Band_Power"] == 0

    assert z["Dominant_Frequency"] == 0

    assert np.all(
        np.isfinite(list(z.values()))
    )

    print("\nAll mathematical tests passed.")

    print("\nSynthetic signal features:")

    for name, value in f.items():

        print(
            f"{name:28s}: {value:.6f}"
        )

    # Plot synthetic signal PSD.

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    ax.plot(frequencies, psd)

    ax.set_xlim(0, 40)

    ax.set_xlabel("Frequency (Hz)")

    ax.set_ylabel("PSD (uV^2/Hz)")

    ax.set_title(
        "Synthetic 10 Hz + 20 Hz Signal"
    )

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(

        results_dir / "synthetic_psd_test.png",

        dpi=200
    )


run_unit_tests()


# ==========================================
# 9. LOAD LABELLED WINDOW INDEX
# ==========================================

if not input_path.exists():

    raise FileNotFoundError(
        f"Labelled index not found: {input_path}"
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
    "Start_Seconds",
    "End_Seconds",
    "Window_Samples",
    "Sampling_Frequency",
    "Label_Strict",
    "Seizure_Overlap_Ratio"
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
        "No EEG windows found."
    )

if not windows_df["Window_ID"].is_unique:

    raise ValueError(
        "Duplicate window IDs."
    )

if not windows_df["Label_Strict"].isin(
    [-1, 0, 1]
).all():

    raise ValueError(
        "Invalid window labels."
    )

feature_columns = [

    f"{channel}__{feature}"

    for channel in STANDARD_CHANNELS

    for feature in FEATURE_NAMES
]

expected_features = len(feature_columns)

assert expected_features == 288

print("\nConfiguration:", config_name)

print("Total windows:", len(windows_df))

print("Features per channel:", len(FEATURE_NAMES))

print("Features per window:", expected_features)

print(
    "Frequency spacing:",
    EXPECTED_FS / NFFT,
    "Hz"
)


# ==========================================
# 10. PROCESS ALL EEG WINDOWS
# ==========================================

start_time = perf_counter()

feature_rows = []

quality_rows = []

# Save average PSDs for each strict class.

class_psd_sum = {

    0: np.zeros(
        (len(STANDARD_CHANNELS), NFFT // 2 + 1)
    ),

    1: np.zeros(
        (len(STANDARD_CHANNELS), NFFT // 2 + 1)
    )
}

class_counts = {0: 0, 1: 0}

example_psds = {}

for relative_path, group in (

    windows_df.groupby(
        "NPY_Path",
        sort=False
    )
):

    npy_path = base / str(relative_path)

    metadata_path = npy_path.with_suffix(
        ".json"
    )

    with open(

        metadata_path,

        "r",

        encoding="utf-8"

    ) as file:

        metadata = json.load(file)

    fs = float(
        metadata["sampling_frequency"]
    )

    channel_names = metadata[
        "channel_names"
    ]

    if channel_names != STANDARD_CHANNELS:

        raise ValueError(
            "Channel ordering mismatch."
        )

    if metadata["unit"] != "microvolts":

        raise ValueError(
            "Expected EEG in microvolts."
        )

    if not np.isclose(fs, EXPECTED_FS):

        raise ValueError(
            "Sampling frequency mismatch."
        )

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
            "Recording shape mismatch."
        )

    print("\nProcessing:", npy_path.stem)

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
                "Window sampling rate mismatch."
            )

        start = int(row["Start_Sample"])

        end = int(row["End_Sample"])

        if not (
            0 <= start < end <= data.shape[1]
        ):

            raise ValueError(
                "Invalid EEG window boundaries."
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
                "Unexpected EEG window shape."
            )

        if window.shape[1] != int(
            row["Window_Samples"]
        ):

            raise ValueError(
                "Window metadata mismatch."
            )

        features, frequencies, psd = (

            extract_multichannel_features(

                window,

                fs,

                channel_names
            )
        )

        if len(features) != expected_features:

            raise ValueError(
                "Incorrect feature count."
            )

        feature_row = dict(row)

        feature_row.update(features)

        feature_rows.append(feature_row)

        # ----------------------------------
        # Quality flags
        # ----------------------------------

        zero_power_channels = [

            channel

            for channel in STANDARD_CHANNELS

            if features[
                f"{channel}__Total_Band_Power"
            ] <= EPS
        ]

        if zero_power_channels:

            quality_rows.append({

                "Window_ID":
                    row["Window_ID"],

                "Recording_ID":
                    row["Recording_ID"],

                "Zero_Power_Channel_Count":
                    len(zero_power_channels),

                "Zero_Power_Channels":
                    ", ".join(zero_power_channels)
            })

        # ----------------------------------
        # Accumulate class PSDs
        # ----------------------------------

        label = int(row["Label_Strict"])

        if label in (0, 1):

            class_psd_sum[label] += psd

            class_counts[label] += 1

            # Keep one illustrative window
            # per class for plotting.

            if label not in example_psds:

                example_psds[label] = {

                    "psd": psd.copy(),

                    "window_id":
                        row["Window_ID"],

                    "recording_id":
                        row["Recording_ID"]
                }

    del window
    del data

    print(
        "Total windows processed:",
        len(feature_rows)
    )


# ==========================================
# 11. BUILD FEATURE DATAFRAME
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
        "Non-finite feature matrix."
    )

binary_df = features_df[

    features_df["Label_Strict"].isin([0, 1])

].copy()

binary_df["Label"] = (
    binary_df["Label_Strict"].astype(int)
)

mixed_df = features_df[

    features_df["Label_Strict"] == -1

].copy()

print("\nComplete feature matrix:")

print(feature_matrix.shape)

print("\nBinary feature matrix:")

print(binary_df[feature_columns].shape)

print("\nClass distribution:")

print(binary_df["Label"].value_counts())


# ==========================================
# 12. SAVE FEATURE DATASETS
# ==========================================

features_df.to_csv(

    output_dir / "frequency_domain_features.csv",

    index=False
)

binary_df.to_csv(

    output_dir / "frequency_domain_binary.csv",

    index=False
)

mixed_df.to_csv(

    output_dir / "frequency_domain_mixed.csv",

    index=False
)

pd.DataFrame(

    quality_rows,

    columns=[

        "Window_ID",
        "Recording_ID",
        "Zero_Power_Channel_Count",
        "Zero_Power_Channels"
    ]

).to_csv(

    output_dir
    / "frequency_domain_quality_flags.csv",

    index=False
)

elapsed = perf_counter() - start_time

feature_metadata = {

    "configuration": config_name,

    "feature_type": "frequency_domain",

    "channel_names": STANDARD_CHANNELS,

    "features_per_channel": FEATURE_NAMES,

    "feature_columns": feature_columns,

    "number_of_features": expected_features,

    "sampling_frequency": EXPECTED_FS,

    "frequency_bands": BANDS,

    "analysis_range_hz": [
        LOW_FREQ, HIGH_FREQ
    ],

    "welch": {

        "window": "hann",

        "nperseg": NPERSEG,

        "noverlap": NOVERLAP,

        "nfft": NFFT,

        "detrend": "constant",

        "scaling": "density",

        "average": "mean"
    },

    "frequency_spacing_hz":
        EXPECTED_FS / NFFT,

    "absolute_power_unit": "microvolts_squared",

    "relative_power_unit": "fraction",

    "spectral_entropy": "normalized_base2",

    "band_integration": "trapezoidal",

    "zero_power_threshold_uV2": EPS,

    "undefined_feature_policy":
        "zero sentinel with quality flag",

    "total_windows": len(features_df),

    "binary_windows": len(binary_df),

    "mixed_windows": len(mixed_df),

    "feature_scaling_applied": False,

    "class_balancing_applied": False,

    "extraction_time_seconds": elapsed
}

with open(

    output_dir / "frequency_domain_metadata.json",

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
# 13. CLASS FEATURE STATISTICS
# ==========================================

if not binary_df.empty:

    summary = (

        binary_df.groupby("Label")[
            feature_columns
        ]

        .agg(["mean", "median", "std"])
    )

    summary.columns = [

        f"{feature}__{statistic}"

        for feature, statistic
        in summary.columns
    ]

    summary.to_csv(

        results_dir
        / "class_frequency_statistics.csv"
    )


# ==========================================
# 14. VISUALIZE CLASS PSD COMPARISON
# ==========================================

selected_channel = "FP1-F7"

channel_index = STANDARD_CHANNELS.index(
    selected_channel
)

if all(class_counts[label] > 0 for label in (0, 1)):

    mean_negative_psd = (

        class_psd_sum[0]

        / class_counts[0]
    )

    mean_positive_psd = (

        class_psd_sum[1]

        / class_counts[1]
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.semilogy(

        frequencies,

        np.maximum(
            mean_negative_psd[channel_index],
            1e-20
        ),

        label="Non-seizure mean PSD"
    )

    ax.semilogy(

        frequencies,

        np.maximum(
            mean_positive_psd[channel_index],
            1e-20
        ),

        label="Seizure mean PSD"
    )

    band_colors = [

        "gray",
        "purple",
        "royalblue",
        "green",
        "orange"
    ]

    for (name, (low, high)), color in zip(

        BANDS.items(),

        band_colors
    ):

        ax.axvspan(

            low, high,

            color=color,

            alpha=0.08
        )

        ax.axvline(
            low,
            color=color,
            linestyle="--",
            alpha=0.4
        )

    ax.set_xlim(0.5, 40)

    ax.set_xlabel("Frequency (Hz)")

    ax.set_ylabel("PSD (uV^2/Hz)")

    ax.set_title(
        f"Mean Class PSD - {selected_channel}"
    )

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(

        results_dir / "mean_class_psd.png",

        dpi=200
    )

    # Save average PSD values.

    pd.DataFrame({

        "Frequency_Hz": frequencies,

        "Nonseizure_Mean_PSD":
            mean_negative_psd[channel_index],

        "Seizure_Mean_PSD":
            mean_positive_psd[channel_index]

    }).to_csv(

        results_dir / "mean_class_psd.csv",

        index=False
    )


# ==========================================
# 15. EXAMPLE WINDOW PSD COMPARISON
# ==========================================

if 0 in example_psds and 1 in example_psds:

    fig, axes = plt.subplots(

        2, 1,

        figsize=(12, 8),

        sharex=True,

        sharey=True
    )

    for label, ax in zip(
        [0, 1], axes
    ):

        example = example_psds[label]

        ax.semilogy(

            frequencies,

            np.maximum(

                example["psd"][channel_index],

                1e-20
            )
        )

        name = (

            "Seizure"

            if label == 1

            else "Non-seizure"
        )

        ax.set_title(

            f"{name}: "
            f"{example['window_id']}"
        )

        ax.set_ylabel("PSD (uV^2/Hz)")

        ax.set_xlim(0.5, 40)

        ax.grid(alpha=0.3)

    axes[-1].set_xlabel(
        "Frequency (Hz)"
    )

    fig.tight_layout()

    fig.savefig(

        results_dir / "example_window_psds.png",

        dpi=200
    )


# ==========================================
# 16. RELATIVE BAND POWER COMPARISON
# ==========================================

negative_df = binary_df[
    binary_df["Label"] == 0
]

positive_df = binary_df[
    binary_df["Label"] == 1
]

if not negative_df.empty and not positive_df.empty:

    relative_columns = [

        f"{selected_channel}__Relative_{band}_Power"

        for band in BANDS
    ]

    negative_power = (

        negative_df[relative_columns]

        .mean()

        .to_numpy() * 100
    )

    positive_power = (

        positive_df[relative_columns]

        .mean()

        .to_numpy() * 100
    )

    positions = np.arange(len(BANDS))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(

        positions - width / 2,

        negative_power,

        width,

        label="Non-seizure"
    )

    ax.bar(

        positions + width / 2,

        positive_power,

        width,

        label="Seizure"
    )

    ax.set_xticks(
        positions,
        list(BANDS.keys())
    )

    ax.set_ylabel(
        "Mean relative band power (%)"
    )

    ax.set_title(

        f"Band Power Comparison - "
        f"{selected_channel}"
    )

    ax.legend()

    ax.grid(
        axis="y", alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(

        results_dir
        / "relative_band_power_comparison.png",

        dpi=200
    )


# ==========================================
# 17. FEATURE BOXPLOTS
# ==========================================

selected_features = [

    "Absolute_Delta_Power",

    "Absolute_Alpha_Power",

    "Relative_Beta_Power",

    "Spectral_Entropy",

    "Dominant_Frequency",

    "SEF50",

    "SEF95",

    "Spectral_Centroid"
]

if not negative_df.empty and not positive_df.empty:

    fig, axes = plt.subplots(

        2, 4,

        figsize=(17, 8)
    )

    for ax, feature in zip(

        axes.ravel(),

        selected_features
    ):

        column = (
            f"{selected_channel}__{feature}"
        )

        negative_values = (
            negative_df[column].to_numpy()
        )

        positive_values = (
            positive_df[column].to_numpy()
        )

        ax.boxplot(

            [
                negative_values,
                positive_values
            ],

            showfliers=False
        )

        ax.scatter(

            np.full(len(positive_values), 2),

            positive_values,

            color="indianred",

            s=18
        )

        ax.set_xticks(

            [1, 2],

            ["Non-seizure", "Seizure"]
        )

        ax.set_title(feature)

        ax.grid(alpha=0.25)

    fig.suptitle(

        f"Frequency-Domain Features: "
        f"{selected_channel}"
    )

    fig.tight_layout()

    fig.savefig(

        results_dir
        / "frequency_feature_boxplots.png",

        dpi=200
    )


# ==========================================
# 18. SPECTRAL FEATURE EVOLUTION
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

    event_windows = seizure_windows[

        seizure_windows["Recording_ID"]
        == recording_id
    ]

    left = (

        event_windows["Start_Seconds"].min()

        - 30
    )

    right = (

        event_windows["End_Seconds"].max()

        + 30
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

        "Relative_Delta_Power",

        "Relative_Alpha_Power",

        "Relative_Beta_Power",

        "Spectral_Entropy",

        "Dominant_Frequency",

        "SEF95"
    ]

    fig, axes = plt.subplots(

        len(plot_features),

        1,

        figsize=(14, 13),

        sharex=True
    )

    for ax, feature in zip(

        axes,

        plot_features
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

    axes[-1].set_xlabel(
        "Recording time (seconds)"
    )

    fig.suptitle(

        f"Spectral Feature Evolution: "
        f"{recording_id}"
    )

    fig.tight_layout()

    fig.savefig(

        results_dir
        / "spectral_feature_evolution.png",

        dpi=200
    )


# ==========================================
# 19. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)

print("FREQUENCY FEATURE EXTRACTION SUMMARY")

print("=" * 60)

print("Total windows:", len(features_df))

print("Binary windows:", len(binary_df))

print("Mixed windows:", len(mixed_df))

print("Channels:", len(STANDARD_CHANNELS))

print("Features per channel:", len(FEATURE_NAMES))

print("Total features per window:", expected_features)

print("Quality-flagged windows:", len(quality_rows))

print(
    "Extraction time:",
    round(elapsed, 2),
    "seconds"
)

print("\nFeature datasets saved to:")

print(output_dir)

print("\nPlots saved to:")

print(results_dir)

print("\nFrequency-domain feature extraction completed!")

plt.show()
