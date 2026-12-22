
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


processed_dir = base / "data" / "processed"

annotation_dir = base / "data" / "annotations"

segmentation_dir = base / "data" / "segmentation"

results_dir = base / "results" / "segmentation"

segmentation_dir.mkdir(parents=True, exist_ok=True)

results_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. SEGMENTATION PARAMETERS
# ==========================================

WINDOW_SECONDS = 5

OVERLAP_PERCENT = 0

EDGE_MARGIN_SECONDS = 10

EXPECTED_CHANNELS = 18

EXPECTED_FS = 256


# Validate parameters.

if WINDOW_SECONDS <= 0:

    raise ValueError(
        "Window duration must be positive."
    )

if not 0 <= OVERLAP_PERCENT < 100:

    raise ValueError(
        "Overlap must be between 0 and 100%."
    )

if EDGE_MARGIN_SECONDS < 0:

    raise ValueError(
        "Edge margin cannot be negative."
    )


# ==========================================
# 3. LOAD ANNOTATIONS
# ==========================================

annotation_path = (
    annotation_dir / "annotations.json"
)

if not annotation_path.exists():

    raise FileNotFoundError(
        "Run 13_parse_annotations.py first."
    )

with open(
    annotation_path,
    "r",
    encoding="utf-8"
) as file:

    annotations = json.load(file)

if not annotations:

    raise ValueError(
        "No recording annotations found."
    )


print("=" * 60)

print("EEG SEGMENTATION PIPELINE")

print("=" * 60)

print("\nRecordings:", len(annotations))

print("Window duration:", WINDOW_SECONDS, "s")

print("Overlap:", OVERLAP_PERCENT, "%")

print("Edge margin:", EDGE_MARGIN_SECONDS, "s")


# ==========================================
# 4. SEGMENTATION FUNCTION
# ==========================================

def generate_window_boundaries(
    n_samples,
    fs,
    window_seconds,
    overlap_percent,
    edge_margin_seconds
):

    # Convert duration into samples.

    window_samples = int(
        round(window_seconds * fs)
    )

    stride_samples = int(
        round(
            window_samples
            * (1 - overlap_percent / 100)
        )
    )

    edge_samples = int(
        round(edge_margin_seconds * fs)
    )

    if window_samples <= 0:

        raise ValueError(
            "Window length is too small."
        )

    if stride_samples <= 0:

        raise ValueError(
            "Stride must be positive."
        )

    # Define usable recording boundaries.

    usable_start = edge_samples

    usable_end = n_samples - edge_samples

    usable_samples = (
        usable_end - usable_start
    )

    if usable_samples < window_samples:

        raise ValueError(
            "Recording is too short for segmentation."
        )

    # Calculate expected number of windows.

    expected_windows = (

        (usable_samples - window_samples)

        // stride_samples

    ) + 1

    # Generate starting sample indices.

    starts = np.arange(

        usable_start,

        usable_end - window_samples + 1,

        stride_samples,

        dtype=np.int64
    )

    # Calculate ending sample indices.

    ends = starts + window_samples

    # Verify the theoretical window count.

    if len(starts) != expected_windows:

        raise ValueError(
            "Window count verification failed."
        )

    # Verify all windows remain inside
    # the usable recording region.

    if np.any(starts < usable_start):

        raise ValueError(
            "Window begins before usable region."
        )

    if np.any(ends > usable_end):

        raise ValueError(
            "Window exceeds usable region."
        )

    if not np.all(
        ends - starts == window_samples
    ):

        raise ValueError(
            "Inconsistent window lengths."
        )

    return {

        "starts": starts,

        "ends": ends,

        "window_samples": window_samples,

        "stride_samples": stride_samples,

        "usable_start": usable_start,

        "usable_end": usable_end,

        "usable_samples": usable_samples,

        "expected_windows": expected_windows
    }


# ==========================================
# 5. PROCESS ALL RECORDINGS
# ==========================================

window_rows = []

summary_rows = []

recording_paths = {}

global_window_id = 0


for recording_id, metadata in annotations.items():

    print("\n" + "=" * 60)

    print("Recording:", recording_id)

    patient_id = metadata["patient_id"]

    subject_group = metadata["subject_group"]

    fs = float(
        metadata["sampling_frequency"]
    )

    n_samples = int(
        metadata["number_of_samples"]
    )

    if fs != EXPECTED_FS:

        raise ValueError(
            f"Unexpected sampling rate: {recording_id}"
        )

    # Find corresponding processed NPY file.

    matches = sorted(

        processed_dir.rglob(
            f"{recording_id}.npy"
        )
    )

    if len(matches) != 1:

        raise ValueError(

            f"Expected one NPY file for "
            f"{recording_id}, found {len(matches)}"
        )

    npy_path = matches[0]

    recording_paths[recording_id] = npy_path

    # Open EEG using memory mapping.

    data = np.load(

        npy_path,

        mmap_mode="r",

        allow_pickle=False
    )

    print("EEG shape:", data.shape)

    print("Data type:", data.dtype)

    # Verify recording dimensions.

    expected_shape = (
        EXPECTED_CHANNELS,
        n_samples
    )

    if data.shape != expected_shape:

        raise ValueError(

            f"Unexpected shape for {recording_id}: "

            f"{data.shape}"
        )

    # Generate window boundaries.

    segmentation = generate_window_boundaries(

        n_samples=n_samples,

        fs=fs,

        window_seconds=WINDOW_SECONDS,

        overlap_percent=OVERLAP_PERCENT,

        edge_margin_seconds=EDGE_MARGIN_SECONDS
    )

    starts = segmentation["starts"]

    ends = segmentation["ends"]

    window_samples = segmentation[
        "window_samples"
    ]

    stride_samples = segmentation[
        "stride_samples"
    ]

    # Create metadata for each window.

    for local_id, (start, end) in enumerate(

        zip(starts, ends)
    ):

        start = int(start)

        end = int(end)

        window_rows.append({

            "Window_ID": global_window_id,

            "Local_Window_ID": local_id,

            "Patient_ID": patient_id,

            "Subject_Group": subject_group,

            "Recording_ID": recording_id,

            "NPY_Path": str(
                npy_path.relative_to(base)
            ),

            "Start_Sample": start,

            "End_Sample": end,

            "Start_Seconds": start / fs,

            "End_Seconds": end / fs,

            "Window_Seconds": (
                end - start
            ) / fs,

            "Window_Samples": window_samples,

            "Stride_Samples": stride_samples,

            "Sampling_Frequency": fs,

            "Channels": EXPECTED_CHANNELS
        })

        global_window_id += 1

    # Verify first and last window shapes.

    first_window = data[

        :,

        int(starts[0]):int(ends[0])
    ]

    last_window = data[

        :,

        int(starts[-1]):int(ends[-1])
    ]

    expected_window_shape = (

        EXPECTED_CHANNELS,

        window_samples
    )

    if first_window.shape != expected_window_shape:

        raise ValueError(
            "Invalid first window shape."
        )

    if last_window.shape != expected_window_shape:

        raise ValueError(
            "Invalid last window shape."
        )

    # Calculate actual unused tail.

    unused_tail = (

        segmentation["usable_end"]

        - int(ends[-1])
    )

    summary_rows.append({

        "Recording_ID": recording_id,

        "Patient_ID": patient_id,

        "Subject_Group": subject_group,

        "Total_Samples": n_samples,

        "Usable_Samples": segmentation[
            "usable_samples"
        ],

        "Window_Samples": window_samples,

        "Stride_Samples": stride_samples,

        "Actual_Overlap_Percent": (

            100 * (
                1 - stride_samples / window_samples
            )
        ),

        "Number_of_Windows": len(starts),

        "First_Window_Start": int(starts[0]),

        "Last_Window_End": int(ends[-1]),

        "Unused_Tail_Samples": unused_tail
    })

    print("Window samples:", window_samples)

    print("Stride samples:", stride_samples)

    print("Number of windows:", len(starts))

    print(
        "First window:",
        starts[0] / fs,
        "to",
        ends[0] / fs,
        "seconds"
    )

    print(
        "Last window:",
        starts[-1] / fs,
        "to",
        ends[-1] / fs,
        "seconds"
    )

    print("Window shape:", first_window.shape)

    print("Unused tail samples:", unused_tail)

    # Release references to memory-mapped data.

    del first_window, last_window, data


# ==========================================
# 6. CREATE WINDOW INDEX
# ==========================================

windows_df = pd.DataFrame(window_rows)

summary_df = pd.DataFrame(summary_rows)

if windows_df.empty:

    raise ValueError(
        "No EEG windows were generated."
    )

if not windows_df["Window_ID"].is_unique:

    raise ValueError(
        "Duplicate global window IDs found."
    )

if len(windows_df) != summary_df[
    "Number_of_Windows"
].sum():

    raise ValueError(
        "Total window count mismatch."
    )


# ==========================================
# 7. SAVE SEGMENTATION RESULTS
# ==========================================

# Separate configurations to prevent
# accidental overwriting of experiments.

config_name = (

    f"window_{WINDOW_SECONDS:g}s"

    f"_overlap_{OVERLAP_PERCENT:g}"

    f"_edge_{EDGE_MARGIN_SECONDS:g}s"
)

config_dir = segmentation_dir / config_name

config_dir.mkdir(
    parents=True,
    exist_ok=True
)

plot_dir = results_dir / config_name

plot_dir.mkdir(
    parents=True,
    exist_ok=True
)

windows_df.to_csv(

    config_dir / "window_index.csv",

    index=False
)

summary_df.to_csv(

    config_dir / "segmentation_summary.csv",

    index=False
)

configuration = {

    "window_seconds": WINDOW_SECONDS,

    "overlap_percent": OVERLAP_PERCENT,

    "edge_margin_seconds": EDGE_MARGIN_SECONDS,

    "expected_channels": EXPECTED_CHANNELS,

    "sampling_frequency": EXPECTED_FS,

    "total_windows": len(windows_df),

    "interval_convention": "start_inclusive_end_exclusive"
}

with open(

    config_dir / "segmentation_config.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        configuration,

        file,

        indent=4
    )


# ==========================================
# 8. FUNCTION TO LOAD ONE EEG WINDOW
# ==========================================

def load_eeg_window(window_row):

    file_path = base / window_row["NPY_Path"]

    data = np.load(

        file_path,

        mmap_mode="r",

        allow_pickle=False
    )

    start = int(window_row["Start_Sample"])

    end = int(window_row["End_Sample"])

    # Copy only the selected window into RAM.

    window = np.array(

        data[:, start:end],

        copy=True
    )

    if window.shape != (

        int(window_row["Channels"]),

        int(window_row["Window_Samples"])
    ):

        raise ValueError(
            "Loaded window has incorrect shape."
        )

    if not np.isfinite(window).all():

        raise ValueError(
            "Window contains invalid numerical values."
        )

    return window


# ==========================================
# 9. VISUALIZE CONSECUTIVE WINDOWS
# ==========================================

first_recording = windows_df.iloc[0][
    "Recording_ID"
]

example_rows = windows_df[

    windows_df["Recording_ID"] == first_recording

].head(4)

fig, axes = plt.subplots(

    len(example_rows),

    1,

    figsize=(13, 3 * len(example_rows)),

    sharey=True,

    squeeze=False
)

channel_index = 0

for ax, (_, row) in zip(

    axes[:, 0],

    example_rows.iterrows()
):

    window = load_eeg_window(row)

    fs = row["Sampling_Frequency"]

    time = (

        row["Start_Seconds"]

        + np.arange(window.shape[1]) / fs
    )

    ax.plot(

        time,

        window[channel_index],

        linewidth=0.9
    )

    ax.set_title(

        f"Window {row['Window_ID']} | "

        f"{row['Start_Seconds']:.2f} - "

        f"{row['End_Seconds']:.2f} s"
    )

    ax.set_ylabel("Amplitude (uV)")

    ax.set_xlabel("Recording time (s)")

    ax.grid(alpha=0.3)

fig.suptitle(

    f"Consecutive EEG Windows - {first_recording}"
)

fig.tight_layout()

fig.savefig(

    plot_dir / "consecutive_windows.png",

    dpi=200
)


# ==========================================
# 10. VISUALIZE WINDOWS NEAR A SEIZURE
# ==========================================

# Find the first recording containing
# an annotated seizure.

seizure_recording = next(

    (

        recording_id

        for recording_id, metadata
        in annotations.items()

        if metadata["seizures"]
    ),

    None
)

if seizure_recording is not None:

    seizure = annotations[
        seizure_recording
    ]["seizures"][0]

    fs = annotations[
        seizure_recording
    ]["sampling_frequency"]

    seizure_start = seizure["start_seconds"]

    seizure_end = seizure["end_seconds"]

    data = np.load(

        recording_paths[seizure_recording],

        mmap_mode="r",

        allow_pickle=False
    )

    plot_start = max(

        0,

        seizure_start - 15
    )

    plot_end = min(

        data.shape[1] / fs,

        seizure_start + 20
    )

    start_sample = int(
        round(plot_start * fs)
    )

    end_sample = int(
        round(plot_end * fs)
    )

    time = np.arange(

        start_sample,

        end_sample

    ) / fs

    signal = data[

        channel_index,

        start_sample:end_sample
    ]

    fig, ax = plt.subplots(

        figsize=(15, 5)
    )

    ax.plot(

        time,

        signal,

        linewidth=0.8,

        color="steelblue",

        label="Filtered EEG"
    )

    ax.axvspan(

        seizure_start,

        min(seizure_end, plot_end),

        color="red",

        alpha=0.12,

        label="Annotated seizure"
    )

    nearby_windows = windows_df[

        (
            windows_df["Recording_ID"]
            == seizure_recording
        )

        &

        (
            windows_df["End_Seconds"]
            > plot_start
        )

        &

        (
            windows_df["Start_Seconds"]
            < plot_end
        )
    ]

    # Show segmentation boundaries.

    for _, row in nearby_windows.iterrows():

        start = row["Start_Seconds"]

        end = row["End_Seconds"]

        ax.axvline(

            start,

            color="black",

            linestyle="--",

            alpha=0.45
        )

        ax.axvline(

            end,

            color="black",

            linestyle="--",

            alpha=0.45
        )

        center = (start + end) / 2

        if plot_start <= center <= plot_end:

            ax.text(

                center,

                0.95,

                f"W{row['Local_Window_ID']}",

                transform=ax.get_xaxis_transform(),

                ha="center",

                fontsize=8
            )

    ax.set_xlim(plot_start, plot_end)

    ax.set_xlabel("Recording time (seconds)")

    ax.set_ylabel("Amplitude (uV)")

    ax.set_title(

        f"EEG Segmentation Near Seizure Onset - "

        f"{seizure_recording}"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        plot_dir / "seizure_region_windows.png",

        dpi=200
    )

    del signal, data


# ==========================================
# 11. FINAL SEGMENTATION SUMMARY
# ==========================================

print("\n" + "=" * 60)

print("FINAL SEGMENTATION SUMMARY")

print("=" * 60)

print("Total recordings:", len(summary_df))

print("Total windows:", len(windows_df))

print("Window duration:", WINDOW_SECONDS, "s")

print("Overlap:", OVERLAP_PERCENT, "%")

print("\nRecording summary:")

print(

    summary_df[

        [

            "Recording_ID",

            "Window_Samples",

            "Stride_Samples",

            "Number_of_Windows"

        ]

    ].to_string(index=False)
)

print("\nFirst five window entries:")

print(

    windows_df[

        [

            "Window_ID",

            "Recording_ID",

            "Start_Sample",

            "End_Sample",

            "Start_Seconds",

            "End_Seconds"

        ]

    ].head().to_string(index=False)
)

print("\nSegmentation files saved to:")

print(config_dir)

print("\nEEG segmentation completed!")

plt.show()
