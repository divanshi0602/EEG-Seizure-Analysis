
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


base = Path(__file__).resolve().parent

workspace = base / "batch_workspace"

config = "window_5s_overlap_0_edge_10s"

data_dir = (
    workspace / "data"
    / "final_dataset" / config
)

stats_dir = (
    workspace / "results"
    / "statistical_analysis"
)

results_dir = (
    workspace / "results"
    / "eeg_visualization"
)

results_dir.mkdir(parents=True, exist_ok=True)


# Load strictly labelled EEG windows

df = pd.read_csv(
    data_dir / "combined_features_binary.csv"
)


# Load all windows, including mixed windows

all_windows = pd.read_csv(
    data_dir / "combined_features_all.csv"
)


# Load Experiment 23 results

patient_effects = pd.read_csv(
    stats_dir / "patient_effect_summary.csv"
)


# Load seizure annotations

with open(
    workspace / "data" / "annotations"
    / "annotations.json",
    encoding="utf-8"
) as file:

    annotations = json.load(file)


# Separate the two classes

nonseizure = df[df["Label"] == 0]

seizure = df[df["Label"] == 1]


print("=" * 60)
print("EEG VISUALIZATION AND INTERPRETATION")
print("=" * 60)

print("Binary windows:", len(df))

print("All windows:", len(all_windows))

print("Patient groups:", df["Subject_Group"].nunique())

print("Statistical results loaded successfully.")


# Standard EEG channel order

channels = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ"
]


# Separate channel names and feature types

patient_effects[
    ["Channel", "Feature_Type"]
] = patient_effects["Feature"].str.split(
    "__", n=1, expand=True
)


# Select important features for visualization

selected_features = [
    "RMS",
    "Variance",
    "Peak_to_Peak",
    "Line_Length",
    "Hjorth_Mobility",
    "Hjorth_Complexity",
    "Spectral_Entropy",
    "Dominant_Frequency",
    "Relative_Delta_Power",
    "Relative_Theta_Power",
    "Relative_Alpha_Power",
    "Relative_Beta_Power",
    "Relative_Gamma_Power"
]


# Convert statistical results into a matrix

heatmap = patient_effects.pivot(
    index="Channel",
    columns="Feature_Type",
    values="Median_Cohens_d"
)

heatmap = heatmap.reindex(
    index=channels,
    columns=selected_features
)


# Save the numerical matrix

heatmap.to_csv(
    results_dir / "channel_effect_matrix.csv"
)


# Generate heatmap

values = heatmap.to_numpy(dtype=float)

finite_values = values[np.isfinite(values)]

if len(finite_values) == 0:
    raise ValueError("No valid effect sizes.")

limit = max(np.max(np.abs(finite_values)), 0.01)

cmap = plt.get_cmap("RdBu").copy()

cmap.set_bad("lightgray")


plt.figure(figsize=(14, 9))

image = plt.imshow(
    np.ma.masked_invalid(values),
    cmap=cmap,
    aspect="auto",
    vmin=-limit,
    vmax=limit
)

plt.colorbar(
    image,
    label="Median patient Cohen's d"
)

plt.xticks(
    range(len(selected_features)),
    selected_features,
    rotation=60,
    ha="right"
)

plt.yticks(
    range(len(channels)),
    channels
)

plt.title("Channel-wise EEG Feature Differences")

plt.tight_layout()

plt.savefig(
    results_dir / "channel_feature_heatmap.png",
    dpi=250
)

print("Channel heatmap generated.")


bands = [
    "Delta", "Theta", "Alpha",
    "Beta", "Gamma"
]

selected_channel = "FP1-F7"

band_results = []


# Compare absolute and relative band power

for power_type in ["Absolute", "Relative"]:

    for band in bands:

        feature = (
            f"{selected_channel}__"
            f"{power_type}_{band}_Power"
        )

        patient_means = df.groupby(
            ["Subject_Group", "Label"]
        )[feature].mean().unstack()

        # Keep patients with both classes

        patient_means = patient_means.reindex(
            columns=[0, 1]
        ).dropna()

        if patient_means.empty:
            raise ValueError(
                "No patients with both classes."
            )

        normal_mean = patient_means[0].mean()

        seizure_mean = patient_means[1].mean()

        if power_type == "Relative":

            normal_mean *= 100

            seizure_mean *= 100

        band_results.append({

            "Band": band,

            "Power_Type": power_type,

            "Nonseizure": normal_mean,

            "Seizure": seizure_mean,

            "Patients": len(patient_means)

        })


band_df = pd.DataFrame(band_results)

band_df.to_csv(
    results_dir / "band_power_comparison.csv",
    index=False
)


# Generate separate graphs

for power_type in ["Absolute", "Relative"]:

    plot_df = band_df[
        band_df["Power_Type"] == power_type
    ]

    x = np.arange(len(bands))

    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        x - width / 2,
        plot_df["Nonseizure"],
        width,
        label="Non-seizure"
    )

    plt.bar(
        x + width / 2,
        plot_df["Seizure"],
        width,
        label="Seizure"
    )

    plt.xticks(x, bands)

    if power_type == "Absolute":

        plt.ylabel("Band power (µV²)")

    else:

        plt.ylabel("Relative band power (%)")

    plt.title(
        f"{power_type} Band Power: "
        f"{selected_channel}"
    )

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        results_dir /
        f"{power_type.lower()}_band_power.png",
        dpi=250
    )


print("Frequency band comparisons generated.")


channel_results = []

for channel in channels:

    feature = f"{channel}__RMS"

    patient_medians = df.groupby(
        ["Subject_Group", "Label"]
    )[feature].median().unstack()

    patient_medians = patient_medians.reindex(
        columns=[0, 1]
    ).dropna()

    if patient_medians.empty:
        continue

    channel_results.append({

        "Channel": channel,

        "Nonseizure_RMS":
            patient_medians[0].median(),

        "Seizure_RMS":
            patient_medians[1].median(),

        "Patients": len(patient_medians)

    })


channel_df = pd.DataFrame(channel_results)

channel_df.to_csv(
    results_dir / "channel_rms_comparison.csv",
    index=False
)


x = np.arange(len(channel_df))

width = 0.35

plt.figure(figsize=(14, 6))

plt.bar(
    x - width / 2,
    channel_df["Nonseizure_RMS"],
    width,
    label="Non-seizure"
)

plt.bar(
    x + width / 2,
    channel_df["Seizure_RMS"],
    width,
    label="Seizure"
)

plt.xticks(
    x,
    channel_df["Channel"],
    rotation=60,
    ha="right"
)

plt.ylabel("Median patient RMS (µV)")

plt.title("RMS Amplitude Across EEG Channels")

plt.legend()

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    results_dir / "channel_rms_comparison.png",
    dpi=250
)

print("Channel RMS comparison generated.")


recording = "chb01_03"

channel = "FP1-F7"

event_index = 0


# Obtain seizure interval from annotations

event = annotations[recording]["seizures"][
    event_index
]

seizure_start = event["start_seconds"]

seizure_end = event["end_seconds"]


# Select the recording

recording_df = all_windows[
    all_windows["Recording_ID"] == recording
].copy()


# Select windows around the seizure

before = 60

after = 60

region = recording_df[
    (recording_df["Start_Seconds"]
     >= seizure_start - before)
    &
    (recording_df["End_Seconds"]
     <= seizure_end + after)
].copy()

region = region.sort_values("Start_Seconds")

if region.empty:
    raise ValueError(
        "No windows found around this seizure."
    )


# Calculate window centre relative to onset

region["Relative_Time"] = (

    (
        region["Start_Seconds"]
        + region["End_Seconds"]
    ) / 2

    - seizure_start

)


# Select features

temporal_features = {

    "RMS": "RMS amplitude (µV)",

    "Line_Length": "Line length (µV)",

    "Spectral_Entropy": "Spectral entropy",

    "Absolute_Beta_Power": "Beta power (µV²)"

}


# Generate feature evolution graphs

fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 10),
    sharex=True
)

for ax, (feature, ylabel) in zip(
    axes,
    temporal_features.items()
):

    column = f"{channel}__{feature}"

    ax.plot(
        region["Relative_Time"],
        region[column],
        marker="o",
        markersize=3
    )

    # Highlight the seizure interval

    ax.axvspan(
        0,
        seizure_end - seizure_start,
        color="red",
        alpha=0.12,
        label="Annotated seizure"
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_ylabel(ylabel)

    ax.grid(alpha=0.3)

    ax.legend(loc="upper right")


axes[-1].set_xlabel(
    "Time relative to seizure onset (seconds)"
)

fig.suptitle(
    f"Seizure Feature Evolution: "
    f"{recording} | {channel}"
)

plt.tight_layout()

plt.savefig(
    results_dir / "seizure_feature_evolution.png",
    dpi=250
)


# Save numerical results

region.to_csv(
    results_dir / "seizure_evolution_data.csv",
    index=False
)

print("Seizure feature evolution generated.")


print("\n" + "=" * 60)
print("EEG VISUALIZATION SUMMARY")
print("=" * 60)


# Largest patient-wise feature differences

top_features = patient_effects.sort_values(
    "Absolute_Median_Cohens_d",
    ascending=False
).head(10)

print("\nTOP 10 OBSERVED FEATURE DIFFERENCES:")

print(
    top_features[
        [
            "Feature",
            "Median_Cohens_d",
            "Patients",
            "Direction_Consistency_Percent"
        ]
    ].round(3).to_string(index=False)
)


# Calculate channel RMS differences

channel_df["RMS_Difference"] = (

    channel_df["Seizure_RMS"]

    - channel_df["Nonseizure_RMS"]

)

print("\nCHANNEL RMS DIFFERENCES:")

print(
    channel_df.round(3).to_string(
        index=False
    )
)


print("\nFREQUENCY BAND COMPARISON:")

print(
    band_df.round(3).to_string(
        index=False
    )
)


print("\nRecording analysed:", recording)

print("Seizure onset:", seizure_start)

print("Seizure end:", seizure_end)

print(
    "Seizure duration:",
    seizure_end - seizure_start
)

print("\nResults saved in:")

print(results_dir)

print("\nEEG VISUALIZATION COMPLETED!")

plt.show()
