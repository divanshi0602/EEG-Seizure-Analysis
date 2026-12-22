
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# Project directory
base = Path(__file__).resolve().parent

config = "window_5s_overlap_0_edge_10s"

# Input directory
data_dir = (
    base / "batch_workspace"
    / "data" / "final_dataset"
    / config
)

# Output directory
results_dir = (
    base / "batch_workspace"
    / "results" / "statistical_analysis"
)

results_dir.mkdir(parents=True, exist_ok=True)


# Load EEG features
df = pd.read_csv(
    data_dir / "combined_features_binary.csv"
)

# Load feature names
with open(
    data_dir / "feature_names.json",
    encoding="utf-8"
) as file:
    feature_names = json.load(file)


# Basic verification
assert len(feature_names) == 522
assert set(df["Label"].unique()) == {0, 1}
assert df["Window_ID"].is_unique
assert np.isfinite(df[feature_names].to_numpy()).all()


print("=" * 60)
print("STATISTICAL ANALYSIS OF EEG FEATURES")
print("=" * 60)

print("Total windows:", len(df))
print("Total features:", len(feature_names))

print(
    "Independent patient groups:",
    df["Subject_Group"].nunique()
)

print("\nClass distribution:")
print(df["Label"].value_counts())


# Separate seizure and non-seizure windows

nonseizure = df[df["Label"] == 0]

seizure = df[df["Label"] == 1]


print("\nNon-seizure windows:", len(nonseizure))

print("Seizure windows:", len(seizure))

print(
    "Class imbalance ratio:",
    round(len(nonseizure) / len(seizure), 2)
)


# Compare one example feature

example_feature = "FP1-F7__RMS"

print("\nEXAMPLE FEATURE:", example_feature)

print("\nNon-seizure statistics:")

print(
    nonseizure[example_feature].describe()
)

print("\nSeizure statistics:")

print(
    seizure[example_feature].describe()
)


def cohens_d(group0, group1):

    n0 = len(group0)
    n1 = len(group1)

    if n0 < 2 or n1 < 2:
        return np.nan

    mean0 = np.mean(group0)
    mean1 = np.mean(group1)

    var0 = np.var(group0, ddof=1)
    var1 = np.var(group1, ddof=1)

    pooled_variance = (
        (n0 - 1) * var0
        + (n1 - 1) * var1
    ) / (n0 + n1 - 2)

    pooled_std = np.sqrt(pooled_variance)

    if pooled_std == 0:
        return np.nan

    d = (mean1 - mean0) / pooled_std

    return d


# Test the function using our theoretical example

test_normal = np.array([20, 25, 22, 18, 30])

test_seizure = np.array([45, 55, 60, 50, 65])

test_d = cohens_d(
    test_normal,
    test_seizure
)

print("\nSynthetic Cohen's d test:", test_d)

assert np.isclose(test_d, 32 / 6.5)

print("Cohen's d function verified.")



statistics = []

for feature in feature_names:

    x0 = nonseizure[feature].to_numpy()

    x1 = seizure[feature].to_numpy()

    d = cohens_d(x0, x1)

    channel, feature_type = feature.split("__", 1)

    statistics.append({

        "Feature": feature,

        "Channel": channel,

        "Feature_Type": feature_type,

        "Nonseizure_Mean": np.mean(x0),

        "Seizure_Mean": np.mean(x1),

        "Nonseizure_Median": np.median(x0),

        "Seizure_Median": np.median(x1),

        "Nonseizure_STD": np.std(x0, ddof=1),

        "Seizure_STD": np.std(x1, ddof=1),

        "Nonseizure_IQR":
            np.percentile(x0, 75)
            - np.percentile(x0, 25),

        "Seizure_IQR":
            np.percentile(x1, 75)
            - np.percentile(x1, 25),

        "Mean_Difference":
            np.mean(x1) - np.mean(x0),

        "Cohens_d": d,

        "Absolute_Cohens_d": abs(d)
    })


stats_df = pd.DataFrame(statistics)

stats_df = stats_df.sort_values(
    "Absolute_Cohens_d",
    ascending=False
)


# Save statistical results

stats_df.to_csv(
    results_dir / "feature_statistics.csv",
    index=False
)


print("\nTOP 10 FEATURES: POOLED ANALYSIS")

print(
    stats_df[
        ["Feature", "Cohens_d"]
    ].head(10).to_string(index=False)
)


patient_statistics = []

# Minimum windows required in each class
MIN_WINDOWS = 5

for patient, patient_df in df.groupby("Subject_Group"):

    patient_normal = patient_df[
        patient_df["Label"] == 0
    ]

    patient_seizure = patient_df[
        patient_df["Label"] == 1
    ]

    n0 = len(patient_normal)
    n1 = len(patient_seizure)

    print(
        f"\n{patient}: "
        f"Non-seizure={n0}, Seizure={n1}"
    )

    # Skip patients with insufficient windows
    if n0 < MIN_WINDOWS or n1 < MIN_WINDOWS:

        print("Insufficient windows. Skipping.")

        continue

    for feature in feature_names:

        x0 = patient_normal[feature].to_numpy()

        x1 = patient_seizure[feature].to_numpy()

        d = cohens_d(x0, x1)

        patient_statistics.append({

            "Patient": patient,

            "Feature": feature,

            "Nonseizure_Windows": n0,

            "Seizure_Windows": n1,

            "Nonseizure_Mean": np.mean(x0),

            "Seizure_Mean": np.mean(x1),

            "Nonseizure_Median": np.median(x0),

            "Seizure_Median": np.median(x1),

            "Cohens_d": d
        })


patient_stats = pd.DataFrame(patient_statistics)

if patient_stats.empty:
    raise ValueError(
        "No patients have sufficient windows "
        "in both classes."
    )

patient_stats.to_csv(
    results_dir / "patient_feature_statistics.csv",
    index=False
)


# Summarize results across patients

summary = []

for feature, feature_df in patient_stats.groupby("Feature"):

    effects = feature_df["Cohens_d"].dropna()

    if len(effects) == 0:
        continue

    positive = np.mean(effects > 0) * 100

    negative = np.mean(effects < 0) * 100

    median_d = effects.median()

    summary.append({

        "Feature": feature,

        "Patients": len(effects),

        "Median_Cohens_d": median_d,

        "Absolute_Median_Cohens_d": abs(median_d),

        "Positive_Percentage": positive,

        "Negative_Percentage": negative,

        "Direction_Consistency_Percent":
            max(positive, negative)
    })


summary_df = pd.DataFrame(summary)

if summary_df.empty:
    raise ValueError("No valid patient effect sizes.")

summary_df = summary_df.sort_values(
    "Absolute_Median_Cohens_d",
    ascending=False
)

summary_df.to_csv(
    results_dir / "patient_effect_summary.csv",
    index=False
)


print("\nTOP 10 FEATURES: PATIENT-WISE ANALYSIS")

print(
    summary_df.head(10).round(3).to_string(
        index=False
    )
)


# ==========================================
# GRAPH 1: RMS BOXPLOT
# ==========================================

plt.figure(figsize=(7, 5))

plt.boxplot(
    [
        nonseizure[example_feature],
        seizure[example_feature]
    ],
    showfliers=False
)

plt.xticks([1, 2], ["Non-seizure", "Seizure"])

plt.ylabel("RMS amplitude (µV)")

plt.title("RMS comparison: FP1-F7")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    results_dir / "rms_boxplot.png",
    dpi=200
)


# ==========================================
# GRAPH 2: TOP 15 POOLED EFFECT SIZES
# ==========================================

top_features = stats_df.dropna(
    subset=["Cohens_d"]
).head(15).iloc[::-1]

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Feature"],
    top_features["Cohens_d"],
    color=[
        "steelblue" if d >= 0 else "indianred"
        for d in top_features["Cohens_d"]
    ]
)

plt.axvline(0, color="black")

plt.xlabel("Cohen's d")

plt.title("Largest pooled EEG feature differences")

plt.tight_layout()

plt.savefig(
    results_dir / "pooled_effect_sizes.png",
    dpi=200
)


# ==========================================
# GRAPH 3: TOP 15 PATIENT-WISE EFFECT SIZES
# ==========================================

top_patient = summary_df.head(15).iloc[::-1]

plt.figure(figsize=(11, 7))

plt.barh(
    top_patient["Feature"],
    top_patient["Median_Cohens_d"],
    color=[
        "steelblue" if d >= 0 else "indianred"
        for d in top_patient["Median_Cohens_d"]
    ]
)

plt.axvline(0, color="black")

plt.xlabel("Median patient Cohen's d")

plt.title("Largest patient-wise EEG feature differences")

plt.tight_layout()

plt.savefig(
    results_dir / "patient_effect_sizes.png",
    dpi=200
)


# ==========================================
# GRAPH 4: PATIENT-WISE RMS COMPARISON
# ==========================================

rms_patients = patient_stats[
    patient_stats["Feature"] == example_feature
]

x = np.arange(len(rms_patients))

width = 0.35

plt.figure(figsize=(10, 5))

plt.bar(
    x - width / 2,
    rms_patients["Nonseizure_Median"],
    width,
    label="Non-seizure"
)

plt.bar(
    x + width / 2,
    rms_patients["Seizure_Median"],
    width,
    label="Seizure"
)

plt.xticks(x, rms_patients["Patient"])

plt.ylabel("Median RMS amplitude (µV)")

plt.title("RMS comparison across patients")

plt.legend()

plt.tight_layout()

plt.savefig(
    results_dir / "patient_rms_comparison.png",
    dpi=200
)


# ==========================================
# GRAPH 5: RELATIVE FREQUENCY BAND POWER
# ==========================================

bands = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]

normal_power = []
seizure_power = []

for band in bands:

    feature = f"FP1-F7__Relative_{band}_Power"

    normal_power.append(
        nonseizure[feature].mean() * 100
    )

    seizure_power.append(
        seizure[feature].mean() * 100
    )

x = np.arange(len(bands))

plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    normal_power,
    width,
    label="Non-seizure"
)

plt.bar(
    x + width / 2,
    seizure_power,
    width,
    label="Seizure"
)

plt.xticks(x, bands)

plt.ylabel("Mean relative band power (%)")

plt.title("EEG frequency band comparison: FP1-F7")

plt.legend()

plt.tight_layout()

plt.savefig(
    results_dir / "frequency_band_comparison.png",
    dpi=200
)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("STATISTICAL ANALYSIS SUMMARY")
print("=" * 60)

print("Total windows:", len(df))

print("Non-seizure windows:", len(nonseizure))

print("Seizure windows:", len(seizure))

print("Features analysed:", len(feature_names))

print(
    "Eligible patient groups:",
    patient_stats["Patient"].nunique()
)

print("\nLargest patient-wise feature difference:")

print(summary_df.iloc[0].to_string())

print("\nResults saved in:")
print(results_dir)

print("\nSTATISTICAL ANALYSIS COMPLETED!")

plt.show()
