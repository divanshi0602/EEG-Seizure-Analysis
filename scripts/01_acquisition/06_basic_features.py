
import mne
import numpy as np
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parents[2]

raw = mne.io.read_raw_edf(
    base / "data" / "raw" / "chb01_03.edf",
    preload=True
)

fs = int(raw.info["sfreq"])

# Extract all channels
non_seizure = raw.get_data(
    start=100 * fs,
    stop=140 * fs
) * 1e6

seizure = raw.get_data(
    start=2996 * fs,
    stop=3036 * fs
) * 1e6

# Function for feature extraction
def extract_features(signal):
    return {
        "Mean": np.mean(signal),
        "Variance": np.var(signal),
        "RMS": np.sqrt(np.mean(signal ** 2)),
        "Peak_to_Peak": np.ptp(signal)
    }

rows = []

# Calculate features for every EEG channel
for i, channel in enumerate(raw.ch_names):

    normal_features = extract_features(non_seizure[i])
    seizure_features = extract_features(seizure[i])

    rows.append({
        "Channel": channel,
        "Label": 0,
        **normal_features
    })

    rows.append({
        "Channel": channel,
        "Label": 1,
        **seizure_features
    })

# Create feature table
df = pd.DataFrame(rows)

print(df.round(3).to_string(index=False))

# Save features
results = base / "results"
results.mkdir(exist_ok=True)

df.to_csv(
    results / "basic_features.csv",
    index=False
)

print("\nFeatures saved successfully!")
