
import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parents[2]

file_path = base / "data" / "raw" / "chb01_03.edf"

raw = mne.io.read_raw_edf(file_path, preload=True)

fs = int(raw.info["sfreq"])

# Select one EEG channel
channel = 0

# Extract non-seizure EEG
non_seizure = raw.get_data(
    picks=[channel],
    start=100 * fs,
    stop=140 * fs
)[0] * 1e6

# Extract seizure EEG
seizure = raw.get_data(
    picks=[channel],
    start=2996 * fs,
    stop=3036 * fs
)[0] * 1e6

# Generate time axis
time = np.arange(len(seizure)) / fs

# Create two plots with identical scales
fig, ax = plt.subplots(
    2, 1,
    figsize=(14, 7),
    sharex=True,
    sharey=True
)

ax[0].plot(time, non_seizure,
           color="blue", linewidth=0.7)

ax[0].set_title("Non-Seizure EEG")
ax[0].set_ylabel("Amplitude (uV)")
ax[0].grid(alpha=0.3)

ax[1].plot(time, seizure,
           color="red", linewidth=0.7)

ax[1].set_title("Seizure EEG")
ax[1].set_ylabel("Amplitude (uV)")
ax[1].set_xlabel("Time (seconds)")
ax[1].grid(alpha=0.3)

fig.suptitle("EEG Comparison: " + raw.ch_names[channel])

plt.tight_layout()

# Save graph for project report
results = base / "results"
results.mkdir(exist_ok=True)

plt.savefig(
    results / "seizure_comparison.png",
    dpi=300
)

plt.show()
