
import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

file_path = (
    Path(__file__).resolve().parents[2]
    / "data" / "raw" / "chb01_03.edf"
)

raw = mne.io.read_raw_edf(file_path, preload=True)

fs = raw.info["sfreq"]

# Select the first 10 seconds
duration = 10
n_samples = int(duration * fs)

# Extract the first EEG channel
eeg = raw.get_data(
    picks=[0],
    start=0,
    stop=n_samples
)[0]

# Convert volts to microvolts
eeg = eeg * 1e6

# Generate time axis
time = np.arange(n_samples) / fs

# Plot EEG signal
plt.figure(figsize=(12, 4))
plt.plot(time, eeg, linewidth=0.8)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (microvolts)")
plt.title("EEG Signal - " + raw.ch_names[0])
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
