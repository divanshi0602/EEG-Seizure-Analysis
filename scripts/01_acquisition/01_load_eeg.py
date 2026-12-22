
import mne
from pathlib import Path

# Location of the EEG file
file_path = (
    Path(__file__).resolve().parents[2]
    / "data" / "raw" / "chb01_03.edf"
)

# Load EEG recording
raw = mne.io.read_raw_edf(
    file_path,
    preload=True
)

# Display recording information
print("\nEEG RECORDING INFORMATION")
print("-------------------------")

print("Sampling frequency:", raw.info["sfreq"])
print("Number of channels:", len(raw.ch_names))
print("Number of samples:", raw.n_times)
print("Duration in seconds:",
      raw.n_times / raw.info["sfreq"])

print("\nChannel names:")
print(raw.ch_names)

# Extract EEG voltage samples
data = raw.get_data()

print("\nShape of EEG data:", data.shape)
