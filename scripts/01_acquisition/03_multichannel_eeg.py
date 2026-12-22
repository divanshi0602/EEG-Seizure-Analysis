
import mne
from pathlib import Path

# Locate the EEG recording
file_path = (
    Path(__file__).resolve().parents[2]
    / "data" / "raw" / "chb01_03.edf"
)

# Load the EEG recording
raw = mne.io.read_raw_edf(file_path, preload=True)

# Select the plotting backend
mne.viz.set_browser_backend("matplotlib")

# Visualize all EEG channels
raw.plot(
    duration=10,
    start=0,
    n_channels=23,
    scalings={"eeg": 100e-6},
    title="Multichannel EEG Recording",
    block=True
)
