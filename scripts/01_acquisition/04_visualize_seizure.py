
import mne
from pathlib import Path

file_path = (
    Path(__file__).resolve().parents[2]
    / "data" / "raw" / "chb01_03.edf"
)

raw = mne.io.read_raw_edf(file_path, preload=True)

# Seizure timings from the summary file
seizure_start = 2996
seizure_end = 3036

seizure_duration = seizure_end - seizure_start

# Create seizure annotation
annotation = mne.Annotations(
    onset=[seizure_start],
    duration=[seizure_duration],
    description=["Seizure"]
)

# Attach annotation to EEG recording
raw.set_annotations(annotation)

print(raw.annotations)

mne.viz.set_browser_backend("matplotlib")

# Display seizure with surrounding EEG
raw.plot(
    start=2976,
    duration=80,
    n_channels=23,
    scalings={"eeg": 200e-6},
    title="Annotated Epileptic Seizure",
    block=True
)
