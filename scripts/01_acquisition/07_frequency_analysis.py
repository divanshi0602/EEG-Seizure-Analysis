
import mne
import matplotlib.pyplot as plt
from scipy.signal import welch
from pathlib import Path

base = Path(__file__).resolve().parents[2]

raw = mne.io.read_raw_edf(
    base / "data" / "raw" / "chb01_03.edf",
    preload=True
)

fs = int(raw.info["sfreq"])

channel = 0

non_seizure = raw.get_data(
    picks=[channel],
    start=100 * fs,
    stop=140 * fs
)[0] * 1e6

seizure = raw.get_data(
    picks=[channel],
    start=2996 * fs,
    stop=3036 * fs
)[0] * 1e6

# Calculate power spectral density
f1, psd1 = welch(
    non_seizure,
    fs=fs,
    nperseg=1024
)

f2, psd2 = welch(
    seizure,
    fs=fs,
    nperseg=1024
)

# Plot frequency-domain comparison
plt.figure(figsize=(12, 6))

plt.semilogy(
    f1, psd1,
    label="Non-Seizure",
    color="blue"
)

plt.semilogy(
    f2, psd2,
    label="Seizure",
    color="red"
)

plt.xlim(0.5, 40)
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (uV squared / Hz)")
plt.title("Power Spectral Density Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

results = base / "results"
results.mkdir(exist_ok=True)

plt.savefig(
    results / "psd_comparison.png",
    dpi=300
)

plt.show()
