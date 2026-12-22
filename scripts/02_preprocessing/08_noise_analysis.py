
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import welch
from scipy.integrate import trapezoid
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

base = Path(__file__).resolve().parents[2]

file_path = (
    base / "data" / "raw" / "chb01_01.edf"
)

results = base / "results"
results.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD EEG RECORDING
# ==========================================

raw = mne.io.read_raw_edf(
    file_path,
    preload=True
)

fs = raw.info["sfreq"]

print("\nRECORDING INFORMATION")
print("Sampling frequency:", fs)
print("Number of channels:", len(raw.ch_names))
print("Nyquist frequency:", fs / 2)

# ==========================================
# 3. EXTRACT 60 SECONDS OF EEG
# ==========================================

start_time = 100
duration = 60

start_sample = int(start_time * fs)

stop_sample = int(
    (start_time + duration) * fs
)

data = raw.get_data(
    start=start_sample,
    stop=stop_sample
) * 1e6

time = np.arange(data.shape[1]) / fs

print("\nSelected EEG shape:", data.shape)

# Select channel for visualization
channel = 0

signal = data[channel]

print("Selected channel:",
      raw.ch_names[channel])

# ==========================================
# 4. CALCULATE PSD FOR ALL CHANNELS
# ==========================================

frequencies, psd = welch(
    data,
    fs=fs,
    window="hann",
    nperseg=4096,
    noverlap=2048,
    detrend="constant",
    scaling="density",
    axis=-1
)

channel_psd = psd[channel]

print("\nPSD shape:", psd.shape)

# ==========================================
# 5. BAND POWER FUNCTION
# ==========================================

def band_power(f, p, low, high):

    mask = (f >= low) & (f <= high)

    return trapezoid(
        p[..., mask],
        x=f[mask],
        axis=-1
    )

# ==========================================
# 6. CALCULATE FREQUENCY BAND POWERS
# ==========================================

total_power = band_power(
    frequencies, psd, 0, fs / 2
)

low_power = band_power(
    frequencies, psd, 0, 0.5
)

eeg_power = band_power(
    frequencies, psd, 0.5, 40
)

high_power = band_power(
    frequencies, psd, 40, fs / 2
)

power_50hz = band_power(
    frequencies, psd, 49, 51
)

power_60hz = band_power(
    frequencies, psd, 59, 61
)

# Avoid division by zero
denominator = np.maximum(
    total_power, 1e-20
)

# ==========================================
# 7. CREATE NOISE ANALYSIS TABLE
# ==========================================

df = pd.DataFrame({
    "Channel": raw.ch_names,

    "Total_Power_uV2": total_power,

    "Low_Frequency_Percent":
        100 * low_power / denominator,

    "EEG_Band_Percent":
        100 * eeg_power / denominator,

    "High_Frequency_Percent":
        100 * high_power / denominator,

    "50Hz_Power_Percent":
        100 * power_50hz / denominator,

    "60Hz_Power_Percent":
        100 * power_60hz / denominator
})

print("\nNOISE ANALYSIS")
print(df.round(4).to_string(index=False))

df.to_csv(
    results / "noise_analysis.csv",
    index=False
)

# ==========================================
# 8. PLOT RAW EEG
# ==========================================

plt.figure(figsize=(13, 4))

plt.plot(
    time,
    signal,
    linewidth=0.7
)

plt.xlabel("Time from segment start (s)")
plt.ylabel("Amplitude (uV)")

plt.title(
    "Raw EEG - " + raw.ch_names[channel]
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "raw_eeg_noise.png",
    dpi=300
)

# ==========================================
# 9. PLOT LOW-FREQUENCY PSD
# ==========================================

plt.figure(figsize=(10, 5))

plt.semilogy(
    frequencies,
    channel_psd
)

plt.axvspan(
    0, 0.5,
    color="orange",
    alpha=0.2,
    label="Below 0.5 Hz"
)

plt.xlim(0, 5)

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (uV^2/Hz)")
plt.title("Low-Frequency EEG Analysis")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "baseline_drift_psd.png",
    dpi=300
)

# ==========================================
# 10. PLOT FULL-FREQUENCY PSD
# ==========================================

plt.figure(figsize=(12, 5))

plt.semilogy(
    frequencies,
    channel_psd
)

plt.axvspan(
    0.5, 40,
    color="green",
    alpha=0.12,
    label="Proposed EEG passband"
)

plt.axvline(
    50,
    color="orange",
    linestyle="--",
    label="50 Hz"
)

plt.axvline(
    60,
    color="red",
    linestyle="--",
    label="60 Hz"
)

plt.xlim(0, fs / 2)

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (uV^2/Hz)")
plt.title("Full EEG Power Spectrum")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "full_noise_psd.png",
    dpi=300
)

# ==========================================
# 11. POWER-LINE INTERFERENCE ANALYSIS
# ==========================================

plt.figure(figsize=(11, 5))

plt.semilogy(
    frequencies,
    channel_psd,
    label=raw.ch_names[channel]
)

plt.semilogy(
    frequencies,
    np.median(psd, axis=0),
    linestyle="--",
    label="Median across channels"
)

plt.axvline(
    50,
    color="orange",
    linestyle="--",
    label="50 Hz"
)

plt.axvline(
    60,
    color="red",
    linestyle="--",
    label="60 Hz"
)

plt.xlim(45, 65)

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (uV^2/Hz)")

plt.title("Power-Line Interference Analysis")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "powerline_noise_psd.png",
    dpi=300
)

print("\nNoise analysis completed!")
print("Results saved in:", results)

plt.show()
