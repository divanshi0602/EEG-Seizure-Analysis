
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

from pathlib import Path

from scipy.signal import (
    butter,
    sosfiltfilt,
    iirnotch,
    tf2sos,
    welch
)

from scipy.integrate import trapezoid


# ==========================================
# 1. PROJECT PATHS
# ==========================================

base = Path(__file__).resolve().parents[2]

results = base / "results" / "preprocessing"

results.mkdir(parents=True, exist_ok=True)

matches = sorted(
    (base / "data").rglob("chb01_03.edf")
)

if not matches:
    raise FileNotFoundError(
        "chb01_03.edf was not found "
        "inside the data folder."
    )

edf_path = matches[0]

print("Loading:", edf_path)


# ==========================================
# 2. LOAD EEG RECORDING
# ==========================================

raw = mne.io.read_raw_edf(
    edf_path,
    preload=True,
    verbose=False
)

raw.pick("eeg")

fs = raw.info["sfreq"]

channel_names = raw.ch_names

# Convert volts to microvolts
data = raw.get_data() * 1e6

n_channels, n_samples = data.shape

duration = n_samples / fs

print("\nRECORDING INFORMATION")

print("Sampling frequency:", fs, "Hz")
print("Number of channels:", n_channels)
print("Number of samples:", n_samples)
print("Duration:", duration, "seconds")
print("Data shape:", data.shape)

print("\nCHANNEL NAMES")

for i, name in enumerate(channel_names):
    print(i, name)

if not np.all(np.isfinite(data)):
    raise ValueError(
        "EEG contains NaN or infinite values."
    )


# ==========================================
# 3. FILTER SPECIFICATIONS
# ==========================================

lowcut = 0.5
highcut = 40
order = 4

notch_freq = 60
Q = 30

if not 0 < lowcut < highcut < fs / 2:
    raise ValueError("Invalid bandpass cutoffs.")

if not 0 < notch_freq < fs / 2:
    raise ValueError("Invalid notch frequency.")


# ==========================================
# 4. DESIGN BUTTERWORTH BANDPASS
# ==========================================

sos = butter(
    N=order,
    Wn=[lowcut, highcut],
    btype="bandpass",
    fs=fs,
    output="sos"
)

print("\nBandpass SOS shape:", sos.shape)


# ==========================================
# 5. APPLY BANDPASS TO ALL CHANNELS
# ==========================================

bandpass_data = sosfiltfilt(
    sos,
    data,
    axis=-1
)

print("Bandpass filtering completed.")

print("Filtered shape:", bandpass_data.shape)


# ==========================================
# 6. DESIGN AND APPLY NOTCH FILTER
# ==========================================

b_notch, a_notch = iirnotch(
    w0=notch_freq,
    Q=Q,
    fs=fs
)

notch_sos = tf2sos(
    b_notch,
    a_notch
)

combined_data = sosfiltfilt(
    notch_sos,
    bandpass_data,
    axis=-1
)

print("Notch filtering completed.")


# ==========================================
# 7. VERIFY FILTERED DATA
# ==========================================

assert data.shape == bandpass_data.shape

assert data.shape == combined_data.shape

assert np.all(np.isfinite(bandpass_data))

assert np.all(np.isfinite(combined_data))

print("\nData integrity checks passed.")


# ==========================================
# 8. DEFINE EEG INTERVALS
# ==========================================

seizure_start = 2996
seizure_end = 3036

nonseizure_interval = (2960, 2970)

seizure_interval = (3005, 3015)

if duration < seizure_end:
    raise ValueError(
        "Recording is shorter than expected."
    )

channel_index = 0

channel_name = channel_names[channel_index]

print("\nSelected channel:", channel_name)


# ==========================================
# 9. FUNCTION TO EXTRACT EEG SEGMENTS
# ==========================================

def extract_segment(signal, start, end):

    if not 0 <= start < end <= duration:
        raise ValueError("Invalid interval.")

    start_sample = int(round(start * fs))
    end_sample = int(round(end * fs))

    segment = signal[
        ..., start_sample:end_sample
    ]

    time = np.arange(
        start_sample,
        end_sample
    ) / fs

    return time, segment


# ==========================================
# 10. TIME-DOMAIN COMPARISON
# ==========================================

def plot_comparison(start, end, label):

    signals = [
        data,
        bandpass_data,
        combined_data
    ]

    titles = [
        "Raw EEG",
        "Bandpass Filtered EEG",
        "Bandpass + Notch Filtered EEG"
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 9),
        sharex=True,
        sharey=True
    )

    for ax, signal, title in zip(
        axes, signals, titles
    ):

        time, segment = extract_segment(
            signal[channel_index],
            start,
            end
        )

        ax.plot(
            time,
            segment,
            linewidth=0.8
        )

        ax.set_title(title)
        ax.set_ylabel("Amplitude (uV)")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        f"{label} EEG - {channel_name}"
    )

    fig.tight_layout()

    fig.savefig(
        results / f"{label}_comparison.png",
        dpi=300
    )


plot_comparison(
    *nonseizure_interval,
    "nonseizure"
)

plot_comparison(
    *seizure_interval,
    "seizure"
)


# ==========================================
# 11. MULTICHANNEL EEG COMPARISON
# ==========================================

start = 2990
end = 3045

time, raw_segment = extract_segment(
    data, start, end
)

_, filtered_segment = extract_segment(
    bandpass_data, start, end
)

# Display up to 8 channels
num_display = min(8, n_channels)

# Same vertical spacing for both plots
offset = max(
    200,
    2.5 * np.percentile(
        np.abs(raw_segment[:num_display]),
        99
    )
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(15, 11),
    sharex=True,
    sharey=True
)

for ax, segment, title in zip(
    axes,
    [raw_segment, filtered_segment],
    ["Raw Multichannel EEG",
     "Filtered Multichannel EEG"]
):

    for i in range(num_display):

        ax.plot(
            time,
            segment[i] + i * offset,
            linewidth=0.6
        )

    ax.set_yticks(
        np.arange(num_display) * offset
    )

    ax.set_yticklabels(
        channel_names[:num_display]
    )

    ax.axvspan(
        seizure_start,
        seizure_end,
        color="red",
        alpha=0.12,
        label="Annotated seizure"
    )

    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")

axes[-1].set_xlabel("Time (seconds)")

fig.tight_layout()

fig.savefig(
    results / "multichannel_comparison.png",
    dpi=300
)


# ==========================================
# 12. POWER SPECTRAL DENSITY
# ==========================================

def calculate_psd(signal):

    nperseg = min(
        4096,
        signal.shape[-1]
    )

    frequencies, psd = welch(
        signal,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1
    )

    return frequencies, psd


# Exclude recording edges for analysis
edge = int(10 * fs)

f, psd_raw = calculate_psd(
    data[:, edge:-edge]
)

_, psd_bandpass = calculate_psd(
    bandpass_data[:, edge:-edge]
)

_, psd_combined = calculate_psd(
    combined_data[:, edge:-edge]
)


# ==========================================
# 13. PLOT PSD COMPARISON
# ==========================================

plt.figure(figsize=(13, 6))

for psd, title in zip(
    [psd_raw, psd_bandpass, psd_combined],
    ["Raw EEG",
     "Bandpass EEG",
     "Bandpass + Notch EEG"]
):

    plt.semilogy(
        f,
        np.maximum(
            psd[channel_index],
            1e-15
        ),
        label=title
    )

plt.axvline(
    0.5,
    color="green",
    linestyle=":"
)

plt.axvline(
    40,
    color="green",
    linestyle=":"
)

plt.axvline(
    60,
    color="red",
    linestyle="--",
    label="60 Hz interference"
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (uV^2/Hz)")

plt.title(
    f"PSD Comparison - {channel_name}"
)

plt.xlim(0, fs / 2)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "psd_comparison.png",
    dpi=300
)


# ==========================================
# 14. FUNCTION TO CALCULATE BAND POWER
# ==========================================

def band_power(frequencies, psd, low, high):

    mask = (
        (frequencies >= low)
        & (frequencies <= high)
    )

    power = trapezoid(
        psd[..., mask],
        x=frequencies[mask],
        axis=-1
    )

    return power


# ==========================================
# 15. QUANTIFY SPECTRAL CHANGES
# ==========================================

bands = {
    "Baseline": (0, 0.5),
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Lower Gamma": (30, 40),
    "Powerline": (59, 61),
    "High Frequency": (40, fs / 2)
}

rows = []

eps = 1e-20

for i, name in enumerate(channel_names):

    for band_name, (low, high) in bands.items():

        raw_power = band_power(
            f, psd_raw[i], low, high
        )

        bp_power = band_power(
            f, psd_bandpass[i], low, high
        )

        combined_power = band_power(
            f, psd_combined[i], low, high
        )

        reduction = 10 * np.log10(
            max(raw_power, eps)
            / max(bp_power, eps)
        )

        notch_reduction = 10 * np.log10(
            max(bp_power, eps)
            / max(combined_power, eps)
        )

        rows.append({
            "Channel": name,
            "Band": band_name,

            "Raw_Power_uV2": raw_power,

            "Bandpass_Power_uV2": bp_power,

            "Combined_Power_uV2": combined_power,

            "Bandpass_Reduction_dB": reduction,

            "Additional_Notch_Reduction_dB":
                notch_reduction
        })

df = pd.DataFrame(rows)

df.to_csv(
    results / "band_power_comparison.csv",
    index=False
)

print("\nBAND POWER ANALYSIS")

print(
    df[df["Channel"] == channel_name]
    .round(4)
    .to_string(index=False)
)


# ==========================================
# 16. RMS ANALYSIS
# ==========================================

def calculate_rms(signal):

    return np.sqrt(
        np.mean(signal ** 2, axis=-1)
    )


rms_df = pd.DataFrame({

    "Channel": channel_names,

    "Raw_RMS_uV":
        calculate_rms(data[:, edge:-edge]),

    "Bandpass_RMS_uV":
        calculate_rms(
            bandpass_data[:, edge:-edge]
        ),

    "Combined_RMS_uV":
        calculate_rms(
            combined_data[:, edge:-edge]
        )
})

rms_df.to_csv(
    results / "rms_comparison.csv",
    index=False
)

print("\nRMS COMPARISON")

print(
    rms_df.round(3).to_string(index=False)
)


# ==========================================
# 17. COMPARE SEIZURE AND NON-SEIZURE
# ==========================================

comparison_rows = []

for label, interval in [
    ("Non-seizure", nonseizure_interval),
    ("Seizure", seizure_interval)
]:

    _, segment = extract_segment(
        bandpass_data,
        *interval
    )

    rms_values = calculate_rms(segment)

    std_values = np.std(
        segment,
        axis=-1
    )

    for i, name in enumerate(channel_names):

        comparison_rows.append({
            "Channel": name,
            "State": label,
            "RMS_uV": rms_values[i],
            "STD_uV": std_values[i]
        })

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    results / "seizure_nonseizure_comparison.csv",
    index=False
)

print("\nSEIZURE VS NON-SEIZURE")

print(
    comparison_df[
        comparison_df["Channel"] == channel_name
    ].round(3).to_string(index=False)
)

print("\nEEG preprocessing completed!")

print("Results saved in:", results)

plt.show()
