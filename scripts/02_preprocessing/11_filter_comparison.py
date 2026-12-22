
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

from pathlib import Path
from time import perf_counter

from scipy.signal import (
    butter,
    cheby1,
    firwin,
    freqz,
    sosfreqz,
    sosfiltfilt,
    iirnotch,
    tf2sos,
    fftconvolve,
    welch
)

from scipy.integrate import trapezoid


# ==========================================
# 1. PROJECT PATHS
# ==========================================

base = Path(__file__).resolve().parents[2]

results = base / "results" / "filter_comparison"

results.mkdir(parents=True, exist_ok=True)

matches = sorted(
    (base / "data").rglob("chb01_03.edf")
)

if not matches:
    raise FileNotFoundError(
        "chb01_03.edf not found."
    )


# ==========================================
# 2. LOAD EEG
# ==========================================

raw = mne.io.read_raw_edf(
    matches[0],
    preload=True,
    verbose=False
)

raw.pick("eeg")

fs = raw.info["sfreq"]

channel_names = raw.ch_names

data = raw.get_data() * 1e6

n_channels, n_samples = data.shape

duration = n_samples / fs

del raw

print("EEG FILTER OPTIMIZATION")

print("Sampling frequency:", fs)

print("Data shape:", data.shape)

print("Duration:", duration)

if not np.all(np.isfinite(data)):
    raise ValueError("Invalid EEG samples.")

if fs / 2 <= 100:
    raise ValueError(
        "Sampling rate is too low "
        "for these experiments."
    )


# ==========================================
# 3. EXPERIMENT CONFIGURATIONS
# ==========================================

# Format:
# Name, family, order/taps, low, high, notch

configs = [
    ("Reference", "butter", 4, 0.5, 40, False),

    ("BW_Order2", "butter", 2, 0.5, 40, False),

    ("BW_Order6", "butter", 6, 0.5, 40, False),

    ("BW_Order8", "butter", 8, 0.5, 40, False),

    ("BW_Low01", "butter", 4, 0.1, 40, False),

    ("BW_Low1", "butter", 4, 1, 40, False),

    ("BW_High30", "butter", 4, 0.5, 30, False),

    ("BW_High45", "butter", 4, 0.5, 45, False),

    ("BW_High70", "butter", 4, 0.5, 70, False),

    ("Chebyshev", "cheby", 4, 0.5, 40, False),

    ("FIR", "fir", 1025, 0.5, 40, False),

    ("BW_Notch", "butter", 4, 0.5, 40, True),

    ("BW_High70_Notch", "butter", 4, 0.5, 70, True)
]


# ==========================================
# 4. DESIGN NOTCH FILTER
# ==========================================

b_notch, a_notch = iirnotch(
    w0=60,
    Q=30,
    fs=fs
)

notch_sos = tf2sos(
    b_notch,
    a_notch
)


# ==========================================
# 5. FILTER DESIGN FUNCTION
# ==========================================

def design_filter(family, order, low, high):

    if family == "butter":

        coefficients = butter(
            N=order,
            Wn=[low, high],
            btype="bandpass",
            fs=fs,
            output="sos"
        )

    elif family == "cheby":

        coefficients = cheby1(
            N=order,
            rp=0.5,
            Wn=[low, high],
            btype="bandpass",
            fs=fs,
            output="sos"
        )

    elif family == "fir":

        coefficients = firwin(
            numtaps=order,
            cutoff=[low, high],
            pass_zero=False,
            window="hamming",
            fs=fs
        )

    else:
        raise ValueError("Unknown filter family.")

    return coefficients


# ==========================================
# 6. FILTER APPLICATION FUNCTION
# ==========================================

def apply_filter(signal, family,
                 coefficients, use_notch):

    if family == "fir":

        # Centered convolution compensates
        # for the symmetric FIR group delay.

        filtered = fftconvolve(
            signal,
            coefficients[np.newaxis, :],
            mode="same",
            axes=-1
        )

    else:

        filtered = sosfiltfilt(
            coefficients,
            signal,
            axis=-1
        )

    if use_notch:

        filtered = sosfiltfilt(
            notch_sos,
            filtered,
            axis=-1
        )

    return filtered


# ==========================================
# 7. FREQUENCY RESPONSE FUNCTION
# ==========================================

def filter_response(family, coefficients,
                    use_notch):

    if family == "fir":

        f, h = freqz(
            coefficients,
            worN=16384,
            fs=fs
        )

        magnitude = np.abs(h)

    else:

        f, h = sosfreqz(
            coefficients,
            worN=16384,
            fs=fs
        )

        # Forward-backward magnitude
        magnitude = np.abs(h) ** 2

    if use_notch:

        _, h_notch = sosfreqz(
            notch_sos,
            worN=f,
            fs=fs
        )

        magnitude *= np.abs(h_notch) ** 2

    response_db = 20 * np.log10(
        np.maximum(magnitude, 1e-12)
    )

    return f, response_db


# ==========================================
# 8. PSD AND BAND POWER FUNCTIONS
# ==========================================

def calculate_psd(signal):

    return welch(
        signal,
        fs=fs,
        nperseg=4096,
        noverlap=2048,
        axis=-1
    )


def band_power(f, psd, low, high):

    mask = (f >= low) & (f <= high)

    return trapezoid(
        psd[..., mask],
        x=f[mask],
        axis=-1
    )


def attenuation_db(before, after):

    eps = 1e-20

    return 10 * np.log10(
        np.maximum(before, eps)
        / np.maximum(after, eps)
    )


# ==========================================
# 9. CORRELATION FUNCTION
# ==========================================

def channel_correlations(x, y):

    correlations = []

    for a, b in zip(x, y):

        if np.std(a) == 0 or np.std(b) == 0:

            correlations.append(np.nan)

        else:

            correlations.append(
                np.corrcoef(a, b)[0, 1]
            )

    return np.array(correlations)


# ==========================================
# 10. DEFINE ANALYSIS REGION
# ==========================================

# Exclude recording edges because the
# 0.1 Hz filter can have long transients.

edge = int(60 * fs)

if n_samples <= 2 * edge + 4096:
    raise ValueError("Recording too short.")

analysis_slice = slice(edge, -edge)

f_raw, psd_raw = calculate_psd(
    data[:, analysis_slice]
)

raw_baseline = band_power(
    f_raw, psd_raw, 0, 0.5
)

raw_powerline = band_power(
    f_raw, psd_raw, 59, 61
)

raw_highfreq = band_power(
    f_raw, psd_raw, 70, 100
)

raw_core = band_power(
    f_raw, psd_raw, 4, 30
)


# ==========================================
# 11. CREATE REFERENCE FILTER
# ==========================================

reference_sos = design_filter(
    "butter", 4, 0.5, 40
)

reference = apply_filter(
    data,
    "butter",
    reference_sos,
    False
)


# ==========================================
# 12. RUN ALL EXPERIMENTS
# ==========================================

rows = []

channel_rows = []

responses = {}

waveforms = {}

spectra = {}

channel_index = 0

seizure_start = 3005
seizure_end = 3010

s1 = int(seizure_start * fs)
s2 = int(seizure_end * fs)

if s2 > n_samples:
    raise ValueError("Seizure interval unavailable.")

for config in configs:

    name, family, order, low, high, notch = config

    print("\nProcessing:", name)

    coefficients = design_filter(
        family, order, low, high
    )

    # Measure filtering execution time
    start_time = perf_counter()

    filtered = apply_filter(
        data,
        family,
        coefficients,
        notch
    )

    elapsed = perf_counter() - start_time

    assert filtered.shape == data.shape

    if not np.all(np.isfinite(filtered)):
        raise ValueError(
            f"Invalid output from {name}"
        )

    # Frequency response
    f_response, response_db = filter_response(
        family,
        coefficients,
        notch
    )

    responses[name] = (
        f_response,
        response_db
    )

    # PSD
    f, psd = calculate_psd(
        filtered[:, analysis_slice]
    )

    # Spectral powers
    baseline = band_power(
        f, psd, 0, 0.5
    )

    powerline = band_power(
        f, psd, 59, 61
    )

    highfreq = band_power(
        f, psd, 70, 100
    )

    core = band_power(
        f, psd, 4, 30
    )

    # Attenuation per channel
    baseline_db = attenuation_db(
        raw_baseline, baseline
    )

    powerline_db = attenuation_db(
        raw_powerline, powerline
    )

    highfreq_db = attenuation_db(
        raw_highfreq, highfreq
    )

    # Core-band power retention
    retention = np.divide(
        core * 100,
        raw_core,
        out=np.full_like(core, np.nan),
        where=raw_core > 1e-20
    )

    # Correlation with reference EEG
    correlations = channel_correlations(
        reference[:, analysis_slice],
        filtered[:, analysis_slice]
    )

    # Save per-channel results
    for i, channel in enumerate(channel_names):

        channel_rows.append({
            "Filter": name,
            "Channel": channel,

            "Baseline_Reduction_dB":
                baseline_db[i],

            "Powerline_Reduction_dB":
                powerline_db[i],

            "HighFreq_Reduction_dB":
                highfreq_db[i],

            "Core_Power_Retention_pct":
                retention[i],

            "Residual_60Hz_Power_uV2":
                powerline[i],

            "Reference_Correlation":
                correlations[i]
        })

    # Median across EEG channels
    rows.append({
        "Filter": name,
        "Family": family,
        "Order_or_Taps": order,
        "Lowcut_Hz": low,
        "Highcut_Hz": high,
        "Notch": notch,

        "Baseline_Reduction_dB":
            np.nanmedian(baseline_db),

        "Powerline_Reduction_dB":
            np.nanmedian(powerline_db),

        "HighFreq_Reduction_dB":
            np.nanmedian(highfreq_db),

        "Core_Power_Retention_pct":
            np.nanmedian(retention),

        "Residual_60Hz_Power_uV2":
            np.nanmedian(powerline),

        "Reference_Correlation":
            np.nanmedian(correlations),

        "Execution_Time_s": elapsed
    })

    # Store only small arrays for plotting
    waveforms[name] = filtered[
        channel_index, s1:s2
    ].copy()

    spectra[name] = (
        f.copy(),
        psd[channel_index].copy()
    )

    print(f"Execution time: {elapsed:.3f} s")

    print(
        "Median 60 Hz attenuation:",
        round(np.nanmedian(powerline_db), 3),
        "dB"
    )

    del filtered


# ==========================================
# 13. EXPORT EXPERIMENTAL RESULTS
# ==========================================

df = pd.DataFrame(rows)

df.to_csv(
    results / "filter_performance.csv",
    index=False
)

pd.DataFrame(channel_rows).to_csv(
    results / "per_channel_performance.csv",
    index=False
)

print("\nFILTER PERFORMANCE SUMMARY")

display_columns = [
    "Filter",
    "Baseline_Reduction_dB",
    "Powerline_Reduction_dB",
    "HighFreq_Reduction_dB",
    "Core_Power_Retention_pct",
    "Reference_Correlation",
    "Execution_Time_s"
]

print(
    df[display_columns]
    .round(3)
    .to_string(index=False)
)


# ==========================================
# 14. FREQUENCY RESPONSE PLOTTING
# ==========================================

def plot_responses(names, title, filename,
                   xlim=(0, 128)):

    plt.figure(figsize=(12, 6))

    for name in names:

        f, response = responses[name]

        plt.plot(
            f,
            response,
            label=name
        )

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title(title)

    plt.xlim(*xlim)
    plt.ylim(-100, 5)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results / filename,
        dpi=300
    )


plot_responses(
    ["BW_Order2", "Reference",
     "BW_Order6", "BW_Order8"],
    "Butterworth Filter Order Comparison",
    "order_comparison.png"
)

plot_responses(
    ["BW_Low01", "Reference", "BW_Low1"],
    "Lower Cutoff Comparison",
    "lower_cutoff_comparison.png",
    xlim=(0, 3)
)

plot_responses(
    ["BW_High30", "Reference",
     "BW_High45", "BW_High70"],
    "Upper Cutoff Comparison",
    "upper_cutoff_comparison.png"
)

plot_responses(
    ["Reference", "Chebyshev", "FIR"],
    "Filter Family Comparison",
    "filter_family_comparison.png"
)

plot_responses(
    ["Reference", "BW_Notch",
     "BW_High70", "BW_High70_Notch"],
    "Effect of Notch Filtering",
    "notch_comparison.png",
    xlim=(45, 75)
)


# ==========================================
# 15. REAL EEG PSD COMPARISON
# ==========================================

plt.figure(figsize=(13, 6))

plt.semilogy(
    f_raw,
    np.maximum(psd_raw[channel_index], 1e-15),
    label="Raw EEG"
)

for name in [
    "Reference",
    "Chebyshev",
    "FIR",
    "BW_Notch"
]:

    f, psd = spectra[name]

    plt.semilogy(
        f,
        np.maximum(psd, 1e-15),
        label=name
    )

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (uV^2/Hz)")

plt.title(
    f"Real EEG PSD - {channel_names[channel_index]}"
)

plt.xlim(0, fs / 2)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "real_eeg_psd_comparison.png",
    dpi=300
)


# ==========================================
# 16. SEIZURE WAVEFORM COMPARISON
# ==========================================

time = np.arange(s1, s2) / fs

names = [
    "Reference",
    "BW_Order8",
    "Chebyshev",
    "FIR"
]

fig, axes = plt.subplots(
    len(names) + 1,
    1,
    figsize=(14, 11),
    sharex=True,
    sharey=True
)

axes[0].plot(
    time,
    data[channel_index, s1:s2],
    linewidth=0.8
)

axes[0].set_title("Raw EEG")

for ax, name in zip(axes[1:], names):

    ax.plot(
        time,
        waveforms[name],
        linewidth=0.8
    )

    ax.set_title(name)

for ax in axes:

    ax.set_ylabel("Amplitude (uV)")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Seizure Waveform Comparison - "
    + channel_names[channel_index]
)

fig.tight_layout()

fig.savefig(
    results / "seizure_waveform_comparison.png",
    dpi=300
)


# ==========================================
# 17. PERFORMANCE BAR GRAPHS
# ==========================================

metrics = {
    "Powerline_Reduction_dB":
        "60 Hz Power Reduction (dB)",

    "Core_Power_Retention_pct":
        "Core EEG Power Retention (%)",

    "Execution_Time_s":
        "Filtering Execution Time (s)",

    "Baseline_Reduction_dB":
        "Baseline Power Reduction (dB)"
}

for metric, title in metrics.items():

    plt.figure(figsize=(13, 6))

    plt.bar(
        df["Filter"],
        df[metric]
    )

    if metric == "Core_Power_Retention_pct":

        plt.axhline(
            100,
            linestyle="--",
            color="red",
            label="100% retention"
        )

        plt.legend()

    plt.xticks(rotation=45, ha="right")

    plt.ylabel(title)
    plt.title(title)

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results / f"{metric}.png",
        dpi=300
    )


# ==========================================
# 18. NOTCH FILTER ANALYSIS
# ==========================================

print("\nNOTCH FILTER ANALYSIS")

notch_comparison = df[
    df["Filter"].isin([
        "Reference",
        "BW_Notch",
        "BW_High70",
        "BW_High70_Notch"
    ])
]

print(
    notch_comparison[[
        "Filter",
        "Powerline_Reduction_dB",
        "Residual_60Hz_Power_uV2",
        "Core_Power_Retention_pct"
    ]].to_string(index=False)
)

print("\nAll experiments completed!")

print("Results saved in:", results)

plt.show()
