
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from scipy.signal import (
    butter,
    sosfreqz,
    sosfiltfilt,
    sos2zpk,
    iirnotch,
    freqz,
    filtfilt,
    welch
)

# ==========================================
# 1. FILTER SPECIFICATIONS
# ==========================================

fs = 256
nyquist = fs / 2

lowcut = 0.5
highcut = 40

order = 4

notch_freq = 60
Q = 30

base = Path(__file__).resolve().parents[2]

results = base / "results"
results.mkdir(exist_ok=True)

print("FILTER SPECIFICATIONS")
print("Sampling frequency:", fs)
print("Nyquist frequency:", nyquist)
print("Lower cutoff:", lowcut)
print("Upper cutoff:", highcut)
print("Prototype order:", order)

# ==========================================
# 2. DESIGN BUTTERWORTH BANDPASS FILTER
# ==========================================

sos = butter(
    N=order,
    Wn=[lowcut, highcut],
    btype="bandpass",
    fs=fs,
    output="sos"
)

print("\nSECOND-ORDER SECTIONS")
print(sos)

print("\nSOS shape:", sos.shape)

# ==========================================
# 3. DESIGN NOTCH FILTER
# ==========================================

b_notch, a_notch = iirnotch(
    w0=notch_freq,
    Q=Q,
    fs=fs
)

print("\nNOTCH FILTER COEFFICIENTS")
print("Numerator:", b_notch)
print("Denominator:", a_notch)
print("Bandwidth:", notch_freq / Q, "Hz")

# ==========================================
# 4. CALCULATE FREQUENCY RESPONSE
# ==========================================

f, h_bandpass = sosfreqz(
    sos,
    worN=16384,
    fs=fs
)

_, h_notch = freqz(
    b_notch,
    a_notch,
    worN=f,
    fs=fs
)

def magnitude_db(h):
    return 20 * np.log10(
        np.maximum(np.abs(h), 1e-12)
    )

bandpass_db = magnitude_db(h_bandpass)

notch_db = magnitude_db(h_notch)

# Effective forward-backward response
zero_phase_db = 2 * bandpass_db

combined_db = 2 * (
    bandpass_db + notch_db
)

# ==========================================
# 5. PLOT MAGNITUDE RESPONSE
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    f,
    bandpass_db,
    label="Bandpass - single pass"
)

plt.plot(
    f,
    zero_phase_db,
    label="Bandpass - forward backward"
)

plt.plot(
    f,
    combined_db,
    linestyle="--",
    label="Bandpass + notch"
)

plt.axvline(
    lowcut,
    color="green",
    linestyle=":"
)

plt.axvline(
    highcut,
    color="green",
    linestyle=":"
)

plt.axvline(
    notch_freq,
    color="red",
    linestyle=":"
)

plt.axhline(
    -3,
    color="gray",
    linestyle="--",
    label="-3 dB"
)

plt.xlim(0, nyquist)
plt.ylim(-100, 5)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.title("Digital Filter Magnitude Response")

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results / "filter_magnitude_response.png",
    dpi=300
)

# ==========================================
# 6. PLOT LOW-FREQUENCY RESPONSE
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(f, bandpass_db, label="Single pass")

plt.plot(
    f,
    zero_phase_db,
    label="Forward backward"
)

plt.axvline(
    lowcut,
    color="red",
    linestyle="--",
    label="0.5 Hz cutoff"
)

plt.xlim(0, 3)
plt.ylim(-60, 5)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.title("Lower Cutoff Frequency Response")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "filter_low_frequency_response.png",
    dpi=300
)

# ==========================================
# 7. PLOT NOTCH RESPONSE
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(f, notch_db)

plt.axvline(
    notch_freq,
    color="red",
    linestyle="--",
    label="60 Hz"
)

plt.axhline(
    -3,
    color="gray",
    linestyle=":"
)

plt.xlim(50, 70)
plt.ylim(-80, 5)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.title("60 Hz Notch Filter Response")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "notch_filter_response.png",
    dpi=300
)

# ==========================================
# 8. PLOT PHASE RESPONSE
# ==========================================

phase = np.unwrap(
    np.angle(h_bandpass)
)

phase_deg = np.degrees(phase)

plt.figure(figsize=(11, 5))

# Phase is undefined at exact response zeros
valid = np.abs(h_bandpass) > 1e-8

plt.plot(
    f[valid],
    phase_deg[valid],
    label="Single-pass phase"
)

plt.axhline(
    0,
    color="red",
    linestyle="--",
    label="Ideal forward-backward phase"
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Phase (degrees)")
plt.title("Butterworth Filter Phase Response")

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results / "filter_phase_response.png",
    dpi=300
)

# ==========================================
# 9. POLE-ZERO ANALYSIS
# ==========================================

zeros, poles, gain = sos2zpk(sos)

pole_magnitudes = np.abs(poles)

print("\nSTABILITY ANALYSIS")
print("Number of poles:", len(poles))
print("Number of zeros:", len(zeros))
print("Maximum pole magnitude:",
      np.max(pole_magnitudes))

if np.all(pole_magnitudes < 1):
    print("Filter is stable.")
else:
    print("Filter is unstable.")

theta = np.linspace(0, 2 * np.pi, 500)

plt.figure(figsize=(7, 7))

plt.plot(
    np.cos(theta),
    np.sin(theta),
    linestyle="--",
    color="gray",
    label="Unit circle"
)

plt.scatter(
    zeros.real,
    zeros.imag,
    facecolors="none",
    edgecolors="blue",
    s=100,
    label="Zeros"
)

plt.scatter(
    poles.real,
    poles.imag,
    marker="x",
    color="red",
    s=80,
    label="Poles"
)

plt.axhline(0, color="gray", linewidth=0.7)
plt.axvline(0, color="gray", linewidth=0.7)

plt.xlabel("Real axis")
plt.ylabel("Imaginary axis")
plt.title("Butterworth Bandpass Pole-Zero Plot")

plt.axis("equal")
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "filter_pole_zero.png",
    dpi=300
)

# ==========================================
# 10. GENERATE SYNTHETIC EEG
# ==========================================

duration = 60

t = np.arange(
    int(duration * fs)
) / fs

alpha = 40 * np.sin(2 * np.pi * 10 * t)

beta = 20 * np.sin(2 * np.pi * 20 * t)

baseline = 50 * np.sin(2 * np.pi * 0.2 * t)

powerline = 15 * np.sin(2 * np.pi * 60 * t)

high_noise = 10 * np.sin(2 * np.pi * 90 * t)

clean_signal = alpha + beta

noisy_signal = (
    clean_signal
    + baseline
    + powerline
    + high_noise
)

# ==========================================
# 11. APPLY DIGITAL FILTERS
# ==========================================

bandpass_signal = sosfiltfilt(
    sos,
    noisy_signal
)

combined_signal = filtfilt(
    b_notch,
    a_notch,
    bandpass_signal
)

# ==========================================
# 12. TIME-DOMAIN COMPARISON
# ==========================================

# Display a central interval to avoid edges
mask = (t >= 20) & (t < 22)

fig, axes = plt.subplots(
    4, 1,
    figsize=(13, 10),
    sharex=True,
    sharey=True
)

signals = [
    clean_signal,
    noisy_signal,
    bandpass_signal,
    combined_signal
]

titles = [
    "Original Clean Signal",
    "Noisy Synthetic EEG",
    "After Butterworth Bandpass",
    "After Bandpass and Notch"
]

for ax, signal, title in zip(
    axes, signals, titles
):
    ax.plot(
        t[mask],
        signal[mask],
        linewidth=0.9
    )

    ax.set_title(title)
    ax.set_ylabel("Amplitude (uV)")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")

plt.tight_layout()

plt.savefig(
    results / "synthetic_eeg_filtering.png",
    dpi=300
)

# ==========================================
# 13. FREQUENCY-DOMAIN COMPARISON
# ==========================================

plt.figure(figsize=(12, 6))

# Exclude boundary transients
valid_samples = (t >= 5) & (t < 55)

for signal, title in zip(signals, titles):

    frequencies, psd = welch(
        signal[valid_samples],
        fs=fs,
        nperseg=4096,
        noverlap=2048
    )

    plt.semilogy(
        frequencies,
        np.maximum(psd, 1e-15),
        label=title
    )

plt.xlim(0, nyquist)

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (uV^2/Hz)")
plt.title("Synthetic EEG PSD Before and After Filtering")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "synthetic_eeg_psd.png",
    dpi=300
)

# ==========================================
# 14. MEASURE ATTENUATION
# ==========================================

test_freqs = np.array([
    0.2, 0.5, 10, 20, 40, 50, 60, 90
])

_, h_test = sosfreqz(
    sos,
    worN=test_freqs,
    fs=fs
)

_, h_notch_test = freqz(
    b_notch,
    a_notch,
    worN=test_freqs,
    fs=fs
)

df = pd.DataFrame({
    "Frequency_Hz": test_freqs,

    "Single_Pass_Gain_dB":
        magnitude_db(h_test),

    "Zero_Phase_Gain_dB":
        2 * magnitude_db(h_test),

    "Combined_Gain_dB":
        2 * (
            magnitude_db(h_test)
            + magnitude_db(h_notch_test)
        )
})

print("\nFILTER ATTENUATION TABLE")
print(df.round(3).to_string(index=False))

df.to_csv(
    results / "filter_attenuation.csv",
    index=False
)

# ==========================================
# 15. CALCULATE SNR IMPROVEMENT
# ==========================================

def calculate_snr(reference, measured):

    error = measured - reference

    signal_power = np.mean(reference ** 2)
    error_power = np.mean(error ** 2)

    return 10 * np.log10(
        signal_power / max(error_power, 1e-20)
    )

reference = clean_signal[valid_samples]

snr_before = calculate_snr(
    reference,
    noisy_signal[valid_samples]
)

snr_bandpass = calculate_snr(
    reference,
    bandpass_signal[valid_samples]
)

snr_combined = calculate_snr(
    reference,
    combined_signal[valid_samples]
)

print("\nSNR ANALYSIS")

print(f"Before filtering: {snr_before:.2f} dB")

print(f"After bandpass: {snr_bandpass:.2f} dB")

print(f"After bandpass + notch: {snr_combined:.2f} dB")

print(
    f"SNR improvement: "
    f"{snr_combined - snr_before:.2f} dB"
)

print("\nFilter design completed!")
print("Results saved in:", results)

plt.show()
