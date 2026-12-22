
import numpy as np
import pandas as pd
import mne
import json
import re

from pathlib import Path
from time import perf_counter

from scipy.signal import (
    butter,
    sosfiltfilt,
    iirnotch,
    tf2sos
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================


script_dir = Path(__file__).resolve().parent

if script_dir.name == "batch_workspace":
    base = script_dir
else:
    base = script_dir.parents[1]


raw_dir = base / "data" / "raw"

processed_dir = base / "data" / "processed"

processed_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. PREPROCESSING CONFIGURATION
# ==========================================

EXPECTED_FS = 256

LOWCUT = 0.5

HIGHCUT = 40

ORDER = 4

APPLY_NOTCH = False

NOTCH_FREQ = 60

NOTCH_Q = 30

# Suggested exclusion margin for later
# segmentation, not removed from saved data.
EDGE_SECONDS = 10


# ==========================================
# 3. STANDARD EEG CHANNELS
# ==========================================

STANDARD_CHANNELS = [

    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",

    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",

    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",

    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",

    "FZ-CZ",
    "CZ-PZ"
]


# ==========================================
# 4. FIND ALL EDF FILES
# ==========================================

edf_files = sorted(
    raw_dir.rglob("*.edf")
)

if not edf_files:

    raise FileNotFoundError(
        "No EDF files found in data/raw."
    )

print("=" * 50)

print("EEG PREPROCESSING PIPELINE")

print("=" * 50)

print("\nEDF recordings found:", len(edf_files))

for file in edf_files:

    print(file.name)


# ==========================================
# 5. CHANNEL NAME STANDARDIZATION
# ==========================================


def normalize_channel_name(name):

    # Remove spaces and standardize capitalization
    name = name.strip().upper()
    name = name.replace(" ", "")

    # Handle duplicate channel names added by MNE
    name = re.sub(r"-\d+$", "", name)

    return name




def standardize_channels(raw):

    channel_map = {}

    print("\nChecking EEG channels...")

    for name in raw.ch_names:

        normalized = normalize_channel_name(name)

        if normalized not in channel_map:

            channel_map[normalized] = name

        else:

            print(
                f"Duplicate channel detected: {name}"
            )

            print(
                f"Keeping: {channel_map[normalized]}"
            )

    # Check for missing required channels
    missing_channels = [

        name for name in STANDARD_CHANNELS

        if name not in channel_map
    ]

    if missing_channels:

        raise ValueError(
            f"Missing channels: {missing_channels}"
        )

    # Select channels in standard order
    selected_channels = [

        channel_map[name]

        for name in STANDARD_CHANNELS
    ]

    raw.pick(selected_channels)

    raw.reorder_channels(selected_channels)

    # Rename channels to standard names
    rename_map = {

        old: new

        for old, new in zip(
            selected_channels,
            STANDARD_CHANNELS
        )

        if old != new
    }

    if rename_map:

        raw.rename_channels(rename_map)

    # Verify final channel order
    if raw.ch_names != STANDARD_CHANNELS:

        raise ValueError(
            "Channel ordering verification failed."
        )

    print("\nFinal standardized channels:")

    for i, name in enumerate(raw.ch_names):

        print(i + 1, name)

    print("\nChannel standardization successful!")

    return raw



# ==========================================
# 6. DIGITAL FILTER DESIGN
# ==========================================

def design_bandpass(fs):

    if not 0 < LOWCUT < HIGHCUT < fs / 2:

        raise ValueError(
            "Invalid bandpass frequencies."
        )

    sos = butter(

        N=ORDER,

        Wn=[LOWCUT, HIGHCUT],

        btype="bandpass",

        fs=fs,

        output="sos"
    )

    return sos


# ==========================================
# 7. EEG FILTERING FUNCTION
# ==========================================

def preprocess_eeg(data, fs):

    sos = design_bandpass(fs)

    filtered = sosfiltfilt(

        sos,

        data,

        axis=-1
    )

    if APPLY_NOTCH:

        b, a = iirnotch(

            w0=NOTCH_FREQ,

            Q=NOTCH_Q,

            fs=fs
        )

        notch_sos = tf2sos(b, a)

        filtered = sosfiltfilt(

            notch_sos,

            filtered,

            axis=-1
        )

    return filtered


# ==========================================
# 8. PATIENT ID EXTRACTION
# ==========================================

def get_patient_id(file_path):

    match = re.match(

        r"(chb\d+)_",

        file_path.stem.lower()
    )

    if match is None:

        raise ValueError(
            f"Cannot identify patient: {file_path.name}"
        )

    return match.group(1)


# ==========================================
# 9. PROCESS ONE RECORDING
# ==========================================

def process_recording(edf_path):

    start_time = perf_counter()

    recording_id = edf_path.stem

    patient_id = get_patient_id(edf_path)

    print("\n" + "=" * 50)

    print("Processing:", recording_id)

    print("Patient case:", patient_id)

    # Load EDF metadata first.
    raw = mne.io.read_raw_edf(

        edf_path,

        preload=False,

        verbose=False
    )

    original_channels = list(raw.ch_names)

    fs = float(raw.info["sfreq"])

    if not np.isclose(fs, EXPECTED_FS):

        raise ValueError(

            f"Unexpected sampling frequency: {fs}"
        )

    # Select and standardize EEG channels.
    raw = standardize_channels(raw)

    # Load selected EEG and convert to uV.
    data = raw.get_data() * 1e6

    n_channels, n_samples = data.shape

    duration = n_samples / fs

    del raw

    if not np.all(np.isfinite(data)):

        raise ValueError(
            "EEG contains invalid numerical values."
        )

    if n_samples <= 2 * EDGE_SECONDS * fs:

        raise ValueError(
            "Recording too short for edge margin."
        )

    print("Original channels:", len(original_channels))

    print("Selected channels:", n_channels)

    print("Sampling frequency:", fs)

    print("Duration:", duration, "seconds")

    print("Data shape:", data.shape)

    # Apply digital filtering.
    filtered = preprocess_eeg(data, fs)

    if filtered.shape != data.shape:

        raise ValueError(
            "Filtered data shape mismatch."
        )

    if not np.all(np.isfinite(filtered)):

        raise ValueError(
            "Filtering produced invalid values."
        )

    del data

    # Convert to storage precision.
    processed = filtered.astype(np.float32)

    # Quantify numerical conversion error.
    conversion_error = float(

        np.max(
            np.abs(filtered - processed)
        )
    )

    del filtered

    if not np.all(np.isfinite(processed)):

        raise ValueError(
            "Float32 conversion produced invalid values."
        )

    # Create patient-specific output directory.
    patient_dir = processed_dir / patient_id

    patient_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    npy_path = patient_dir / (
        recording_id + ".npy"
    )

    json_path = patient_dir / (
        recording_id + ".json"
    )

    # Save numerical EEG data.
    np.save(

        npy_path,

        processed,

        allow_pickle=False
    )

    # Store recording information.
    metadata = {

        "patient_id": patient_id,

        # chb01 and chb21 are the same subject.
        "subject_group": (
            "chb01"
            if patient_id == "chb21"
            else patient_id
        ),

        "recording_id": recording_id,

        "source_file": str(
            edf_path.relative_to(base)
        ),

        "sampling_frequency": fs,

        "number_of_channels": n_channels,

        "number_of_samples": n_samples,

        "duration_seconds": duration,

        "channel_names": STANDARD_CHANNELS,

        "original_channel_names": original_channels,

        "unit": "microvolts",

        "dtype": str(processed.dtype),

        "edge_margin_seconds": EDGE_SECONDS,

        "annotation_status": "not_parsed",

        "filter": {

            "family": "Butterworth",

            "prototype_order": ORDER,

            "bandpass_order": 2 * ORDER,

            "lowcut_hz": LOWCUT,

            "highcut_hz": HIGHCUT,

            "method": "sosfiltfilt",

            "notch_applied": APPLY_NOTCH,

            "notch_frequency_hz": (
                NOTCH_FREQ
                if APPLY_NOTCH else None
            ),

            "notch_q": (
                NOTCH_Q
                if APPLY_NOTCH else None
            )
        },

        "float32_max_error_uV": conversion_error
    }

    with open(

        json_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metadata,

            file,

            indent=4
        )

    # Verify saved array without loading
    # the entire recording into RAM.
    saved_data = np.load(

        npy_path,

        mmap_mode="r",

        allow_pickle=False
    )

    if saved_data.shape != processed.shape:

        raise ValueError(
            "Saved array shape mismatch."
        )

    if saved_data.dtype != np.float32:

        raise ValueError(
            "Saved array dtype mismatch."
        )

    if not np.array_equal(saved_data, processed):

        raise ValueError(
            "Saved EEG values do not match."
        )

    del saved_data

    elapsed = perf_counter() - start_time

    size_mib = npy_path.stat().st_size / (1024 ** 2)

    print("Saved:", npy_path.name)

    print("Storage size:", round(size_mib, 2), "MiB")

    print("Data type:", processed.dtype)

    print("Float32 conversion error:", conversion_error)

    print("Processing time:", round(elapsed, 3), "s")

    print("Verification successful!")

    return {

        "Patient_ID": patient_id,

        "Subject_Group": metadata["subject_group"],

        "Recording_ID": recording_id,

        "Sampling_Frequency": fs,

        "Channels": n_channels,

        "Samples": n_samples,

        "Duration_Seconds": duration,

        "Data_Path": str(
            npy_path.relative_to(base)
        ),

        "Metadata_Path": str(
            json_path.relative_to(base)
        ),

        "Storage_MiB": size_mib,

        "Processing_Time_s": elapsed,

        "Status": "Success"
    }


# ==========================================
# 10. PROCESS ALL RECORDINGS
# ==========================================

successful_records = []

failed_records = []

for edf_path in edf_files:

    try:

        result = process_recording(edf_path)

        successful_records.append(result)

    except Exception as error:

        print("\nProcessing failed:", edf_path.name)

        print("Reason:", str(error))

        failed_records.append({

            "File": str(
                edf_path.relative_to(base)
            ),

            "Reason": str(error)
        })


# ==========================================
# 11. CREATE DATASET INDEX
# ==========================================

index_columns = [

    "Patient_ID",
    "Subject_Group",
    "Recording_ID",
    "Sampling_Frequency",
    "Channels",
    "Samples",
    "Duration_Seconds",
    "Data_Path",
    "Metadata_Path",
    "Storage_MiB",
    "Processing_Time_s",
    "Status"
]

index_df = pd.DataFrame(

    successful_records,

    columns=index_columns
)

index_path = processed_dir / "dataset_index.csv"

index_df.to_csv(

    index_path,

    index=False
)

failure_df = pd.DataFrame(

    failed_records,

    columns=["File", "Reason"]
)

failure_df.to_csv(

    processed_dir / "failed_recordings.csv",

    index=False
)


# ==========================================
# 12. FINAL PROCESSING SUMMARY
# ==========================================

print("\n" + "=" * 50)

print("FINAL PREPROCESSING SUMMARY")

print("=" * 50)

print("Total recordings:", len(edf_files))

print("Successfully processed:", len(successful_records))

print("Failed recordings:", len(failed_records))

if not index_df.empty:

    total_hours = (

        index_df["Duration_Seconds"].sum() / 3600
    )

    total_storage = (

        index_df["Storage_MiB"].sum()
    )

    print("Total EEG hours:", round(total_hours, 3))

    print("Total storage:", round(total_storage, 2), "MiB")

    print("\nDATASET INDEX")

    print(

        index_df[[

            "Recording_ID",

            "Channels",

            "Samples",

            "Duration_Seconds",

            "Storage_MiB",

            "Status"

        ]].round(3).to_string(index=False)
    )

print("\nDataset index saved at:")

print(index_path)

if failed_records:

    print(
        "\nCheck failed_recordings.csv for errors."
    )

if not successful_records:

    raise RuntimeError(
        "No EEG recordings were processed successfully."
    )

print("\nPreprocessing pipeline completed!")
