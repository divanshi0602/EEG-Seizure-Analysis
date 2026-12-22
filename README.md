# Digital Signal Processing and Statistical Characterization of Epileptic Seizures Using EEG Signals

### Multichannel Biomedical Signal Processing and Patient-wise Statistical Analysis Using Python







## 1. Project Overview

This project presents a multichannel EEG signal processing and statistical analysis pipeline for investigating the electrophysiological characteristics of epileptic seizures.

Using real clinical EEG recordings from the CHB-MIT Scalp EEG Database, the project implements digital filtering, signal segmentation, seizure annotation extraction, time-domain and frequency-domain feature extraction, automated batch processing and patient-wise statistical characterization.

The primary objective is to investigate quantitative differences between seizure and non-seizure EEG activity using digital signal processing techniques.

The project bridges electronics and communication engineering, biomedical signal processing and computational neuroscience.

## 2. Key Achievements

- Processed 60 EEG recordings from 10 subject groups.
- Standardized recordings to 18 bipolar EEG channels.
- Designed and evaluated multiple digital filtering configurations.
- Segmented approximately 128 hours of usable EEG data.
- Generated 92,260 EEG windows.
- Extracted 522 numerical features per window.
- Developed an automated multistage batch-processing pipeline.
- Performed patient-wise statistical analysis and effect-size estimation.
- Implemented numerical dataset validation and feature quality assessment.

## 3. Dataset

The project uses the publicly available [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/) hosted on PhysioNet.

| Parameter                      | Specification     |
| ------------------------------ | ----------------- |
| Dataset                        | CHB-MIT Scalp EEG |
| Subject groups                 | 10                |
| Recordings processed           | 60                |
| Sampling frequency             | 256 Hz            |
| Standardized channels          | 18                |
| File format                    | EDF               |
| Window duration                | 5 seconds         |
| Samples per channel per window | 1,280             |
| Window overlap                 | 0%                |
| Filter passband                | 0.5–40 Hz         |

The analyzed recordings constitute a selected subset of the complete CHB-MIT database.

## 4. Signal Processing Pipeline

```mermaid
flowchart TD
    A[Raw EEG Recordings] --> B[EEG Acquisition and Visualization]
    B --> C[Noise and Spectral Analysis]
    C --> D[Digital Filter Design]
    D --> E[Multichannel EEG Preprocessing]
    E --> F[Seizure Annotation Extraction]
    F --> G[EEG Window Segmentation]
    G --> H[Window Labelling]
    H --> I[Time-Domain Feature Extraction]
    H --> J[Frequency-Domain Feature Extraction]
    I --> K[Combined Feature Dataset]
    J --> K
    K --> L[Dataset Quality Assessment]
    L --> M[Patient-wise Statistical Analysis]
    M --> N[EEG Visualization and Interpretation]
```

## 5. EEG Preprocessing

The preprocessing stage reduces unwanted frequency components while preserving the EEG frequency range of interest.

### Digital Filter Specifications

| Parameter              | Value                                 |
| ---------------------- | ------------------------------------- |
| Filter family          | Butterworth IIR                       |
| Prototype order        | 4                                     |
| Digital bandpass order | 8                                     |
| Lower cutoff frequency | 0.5 Hz                                |
| Upper cutoff frequency | 40 Hz                                 |
| Implementation         | Second-order sections                 |
| Filtering method       | Forward-backward zero-phase filtering |
| Edge exclusion         | 10 seconds at each recording boundary |

Multiple filter configurations were evaluated using frequency response, spectral attenuation, EEG-band preservation and computational performance.

A 60 Hz notch filter was also investigated during filter design. The final preprocessing configuration uses the Butterworth bandpass filter without an additional notch filter.

Zero-phase filtering is used for offline analysis rather than real-time processing.

## 6. EEG Segmentation and Labelling

The continuous EEG recordings are divided into non-overlapping five-second windows.

Each window contains 18 channels and 1,280 samples per channel.

Window labels are assigned using the original seizure annotations.

| Label | Interpretation                            |
| ----- | ----------------------------------------- |
| 0     | Entirely outside an annotated seizure     |
| 1     | Entirely inside an annotated seizure      |
| -1    | Partial overlap with an annotated seizure |

Mixed windows are retained separately and excluded from the binary feature dataset.

## 7. Feature Extraction

### Time-Domain Features

Thirteen features are extracted from each EEG channel:

- Mean
- Variance
- Standard deviation
- Root mean square
- Peak-to-peak amplitude
- Skewness
- Kurtosis
- Energy
- Line length
- Zero-crossing rate
- Hjorth activity
- Hjorth mobility
- Hjorth complexity

Total time-domain features: 18 × 13 = **234**

### Frequency-Domain Features

Power spectral density is estimated using Welch's method.

The EEG spectrum is divided into five frequency bands:

| Frequency band     | Range    |
| ------------------ | -------- |
| Delta              | 0.5–4 Hz |
| Theta              | 4–8 Hz   |
| Alpha              | 8–13 Hz  |
| Beta               | 13–30 Hz |
| Gamma (restricted) | 30–40 Hz |

The extracted spectral features include:

- Absolute band powers
- Relative band powers
- Total band power
- Spectral entropy
- Dominant frequency
- Spectral edge frequency (50%)
- Spectral edge frequency (95%)
- Spectral centroid

Total frequency-domain features: 18 × 16 = **288**

### Combined Feature Representation

| Feature category          | Features |
| ------------------------- | -------: |
| Time-domain features      |      234 |
| Frequency-domain features |      288 |
| Total features per window |  **522** |

## 8. Experimental Results

### Final Dataset Summary

| Parameter               |              Result |
| ----------------------- | ------------------: |
| Total recordings        |                  60 |
| Subject groups          |                  10 |
| Total EEG windows       |              92,260 |
| Non-seizure windows     |              91,722 |
| Seizure windows         |                 477 |
| Mixed windows           |                  61 |
| Binary-labelled windows |              92,199 |
| Features per window     |                 522 |
| Final feature matrix    |        92,199 × 522 |
| Class imbalance ratio   | Approximately 192:1 |

These results correspond to the original full-dataset experiment.

### EEG Waveform Comparison



Comparison of EEG activity during selected seizure and non-seizure intervals.

### Power Spectral Density Analysis



Comparison of spectral energy distribution during seizure and non-seizure activity.

### Digital Filter Frequency Response



Frequency-domain characterization of the designed digital filter.

### EEG Preprocessing



Comparison of EEG signals before and after digital filtering.

### Feature Correlation Analysis



Investigation of statistical relationships and redundancy among extracted EEG features.

## 9. Statistical Analysis

The extracted features were investigated using descriptive statistics, class-wise comparisons and patient-wise effect-size analysis.

The analysis includes:

- Seizure and non-seizure feature distributions
- Cohen's d effect-size estimation
- Patient-wise feature consistency
- Channel-wise statistical comparisons
- Absolute and relative EEG band-power analysis
- Temporal evolution of EEG features
- Feature correlation and redundancy assessment

Patient-wise analysis is particularly important because EEG characteristics vary substantially between individuals.

The findings are exploratory and descriptive rather than evidence of clinical diagnostic performance.

Additional figures and numerical summaries are available in the [results directory](results/).

## 10. Repository Structure

```text
EEG-Seizure-Analysis/
│
├── data/
│   └── README.md
│
├── docs/
│   └── EEG_Seizure_Analysis_Project_Report.docx
│
├── results/
│   ├── figures/
│   └── statistics/
│
├── scripts/
│   ├── 01_acquisition/
│   ├── 02_preprocessing/
│   ├── 03_feature_extraction/
│   ├── 04_batch_processing/
│   └── 05_statistical_analysis/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 11. Technologies and Tools

| Tool           | Application                                  |
| -------------- | -------------------------------------------- |
| Python         | Pipeline development                         |
| NumPy          | Numerical signal processing                  |
| SciPy          | Digital filtering and spectral analysis      |
| Pandas         | Dataset management and statistical summaries |
| Matplotlib     | Scientific visualization                     |
| MNE-Python     | EEG acquisition and EDF processing           |
| PyCharm        | Development environment                      |
| Git and GitHub | Version control and documentation            |

## 12. Installation and Execution

### Install Dependencies

Clone this repository or download its source code.

Open a terminal in the project root and install the required libraries:

```bash
python -m pip install -r requirements.txt
```

### Download EEG Recordings

```bash
python scripts/04_batch_processing/19_download_dataset.py
```

### Execute the Automated Pipeline

```bash
python scripts/04_batch_processing/20_batch_processing.py
```

The batch-processing script can be configured for a smaller pilot dataset using:

```python
PILOT_PATIENTS = ["chb01", "chb02"]
```

To process the complete selected dataset, change the configuration to:

```python
PILOT_PATIENTS = None
```

The automated pipeline generates processed EEG arrays, seizure annotations, window indices, feature datasets and quality assessment reports inside `batch_workspace/`.

Raw EEG recordings and generated numerical datasets are excluded from this repository due to their storage requirements.

Refer to [Dataset Information](data/README.md) for additional details.

## 13. Project Verification

The project includes several validation procedures:

- Sampling frequency verification
- EEG channel compatibility checks
- Duplicate channel inspection
- Seizure annotation validation
- Window boundary verification
- Feature dimension verification
- Missing and non-finite value detection
- Feature and label alignment checks
- Automated pipeline execution reports

Following repository restructuring, the individual processing stages and a smaller batch-processing pilot were successfully tested.

## 14. Project Documentation

The complete technical report includes theoretical foundations, mathematical formulations, experimental methodology, signal processing results, statistical analysis and project limitations.

[View the Complete Project Report](docs/EEG_Seizure_Analysis_Project_Report.docx)

## 15. Limitations

- The project uses a selected subset of the complete CHB-MIT dataset.
- Seizure and non-seizure windows exhibit substantial class imbalance.
- Consecutive EEG windows from the same recording are not statistically independent.
- EEG characteristics vary across patients and recording conditions.
- Frequency-domain filtering cannot eliminate every physiological artifact.
- Zero-phase filtering is intended for offline processing.
- No machine learning classifier or clinical seizure detection system is implemented.

## 16. Future Scope

- Wavelet-based EEG time-frequency analysis
- Advanced physiological artifact removal
- EEG functional connectivity analysis
- Patient-independent seizure classification
- Real-time EEG signal processing
- Integration with low-power biomedical analog front-end circuits
- Hardware implementation of EEG feature extraction

## 17. References

1. [CHB-MIT Scalp EEG Database — PhysioNet](https://physionet.org/content/chbmit/1.0.0/)
2. [MNE-Python Documentation](https://mne.tools/stable/index.html)
3. [SciPy Signal Processing Documentation](https://docs.scipy.org/doc/scipy/reference/signal.html)
4. [NumPy Documentation](https://numpy.org/doc/)
5. [Welch's Power Spectral Density Estimation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)

---

**Disclaimer:** This project is intended for educational and exploratory research purposes. It is not a clinically validated medical device, diagnostic system or seizure detection tool.
