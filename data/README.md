# Dataset Information

## CHB-MIT Scalp EEG Database

This project uses the publicly available CHB-MIT Scalp EEG Database hosted on PhysioNet.

Dataset source: https://physionet.org/content/chbmit/1.0.0/

## Dataset Specifications

| Parameter | Value |
|---|---|
| Subject groups analyzed | 10 |
| EEG recordings processed | 60 |
| Sampling frequency | 256 Hz |
| Standardized EEG channels | 18 |
| Recording format | EDF |
| Filter frequency range | 0.5–40 Hz |
| Window duration | 5 seconds |
| Window overlap | 0% |
| Total EEG windows | 92,260 |
| Non-seizure windows | 91,722 |
| Seizure windows | 477 |
| Mixed windows | 61 |
| Features per window | 522 |

## Download Instructions

Raw EEG recordings are not included in this repository because of their large storage requirements.

To download the selected recordings and corresponding seizure annotations, run the following command from the project root:

```bash
python scripts/04_batch_processing/19_download_dataset.py
```

The project uses selected recordings from subject groups chb01 through chb10.

## Generated Data

The pipeline generates processed EEG signals, seizure annotations, segmented windows, window labels and extracted feature datasets.

These generated datasets are excluded from version control.

Selected figures and statistical summaries are available in the results directory.

## Disclaimer

This project is intended for educational and exploratory biomedical signal processing research. It is not a clinically validated seizure detection or diagnostic system.

Users should follow the original dataset's license and citation requirements.