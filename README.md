# MS-StatsNet

A PyTorch implementation of MS-StatsNet: A Lightweight
Multi-Scale Temporal Network for Cross-Subject EEG-Based
Drowsiness Detection on Edge Devices.

## Repository Structure

- `net_imp.py`: Model architecture.
- `main_imp.py`: Training and LOSO evaluation.
- `EdgeDployment/`: Raspberry Pi deployment files.
- `requirements.txt`: Python dependencies.

## Datasets

Two publicly available EEG datasets are used:

- [Dataset I](https://doi.org/10.6084/m9.figshare.14273687)
- [Dataset II](https://doi.org/10.6084/m9.figshare.5202739)

The processed MATLAB dataset should contain:

- `EEGsample`: EEG samples of shape `(N, 30, 384)`.
- `substate`: Binary classification labels.
- `subindex`: Subject identifiers.

Place the processed dataset as `dataset.mat` in the project root.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main_imp.py
```

## Evaluation Protocol

The model is evaluated using leave-one-subject-out (LOSO)
cross-subject validation. Model selection and classification
threshold determination are performed using development
subjects only.

All available subject identifiers are included in the LOSO
evaluation.

## Edge Deployment

The FP32 ONNX implementation and Raspberry Pi benchmarking
files are provided in `EdgeDployment/`.
