# FineGym Skeleton Transformer

A Transformer-based approach to human action recognition using skeletal pose and motion information from the FineGym dataset.

## Overview

This project implements a skeleton-based action recognition pipeline using Python and PyTorch. It uses two complementary representations of human skeletal movement:

- **Pose:** Spatial information representing joint coordinates and confidence scores across a sequence.
- **Motion:** Temporal information representing changes in joint coordinates between consecutive frames.

The two representations are processed by a spatio-temporal Transformer to classify human actions into 99 FineGym classes.

## Model Architecture

The model uses skeletal pose and motion features as inputs.

- **Pose input:** 64 frames × 17 joints × 3 features (x, y, confidence score).
- **Motion input:** 64 frames × 17 joints × 2 features (x and y displacement).
- **Spatial transformer:** Learns relationships between joints within each frame.
- **Temporal transformer:** Captures movement patterns across consecutive frames.
- **Classification:** Produces predictions across 99 action classes.

The architecture uses Transformer-based spatial and temporal feature extraction, followed by feature aggregation and classification.

## Dataset

The project uses the FineGym dataset, which contains video clips of gymnastic activities annotated with action labels.

The preprocessing pipeline expects an annotation pickle file named `gym_2d.pkl`, containing:

- `annotations`: Sample-level information, including frame directories, labels and keypoints.
- `split`: Official training and validation sample IDs.
- `keypoint`: Skeletal coordinates for each sample.
- `keypoint_score`: Joint confidence scores, when available.

The original FineGym repository is available at: [FineGym-Github](https://github.com/SDOlivia/FineGym)

## Data Preprocessing

The preprocessing pipeline converts the original skeletal annotations into pose and motion representations suitable for Transformer-based learning.

The main steps are:

1. **Keypoint extraction:** Extracts 17 COCO-format skeletal joints and their confidence scores.
2. **Temporal sampling:** Resamples each sequence to 64 frames using uniform sampling. For sequences shorter than 64 frames, the original sequence and its reversed version are alternated until the required length is reached.
3. **Pose normalization:** Centers the skeletal coordinates around the midpoint of the hips and scales them using the shoulder-to-hip distance.
4. **Scale smoothing:** Applies a rolling median filter with a window size of 9 to smooth variations in the scale factor.
5. **Motion extraction:** Computes frame-to-frame joint displacement from the sampled skeletal coordinates. The first frame is assigned zero displacement.
6. **Dataset splitting:** Splits the official training set into training and validation subsets using stratified sampling (90:10). The official validation split is used as the test set.

## Dataset and Preprocessing Resources

The preprocessed skeletal data and the preprocessing implementation are available at the following links:

- **Preprocessed Dataset:** [Google Drive Link](https://drive.google.com/drive/folders/1NB5nmQYa9Tsjt2qIO9dcEvARS-pT1Cc2?usp=sharing)  
  Contains the preprocessed training, validation, and test data (`train.pkl`, `val.pkl`, and `test.pkl`).

- **Preprocessing Notebook:** [Google Colab Notebook](https://colab.research.google.com/drive/1Gig3JPj-oHp7qUugJzReY7dvsbLPlDkE?authuser=1#scrollTo=eiHOONfIzsY7)  
  Contains the code and steps followed to generate the pose and motion representations from the original FineGym skeletal annotations.

### Preprocessed Data Format

The data preprocessing pipeline generates three pickle files:

- `train.pkl`
- `val.pkl`
- `test.pkl`

Each file contains the following arrays:

| Key | Shape | Description |
|---|---|---|
| `pose` | `(N, 64, 17, 3)` | Joint coordinates and confidence scores |
| `motion` | `(N, 64, 17, 2)` | Frame-to-frame joint displacement |
| `label` | `(N,)` | Action class labels |

Here, `N` represents the number of samples in the corresponding split. Pose and motion arrays use `float32`, while labels use `int64`.

The preprocessed dataset files should be placed in the repository's `data/` directory.
The preprocessed data is available on

## Repository Structure

```text
FineGym-Skeleton-Transformer/
│
├── data/
│   └── dataset.py
│
├── models/
│   ├── modules.py
│   └── transformer.py
│
├── training/
│   ├── checkpoint.py
│   ├── engine.py
│   └── train.py
│
├── evaluation/
│   └── evaluate.py
│
├── utils/
│   ├── device.py
│   ├── metrics.py
│   └── seed.py
│
├── config.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/medha03/FineGym-Skeleton-Transformer.git
cd FineGym-Skeleton-Transformer
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Run the preprocessing pipeline using the required FineGym annotations. Place the generated `train.pkl`, `val.pkl`, and `test.pkl` files inside the repository's `data/` directory.

The preprocessing notebook was developed in Google Colab and uses Google Drive paths. Those paths must be adapted if the preprocessing code is run in a different environment.

### 5. Run the project

```bash
python main.py
```

Refer to `config.py` for the model and training configuration.

## Evaluation

The model is evaluated using classification metrics:

- Top-1 accuracy

Evaluation is performed on the test split.

## Reproducibility

Random seeds are configured for reproducible data loading and model training. Training checkpoints are used to save model states and support resuming training.

## Acknowledgements

This project uses the FineGym dataset introduced for fine-grained action recognition in gymnastics.

**Dataset:** [FineGym](https://github.com/SDOlivia/FineGym)
