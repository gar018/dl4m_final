# dl4m_final

## About

Lorem ipsum or something

## Setup

1. After cloning the repository onto your machine, you must download the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013?resource=download)

2. Extract the contents and move it into the 'data' folder.

3. To run these files on VSCode, make sure your Python environment has the following (install with pip)

    - python -m pip install torch torchvision pillow scikit-learn pandas
    - python -m pip install tensorflow matplotlib (needed by utils.py, the CNN and data prep)
    - python -m pip install git+https://github.com/openai/CLIP.git
    - python -m pip install "transformers>=4.56.0"

4. DINOv3 requires that you [request permission to access their models](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) 
    1. Go to Huggingface using the link above.
    2. Login/Sign up and fill out your information.
    3. Once granted access, return to your python environment and run 'hf auth login'. Log in, and you will be able to run the model.

## How To Run

Command structure between all 4 models:

```python (name of python file).py "path\to\folder" [--validation ratio] [--batch-size] [--epochs]```

## Data prep and CNN baseline (run from the repo root, in order)

```
python src/FER2013/data_prep.py data            # ~4 min
python src/FER2013/train_cnn_baseline.py data   # trains the CNN at 1, 5, 10, 25, 50, 100%
```

**Splits (`data/splits/`)**: so results are comparable, every model should train and evaluate on
these. Columns: `path` (relative to `data/`), `label` (0–6), `emotion`.
- `train.csv`: cleaned training pool. Removed from FER-2013's train/: 12 blank images, ~1,100 exact
  duplicates (73 of them with conflicting labels), and 692 train images that are copies of test
  images (see `cleaning_report.csv`).
- `val.csv`: fixed 20% stratified validation set. `test.csv`: the official test set, unchanged.
- `train_1pct.csv` … `train_100pct.csv`: nested, stratified data-size subsets of `train.csv`.
- `dataset_stats.csv`: emotion counts for every split. Figures are in `results/dataset/`.

**CNN baseline (`results/cnn_baseline/`)**: `summary.csv` plus, per data size, `predictions.csv`
(true label, predicted label and probability of every emotion for each test image), `history.csv`
and `metrics.json`.


