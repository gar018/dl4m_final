# dl4m_final

## About

In this project, we compare pretrained models (CLIP, DINOv3, ResNet-50) with a CNN trained from scratch on the FER-2013 face dataset to find out: [can a game tell you're afraid?](https://docs.google.com/presentation/d/1br6j6l22fHoEp8oB3jM56bRikCb0ordYHdqhgiYxSlg/edit?usp=sharing)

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

CNN baseline:

```
python src/FER2013/data_prep.py data
python src/FER2013/train_cnn_baseline.py data
```

## To Use Shared Splits

All models should use the same splits in `data/splits/` so results can be compared.

1. Run splits file once:

    ```
    python src/FER2013/data_prep.py data
    ```

2. In your model script, delete the `load_image_splits(...)` line and paste this in its place:

    ```python
    import pandas as pd

    def load_split(name):
        df = pd.read_csv(f"data/splits/{name}.csv")
        return ["data/" + p for p in df["path"]], df["label"].to_numpy()

    val_paths, val_labels = load_split("val")
    test_paths, test_labels = load_split("test")
    ```

3. Put your training and testing code inside this loop, so it runs once per data size:

    ```python
    rows = []
    for pct in (1, 5, 10, 25, 50, 100):
        train_paths, train_labels = load_split(f"train_{pct}pct")
        # ... your existing train + test code here ...
        rows.append({"percent": pct, "accuracy": acc, "macro_f1": f1})
    ```

4. After the loop, save the results (replace `clip` with your model name):

    ```python
    import os
    os.makedirs("results/clip", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/clip/summary.csv", index=False)
    ```
