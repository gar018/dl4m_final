"""Prepare FER-2013: index, clean, split into data sizes, and describe the dataset.

Usage (from the repo root):
    python src/FER2013/data_prep.py data

Reads data/train/<emotion>/*.jpg and data/test/<emotion>/*.jpg and writes:

    data/splits/
        train.csv              cleaned training pool (= the 100% subset)
        val.csv                fixed validation set (20% of the cleaned train/, stratified)
        test.csv               the official FER-2013 test set, untouched
        train_1pct.csv ...     nested, stratified subsets of train.csv
        train_100pct.csv         (1% is inside 5%, 5% inside 10%, and so on)
        cleaning_report.csv    every image that was flagged, and why
        dataset_stats.csv      emotion counts for every split above
    results/dataset/
        class_distribution.png
        mean_faces.png         average face per emotion
        flagged_examples.png   examples of removed images

Every CSV has the columns: path (relative to the data dir), label (int), emotion.
Everyone on the team should train and evaluate from these CSVs so the splits match.

Only needs numpy, pandas, pillow, scikit-learn and matplotlib (no TensorFlow).
"""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

# Must stay in the same order as utils.CLASS_NAMES (the label integers depend on it).
CLASS_NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.00)
BLANK_STD_THRESHOLD = 2.0  # pixel std below this = (nearly) one flat colour, no face


def frac_name(fraction):
    return f"train_{round(fraction * 100)}pct"


def index_split(data_dir, split):
    """List every image in data_dir/split/<emotion>/ with its label and pixel stats."""
    rows = []
    for label, emotion in enumerate(CLASS_NAMES):
        class_dir = data_dir / split / emotion
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            pixels = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
            rows.append({
                "path": path.relative_to(data_dir).as_posix(),
                "label": label,
                "emotion": emotion,
                "pixel_hash": hashlib.md5(pixels.tobytes()).hexdigest(),
                "mean": float(pixels.mean()),
                "std": float(pixels.std()),
                "height": pixels.shape[0],
                "width": pixels.shape[1],
            })
    if not rows:
        raise ValueError(f"No images found under {data_dir / split}")
    return pd.DataFrame(rows)


def flag_problems(train, test):
    """Return a Series of reasons (or None) for each train row; test is only reported."""
    reason = pd.Series([None] * len(train), index=train.index, dtype=object)

    # 1. Blank / flat images (no face to learn from).
    reason[train["std"] < BLANK_STD_THRESHOLD] = "blank"

    # 2. The same picture in train and test leaks test answers into training.
    reason[reason.isna() & train["pixel_hash"].isin(set(test["pixel_hash"]))] = "also_in_test"

    # 3. Exact duplicates inside train. If the copies disagree on the emotion,
    #    the label is unreliable, so drop all of them; otherwise keep the first copy.
    remaining = train[reason.isna()]
    labels_per_hash = remaining.groupby("pixel_hash")["label"].nunique()
    conflicting = set(labels_per_hash[labels_per_hash > 1].index)
    reason[reason.isna() & train["pixel_hash"].isin(conflicting)] = "duplicate_conflicting_labels"
    remaining = train[reason.isna()]
    reason[remaining.index[remaining.duplicated("pixel_hash", keep="first")]] = "duplicate"

    return reason


def nested_subsets(train, fractions, seed):
    """Stratified subsets where every smaller subset is contained in the larger ones.

    Each emotion is shuffled once; a subset of fraction f takes the first
    ceil(f * n) images of every emotion (at least 1), so class proportions match
    the full training set and the learning curve only ever adds data.
    """
    rng = np.random.default_rng(seed)
    order = {}
    for label, group in train.groupby("label"):
        order[label] = group.index.to_numpy()[rng.permutation(len(group))]

    subsets = {}
    for fraction in fractions:
        keep = []
        for label, idx in order.items():
            keep.extend(idx[: max(1, math.ceil(fraction * len(idx)))])
        subsets[fraction] = train.loc[sorted(keep)]
    return subsets


def save_figures(data_dir, splits, flagged, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # Class distribution (train vs test, as percentages so they are comparable).
    counts = pd.DataFrame({
        name: df["emotion"].value_counts().reindex(CLASS_NAMES, fill_value=0)
        for name, df in splits.items() if name in ("train", "val", "test")
    })
    fig, ax = plt.subplots(figsize=(8, 4))
    (counts / counts.sum() * 100).plot.bar(ax=ax, rot=0)
    ax.set_ylabel("% of split")
    ax.set_title("FER-2013 emotion distribution")
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Mean face per emotion (train): shows alignment and typical expression.
    train = splits["train"]
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(2 * len(CLASS_NAMES), 2.4))
    for ax, emotion in zip(axes, CLASS_NAMES):
        paths = train.loc[train["emotion"] == emotion, "path"]
        stack = np.stack([
            np.asarray(Image.open(data_dir / p).convert("L").resize((48, 48)), dtype=np.float32)
            for p in paths
        ])
        ax.imshow(stack.mean(axis=0), cmap="gray")
        ax.set_title(f"{emotion}\n(n={len(paths)})", fontsize=9)
        ax.axis("off")
    fig.suptitle("Average training face per emotion")
    fig.tight_layout()
    fig.savefig(out_dir / "mean_faces.png", dpi=150)
    plt.close(fig)

    # Examples of what the cleaning removed.
    examples = flagged.groupby("reason").head(6)
    if len(examples):
        cols = 6
        rows = examples["reason"].nunique()
        fig, axes = plt.subplots(rows, cols, figsize=(1.8 * cols, 2.1 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for r, (reason, group) in enumerate(examples.groupby("reason")):
            for c, (_, row) in enumerate(group.iterrows()):
                ax = axes[r][c]
                ax.imshow(Image.open(data_dir / row["path"]).convert("L"), cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{reason}\n{row['emotion']}", fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "flagged_examples.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data_dir", help="Dataset directory containing train/ and test/")
    parser.add_argument("--validation-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default="results/dataset")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    split_dir = data_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    print("Indexing images (reads every file once)...")
    raw_train = index_split(data_dir, "train")
    test = index_split(data_dir, "test")
    print(f"  train/: {len(raw_train)} images, test/: {len(test)} images")

    sizes = set(zip(raw_train["height"], raw_train["width"])) | set(zip(test["height"], test["width"]))
    print(f"  image sizes found: {sorted(sizes)}")

    # --- Cleaning (train only; test stays the official benchmark) ---
    raw_train["reason"] = flag_problems(raw_train, test)
    train_flagged = raw_train[raw_train["reason"].notna()].assign(split="train")

    test_reason = pd.Series([None] * len(test), index=test.index, dtype=object)
    test_reason[test["std"] < BLANK_STD_THRESHOLD] = "blank"
    test_reason[test_reason.isna() & test.duplicated("pixel_hash", keep=False)] = "duplicate"
    test_flagged = test.assign(reason=test_reason)[test_reason.notna()].assign(split="test (kept)")

    flagged = pd.concat([train_flagged, test_flagged])
    flagged[["split", "path", "emotion", "reason", "mean", "std"]].to_csv(
        split_dir / "cleaning_report.csv", index=False)

    clean = raw_train[raw_train["reason"].isna()].reset_index(drop=True)
    print("Cleaning (train):")
    for reason, n in train_flagged["reason"].value_counts().items():
        print(f"  removed {n:5d}  {reason}")
    print(f"  kept {len(clean)} of {len(raw_train)}")
    if len(test_flagged):
        print(f"  test/: {len(test_flagged)} flagged images reported but kept "
              f"({test_flagged['reason'].value_counts().to_dict()})")

    # --- Fixed validation split, then nested data-size subsets of the rest ---
    train_idx, val_idx = train_test_split(
        clean.index, test_size=args.validation_ratio,
        stratify=clean["label"], random_state=args.seed)
    train = clean.loc[train_idx].sort_index()
    val = clean.loc[val_idx].sort_index()
    subsets = nested_subsets(train, FRACTIONS, args.seed)

    columns = ["path", "label", "emotion"]
    splits = {"train": train, "val": val, "test": test}
    splits.update({frac_name(f): df for f, df in subsets.items()})
    for name, df in splits.items():
        df[columns].to_csv(split_dir / f"{name}.csv", index=False)

    # --- Dataset statistics ---
    stats = pd.DataFrame({"train/ (raw)": raw_train["emotion"].value_counts()})
    for name, df in splits.items():
        stats[name] = df["emotion"].value_counts()
    stats = stats.reindex(CLASS_NAMES).fillna(0).astype(int)
    stats.loc["TOTAL"] = stats.sum()
    stats.index.name = "emotion"
    stats.to_csv(split_dir / "dataset_stats.csv")
    print("\nImages per emotion:")
    print(stats.to_string())

    share = stats.drop("TOTAL")["train"] / stats.loc["TOTAL", "train"] * 100
    print("\nTrain share per emotion (%): " +
          ", ".join(f"{e} {s:.1f}" for e, s in share.items()))

    print("\nMaking figures...")
    save_figures(data_dir, splits, flagged, Path(args.results_dir))
    print(f"Wrote CSVs to {split_dir} and figures to {args.results_dir}")


if __name__ == "__main__":
    main()
