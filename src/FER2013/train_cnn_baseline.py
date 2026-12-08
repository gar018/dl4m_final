import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

import utils
from data_prep import CLASS_NAMES

# label ints come from the class order -> both files must agree
assert tuple(CLASS_NAMES) == tuple(utils.CLASS_NAMES), "class order must match utils.py"


def dataset_from_csv(data_dir, csv_path, batch_size, shuffle=False, seed=42):
    # split csv -> (rows, batched image dataset in the same order)
    rows = pd.read_csv(csv_path)
    paths = [str(Path(data_dir) / p) for p in rows["path"]]
    return rows, utils._make_dataset(paths, rows["label"].tolist(), batch_size, shuffle=shuffle, seed=seed)


def predict(model, dataset):
    # dataset -> softmax probs, shape (n_images, 7)
    return np.concatenate([model(images, training=False).numpy() for images, _ in dataset])


def evaluate(rows, probs):
    # true labels + probs -> (metrics dict, per-image predictions table)
    y_true = rows["label"].to_numpy()
    y_pred = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASS_NAMES)), zero_division=0)
    # macro f1 = mean of per-emotion f1 -> rare emotions count as much as common ones
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "per_emotion": {
            name: {"precision": p, "recall": r, "f1": f, "support": int(s)}
            for name, p, r, f, s in zip(CLASS_NAMES, precision, recall, f1, support)
        },
    }
    predictions = rows[["path", "label", "emotion"]].copy()
    predictions["pred"] = y_pred
    predictions["pred_emotion"] = [CLASS_NAMES[i] for i in y_pred]
    for i, name in enumerate(CLASS_NAMES):
        predictions[f"prob_{name}"] = probs[:, i].round(5)
    return metrics, predictions


def main():
    parser = argparse.ArgumentParser(description="Train the small CNN on each data size and test it.")
    parser.add_argument("data_dir", help="Dataset directory (contains splits/ from data_prep.py)")
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 5, 10, 25, 50, 100],
                        help="Data sizes in percent (must exist as splits/train_<N>pct.csv)")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum epochs (early stopping on val loss)")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--class-weights", action="store_true",
                        help="Weight the loss by inverse class frequency (helps rare emotions like disgust)")
    parser.add_argument("--augment", action="store_true",
                        help="Randomly flip/rotate/zoom/shift/contrast training images (see utils.augmentation_layers)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="results/cnn_baseline")
    parser.add_argument("--model-dir", default="models/cnn_baseline")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    split_dir = data_dir / "splits"
    out_dir, model_dir = Path(args.out_dir), Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # val and test are fixed -> only the training size changes between runs
    _, val_data = dataset_from_csv(data_dir, split_dir / "val.csv", args.batch_size)
    test_rows, test_data = dataset_from_csv(data_dir, split_dir / "test.csv", args.batch_size)

    # for each data size: new model -> train -> test -> save
    summary = []
    for pct in args.fractions:
        name = f"train_{pct}pct"
        print(f"\n===== {name} =====")
        keras.utils.set_random_seed(args.seed)
        train_rows, train_data = dataset_from_csv(
            data_dir, split_dir / f"{name}.csv", args.batch_size, shuffle=True, seed=args.seed)
        print(f"{len(train_rows)} training images")

        # class-weighted variant: weight = n_total / (n_classes * n_in_class)
        # -> mistakes on rare emotions (disgust) cost more in the loss
        class_weight = None
        if args.class_weights:
            weights = compute_class_weight("balanced", classes=np.arange(len(CLASS_NAMES)),
                                           y=train_rows["label"])
            class_weight = dict(enumerate(weights))

        # cnn layers (utils.build_model_CNN):
        # [augment: random flip / rotate / zoom / shift / contrast, training only]
        # -> rescale to 0..1
        # -> 3 x (conv 3x3 + maxpool), 32 -> 64 -> 128 filters: edges -> face parts -> expressions
        # -> flatten -> dense 128 -> dropout 0.3 (less overfitting) -> softmax over 7 emotions
        # early stopping: val_loss not better for `patience` epochs -> stop, restore best weights
        model = utils.compile_model(utils.build_model_CNN(augment=args.augment))
        history = model.fit(
            train_data, validation_data=val_data, epochs=args.epochs,
            class_weight=class_weight, verbose=2,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience, restore_best_weights=True)])

        metrics, predictions = evaluate(test_rows, predict(model, test_data))
        metrics.update(train_images=len(train_rows), epochs_run=len(history.history["loss"]),
                       class_weights=args.class_weights, augment=args.augment,
                       patience=args.patience, seed=args.seed)

        run_dir = out_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(run_dir / "predictions.csv", index=False)
        pd.DataFrame(history.history).rename_axis("epoch").to_csv(run_dir / "history.csv")
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        model.save(model_dir / f"{name}.keras")

        row = {"data_size": name, "percent": pct, "train_images": len(train_rows),
               "epochs_run": metrics["epochs_run"], "accuracy": metrics["accuracy"],
               "macro_f1": metrics["macro_f1"]}
        row.update({f"f1_{e}": metrics["per_emotion"][e]["f1"] for e in CLASS_NAMES})
        summary.append(row)
        print(f"test accuracy {metrics['accuracy']:.3f}, macro F1 {metrics['macro_f1']:.3f}, "
              f"fear F1 {metrics['per_emotion']['fear']['f1']:.3f}")

        # rewrite after every run so partial results survive an interrupted job
        pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)

    print("\n" + pd.DataFrame(summary).round(3).to_string(index=False))
    print(f"\nModel size: {utils.build_model_CNN().count_params():,} parameters")


if __name__ == "__main__":
    main()
