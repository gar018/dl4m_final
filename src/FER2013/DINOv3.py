"""Train a FER-2013 linear classifier on frozen Meta DINOv3 image embeddings.

With the project dependencies installed, add Transformers:
    python -m pip install "transformers>=4.56.0"
Request access to the Meta checkpoint on Hugging Face and run `hf auth login`
before downloading it, or pass an existing local checkpoint directory.
Run: python DINOv3.py path/to/data
"""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from utils import CLASS_NAMES, load_image_splits, per_class_metrics


DEFAULT_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"


def extract_embeddings(model, processor, device, paths, batch_size):
    """Encode image paths in order and return a float32 feature matrix."""
    import torch
    from PIL import Image

    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            batch = processor(images=images, return_tensors="pt").to(device)
            features = model(**batch).pooler_output
            embeddings.append(features.float().cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def train_linear_probe(train_features, train_labels, val_features, val_labels):
    """Select logistic regression regularization using validation macro F1."""
    best_classifier = None
    best_f1 = -1.0
    for c in (0.1, 1.0, 10.0):
        classifier = LogisticRegression(C=c, max_iter=2000)
        classifier.fit(train_features, train_labels)
        score = macro_f1(val_labels, classifier.predict(val_features))
        if score > best_f1:
            best_classifier = classifier
            best_f1 = score
    return best_classifier, best_f1


def macro_f1(labels, predictions):
    return f1_score(
        labels, predictions, labels=range(len(CLASS_NAMES)),
        average="macro", zero_division=0,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a frozen DINOv3 linear probe on FER-2013."
    )
    parser.add_argument("data_dir", help="Dataset directory containing train/ and test/")
    parser.add_argument("--validation-ratio", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42, help="Train/validation split seed")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="DINOv3 checkpoint ID or local directory with model and processor files",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = (
        load_image_splits(args.data_dir, args.validation_ratio, args.seed)
    )

    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device}.")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    print("Encoding training and validation images.")
    train_features = extract_embeddings(model, processor, device, train_paths, args.batch_size)
    val_features = extract_embeddings(model, processor, device, val_paths, args.batch_size)
    classifier, validation_f1 = train_linear_probe(
        train_features, train_labels, val_features, val_labels
    )
    print(f"Selected C={classifier.C:g} (validation macro F1={validation_f1:.4f})")

    print("Encoding held-out test images.")
    test_features = extract_embeddings(model, processor, device, test_paths, args.batch_size)
    predictions = classifier.predict(test_features)
    print(per_class_metrics(test_labels, predictions).round(4).to_string())
    print(f"Test accuracy = {accuracy_score(test_labels, predictions):.4f}")
    print(f"Test macro F1 = {macro_f1(test_labels, predictions):.4f}")


if __name__ == "__main__":
    main()
