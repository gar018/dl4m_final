"""Train a FER-2013 linear classifier on frozen ImageNet-pretrained ResNet-50 image embeddings.

Requires the project's utils.py and its dependencies, plus torch, torchvision,
and Pillow. Torchvision downloads the ImageNet weights on first use.
Run: python ResNet50.py path/to/data
"""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from utils import CLASS_NAMES, load_image_splits, per_class_metrics


def extract_embeddings(model, preprocess, device, paths, batch_size):
    """Encode image paths in order and return a float32 feature matrix."""
    import torch
    from PIL import Image

    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(preprocess(image.convert("RGB")))
            batch = torch.stack(images).to(device)
            embeddings.append(model(batch).float().cpu().numpy())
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
        description="Train and evaluate a frozen ResNet-50 linear probe on FER-2013."
    )
    parser.add_argument("data_dir", help="Dataset directory containing train/ and test/")
    parser.add_argument("--validation-ratio", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42, help="Train/validation split seed")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = (
        load_image_splits(args.data_dir, args.validation_ratio, args.seed)
    )

    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading ResNet-50 on {device}.")
    weights = ResNet50_Weights.DEFAULT
    preprocess = weights.transforms()
    model = resnet50(weights=weights)
    # Expose the 2,048 pooled features before the ImageNet classifier.
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()

    print("Encoding training and validation images.")
    train_features = extract_embeddings(model, preprocess, device, train_paths, args.batch_size)
    val_features = extract_embeddings(model, preprocess, device, val_paths, args.batch_size)
    classifier, validation_f1 = train_linear_probe(
        train_features, train_labels, val_features, val_labels
    )
    print(f"Selected C={classifier.C:g} (validation macro F1={validation_f1:.4f})")

    print("Encoding held-out test images.")
    test_features = extract_embeddings(model, preprocess, device, test_paths, args.batch_size)
    predictions = classifier.predict(test_features)
    print(per_class_metrics(test_labels, predictions).round(4).to_string())
    print(f"Test accuracy = {accuracy_score(test_labels, predictions):.4f}")
    print(f"Test macro F1 = {macro_f1(test_labels, predictions):.4f}")


if __name__ == "__main__":
    main()
