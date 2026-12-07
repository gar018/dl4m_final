

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
#from tensorflow import keras
import keras


# TODO save a trained CNN model to the repo
# TODO add our transfer learned models as well (CLIP, DINOv3, ResNet-50)



CLASS_NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
IMAGE_SIZE = (48, 48)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _index_images(directory):
    paths, labels = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        class_directory = directory / class_name
        if not class_directory.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_directory}")

        class_paths = sorted(
            str(path)
            for path in class_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not class_paths:
            raise ValueError(f"No supported images found in {class_directory}")

        paths.extend(class_paths)
        labels.extend([label] * len(class_paths))

    return paths, labels


def _make_dataset(paths, labels, batch_size, shuffle=False, seed=42):
    def load_image(path, label):
        image = tf.io.decode_image(
            tf.io.read_file(path), channels=1, expand_animations=False
        )
        image.set_shape((None, None, 1))
        return tf.image.resize(image, IMAGE_SIZE), label

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(len(paths), seed=seed)
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def load_image_splits(data_dir, validation_ratio=0.20, seed=42):
    """Return (paths, labels) pairs for train, validation, and test."""
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1 (exclusive).")

    root = Path(data_dir)
    paths, labels = _index_images(root / "train")
    test_paths, test_labels = _index_images(root / "test")
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels, test_size=validation_ratio, stratify=labels, random_state=seed
    )

    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def load_datasets(data_dir, validation_ratio=0.20, batch_size=64, seed=42):
    """Return (train, validation, test) batched datasets.

    validation_ratio is the fraction of the existing train/ directory
    reserved for validation. The split is stratified by emotion and test/
    membership is preserved.
    """
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1 (exclusive).")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    root = Path(data_dir)
    paths, labels = _index_images(root / "train")
    test_paths, test_labels = _index_images(root / "test")
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels, test_size=validation_ratio, stratify=labels, random_state=seed
    )

    return (
        _make_dataset(train_paths, train_labels, batch_size, shuffle=True, seed=seed),
        _make_dataset(val_paths, val_labels, batch_size),
        _make_dataset(test_paths, test_labels, batch_size),
    )


def augmentation_layers():
    """Random, face-safe changes applied to training images only.

    Keras turns these layers off automatically for validation, testing and
    prediction, so evaluation always sees the original images.
    """
    layers = keras.layers
    return [
        layers.RandomFlip("horizontal"),            # mirror image; no upside-down flips
        layers.RandomRotation(0.03),                # up to about +/-11 degrees
        layers.RandomZoom(0.1),                     # zoom in or out up to 10%
        layers.RandomTranslation(0.1, 0.1),         # shift up to 10% (about 5 px)
        layers.RandomContrast(0.2),                 # lighting differences
    ]


def build_model_CNN(augment=False):
    """Build an uncompiled CNN with seven softmax outputs in CLASS_NAMES order.

    augment=True adds random training-time augmentation before the conv layers.
    """
    layers = keras.layers
    return keras.Sequential(
        [
            keras.Input(shape=(*IMAGE_SIZE, 1)),
            *(augmentation_layers() if augment else []),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ],
        name="fer2013_cnn",
    )


def compile_model(model, optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=("accuracy",)):
    """Compile a model for integer class labels and return it."""
    model.compile(optimizer=optimizer, loss=loss, metrics=list(metrics))
    return model


def train_model(model, train_data, validation_data, epochs=15, callbacks=None):
    """Fit a compiled model and return the Keras History."""
    return model.fit(
        train_data, validation_data=validation_data, epochs=epochs, callbacks=callbacks
    )


def test_model(model, test_data):
    """Return a DataFrame with precision, recall, and support for each emotion.

    Undefined precision or recall is reported as 0. Support is the number
    of actual test examples belonging to the class.
    """
    true_labels, predicted_labels = [], []
    for images, labels in test_data:
        scores = model(images, training=False)
        predicted_labels.extend(np.argmax(scores, axis=1))
        true_labels.extend(np.asarray(labels))

    return per_class_metrics(true_labels, predicted_labels)

def per_class_metrics(true_labels, predicted_labels):
    """Return precision, recall, and support in FER-2013 class order."""
    precision, recall, _, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=range(len(CLASS_NAMES)),
        zero_division=0,
    )
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "support": support},
        index=pd.Index(CLASS_NAMES, name="emotion"),
    )

