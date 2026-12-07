"""Extract frozen ResNet-50 (ImageNet) embeddings for every image in the splits.

Usage (from the repo root, after data_prep.py):
    python src/FER2013/embed_resnet.py data

Writes, for split in train / val / test:
    data/embeddings/resnet50/<split>.npy   float32 array, shape (n_images, 2048)
    data/embeddings/resnet50/<split>.csv   the matching rows (same order as the .npy)
    data/embeddings/resnet50/info.json     model details for the report

The data-size subsets (train_1pct.csv, ...) are subsets of train.csv, so their
embeddings are found by matching on the path column, e.g.:

    emb = np.load(".../train.npy"); rows = pd.read_csv(".../train.csv")
    sub = pd.read_csv("data/splits/train_10pct.csv")
    X = emb[rows["path"].isin(sub["path"]).to_numpy()]

How the 48x48 grayscale faces are fed to ResNet-50 (trained on 224x224 colour photos):
resize to 224x224, copy the gray channel into R, G and B, then apply ResNet-50's own
ImageNet preprocessing. Global average pooling of the last conv block gives 2048 numbers.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

SPLITS = ("train", "val", "test")


def make_input_pipeline(data_dir, paths, image_size, batch_size):
    preprocess = keras.applications.resnet50.preprocess_input

    def load(path):
        image = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)
        image.set_shape((None, None, 1))
        image = tf.image.resize(tf.cast(image, tf.float32), (image_size, image_size))
        image = tf.image.grayscale_to_rgb(image)  # 0..255, 3 identical channels
        return preprocess(image)

    full_paths = [str(Path(data_dir) / p) for p in paths]
    return (tf.data.Dataset.from_tensor_slices(full_paths)
            .map(load, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data_dir", help="Dataset directory (contains splits/ from data_prep.py)")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Side length the 48x48 faces are upscaled to (default 224)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Keep small on CPU: 128 crashed with ~9 GB free RAM")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only embed the first N images per split (quick test)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = data_dir / "embeddings" / "resnet50"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = keras.applications.ResNet50(
        include_top=False, weights="imagenet", pooling="avg",
        input_shape=(args.image_size, args.image_size, 3))
    model.trainable = False

    for split in SPLITS:
        rows = pd.read_csv(data_dir / "splits" / f"{split}.csv")
        if args.limit:
            rows = rows.head(args.limit)
        dataset = make_input_pipeline(data_dir, rows["path"], args.image_size, args.batch_size)

        start = time.time()
        chunks = []
        for i, batch in enumerate(dataset):
            chunks.append(model(batch, training=False).numpy())
            done = min((i + 1) * args.batch_size, len(rows))
            rate = done / (time.time() - start)
            print(f"\r{split}: {done}/{len(rows)} images ({rate:.0f} img/s, "
                  f"~{(len(rows) - done) / rate / 60:.1f} min left)", end="", flush=True)
        embeddings = np.concatenate(chunks).astype(np.float32)
        print()

        np.save(out_dir / f"{split}.npy", embeddings)
        rows.to_csv(out_dir / f"{split}.csv", index=False)
        print(f"  saved {embeddings.shape} to {out_dir / (split + '.npy')}")

    info = {
        "model": "ResNet-50 (keras.applications), frozen, include_top=False, global average pooling",
        "pretraining_data": "ImageNet-1k (1.28M natural photos, 1000 object classes; not faces or emotions)",
        "parameters": int(model.count_params()),
        "embedding_dim": int(model.output_shape[-1]),
        "input": f"48x48 grayscale resized to {args.image_size}x{args.image_size}, "
                 "gray copied to RGB, resnet50.preprocess_input (BGR, ImageNet mean subtracted)",
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
