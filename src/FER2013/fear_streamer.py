"""Run a trained FER-2013 CNN on a streamer's facecam and plot the fear score over time.

Steps for every frame of the video:
  1. crop the facecam box (--cam x,y,w,h in full-video pixels)
  2. find the face inside it (OpenCV face detector; reuse the last box if it misses)
  3. turn the face into 48x48 grayscale, like FER-2013
  4. run the CNN -> 7 emotion probabilities

Outputs (in --out):
  frames.csv      one row per frame: time, whether a face was found, 7 probabilities
  fear_timeline.png   fear score over time, smoothed over ~1 second, with scare markers
  startle_timeline.png   fear + surprise over time, stacked, with the same scare markers
  crops/          a few sample 48x48 faces, to check what the model actually sees

Example:
  python src/FER2013/fear_streamer.py "path/to/clip.mp4" --cam 0,136,404,296 --scares 12.5,27
"""

import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--cam", default="0,136,404,296",
                   help="facecam box x,y,w,h in full-video pixels")
    p.add_argument("--model", default="models/cnn_baseline_aug/train_100pct.keras")
    p.add_argument("--scares", default="",
                   help="comma-separated scare times in seconds, drawn as red lines")
    p.add_argument("--step", type=int, default=1, help="use every Nth frame")
    p.add_argument("--smooth", type=float, default=1.0, help="smoothing window in seconds")
    p.add_argument("--equalize", action="store_true",
                   help="boost contrast of each face (helps with dark facecams)")
    p.add_argument("--out", default="results/streamer")
    return p.parse_args()


def find_face(gray_cam, detector, last_box):
    faces = detector.detectMultiScale(gray_cam, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return last_box, False
    return max(faces, key=lambda f: f[2] * f[3]), True  # biggest face


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out, "crops"), exist_ok=True)
    cx, cy, cw, ch = map(int, args.cam.split(","))
    scares = [float(s) for s in args.scares.split(",") if s.strip()]

    model = keras.models.load_model(args.model)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    video = cv2.VideoCapture(args.video)
    fps = video.get(cv2.CAP_PROP_FPS)
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    rows, faces, last_box, index = [], [], None, 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if index % args.step == 0:
            cam = cv2.cvtColor(frame[cy:cy + ch, cx:cx + cw], cv2.COLOR_BGR2GRAY)
            box, found = find_face(cam, detector, last_box)
            if box is not None:
                last_box = box
                x, y, w, h = box
                face = cv2.resize(cam[y:y + h, x:x + w], (48, 48), interpolation=cv2.INTER_AREA)
                if args.equalize:
                    face = cv2.equalizeHist(face)
                faces.append(face)
                rows.append({"frame": index, "time": index / fps, "face_found": found})
        index += 1
    video.release()

    if not rows:
        raise SystemExit("No face found anywhere. Check the --cam box.")

    batch = np.stack(faces).astype("float32")[..., None]  # model rescales /255 itself
    probs = model.predict(batch, batch_size=256, verbose=0)
    df = pd.DataFrame(rows)
    for i, name in enumerate(EMOTIONS):
        df[f"prob_{name}"] = probs[:, i]
    df["pred_emotion"] = [EMOTIONS[i] for i in probs.argmax(1)]
    df.to_csv(os.path.join(args.out, "frames.csv"), index=False)

    for k in np.linspace(0, len(faces) - 1, 8).astype(int):
        cv2.imwrite(os.path.join(args.out, "crops", f"t{df.time[k]:05.1f}s_{df.pred_emotion[k]}.png"),
                    faces[k])

    window = max(1, int(round(args.smooth * fps / args.step)))
    smooth = df["prob_fear"].rolling(window, center=True, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df.time, df.prob_fear, color="#9aa", lw=0.8, label="fear score (each frame)")
    ax.plot(df.time, smooth, color="#5b2a86", lw=2.2, label=f"fear score ({args.smooth:g}s average)")
    for i, t in enumerate(scares):
        ax.axvline(t, color="#d62728", ls="--", lw=1.5, label="scare" if i == 0 else None)
    ax.set(xlabel="time (s)", ylabel="P(fear)", ylim=(0, 1),
           title="Fear score from the facecam over the clip")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fear_timeline.png"), dpi=150)
    plt.close(fig)

    # startle = fear + surprise. A scared face is often read as surprise, so the sum
    # reacts to scares more clearly than fear alone.
    smooth_surprise = df["prob_surprise"].rolling(window, center=True, min_periods=1).mean()
    startle = smooth + smooth_surprise

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(df.time, 0, smooth, color="#5b2a86", alpha=0.85, label="fear")
    ax.fill_between(df.time, smooth, startle, color="#e0a030", alpha=0.85, label="surprise")
    ax.plot(df.time, startle, color="black", lw=1.5, label="startle = fear + surprise")
    for i, t in enumerate(scares):
        ax.axvline(t, color="#d62728", ls="--", lw=1.5, label="scare" if i == 0 else None)
    title = "Startle score from the facecam"
    if args.equalize:
        title += " (contrast-equalized faces)"
    ax.set(xlabel="time (s)", ylabel=f"probability ({args.smooth:g}s average)", ylim=(0, 1),
           title=title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "startle_timeline.png"), dpi=150)
    plt.close(fig)

    print(f"{len(df)} of {total // args.step} frames had a face "
          f"({df.face_found.mean():.0%} detected fresh, rest reused the last box)")
    print("most common predicted emotion:", df.pred_emotion.value_counts(normalize=True).round(2).to_dict())
    print(f"mean fear score: {df.prob_fear.mean():.2f}, max (smoothed): {smooth.max():.2f} "
          f"at {df.time[smooth.idxmax()]:.1f}s")
    print(f"max startle score (smoothed): {startle.max():.2f} at {df.time[startle.idxmax()]:.1f}s")
    print("saved to", args.out)


if __name__ == "__main__":
    main()
