"""Pick sharp, varied frames from short videos of good Lego bricks.

    cd code && PYTHONPATH=. ~/anomalib-env/bin/python \
        -m shalemaro.detect.anomalydino.extract_frames VIDEO_OR_FOLDER [...] \
        --per-video 40 --out ~/shalemaro-data/lego-t1-dataset/video_frames/good

For each video:
1. Sample frames (every --step frames).
2. Drop blurry ones: Laplacian variance below the --blur-pct percentile of
   that video, and anything nearly black or white.
3. Describe each frame by a small grey thumbnail, its edge map and a colour
   histogram, so different angles, faces and colours end up far apart.
4. Pick --per-video frames by farthest-point sampling: each new pick is the
   frame least like everything picked so far. Near-duplicates never make it.

Output: OUT/<video name>_f<frame>.png plus picks.csv with the scores, and a
contact sheet per video (OUT/_sheets) to check the picks at a glance.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
THUMB = 32
HIST_BINS = (8, 4, 4)
MIN_MEAN, MAX_MEAN = 15, 240  # nearly black or blown-out frames
SHEET_COLS = 8
SHEET_TILE = 160


def videos(paths: list[Path]) -> list[Path]:
    found = []
    for p in paths:
        if p.is_dir():
            found += sorted(
                f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXT
            )
        else:
            found.append(p)
    return found


def sample(video: Path, step: int) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video))
    frames, index = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                frames.append((index, frame))
        index += 1
    cap.release()
    return frames


def sharpness(bgr: np.ndarray) -> float:
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def feature(bgr: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(grey, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
    thumb = thumb.astype(np.float32).ravel()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    edges = cv2.resize(
        cv2.Canny(grey, 50, 150), (THUMB, THUMB), interpolation=cv2.INTER_AREA
    )
    edges = edges.astype(np.float32).ravel()
    edges /= np.linalg.norm(edges) + 1e-6
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256]
    ).ravel()
    hist /= hist.sum() + 1e-6
    # Each part scaled to unit norm so none dominates the distance.
    parts = [
        thumb / np.linalg.norm(thumb),
        edges,
        hist / (np.linalg.norm(hist) + 1e-6),
    ]
    return np.concatenate(parts)


def farthest_points(feats: np.ndarray, k: int, start: int) -> list[int]:
    picked = [start]
    dist = np.linalg.norm(feats - feats[start], axis=1)
    while len(picked) < min(k, len(feats)):
        nxt = int(dist.argmax())
        if dist[nxt] <= 0:
            break
        picked.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(feats - feats[nxt], axis=1))
    return picked


def contact_sheet(images: list[np.ndarray], path: Path) -> None:
    tiles = []
    for img in images:
        h, w = img.shape[:2]
        tiles.append(cv2.resize(img, (SHEET_TILE, SHEET_TILE * h // w)))
    th, tw = tiles[0].shape[:2]
    rows = -(-len(tiles) // SHEET_COLS)
    sheet = np.zeros((rows * th, SHEET_COLS * tw, 3), np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, SHEET_COLS)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile[:th, :tw]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path.home()
        / "shalemaro-data/lego-t1-dataset/video_frames/good",
    )
    ap.add_argument("--per-video", type=int, default=40)
    ap.add_argument(
        "--step", type=int, default=3, help="look at every Nth frame"
    )
    ap.add_argument(
        "--blur-pct",
        type=float,
        default=30,
        help="drop the blurriest N%% of each video",
    )
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for video in videos(args.inputs):
        frames = sample(video, args.step)
        if not frames:
            print(f"[skip] {video}: no frames read")
            continue
        sharp = np.array([sharpness(f) for _, f in frames])
        means = np.array([f.mean() for _, f in frames])
        keep = (
            (sharp >= np.percentile(sharp, args.blur_pct))
            & (means > MIN_MEAN)
            & (means < MAX_MEAN)
        )
        cands = [i for i in range(len(frames)) if keep[i]]
        if not cands:
            print(f"[skip] {video}: every frame blurry or too dark")
            continue
        feats = np.stack([feature(frames[i][1]) for i in cands])
        start = int(np.argmax(sharp[cands]))  # begin with the sharpest
        chosen = sorted(
            cands[j] for j in farthest_points(feats, args.per_video, start)
        )
        picked_imgs = []
        for i in chosen:
            index, img = frames[i]
            name = f"{video.stem}_f{index:05d}.png"
            cv2.imwrite(str(args.out / name), img)
            picked_imgs.append(img)
            rows.append([name, video.name, index, round(sharp[i], 1)])
        contact_sheet(picked_imgs, args.out / "_sheets" / f"{video.stem}.jpg")
        print(
            f"[ok] {video.name}: {len(frames)} sampled, "
            f"{len(cands)} sharp, {len(chosen)} picked"
        )

    with open(args.out / "picks.csv", "a", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        if f.tell() == 0:
            writer.writerow(["file", "video", "frame", "sharpness"])
        writer.writerows(rows)
    print(f"Saved to {args.out} (contact sheets in {args.out / '_sheets'})")


if __name__ == "__main__":
    main()
