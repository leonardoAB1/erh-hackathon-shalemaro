"""Turn the Studio recording into brick crops for anomaly detection.

    cd code && PYTHONPATH=. ~/anomalib-env/bin/python \
        -m shalemaro.detect.anomalydino.make_dataset

Reads Studio's "lego-t1-dataset" recording. Each episode's task is the brick
name. Per camera and brick it picks sharp, varied frames, crops the brick and
writes:

    ~/shalemaro-data/lego-t1-dataset/<camera>/<brick>/train/good/   (+ aug)
    ~/shalemaro-data/lego-t1-dataset/<camera>/<brick>/test/good/    (held out)

Put photos of damaged bricks in .../<brick>/test/defect/ for evaluation.
"""

import argparse
import json
import re
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from shalemaro.detect.anomalydino.extract_frames import (
    farthest_points,
    feature,
    sharpness,
)

DATA = Path.home() / "shalemaro-data"
DB = DATA / "studio/data/physicalai.db"
OUT = DATA / "lego-t1-dataset"
CAMERAS = ["gripper", "inspect camera"]
SIZE = 224
GRIPPER_BOX = (0.06, 0.22, 0.74, 0.88)  # x0, y0, x1, y1: brick in gripper
TABLE_Y = 0.82  # inspect camera: ignore the table strip below this
MIN_BLOB = 1500  # px; smaller colour blobs are not the brick
HOLDOUT = 0.25  # last quarter of each episode is test data
BACKGROUND = 128  # flat grey behind the segmented brick
HUE_TOL = 25  # degrees a crop's colour may differ from its episode's brick


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def brick_blob(bgr: np.ndarray) -> np.ndarray | None:
    """Largest vibrant-colour region, as a filled convex hull."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 70, 60), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    blob = max(contours, key=cv2.contourArea)
    return blob if cv2.contourArea(blob) >= MIN_BLOB else None


def isolate(img: np.ndarray) -> np.ndarray | None:
    """Grey out everything but the brick: colour seed, GrabCut, smoothing."""
    blob = brick_blob(img)
    if blob is None:
        return None
    hull = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(blob)], 1)
    seed = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
    seed[cv2.dilate(hull, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_PR_BGD
    seed[hull > 0] = cv2.GC_PR_FGD
    seed[cv2.erode(hull, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_FGD
    cv2.grabCut(
        img,
        seed,
        None,
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        3,
        cv2.GC_INIT_WITH_MASK,
    )
    fg = np.isin(seed, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fg = cv2.GaussianBlur(fg.astype(np.float32), (7, 7), 0)[..., None]
    return (img * fg + BACKGROUND * (1 - fg)).astype(np.uint8)


def crop(cam: str, bgr: np.ndarray) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    if cam == "gripper":
        x0, y0, x1, y1 = GRIPPER_BOX
        box = bgr[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]
    else:
        frame = bgr.copy()
        frame[int(TABLE_Y * h) :] = 0  # the table strip is never the brick
        blob = brick_blob(frame)
        if blob is None:
            return None
        x, y, bw, bh = cv2.boundingRect(blob)
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= TABLE_Y * h - 2:
            return None  # brick cut off by the frame edge or table line
        side = int(max(bw, bh) * 1.2)
        cx, cy = x + bw // 2, y + bh // 2
        x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
        box = frame[y0 : y0 + side, x0 : x0 + side]
    return isolate(cv2.resize(box, (SIZE, SIZE)))


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Only changes a real view could show: small turn, light, mirror."""
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), rng.uniform(-10, 10), 1.0)
    img = cv2.warpAffine(img, m, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.9, 1.1))
    return img[:, ::-1] if rng.random() < 0.5 else img


def frames(video: Path, start: float, end: float, step: int):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    i = 0
    while cap.get(cv2.CAP_PROP_POS_MSEC) < end * 1000:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield f
        i += 1


def hue(img: np.ndarray) -> float:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0][hsv[..., 1] > 70].astype(float) * 2 * np.pi / 180
    return float(np.angle(np.exp(1j * h).mean())) if h.size else 0.0


def same_colour(imgs: list[np.ndarray]) -> list[np.ndarray]:
    """Drop crops that grabbed a hand, bowl or mat instead of the brick."""
    if not imgs:
        return []
    hues = np.array([hue(i) for i in imgs])
    ref = np.angle(np.exp(1j * hues).mean())
    off = np.abs(np.angle(np.exp(1j * (hues - ref))))
    return [
        i for i, o in zip(imgs, off, strict=True) if o < np.radians(HUE_TOL)
    ]


def pick(imgs: list[np.ndarray], k: int) -> list[np.ndarray]:
    imgs = same_colour(imgs)
    if not imgs:
        return []
    sharp = np.array([sharpness(i) for i in imgs])
    keep = [i for i in range(len(imgs)) if sharp[i] >= np.percentile(sharp, 30)]
    feats = np.stack([feature(imgs[i]) for i in keep])
    return [imgs[keep[j]] for j in farthest_points(feats, k, 0)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lego-t1-dataset")
    ap.add_argument("--db", type=Path, default=DB, help="Studio sqlite db")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--train", type=int, default=15, help="views per brick")
    ap.add_argument("--test", type=int, default=5, help="held-out views")
    ap.add_argument("--aug", type=int, default=2, help="copies per view")
    ap.add_argument("--step", type=int, default=5, help="every Nth frame")
    args = ap.parse_args()

    with sqlite3.connect(args.db) as con:
        root = Path(
            con.execute(
                "select path from datasets where name=?", (args.dataset,)
            ).fetchone()[0]
        )
    eps = pd.concat(
        pd.read_parquet(f)
        for f in sorted(root.glob("meta/episodes/*/*.parquet"))
    )
    rng = np.random.default_rng(0)

    for cam in CAMERAS:
        key = f"videos/observation.images.{cam}"
        pools: dict[str, dict[str, list]] = {}
        for _, ep in eps.iterrows():
            brick = slug(ep["tasks"][0])
            video = (
                root
                / key
                / (
                    f"chunk-{ep[key + '/chunk_index']:03d}/"
                    f"file-{ep[key + '/file_index']:03d}.mp4"
                )
            )
            t0 = ep[key + "/from_timestamp"]
            t1 = ep[key + "/to_timestamp"]
            split = t0 + (t1 - t0) * (1 - HOLDOUT)
            pool = pools.setdefault(brick, {"train": [], "test": []})
            for part, (a, b) in (("train", (t0, split)), ("test", (split, t1))):
                pool[part] += [
                    c
                    for f in frames(video, a, b, args.step)
                    if (c := crop(cam, f)) is not None
                ]

        for brick, pool in pools.items():
            base = args.out / slug(cam) / brick
            train = pick(pool["train"], args.train)
            test = pick(pool["test"], args.test)
            for d in ("train/good", "test/good"):
                (base / d).mkdir(parents=True, exist_ok=True)
            for i, img in enumerate(train):
                cv2.imwrite(str(base / f"train/good/v{i:03d}.png"), img)
                for a in range(args.aug):
                    cv2.imwrite(
                        str(base / f"train/good/v{i:03d}_a{a}.png"),
                        augment(img, rng),
                    )
            for i, img in enumerate(test):
                cv2.imwrite(str(base / f"test/good/t{i:03d}.png"), img)
            (base / "test/defect").mkdir(exist_ok=True)
            print(
                f"{slug(cam)}/{brick}: {len(train)} views "
                f"(+{len(train) * args.aug} aug), {len(test)} test"
            )
    (args.out / "source.json").write_text(
        json.dumps({"studio": str(root)}), newline="\n"
    )


if __name__ == "__main__":
    main()
