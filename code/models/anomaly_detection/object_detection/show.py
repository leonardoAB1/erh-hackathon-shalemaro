"""Show one method's boxes on a folder of photos. Nothing is written.

    .venv/bin/python detection/show.py --method m1 --camera top --photos data/benches/top/detection/val --run 2026-12-04_1039_model-s_prompt-lego-brick

--run is the folder under results/runs/<camera>/<method>/. Green is a hand-drawn
box when the photo has one. Orange is the prediction.

Keys: n next, p previous, q quit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CAMERAS, label_file, method_runs, read_yolo, to_xyxy
from methods import get

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DRAWN = (58, 127, 27)      # BGR green
PREDICTED = (0, 122, 224)  # BGR orange


def resolve_run(method: str, camera: str, run: str) -> Path:
    """A run folder name, or a path to one, under this camera and method."""
    path = Path(run)
    if not path.is_absolute() and path.parent == Path("."):
        path = method_runs(method, camera) / run
    if not (path / "config.yaml").is_file():
        raise SystemExit(f"No finished run at {path}")
    expected = method_runs(method, camera)
    if path.resolve().parent != expected.resolve():
        raise SystemExit(f"{path.name} is not a {camera} {method} run.")
    return path


def photos_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise SystemExit(f"Photos folder not found: {folder}")
    photos = [path for path in sorted(folder.iterdir()) if path.is_file() and path.suffix.lower() in IMAGES]
    if not photos:
        raise SystemExit(f"No photos in {folder}")
    return photos


def draw_box(image, box: list[float], color: tuple[int, int, int], text: str = "") -> None:
    import cv2
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(value)) for value in to_xyxy(box, width, height))
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if text:
        cv2.putText(image, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def fit(image, max_width: int = 1400, max_height: int = 900):
    import cv2
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return image
    return cv2.resize(image, (int(width * scale), int(height * scale)))


def photos_camera(folder: Path) -> str:
    text = f"/{Path(folder).as_posix()}/"
    for name in ("wrist", "top", "inspection"):
        if f"/{name}/" in text:
            return name
    return ""


def show(method: str, folder: Path, camera: str, run: str) -> None:
    import cv2
    found = photos_camera(folder)
    if found and found != camera:
        raise SystemExit(
            f"Those photos are the {found} camera. Pass --camera {found}."
        )
    run = resolve_run(method, camera, run)
    photos = photos_in(folder)
    print(f"{method}: {run.name}")
    print(f"{len(photos)} photos in {folder}")
    print("n next, p previous, q quit")
    detector = get(method).load(run)
    index = 0
    while True:
        image = cv2.imread(str(photos[index]))
        if image is None:
            raise SystemExit(f"Could not read {photos[index]}")
        label = label_file(photos[index])
        for box in read_yolo(label) if label.is_file() else []:
            draw_box(image, box, DRAWN)
        boxes, scores = detector.detect(photos[index])
        for box, score in zip(boxes, scores):
            draw_box(image, box, PREDICTED, f"{score:.2f}")
        caption = f"{index + 1}/{len(photos)}  {photos[index].name}  green=drawn  orange=predicted  n/p/q"
        cv2.putText(image, caption, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(method, fit(image))
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("n"), ord(" "), 83, 3):  # n, space, right arrow
            index = (index + 1) % len(photos)
        elif key in (ord("p"), 81, 2):  # p, left arrow
            index = (index - 1) % len(photos)
    cv2.destroyAllWindows()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Look at one method's boxes")
    parser.add_argument("--method", required=True, choices=("m1", "m2", "m3", "m5"))
    parser.add_argument("--camera", default="inspection", choices=CAMERAS)
    parser.add_argument("--photos", required=True, type=Path)
    parser.add_argument("--run", required=True, help="Run folder name under results/runs/<camera>/<method>/")
    args = parser.parse_args(argv)
    show(args.method, args.photos, args.camera, args.run)


if __name__ == "__main__":
    main()
