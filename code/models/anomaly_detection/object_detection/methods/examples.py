"""Pick labelled reference photos for the visual-prompt methods."""
from __future__ import annotations

from PIL import Image

from common import records, yolo_to_xyxy


def choose(config: dict) -> list[dict]:
    """Return reference images and their pixel boxes. Only labelled photos are eligible."""
    pool = [row for row in records(config.get("reference_split", "ref")) if row["boxes"]]
    colour = config.get("colour", "yellow")
    if colour and colour != "any":
        pool = [row for row in pool if row["colour"] == colour]
    views = list(config.get("views") or [])
    n = int(config.get("n_examples", 1))
    chosen = []
    if config.get("one_per_view") and views:
        for view in views:
            hits = [row for row in pool if row["view"] == view]
            if hits:
                chosen.append(hits[0])
            if len(chosen) >= n:
                break
    if len(chosen) < n:
        seen = {row["image"] for row in chosen}
        for row in pool:
            if row["image"] in seen:
                continue
            chosen.append(row)
            if len(chosen) >= n:
                break
    if not chosen:
        raise SystemExit("No labelled reference photo matches the visual-prompt config.")
    if len(chosen) < n:
        print(f"Visual prompt: asked for {n} examples, found {len(chosen)}.")
    from common import ROOT
    examples = []
    for row in chosen[:n]:
        width, height = Image.open(row["image"]).size
        examples.append({
            "image": str(row["image"].relative_to(ROOT)),
            "file": row["file"],
            "view": row["view"],
            "colour": row.get("colour", ""),
            "xyxy": [yolo_to_xyxy(box, width, height) for box in row["boxes"]],
        })
    return examples
