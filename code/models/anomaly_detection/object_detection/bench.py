"""Build a bench (photos + index.csv) from the capture records, driven by a small YAML spec.

    .venv/bin/python detection/bench.py --spec configs/benches/inspection_detection.yaml
    .venv/bin/python detection/bench.py --spec configs/benches/top_detection.yaml

Also rewrites data/metadata/bricks.csv from every block: one row per capture, or one
row per brick_id when that label is present and the captures agree.

The split, condition, colour, light ... come from the block LABELS (the fixed choices the capture
tool asked), not from the free-text note. The note is only a fallback for old blocks that were
captured before `pool` was a label (`legacy_notes: true`), and every such block is reported.

What it does
  1. takes OK photos of the spec's cameras and protocols (golden photos and other blocks are ignored)
  2. pool  = labels[pool_label] mapped by pool_map (e.g. reference -> ref)
             + "_anomalous" when the block matches `anomalous.when` (e.g. condition: defective)
  3. copies each photo to <out>/<pool>/. Box files stay in labels_dir; the bench only checks
     that each photo has one there.
  4. writes <out>/index.csv: file, pool + every block label and per-photo label as its own column
  5. reports counts, skipped photos, missing label files, and any brick_id found in two pools
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "metadata"
FIRST = ["file", "pool", "camera", "protocol", "session_id", "object_id", "brick_id", "view",
         "variation_id", "condition", "n_bricks", "label_source"]
LEGACY_POOLS = {"REF": "reference", "TRAIN": "train", "VAL": "val", "TEST": "test"}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_json(text: str) -> dict:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def legacy_from_note(note: str) -> dict:
    """Old blocks: REF_A, TRAIN_A, VAL_C, TEST_E_COIN, TEST_D_5 -> pool + condition (+ brick count)."""
    prefix, _, rest = (note or "").strip().partition("_")
    pool = LEGACY_POOLS.get(prefix.upper())
    if pool is None or not rest:
        return {}
    out = {"pool": pool, "test_condition": rest}
    digits = "".join(ch if ch.isdigit() else " " for ch in rest).split()
    if digits:
        out["n_bricks"] = digits[0]
    elif "MANY" in rest.upper():
        out["n_bricks"] = ""
    return out


def matches(labels: dict, when: dict) -> bool:
    for key, want in (when or {}).items():
        wants = want if isinstance(want, list) else [want]
        if labels.get(key) not in wants:
            return False
    return bool(when)


def find_label(labels_dir: Path, stem: str) -> Path | None:
    """The box file for one photo. Flat in labels_dir, or inside any pool folder under it."""
    direct = labels_dir / f"{stem}.txt"
    if direct.is_file():
        return direct
    found = sorted(path for path in labels_dir.glob(f"*/{stem}.txt") if path.is_file())
    return found[0] if found else None


def brick_count(labels: dict) -> str:
    if labels.get("n_bricks") not in (None, ""):
        return str(labels["n_bricks"])
    if "n_bricks" in labels:                       # explicitly unknown (MANY without a number)
        return ""
    return "0" if labels.get("object_type") == "empty_table" else "1"


def build(spec: dict) -> int:
    out = ROOT / spec["out"]
    cams, protos = set(spec.get("cameras") or []), set(spec.get("protocols") or [])
    pool_label = spec.get("pool_label", "pool")
    pool_map = spec.get("pool_map") or {}
    rename = spec.get("rename") or {}
    anom = spec.get("anomalous") or {}
    labels_dir = ROOT / spec["labels_dir"] if spec.get("labels_dir") else None
    defaults = spec.get("defaults") or {}          # per protocol, e.g. anomaly: {test_condition: A_base}

    blocks = {b["object_id"]: b for b in read_csv(META / "blocks.csv")}
    rows, skipped, missing_labels, legacy = [], [], [], set()
    for image in read_csv(META / "images.csv"):
        if image.get("status") != "ok" or not image.get("filename"):
            continue
        if (cams and image["camera"] not in cams) or (protos and image["protocol"] not in protos):
            continue
        block = blocks.get(image["object_id"])
        if block is None:                              # GOLDEN photos have no block: not bench data
            continue
        labels = {**(defaults.get(image["protocol"]) or {}), **parse_json(block.get("labels", ""))}
        source = "labels"
        if pool_label not in labels and spec.get("legacy_notes"):
            old = legacy_from_note(block.get("notes", ""))
            if old:
                labels = {**old, **labels}
                source = "notes"
                legacy.add(block["object_id"])
        raw_pool = labels.get(pool_label)
        pool = pool_map.get(raw_pool, raw_pool) if raw_pool else None
        if not pool:
            skipped.append(f"{image['object_id']}: no {pool_label} label (note {block.get('notes', '')!r})")
            continue
        if matches(labels, anom.get("when")):
            if pool not in (anom.get("allowed_pools") or []):
                skipped.append(f"{image['object_id']}: anomalous brick in pool {pool!r} (not allowed)")
                continue
            pool = f"{pool}_anomalous"
        src = ROOT / image["filename"]
        if not src.is_file():
            skipped.append(f"missing file {image['filename']}")
            continue

        row = {"pool": pool, "camera": image["camera"], "protocol": image["protocol"],
               "session_id": image["session_id"], "object_id": image["object_id"],
               "view": image.get("view", ""), "variation_id": image.get("variation_id", ""),
               "n_bricks": brick_count(labels), "label_source": source}
        for key, value in labels.items():
            if key not in ("n_bricks", pool_label):
                row[rename.get(key, key)] = value
        for key, value in parse_json(image.get("image_labels", "")).items():
            row[rename.get(key, key)] = value
        row["file"] = f"{pool}/{src.name}"
        rows.append((src, row))

    # one physical brick must stay in one split
    pools_of = defaultdict(set)
    for _, row in rows:
        if row.get("brick_id"):
            pools_of[row["brick_id"]].add(row["pool"].replace("_anomalous", ""))
    conflicts = {b: sorted(p) for b, p in pools_of.items() if len(p) > 1}
    if conflicts:                                  # refuse to build a leaky bench
        for brick, pools in conflicts.items():
            print(f"ERROR brick {brick} appears in several pools: {pools}")
        print("Nothing written. Fix the pool label of those blocks, then run again.")
        return 1

    # write: clear photos (not label folders) of the pools we own, then copy
    for pool in {row["pool"] for _, row in rows} | set(pool_map.values()):
        folder = out / pool
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            if old.is_file():
                old.unlink()
    for src, row in rows:
        dest = out / row["file"]
        shutil.copy2(src, dest)
        if labels_dir is not None and find_label(labels_dir, src.stem) is None:
            missing_labels.append(row["file"])

    extra = sorted({k for _, r in rows for k in r} - set(FIRST))
    columns = FIRST + extra
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows({c: r.get(c, "") for c in columns} for _, r in rows)

    print(f"{spec.get('name', out.name)}: wrote {len(rows)} photos and {out / 'index.csv'}")
    by_pool = Counter(r["pool"] for _, r in rows)
    by_cond = Counter((r["pool"], r.get("condition", "")) for _, r in rows)
    for pool in sorted(by_pool):
        conds = ", ".join(f"{c or '?'}: {n}" for (p, c), n in sorted(by_cond.items()) if p == pool)
        print(f"  {pool:16s} {by_pool[pool]:4d}   ({conds})")
    if legacy:
        print(f"  {len(legacy)} blocks used their NOTE (no {pool_label} label): {', '.join(sorted(legacy))}")
    if labels_dir is not None and missing_labels:
        print(f"  {len(missing_labels)} photos have no label file in {labels_dir} (not labelled yet?)")
    for item in skipped:
        print(f"  skipped {item}")
    return 0


BRICK_COLUMNS = ["brick_id", "object_id", "kind", "split", "defect_type"]
POOL_NAMES = {"reference": "ref", "train": "train", "val": "val", "test": "test"}


def split_name(labels: dict, camera: str) -> str:
    """Bench folder for this block. Inspection defects in val/test get their own folder."""
    pool = POOL_NAMES.get(labels.get("pool") or "", labels.get("pool") or "")
    if camera == "inspection" and labels.get("condition") == "defective" and pool in {"val", "test"}:
        return f"{pool}_anomalous"
    return pool


def write_bricks() -> int:
    """One row per physical brick, derived from the blocks. A repeated brick_id must agree."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    singles = []
    for block in read_csv(META / "blocks.csv"):
        labels = parse_json(block.get("labels", ""))
        if labels.get("object_type") == "empty_table":
            continue
        row = {
            "brick_id": labels.get("brick_id", ""),
            "object_id": block["object_id"],
            "kind": labels.get("condition", ""),
            "split": split_name(labels, block.get("camera", "")),
            "defect_type": labels.get("defect_type", ""),
        }
        if row["brick_id"]:
            grouped[row["brick_id"]].append(row)
        else:
            singles.append(row)
    rows = list(singles)
    for brick_id, items in grouped.items():
        same = {(item["kind"], item["split"], item["defect_type"]) for item in items}
        if len(same) > 1:
            print(f"ERROR brick {brick_id} disagrees across blocks: "
                  + ", ".join(item["object_id"] for item in items))
            rows.extend(items)
            continue
        rows.append({**items[0], "object_id": ";".join(item["object_id"] for item in items)})
    rows.sort(key=lambda item: (item["brick_id"], item["object_id"]))
    path = META / "bricks.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, BRICK_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    code = build(yaml.safe_load(open(args.spec)))
    write_bricks()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
