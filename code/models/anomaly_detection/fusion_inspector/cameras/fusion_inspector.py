#!/usr/bin/env python3
"""fusion_inspector.py - 3 live camera streams -> YOLO per stream -> crop -> anomaly score -> late fusion -> one decision.

  python cameras/fusion_inspector.py run       --config configs/fusion.yaml
  python cameras/fusion_inspector.py calibrate --config configs/fusion.yaml --stream inspection \
         --good data/video_bench/anomalib/val/good [--defect data/video_bench/anomalib/val/defect]

How it works
  * One reader thread per stream keeps the LATEST frame (camera index, video file, or realsense:<serial>).
  * Every `period_s` each stream is checked: exposure gate -> motion gate (vs the frame one period earlier)
    -> its OWN YOLO (best box, or largest) -> box gates (inside the image, big enough) -> square crop
    -> sharpness gate (measured on the crop, not the whole frame) -> its OWN anomaly model -> score.
  * Scores are made comparable per stream: z = (score - mean_good) / std_good  (from `calibrate`).
  * A brick "cycle" starts when the presence stream (e.g. inspection) sees a brick, and ends when it has
    not seen one for `end_after_s`. Then: per stream take its MAX z, fuse over streams (max or mean),
    compare with `fusion.threshold` -> DEFECT / GOOD / UNSURE (too few scored crops). One JSON line per
    brick in <output>/decisions.jsonl, crops in <output>/crops/<brick>/.
  * Robot state machine instead of presence: use FusionInspector in your code:
        insp.begin("B17"); ...at each settle point: insp.evaluate_now(); ...; result = insp.decide()

WORKFLOW (important: train and calibrate on crops made by THIS pipeline, not on crops made another way -
compression and the detector's box change the scores; offline crops did not transfer in testing):
  1. collect : set `anomaly: null` for all streams, `run` over recordings of GOOD bricks (all colours, poses,
               grasps). Crops land in <output>/crops/<brick>/<stream>_*.png, one folder per brick cycle.
  2. train   : per stream, train Anomalib on the good crops (Folder: train/good), validate on held-out bricks
               (val/good + val/defect, also collected with step 1). Different bricks in train and val.
  3. calibrate: per stream on the validation crops -> mean/std of good scores + suggested z threshold.
  4. set fusion.threshold on BRICK level (fused score of val bricks), check on separate test bricks.
  5. run.

Anomaly models: an Anomalib 2.x Lightning checkpoint (.ckpt from train.py) + its class name
(Patchcore, AnomalyDINO, Padim, ...). A stream with `anomaly: null` only detects (e.g. top camera).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------- small helpers
def sharpness(gray: np.ndarray) -> float:
    c = gray.std()
    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_64F)
    return float(lap.var() / (c * c + 1e-9))


def square_crop(img, box, pad=0.10, size=256):
    x0, y0, x1, y1 = box
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    h = side / 2
    X0, Y0, X1, Y1 = int(round(cx - h)), int(round(cy - h)), int(round(cx + h)), int(round(cy + h))
    H, W = img.shape[:2]
    padded = cv2.copyMakeBorder(img, max(0, -Y0), max(0, Y1 - H), max(0, -X0), max(0, X1 - W), cv2.BORDER_REPLICATE)
    crop = padded[Y0 + max(0, -Y0):Y1 + max(0, -Y0), X0 + max(0, -X0):X1 + max(0, -X0)]
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def masked_crop(img, box, pad=0.05, size=None):
    """Square around the box, everything outside the box black, native size.

    Same crop as anomalib/crop.py::masked_crop, which built the training crops of
    the released checkpoints. `size` is ignored: the model's pre-processor resizes.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + 2 * pad) / 2
    left, top = int(round(cx - half)), int(round(cy - half))
    right, bottom = int(round(cx + half)), int(round(cy + half))
    H, W = img.shape[:2]
    canvas = cv2.copyMakeBorder(img, max(0, -top), max(0, bottom - H), max(0, -left), max(0, right - W),
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    ox, oy = left + max(0, -left), top + max(0, -top)
    crop = canvas[oy:oy + (bottom - top), ox:ox + (right - left)].copy()
    ch, cw = crop.shape[:2]
    mask = np.zeros((ch, cw), dtype=np.uint8)
    xa, ya = max(0, int(round(x1 - left))), max(0, int(round(y1 - top)))
    xb, yb = min(cw, int(round(x2 - left))), min(ch, int(round(y2 - top)))
    if xb > xa and yb > ya:
        mask[ya:yb, xa:xb] = 255
    crop[mask == 0] = 0
    return crop


CROPS = {"masked": masked_crop, "square": square_crop}
CROP_PAD = {"masked": 0.05, "square": 0.10}


def resolve_paths(cfg: dict, base: Path) -> dict:
    """Expand ~ and make relative paths relative to the config file's folder."""
    def fix(p):
        if p is None:
            return None
        q = Path(str(p)).expanduser()
        return str(q if q.is_absolute() else base / q)
    for key in ("calibration", "output"):
        if key in cfg:
            cfg[key] = fix(cfg[key])
    for sc in cfg.get("streams", {}).values():
        sc["yolo"] = fix(sc.get("yolo"))
        if sc.get("anomaly"):
            sc["anomaly"]["ckpt"] = fix(sc["anomaly"]["ckpt"])
        if isinstance(sc.get("source"), str) and not sc["source"].startswith("realsense"):
            sc["source"] = fix(sc["source"])
    return cfg


# ---------------------------------------------------------------- stream reading
class StreamReader(threading.Thread):
    """Keeps the newest frame of one source. Video files play at their own frame rate (like a live camera)."""

    def __init__(self, name: str, source, loop: bool = False):
        super().__init__(daemon=True)
        self.name, self.source, self.loop = name, source, loop
        self.lock = threading.Lock()
        self.frame, self.t, self.count, self.ended = None, 0.0, 0, False
        self._halt = threading.Event()

    def _open(self):
        src = self.source
        if isinstance(src, str) and src.startswith("realsense"):
            return RealSenseColor(src.split(":", 1)[1] if ":" in src else None)
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else str(src))
        if not cap.isOpened():
            raise RuntimeError(f"stream {self.name}: cannot open {src}")
        return cap

    def run(self):
        cap = self._open()
        is_file = not str(self.source).isdigit() and not str(self.source).startswith("realsense")
        fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0
        dt = 1.0 / fps if fps and fps > 0 else 0.0
        while not self._halt.is_set():
            t0 = time.perf_counter()
            ok, img = cap.read()
            if not ok:
                if is_file and self.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.ended = True
                break
            with self.lock:
                self.frame, self.t, self.count = img, time.time(), self.count + 1
            if dt:                                    # play files in real time
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        cap.release()

    def latest(self):
        with self.lock:
            return self.frame, self.t, self.count

    def stop(self):
        self._halt.set()


class RealSenseColor:
    """Colour-only RealSense source with a cv2.VideoCapture-like read()."""

    def __init__(self, serial=None, w=1920, h=1080, fps=30):
        import pyrealsense2 as rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        self.pipe.start(cfg)

    def read(self):
        f = self.pipe.wait_for_frames().get_color_frame()
        return (True, np.asanyarray(f.get_data()).copy()) if f else (False, None)

    def get(self, _prop):
        return 0

    def release(self):
        self.pipe.stop()


# ---------------------------------------------------------------- models
class AnomalyModel:
    """Anomalib 2.x checkpoint. Uses the RAW score (pre-processing + model, no post-processing):
    the post-processor squashes scores into [0, 1] and clips most good crops to exactly 0, which
    destroys the spread that the per-stream z-score needs."""

    def __init__(self, cls_name: str, ckpt: str, device: str = "cpu"):
        import torch
        import anomalib.models as am
        self.torch, self.device = torch, device
        cls = getattr(am, cls_name)
        self.model = cls.load_from_checkpoint(ckpt, map_location=device).to(device).eval()

    def score(self, crop_bgr: np.ndarray) -> float:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = self.torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device)
        with self.torch.no_grad():
            m = self.model
            x = m.pre_processor(x) if m.pre_processor else x
            out = m.model(x)                          # raw score; post-processing skipped on purpose
        return float(out.pred_score.flatten()[0])


class Stream:
    """One camera: reader + its own detector + optional anomaly model + gates + calibration."""

    def __init__(self, name: str, cfg: dict, calib: dict, device: str):
        from ultralytics import YOLO
        self.name, self.cfg = name, cfg
        self.reader = StreamReader(name, cfg["source"], cfg.get("loop", False))
        self.yolo = YOLO(cfg["yolo"])
        an = cfg.get("anomaly")
        self.anomaly = AnomalyModel(an["model"], an["ckpt"], device) if an else None
        c = calib.get(name, {})
        self.mean, self.std = float(c.get("mean", 0.0)), max(float(c.get("std", 1.0)), 1e-6)
        self.prev_small = None
        self.last_count = -1

    def check(self, device: str) -> dict:
        """One evaluation of the newest frame. Returns a record with status and (maybe) a crop and z-score."""
        g = self.cfg.get("gates", {})
        frame, t, count = self.reader.latest()
        rec = {"stream": self.name, "t": t, "status": "", "box": None, "z": None, "raw": None}
        if frame is None or count == self.last_count:
            rec["status"] = "no_new_frame"
            return rec
        self.last_count = count
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lo, hi = g.get("brightness", [25, 230])
        if not lo <= gray.mean() <= hi or ((gray <= 5) | (gray >= 250)).mean() * 100 > g.get("max_clipped", 20):
            rec["status"] = "bad_exposure"
            return rec
        small = cv2.resize(gray, (160, int(160 * gray.shape[0] / gray.shape[1]))).astype(np.int16)
        motion = 100.0 * float(np.mean(np.abs(small - self.prev_small) > 15)) if self.prev_small is not None else 0.0
        self.prev_small = small
        rec["motion"] = round(motion, 2)
        res = self.yolo.predict(frame, conf=self.cfg.get("conf", 0.25), iou=self.cfg.get("iou", 0.45),
                                max_det=self.cfg.get("max_det", 5), imgsz=self.cfg.get("imgsz", 640),
                                device=device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            rec["status"] = "no_brick"
            return rec
        boxes, confs = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
        k = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))) \
            if self.cfg.get("pick", "conf") == "largest" else int(np.argmax(confs))
        x0, y0, x1, y1 = boxes[k].tolist()
        rec["box"], rec["det_conf"] = [round(v, 1) for v in (x0, y0, x1, y1)], round(float(confs[k]), 3)
        H, W = frame.shape[:2]
        m = g.get("edge_margin", 3)
        if not (x0 > m and y0 > m and x1 < W - 1 - m and y1 < H - 1 - m):
            rec["status"] = "cut_off"                 # brick touches the image edge
            return rec
        if (x1 - x0) * (y1 - y0) < g.get("min_box", 0.02) * H * W:
            rec["status"] = "too_small"
            return rec
        if motion > g.get("max_motion", 0.5):
            rec["status"] = "moving"                  # present, but not scored (blur)
            return rec
        mode = self.cfg.get("crop", {}).get("mode", "masked")   # masked = how the checkpoints were trained
        crop = CROPS[mode](frame, (x0, y0, x1, y1), self.cfg.get("crop", {}).get("pad", CROP_PAD[mode]),
                           self.cfg.get("crop", {}).get("size", 256))
        sh = sharpness(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        rec["sharpness"] = round(sh, 5)
        if g.get("min_sharpness") is not None and sh < g["min_sharpness"]:
            rec["status"] = "blurry"
            return rec
        rec["crop"] = crop
        if self.anomaly is None:
            rec["status"] = "detected"                # detection-only stream
            return rec
        raw = self.anomaly.score(crop)
        rec.update(status="scored", raw=round(raw, 5), z=round((raw - self.mean) / self.std, 3))
        return rec


# ---------------------------------------------------------------- fusion
class FusionInspector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = cfg.get("device", "cpu")
        calib_path = Path(cfg.get("calibration", "results/fusion/calib.json"))
        calib = json.loads(calib_path.read_text()) if calib_path.is_file() else {}
        if not calib:
            print(f"NOTE: no calibration at {calib_path}: scores are used raw (run `calibrate` per stream).")
        self.streams = {n: Stream(n, c, calib, self.device) for n, c in cfg["streams"].items()}
        self.out = Path(cfg.get("output", "results/fusion"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.cycle = None
        self.n_bricks = 0

    def start_streams(self):
        for s in self.streams.values():
            s.reader.start()

    def stop_streams(self):
        for s in self.streams.values():
            s.reader.stop()

    # --- API for a robot state machine
    def begin(self, brick_id: str | None = None):
        self.n_bricks += 1
        self.cycle = {"brick": brick_id or f"brick_{time.strftime('%Y%m%d_%H%M%S')}_{self.n_bricks:03d}",
                      "start": time.time(), "records": []}

    def evaluate_now(self) -> list[dict]:
        recs = [s.check(self.device) for s in self.streams.values()]
        if self.cycle is not None:
            for r in recs:
                if r["status"] in ("scored", "detected") and r.get("crop") is not None:
                    d = self.out / "crops" / self.cycle["brick"]
                    d.mkdir(parents=True, exist_ok=True)
                    name = f"{r['stream']}_{len(self.cycle['records']):04d}" + (f"_z{r['z']:+.2f}" if r["z"] is not None else "") + ".png"
                    cv2.imwrite(str(d / name), r["crop"])
                    r["crop_file"] = str(d / name)
                self.cycle["records"].append({k: v for k, v in r.items() if k != "crop"})
        return recs

    def decide(self) -> dict:
        f = self.cfg.get("fusion", {})
        recs = self.cycle["records"] if self.cycle else []
        per_stream = {}
        for r in recs:
            if r["status"] == "scored":
                per_stream.setdefault(r["stream"], []).append(r["z"])
        stream_max = {s: max(v) for s, v in per_stream.items()}
        n_scored = sum(len(v) for v in per_stream.values())
        if n_scored < f.get("min_scores", 2) or not stream_max:
            fused, verdict = None, "UNSURE"
        else:
            vals = list(stream_max.values())
            fused = max(vals) if f.get("rule", "max") == "max" else float(np.mean(vals))
            verdict = "DEFECT" if fused >= f.get("threshold", 3.0) else "GOOD"
            band = f.get("review_band")
            if band and abs(fused - f.get("threshold", 3.0)) < band:
                verdict = "REVIEW"
        result = {"brick": self.cycle["brick"] if self.cycle else None, "verdict": verdict,
                  "fused_z": None if fused is None else round(fused, 3), "rule": f.get("rule", "max"),
                  "threshold": f.get("threshold", 3.0), "stream_max_z": stream_max,
                  "n_scored": {s: len(v) for s, v in per_stream.items()},
                  "n_checks": len(recs), "duration_s": round(time.time() - self.cycle["start"], 2) if self.cycle else 0,
                  "statuses": {st: sum(1 for r in recs if r["status"] == st) for st in sorted({r["status"] for r in recs})}}
        with (self.out / "decisions.jsonl").open("a") as fh:
            fh.write(json.dumps(result) + "\n")
        self.cycle = None
        return result

    # --- standalone loop: presence stream opens/closes brick cycles
    def run(self, max_seconds: float | None = None):
        period = float(self.cfg.get("period_s", 0.5))
        presence = self.cfg.get("presence_stream", next(iter(self.streams)))
        end_after = float(self.cfg.get("fusion", {}).get("end_after_s", 1.5))
        self.start_streams()
        t_start, last_seen = time.time(), 0.0
        print(f"running: period {period}s, presence stream '{presence}', Ctrl+C to stop")
        try:
            while True:
                t0 = time.time()
                recs = self.evaluate_now()
                seen = any(r["stream"] == presence and r["box"] is not None for r in recs)
                if seen:
                    last_seen = t0
                    if self.cycle is None:
                        self.begin()
                        self.cycle["records"].extend({k: v for k, v in r.items() if k != "crop"} for r in recs)
                        print(f"[{time.strftime('%H:%M:%S')}] brick in view -> {self.cycle['brick']}")
                elif self.cycle is not None and t0 - last_seen > end_after:
                    res = self.decide()
                    print(f"[{time.strftime('%H:%M:%S')}] {res['brick']}: {res['verdict']}  fused z={res['fused_z']}  "
                          f"per stream {res['stream_max_z']}  scored {res['n_scored']}")
                ended = all(s.reader.ended for s in self.streams.values())
                if ended or (max_seconds and time.time() - t_start > max_seconds):
                    if self.cycle is not None:
                        res = self.decide()
                        print(f"[end] {res['brick']}: {res['verdict']}  fused z={res['fused_z']}  per stream {res['stream_max_z']}")
                    break
                time.sleep(max(0.0, period - (time.time() - t0)))
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_streams()


# ---------------------------------------------------------------- calibration
def cmd_calibrate(cfg: dict, a):
    """Score good (and defect) crops of ONE stream; store mean/std of good scores (+ suggested z threshold)."""
    sc = cfg["streams"][a.stream]
    model = AnomalyModel(sc["anomaly"]["model"], sc["anomaly"]["ckpt"], cfg.get("device", "cpu"))
    def scores(folder):
        fs = sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        return [model.score(cv2.imread(str(p))) for p in fs]
    good = scores(a.good)
    if len(good) < 3:
        sys.exit(f"Need at least 3 good crops in {a.good}")
    mean = float(np.mean(good))
    std = max(float(np.std(good, ddof=1)), 0.05 * abs(mean), 1e-6)   # floor: a too-steady baseline explodes z
    entry = {"mean": mean, "std": std, "n_good": len(good)}
    if a.defect:
        bad = scores(a.defect)
        zg, zb = (np.array(good) - mean) / std, (np.array(bad) - mean) / std
        best = (0.0, 3.0)
        for t in np.unique(np.r_[zg, zb]):
            tp, fp, fn = np.sum(zb >= t), np.sum(zg >= t), np.sum(zb < t)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best[0]:
                best = (float(f1), float(t))
        auroc = float(np.mean([(b > g) + 0.5 * (b == g) for b in zb for g in zg])) if len(zb) else None
        entry.update({"n_defect": len(bad), "auroc": auroc, "suggested_z_threshold": best[1], "f1_at_threshold": best[0]})
    path = Path(cfg.get("calibration", "results/fusion/calib.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    allc = json.loads(path.read_text()) if path.is_file() else {}
    allc[a.stream] = entry
    path.write_text(json.dumps(allc, indent=2))
    print(f"{a.stream}: {json.dumps(entry)}  -> {path}")
    print("NOTE: fusion.threshold must be set on BRICK level (fused score per val brick); the per-stream value is a hint.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "calibrate"))
    ap.add_argument("--config", default="configs/fusion.yaml")
    ap.add_argument("--stream", help="calibrate: stream name")
    ap.add_argument("--good", help="calibrate: folder of good crops (validation)")
    ap.add_argument("--defect", help="calibrate: folder of defect crops (validation), optional")
    ap.add_argument("--seconds", type=float, default=None, help="run: stop after N seconds")
    a = ap.parse_args()
    cfg = resolve_paths(yaml.safe_load(Path(a.config).read_text()), Path(a.config).resolve().parent)
    if a.command == "calibrate":
        if not (a.stream and a.good):
            sys.exit("calibrate needs --stream and --good")
        return cmd_calibrate(cfg, a)
    FusionInspector(cfg).run(a.seconds)


if __name__ == "__main__":
    main()
