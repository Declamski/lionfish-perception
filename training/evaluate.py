"""Score the lionfish detector on labelled image folders, and on lionfish-free ones.

Run from the repo root:

    pixi run python training/evaluate.py                      # default baseline sets
    pixi run python training/evaluate.py --set noaa=data/hard-cases/noaa-labelled/test

Each set is a folder with `images/` and, for lionfish sets, `labels/` in YOLO format
(one `class cx cy w h` line per fish, normalised 0-1). A folder with no `labels/`
is treated as "no lionfish anywhere": every detection there is a false alarm.

What gets reported, per set:
- Recall:     of the real lionfish, how many were found.
- Precision:  of the boxes drawn, how many were real lionfish.
- FA/img:     false alarms (wrong boxes) per image, on average.
- Img w/ FA:  share of images with at least one false alarm.
- mAP50:      one summary number over all confidence thresholds (see average_precision).
- Recall by size: small / medium / large fish, to see whether distant fish are missed.

Recall, precision and false alarms are measured at ONE confidence threshold (--conf),
the same one the ROS node uses (Ultralytics' default, 0.25), so they describe what the
robot would actually see. A detection counts as correct when its box overlaps an
unclaimed real box by IoU >= 0.5.

Outputs go to runs/eval/<name>/ (git-ignored): results.md, results.json, and pictures
of the worst images per set (green = real fish found, red = false alarm,
yellow = missed fish).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent

DEFAULT_SETS = {
    "zehra-test": "data/lionfish-1/test",
    # Whole held-out videos (training/split_by_video.py). Never the Roboflow random split:
    # its test frames share videos with the frames v0.2 trains on.
    "fluidrobotics-test": "data/hard-cases/lionfish/fluidrobotics-by-video/test",
    "coral-negatives": "data/hard-cases/coral-negatives",
}

# COCO's size buckets: small < 32x32 <= medium < 96x96 <= large, measured in pixels of the
# image as the MODEL sees it (resized so its longest side is --imgsz), not the original file.
SMALL, MEDIUM = 32**2, 96**2
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_labels(label_file, width, height):
    """Read a YOLO label file into an (N, 4) array of pixel boxes [x1, y1, x2, y2].

    Every class counts as lionfish: all our sets have a single class.
    """
    if label_file is None or not label_file.exists():
        return np.zeros((0, 4))
    boxes = []
    for line in label_file.read_text().split("\n"):
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = (float(p) for p in parts[1:5])
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height])
    return np.array(boxes).reshape(-1, 4)


def iou_matrix(a, b):
    """Intersection-over-union between every box in a and every box in b.

    IoU = overlapping area / combined area: 1 means identical boxes, 0 means no overlap.
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match(pred_boxes, gt_boxes, iou_thr):
    """Decide which predictions are correct.

    Predictions must already be sorted by confidence, highest first. Each one claims
    the real box it overlaps most, if IoU >= iou_thr and nobody claimed that box yet.
    Returns (is_true_positive per prediction, was_found per real box).
    """
    tp = np.zeros(len(pred_boxes), dtype=bool)
    found = np.zeros(len(gt_boxes), dtype=bool)
    ious = iou_matrix(pred_boxes, gt_boxes)
    for i in range(len(pred_boxes)):
        if len(gt_boxes) == 0:
            break
        candidates = np.where(~found, ious[i], -1)
        j = int(candidates.argmax())
        if candidates[j] >= iou_thr:
            tp[i] = True
            found[j] = True
    return tp, found


def average_precision(scores, is_tp, n_gt):
    """Area under the precision-recall curve (the "AP" in mAP).

    Sort every detection in the set by confidence and lower the threshold one detection
    at a time: recall can only go up, precision usually drifts down. AP summarises that
    whole trade-off in one number, so it doesn't depend on picking a threshold.
    With one class, mAP50 is simply AP at IoU 0.5. Uses 101-point interpolation, as COCO
    and Ultralytics do.
    """
    if n_gt == 0:
        return None
    order = np.argsort(-scores)
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    # Make precision never increase as recall grows (the "envelope" of the curve).
    precision = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    points = np.linspace(0, 1, 101)
    ap = 0.0
    for r in points:
        above = precision[recall >= r]
        ap += above.max() if len(above) else 0.0
    return ap / len(points)


def size_bucket(box, scale):
    area = (box[2] - box[0]) * (box[3] - box[1]) * scale**2
    return "small" if area < SMALL else "medium" if area < MEDIUM else "large"


def draw(image, pred_boxes, tp, gt_boxes, found):
    out = image.copy()
    for box, ok in zip(gt_boxes, found):
        if not ok:  # missed fish: yellow
            cv2.rectangle(out, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (0, 220, 255), 2)
    for box, ok in zip(pred_boxes, tp):
        colour = (0, 200, 0) if ok else (0, 0, 255)  # found: green, false alarm: red
        cv2.rectangle(out, tuple(map(int, box[:2])), tuple(map(int, box[2:])), colour, 2)
    return out


def evaluate_set(model, name, folder, args, device, out_dir):
    image_dir = folder / "images"
    label_dir = folder / "labels"
    has_labels = label_dir.is_dir()
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images in {image_dir}")

    all_scores, all_tp = [], []           # every detection down to conf 0.001, for mAP
    n_gt = tp_count = fp_count = 0        # at the working threshold --conf
    images_with_fa = 0
    size_total = {"small": 0, "medium": 0, "large": 0}
    size_found = {"small": 0, "medium": 0, "large": 0}
    per_image = []

    for path in images:
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        label_file = label_dir / (path.stem + ".txt") if has_labels else None
        gt = load_labels(label_file, w, h)

        # Ask for nearly everything (conf 0.001) once; filter to --conf below.
        result = model.predict(image, conf=0.001, imgsz=args.imgsz, device=device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        order = np.argsort(-scores)
        boxes, scores = boxes[order], scores[order]

        tp_all, _ = match(boxes, gt, args.iou)
        all_scores.append(scores)
        all_tp.append(tp_all)

        keep = scores >= args.conf
        kept_boxes = boxes[keep]
        tp, found = match(kept_boxes, gt, args.iou)
        n_fp = int((~tp).sum())

        n_gt += len(gt)
        tp_count += int(tp.sum())
        fp_count += n_fp
        images_with_fa += n_fp > 0
        scale = args.imgsz / max(w, h)
        for box, ok in zip(gt, found):
            size_total[size_bucket(box, scale)] += 1
            size_found[size_bucket(box, scale)] += int(ok)

        per_image.append({"image": path.name, "fish": len(gt), "found": int(found.sum()),
                          "false_alarms": n_fp, "errors": n_fp + int((~found).sum())})
        if args.examples:
            per_image[-1]["_drawing"] = (image, kept_boxes, tp, gt, found)

    # Save pictures of the images with the most mistakes.
    if args.examples:
        pic_dir = out_dir / name
        pic_dir.mkdir(parents=True, exist_ok=True)
        worst = sorted(per_image, key=lambda r: -r["errors"])[: args.examples]
        for r in worst:
            if r["errors"] > 0:
                cv2.imwrite(str(pic_dir / r["image"]), draw(*r["_drawing"]))
    for r in per_image:
        r.pop("_drawing", None)

    scores = np.concatenate(all_scores)
    is_tp = np.concatenate(all_tp)
    n_images = len(images)
    return {
        "set": name,
        "folder": str(folder.relative_to(REPO)) if folder.is_relative_to(REPO) else str(folder),
        "images": n_images,
        "lionfish": n_gt,
        "has_labels": has_labels,
        "recall": tp_count / n_gt if n_gt else None,
        "precision": tp_count / (tp_count + fp_count) if (tp_count + fp_count) else None,
        "map50": average_precision(scores, is_tp, n_gt),
        "false_alarms": fp_count,
        "fa_per_image": fp_count / n_images,
        "images_with_fa": images_with_fa / n_images,
        "recall_by_size": {k: (size_found[k], size_total[k]) for k in size_total},
        "per_image": per_image,
    }


def fmt(x, pct=False):
    if x is None:
        return "–"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def table(results, args, model_path):
    lines = [
        f"Model: `{model_path.name}` · conf ≥ {args.conf} · IoU ≥ {args.iou} · imgsz {args.imgsz}",
        "",
        "| Set | Images | Lionfish | Recall | Precision | mAP50 | False alarms / img | Images with a false alarm |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['set']} | {r['images']} | {r['lionfish']} | {fmt(r['recall'])} | "
            f"{fmt(r['precision'])} | {fmt(r['map50'])} | {r['fa_per_image']:.2f} | "
            f"{fmt(r['images_with_fa'], pct=True)} |")
    lines += ["", "Recall by fish size (found / total; small < 32², medium < 96² px at model input size):", ""]
    lines += ["| Set | Small | Medium | Large |", "|---|---|---|---|"]
    for r in results:
        if r["lionfish"]:
            cells = [f"{f}/{t} ({f / t:.0%})" if t else "–" for f, t in r["recall_by_size"].values()]
            lines.append(f"| {r['set']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(REPO / "models" / "lionfish_yolo26n.pt"))
    parser.add_argument("--set", action="append", metavar="NAME=FOLDER",
                        help="a set to score (repeatable); default: the three baseline sets")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold (ROS node uses 0.25)")
    parser.add_argument("--iou", type=float, default=0.5, help="overlap needed to count as a correct box")
    parser.add_argument("--imgsz", type=int, default=640, help="image size the model sees (trained at 640)")
    parser.add_argument("--examples", type=int, default=12, help="worst images to save per set (0 = none)")
    parser.add_argument("--name", default=None, help="output folder name under runs/eval/")
    args = parser.parse_args()

    sets = dict(s.split("=", 1) for s in args.set) if args.set else DEFAULT_SETS
    model_path = Path(args.model)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out_dir = REPO / "runs" / "eval" / (args.name or datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    results = []
    for name, folder in sets.items():
        folder = Path(folder)
        folder = folder if folder.is_absolute() else REPO / folder
        print(f"Scoring {name} ({folder}) on {device} ...")
        results.append(evaluate_set(model, name, folder, args, device, out_dir))

    report = table(results, args, model_path)
    (out_dir / "results.md").write_text(report + "\n")
    (out_dir / "results.json").write_text(json.dumps(
        {"model": str(model_path), "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz,
         "results": results}, indent=2))
    print("\n" + report + f"\n\nSaved to {out_dir.relative_to(REPO)}/")


if __name__ == "__main__":
    main()
