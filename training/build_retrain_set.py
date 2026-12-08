"""Assemble the v0.2 training set from the vetted sources (links + normalised labels).

Run from the repo root, after downloading the datasets (see the README "Data" section):

    pixi run python training/split_by_video.py      # fluidrobotics, one video per split
    pixi run python training/build_retrain_set.py

Output: data/retrain/v0.2/{train,valid}/{images,labels} + data.yaml

What goes in, and why
- Lionfish (positives), one copy per original image (Roboflow exports can hold
  several augmented copies of the same photo; YOLO augments on its own):
    * Zehra Acer's lionfish set, train split (the v0.1 data).
    * fluidrobotics, train VIDEOS only (distant fish).
    * su-eaelw "lionfish", minus every frame of the "Facts: The Lionfish" video,
      which is one of our fluidrobotics TEST videos (found by check_leakage.py).
    * Uhland "LionFish": GoPro culling footage, many small fish.
- Not-lionfish (negatives, image with no label file): the hand-reviewed list in
  training/negatives_manifest.txt (reef slopes, sea fans, coral, turtles, divers,
  other fish). These target the "coral/anything big = lionfish" false alarms.
- Validation (picks the best epoch): Zehra's valid split + the fluidrobotics valid video.
- NOT used for training, ever: Zehra's test split, fluidrobotics test videos,
  the coral-negatives test photos, the NOAA frames.
All labels are rewritten as class 0 ("lionfish"); polygon labels become boxes.
"""

import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
OUT = DATA / "retrain" / "v0.2"
CAND = DATA / "candidates"

POSITIVES = [
    # (tag, folder with split subfolders, splits to use, name prefixes to EXCLUDE)
    ("zehra", DATA / "lionfish-1", ["train"], []),
    ("fluid", DATA / "hard-cases/lionfish/fluidrobotics-by-video", ["train"], []),
    ("su", CAND / "su-lionfish", ["train", "valid", "test"], ["Facts_-The-Lionfish"]),
    ("uhland", CAND / "uhland-lionfish", ["train", "valid", "test"], []),
]
VALIDATION = [
    ("zehra", DATA / "lionfish-1", ["valid"]),
    ("fluid", DATA / "hard-cases/lionfish/fluidrobotics-by-video", ["valid"]),
]
NEG_DIRS = {
    "undp-reef-fish": CAND / "undp-reef-fish",
    "prismauto-pilot-underwater": CAND / "prismauto-pilot-underwater",
    "coral-b6pp8": CAND / "coral-b6pp8",
    "Fish-Detection-1": DATA / "Fish-Detection-1",
}


def original_name(path):
    return re.sub(r"\.rf\..*", "", path.name)


def boxes_from_label(label_file):
    """Return YOLO box lines with class 0; polygons are converted to their bounding box."""
    lines = []
    if not label_file.exists():
        return lines
    for raw in label_file.read_text().splitlines():
        parts = raw.split()
        if len(parts) == 5:
            lines.append("0 " + " ".join(parts[1:]))
        elif len(parts) > 5 and len(parts) % 2 == 1:          # polygon: x1 y1 x2 y2 ...
            xs = [float(v) for v in parts[1::2]]
            ys = [float(v) for v in parts[2::2]]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            lines.append(f"0 {cx:.6f} {cy:.6f} {max(xs) - min(xs):.6f} {max(ys) - min(ys):.6f}")
    return lines


def add(split, tag, image, label_lines):
    """Link the image and write its (normalised) label; no label file means 'no lionfish'."""
    name = f"{tag}__{image.name}"
    dst = OUT / split / "images" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink(image.resolve(), dst)
    if label_lines is not None:
        (OUT / split / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(label_lines) + "\n")


def add_positive_sets(split, sets):
    counts = {}
    for tag, folder, splits, *exclude in sets:
        exclude = exclude[0] if exclude else []
        seen = set()
        for s in splits:
            for image in sorted((folder / s / "images").iterdir()):
                orig = original_name(image)
                if orig in seen or any(orig.startswith(p) for p in exclude):
                    continue
                seen.add(orig)
                label = image.parent.parent / "labels" / (image.stem + ".txt")
                add(split, tag, image, boxes_from_label(label))
                counts[tag] = counts.get(tag, 0) + 1
    return counts


def add_negatives():
    wanted = {}
    for line in (REPO / "training" / "negatives_manifest.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            dataset, orig = line.split("\t")
            wanted.setdefault(dataset, set()).add(orig)
    counts = {}
    for dataset, names in wanted.items():
        found = {}
        for image in sorted(NEG_DIRS[dataset].glob("*/images/*")):
            found.setdefault(original_name(image), image)
        for orig in sorted(names):
            add("train", "neg-" + dataset, found[orig], None)
        counts["neg-" + dataset] = len(names)
    return counts


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; delete it first to rebuild")
    print("train:", add_positive_sets("train", POSITIVES), add_negatives())
    print("valid:", add_positive_sets("valid", VALIDATION))
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: train/images\nval: valid/images\nnames: ['lionfish']\n")
    n_img = len(list((OUT / "train/images").iterdir()))
    n_lab = len(list((OUT / "train/labels").iterdir()))
    print(f"train images {n_img}, of which no-lionfish {n_img - n_lab}")


if __name__ == "__main__":
    main()
