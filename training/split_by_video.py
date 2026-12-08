"""Re-split the fluidrobotics small-lionfish set so each source video sits in ONE split.

Why: the Roboflow export split frames at random, so neighbouring frames of the same
video ended up in train and test. A model trained on one frame has effectively seen
the frame a second later, so the test score would be too optimistic.

Run from the repo root (makes links, copies nothing):

    pixi run python training/split_by_video.py

Result: data/hard-cases/lionfish/fluidrobotics-by-video/{train,valid,test}/{images,labels}
"""

import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "data/hard-cases/lionfish/fluidrobotics-small-lionfish"
DST = REPO / "data/hard-cases/lionfish/fluidrobotics-by-video"

# Chosen so both train and test contain medium-sized (distant) fish:
# "Invasive..." holds most of them (145) and trains; "Facts..." (46) tests.
SPLIT_OF_VIDEO = {
    "Facts_-The-Lionfish": "test",
    "Lionfish-Swimming-Among-Caribbean-Reefs": "test",
    "Following-two-lionfish-swimming-in-the-sea": "valid",
    "Invasive-Lionfish-Destroying-Our-Reefs": "train",
    "Lionfish-VERSUS-Grouper": "train",
    "lionfish-vs-cuttlefish-rematch": "train",
    "lionfish-swimming-YouTube": "train",
    "Lionfish-and-other-predatory-fish-in-tanks": "train",
}


def video_split(name):
    matches = [s for prefix, s in SPLIT_OF_VIDEO.items() if name.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"cannot place {name}: matched {len(matches)} videos")
    return matches[0]


def main():
    counts = {}
    for image in sorted(SRC.glob("*/images/*")):
        label = image.parent.parent / "labels" / (image.stem + ".txt")
        split = video_split(re.sub(r"\.rf\..*", "", image.name))
        for src, kind in [(image, "images"), (label, "labels")]:
            dst = DST / split / kind / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                os.symlink(src, dst)
        counts[split] = counts.get(split, 0) + 1
    (DST / "data.yaml").write_text(
        f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames: ['lionfish']\n")
    print(counts)


if __name__ == "__main__":
    main()
