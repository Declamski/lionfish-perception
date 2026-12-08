"""Download the public Roboflow Universe datasets used for testing and retraining.

Needs a Roboflow login once: `pixi run roboflow auth login` (saves your key locally),
or an exported ROBOFLOW_API_KEY. Run from the repo root:

    pixi run python training/download_hard_cases.py

Everything lands under data/ (git-ignored). Versions are pinned, so a rerun gets the
same images. Licences are as stated on Roboflow Universe; check them before use.
- TEST_SETS   -> data/hard-cases/...  (never trained on)
- TRAIN_SETS  -> data/candidates/<name>/  (used by build_retrain_set.py after review)
- Coral test photos are copied to data/hard-cases/coral-negatives/images/ as IMAGES
  ONLY, so that a coral photo means "no lionfish here".
"""

import os
import shutil
from pathlib import Path

from roboflow import Roboflow

DATA = Path(__file__).resolve().parent.parent / "data"

# (workspace, project, version, destination)
TEST_SETS = [
    # Frames from 8 videos; training/split_by_video.py re-splits them by video
    # (train videos are used for training, test videos only for testing).
    ("fluidrobotics", "small-lionfish-data-set", 1, DATA / "hard-cases/lionfish/fluidrobotics-small-lionfish"),
]
CORAL_TEST_SETS = [
    ("coral-reef-monitoring-oam0v", "coral-reef-rymah", 4, "coral-reef-rymah"),
]
TRAIN_SETS = [
    # Lionfish (CC BY 4.0)
    ("su-eaelw", "lionfish-qs3tq", 51, DATA / "candidates/su-lionfish"),
    ("gregory-alan-uhland-jr", "lionfish-k1zkz", 14, DATA / "candidates/uhland-lionfish"),
    # Not-lionfish scenes; only the hand-reviewed images in negatives_manifest.txt are used (CC BY 4.0)
    ("undp-annotate", "target-class-2-j3b0i", 2, DATA / "candidates/undp-reef-fish"),
    ("prismauto", "pilot-underwater", 2, DATA / "candidates/prismauto-pilot-underwater"),
    ("coral-b6pp8", "coral-sb6cx", 3, DATA / "candidates/coral-b6pp8"),
]
# Looked at and not used (8 Dec 2026):
# - aliasghar-taqi/project-lionfish-source-refresh: unusable auto-generated labels
# - aceshigh/coral-i4zpb: not coral (robotics-competition photos)
# - lionfish-ospap/lionfish-v3: an urchin labelled as lionfish
# - semi-new-5-fishes-7/lionfish-new1, CSU East Bay underwater-marine-species: not needed yet
# - samardeep/coral-reef-segmentation, sutd-dkagx/coral-36mmc: empty


def download(rf, workspace, slug, version, dest):
    project = rf.workspace(workspace).project(slug)
    print(f"{workspace}/{slug} v{version}: licence={getattr(project, 'license', 'unknown')}")
    if dest.exists():
        print(f"  already downloaded: {dest}")
    else:
        project.version(version).download("yolov11", location=str(dest))


def main():
    key = os.environ.get("ROBOFLOW_API_KEY")
    rf = Roboflow(api_key=key) if key else Roboflow()

    for ws, slug, version, dest in TEST_SETS + TRAIN_SETS:
        download(rf, ws, slug, version, dest)

    neg_dir = DATA / "hard-cases/coral-negatives/images"
    neg_dir.mkdir(parents=True, exist_ok=True)
    for ws, slug, version, name in CORAL_TEST_SETS:
        raw = DATA / "hard-cases/coral-negatives" / f"_raw-{name}"
        download(rf, ws, slug, version, raw)
        n = 0
        for img in raw.rglob("*"):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"} and "images" in img.parts:
                shutil.copy2(img, neg_dir / f"{name}__{img.name}")
                n += 1
        print(f"  copied {n} coral images (labels dropped)")

    print("\nCredits for every set are listed in the main README.")


if __name__ == "__main__":
    main()
