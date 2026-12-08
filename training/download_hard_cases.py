"""Download the public datasets used to find the detector's weak spots.

Needs a Roboflow login once: `pixi run roboflow auth login` (saves your key locally),
or an exported ROBOFLOW_API_KEY. Run from the repo root:

    pixi run python training/download_hard_cases.py

Everything lands in data/hard-cases/, which is git-ignored.
- Lionfish sets go to data/hard-cases/lionfish/<name>/ with their labels, for testing.
- Coral sets go to data/hard-cases/coral-negatives/images/ as IMAGES ONLY, with the
  labels dropped, so that a coral photo means "no lionfish here" (a hard negative).
"""

import os
import shutil
from pathlib import Path

from roboflow import Roboflow

ROOT = Path(__file__).resolve().parent.parent / "data" / "hard-cases"

LIONFISH_SETS = [
    # (workspace, project, local folder name)
    ("fluidrobotics", "small-lionfish-data-set", "fluidrobotics-small-lionfish"),
    ("aliasghar-taqi", "project-lionfish-source-refresh", "project-lionfish-source-refresh"),
]
CORAL_SETS = [
    ("samardeep", "coral-reef-segmentation", "samardeep-coral-reef"),
    ("sutd-dkagx", "coral-36mmc", "sutd-coral"),
]


def latest_version(project):
    versions = project.versions()
    if not versions:
        raise RuntimeError(f"{project.id} has no published versions")
    return max(versions, key=lambda v: int(str(v.version).split("/")[-1]))


def download(rf, workspace, slug, dest):
    project = rf.workspace(workspace).project(slug)
    licence = getattr(project, "license", "unknown")
    version = latest_version(project)
    print(f"{workspace}/{slug}: licence={licence}, version={version.version}")
    if dest.exists():
        print(f"  already downloaded: {dest}")
    else:
        version.download("yolov11", location=str(dest))
    return licence


def main():
    rf = Roboflow(api_key=os.environ.get("ROBOFLOW_API_KEY")) if os.environ.get("ROBOFLOW_API_KEY") else Roboflow()
    credits = []

    for ws, slug, name in LIONFISH_SETS:
        lic = download(rf, ws, slug, ROOT / "lionfish" / name)
        credits.append(f"- {name}: https://universe.roboflow.com/{ws}/{slug} ({lic})")

    neg_dir = ROOT / "coral-negatives" / "images"
    neg_dir.mkdir(parents=True, exist_ok=True)
    for ws, slug, name in CORAL_SETS:
        raw = ROOT / "coral-negatives" / f"_raw-{name}"
        lic = download(rf, ws, slug, raw)
        n = 0
        for img in raw.rglob("*"):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"} and "images" in img.parts:
                shutil.copy2(img, neg_dir / f"{name}__{img.name}")
                n += 1
        print(f"  copied {n} coral images (labels dropped)")
        credits.append(f"- {name}: https://universe.roboflow.com/{ws}/{slug} ({lic}), images only")

    (ROOT / "CREDITS-roboflow.md").write_text("# Roboflow sources\n\n" + "\n".join(credits) + "\n")
    print("\nCheck each licence above before using a set for training or publishing.")


if __name__ == "__main__":
    main()
