# lionfish-perception

Detecting invasive lionfish in underwater video with YOLO, running as a ROS 2 node. This is the perception layer for a robot that could help remove lionfish from reefs where they're invasive (the Caribbean, and increasingly the eastern Mediterranean).

<!-- TODO: detection GIF here -->

## Results (so far)

YOLO26n, trained in two stages on an Apple M3 Pro (MPS). Numbers are from the final epoch of each run:

| Stage | Data | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 1. Pre-train | 13 reef/aquarium fish species (3,421 train images) | 0.93 | 0.89 | 0.93 | 0.73 |
| 2. Fine-tune | Lionfish (385 train / 110 val / 55 test images) | 0.98 | 0.83 | **0.90** | 0.75 |

These are **validation-set** numbers. The 55-image test set hasn't been used yet, and the next step is an honest evaluation (see [Roadmap](#roadmap)). Training curves, PR curves and confusion matrices are in [`training/results/`](training/results).

## Repository layout

```
lionfish-perception/
├── pixi.toml                    # one environment: ROS 2 Jazzy (RoboStack) + PyTorch/Ultralytics
├── training/
│   ├── train.ipynb              # two-stage training (pre-train on 13 species, fine-tune on lionfish)
│   ├── extract_frames.py        # pull every Nth frame from a video, for labelling new data
│   ├── explore_hsv_mask.py      # early experiment: colour thresholding before trying deep learning
│   └── results/                 # metrics and plots from both training runs
├── ros2_ws/src/
│   ├── lionfish_interfaces/     # custom Detection.msg (class, confidence, box centre, size)
│   └── lionfish_perception/     # detector node (talker), listener node, launch file
├── models/                      # weights, not in git (see Releases)
├── data/                        # datasets, not in git
└── test_videos/                 # not in git
```

`lionfish_interfaces` is an `ament_cmake` package because `.msg` files are always built through CMake. The node logic lives in the `ament_python` package `lionfish_perception`.

## Running it

Requires [pixi](https://pixi.sh) on an Apple Silicon Mac. ROS 2 Jazzy is installed through RoboStack, with no Docker or VM needed.

```bash
pixi install                  # first time only
gh release download v0.1 --pattern 'lionfish_yolo26n.pt' --dir models   # trained weights (or download from the Releases page)
pixi run detect               # builds the workspace and launches detector + listener
```

`pixi run detect` expects a video at `test_videos/test_video.mp4`, or pass your own with the `video_path` parameter (below). No video is included in the repo.

The detector runs YOLO on each video frame, shows boxes in an OpenCV window and publishes a `Detection` message per lionfish on `/detection`. The listener prints what it receives.

Paths are ROS parameters, so nothing is tied to one machine:

```bash
pixi shell
source ros2_ws/install/setup.bash
ros2 run lionfish_perception talker --ros-args -p video_path:=/path/to/dive.mp4 -p model_path:=/path/to/weights.pt
```

### Training

```bash
export ROBOFLOW_API_KEY=...   # your own key; never commit it
pixi run notebook             # opens training/train.ipynb
```

## Known limitations

Observed when running the detector on dive footage it wasn't trained on:

- **Crowded scenes:** with several lionfish in frame, some are missed.
- **Distant, small lionfish** are often missed.
- **False positives on coral:** some coral is detected as lionfish. For a robot that acts on detections, this is the most serious failure.

The training set is small (385 training images), and most lionfish in it are close-up and alone. These limitations shape the roadmap below.

## Environment notes

- Use **zsh or bash**. PowerShell caused persistent sourcing failures with ROS 2.
- `ultralytics` and the other Python ML packages come from PyPI through pixi's `[pypi-dependencies]`, so they aren't declared in `package.xml` (which only tracks ROS and system dependencies).
- If you move or rename this folder, run `pixi clean && pixi install`. The environment stores absolute paths.

## Roadmap

1. **Honest evaluation:** score the untouched test set, and check for near-duplicate images across train, validation and test.
2. **"Would it target the wrong fish?"** Measure false positives on coral, look-alike species (scorpionfish, other red or striped reef fish) and unseen video. Then fix them: add coral and reef background images with no labels ("hard negatives"), plus more crowded and distant examples, and train at a higher resolution for small fish.
3. **Does underwater image enhancement help?** Compare raw images, CLAHE, white balance and a learned enhancer.
4. **Latency:** CPU vs Apple GPU (MPS).
5. Publish annotated frames as a ROS image topic (view in Foxglove), and record runs with `rosbag2`.
6. Camera input instead of pre-recorded video.

## Data

Both datasets are by **Zehra Acer** on Roboflow Universe and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I used them unchanged (exported in YOLO format, no augmentation):

- **Lionfish** (fine-tuning): [universe.roboflow.com/zehra-acer/lionfish-6f19u](https://universe.roboflow.com/zehra-acer/lionfish-6f19u), 550 images, one class.
- **Fish Detection** (pre-training): [universe.roboflow.com/zehra-acer/fish-detection-fztlb](https://universe.roboflow.com/zehra-acer/fish-detection-fztlb), 4,821 images, 13 species.

## Related

[monocular-visual-odometry](https://github.com/Declamski/monocular-visual-odometry): camera motion from video, a separate project toward the localisation side of an underwater robot.
