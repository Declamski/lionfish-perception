"""Find near-duplicate images across dataset splits (or across datasets).

Why: if a test image is a near-copy of a training image, the model has effectively
seen the answer, and the test score is too optimistic ("leakage"). This is common
in datasets built from video frames or from web searches that return the same photo
several times (resized, re-compressed, cropped or mirrored).

Run from the repo root:

    pixi run python training/check_leakage.py data/lionfish-1
    pixi run python training/check_leakage.py data/lionfish-1 --against data/Fish-Detection-1

Two independent checks, each catching what the other misses:
1. Perceptual hash (pHash): shrinks the image to 32x32 grey, keeps its coarse pattern
   as 64 bits. Copies that were resized or re-compressed get (nearly) the same bits;
   we also hash the mirrored image to catch flips. Distance = how many bits differ.
2. Neural-network embedding: the pre-trained fish detector turns each image into a
   feature vector. We subtract the average vector first ("centring"): without that,
   every underwater photo looks ~0.97 similar to every other one. Centred cosine near 1
   means "the network sees these as the same picture", which also catches crops and
   neighbouring video frames.

A pair is flagged if pHash distance <= --hash-dist OR centred cosine >= --cos.
pairs.jpg always shows the closest cross-split pairs, flagged or not, so you can LOOK:
both checks can flag images that are merely similar, and a clean result should be seen
too. On Zehra Acer's lionfish set the closest pairs (cos ~0.9) were different photos.
Outputs go to runs/leakage/<name>/ (git-ignored).
"""

import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def phash(gray):
    """64-bit perceptual hash: sign of the low-frequency DCT coefficients vs their median."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    return low > np.median(low[1:])


def list_images(dataset, splits):
    items = []
    for split in splits:
        folder = dataset / split / "images"
        if folder.is_dir():
            items += [(f"{dataset.name}/{split}", p) for p in sorted(folder.iterdir())
                      if p.suffix.lower() in IMAGE_EXTS]
    return items


def describe(items, model, device):
    hashes, flipped, embeds = [], [], []
    for i in range(0, len(items), 32):
        batch = [cv2.imread(str(p)) for _, p in items[i:i + 32]]
        for img in batch:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            hashes.append(phash(gray))
            flipped.append(phash(cv2.flip(gray, 1)))
        for e in model.embed(batch, imgsz=320, device=device, verbose=False):
            e = e.cpu().numpy().ravel()
            embeds.append(e / np.linalg.norm(e))
    return np.array(hashes), np.array(flipped), np.array(embeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="folder with train/valid/test subfolders")
    parser.add_argument("--against", help="second dataset: only report pairs ACROSS the two datasets")
    parser.add_argument("--model", default=str(REPO / "models" / "fish13_pretrain.pt"),
                        help="network used for embeddings")
    parser.add_argument("--hash-dist", type=int, default=8, help="max differing bits out of 64")
    parser.add_argument("--cos", type=float, default=0.95, help="min centred cosine similarity")
    parser.add_argument("--show", type=int, default=40, help="pairs to draw in pairs.jpg")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    splits = ["train", "valid", "test"]
    a = REPO / args.dataset
    items = list_images(a, splits)
    if args.against:
        b = REPO / args.against
        items_b = list_images(b, splits)
        n_a = len(items)
        items += items_b
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(args.model)
    print(f"Describing {len(items)} images on {device} ...")
    h, hf, emb = describe(items, model, device)

    # Hamming distances between all pairs (min of normal vs mirrored), and cosine similarities.
    # Pack each 64-bit hash into one integer; XOR + bit count = number of differing bits.
    hp = np.packbits(h, axis=1).view(">u8").ravel()
    hfp = np.packbits(hf, axis=1).view(">u8").ravel()
    dist = np.minimum(np.bitwise_count(hp[:, None] ^ hp[None]),
                      np.bitwise_count(hp[:, None] ^ hfp[None])).astype(np.uint8)
    emb = emb - emb.mean(0)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cos = emb @ emb.T

    groups = [g for g, _ in items]
    candidates = []
    for i, j in itertools.combinations(range(len(items)), 2):
        if args.against:
            if not (i < n_a <= j):
                continue          # only cross-dataset pairs
        elif groups[i] == groups[j]:
            continue              # only cross-split pairs
        candidates.append((i, j))
    candidates.sort(key=lambda ij: (dist[ij] > args.hash_dist, -cos[ij]))
    pairs = [(i, j) for i, j in candidates if dist[i, j] <= args.hash_dist or cos[i, j] >= args.cos]

    name = args.name or (a.name + (f"-vs-{Path(args.against).name}" if args.against else ""))
    out = REPO / "runs" / "leakage" / name
    out.mkdir(parents=True, exist_ok=True)

    counts = {}
    with open(out / "pairs.csv", "w") as f:
        f.write("split_a,image_a,split_b,image_b,phash_dist,cosine\n")
        for i, j in pairs:
            key = " ↔ ".join(sorted([groups[i], groups[j]]))
            counts[key] = counts.get(key, 0) + 1
            f.write(f"{groups[i]},{items[i][1].name},{groups[j]},{items[j][1].name},"
                    f"{dist[i, j]},{cos[i, j]:.3f}\n")

    # Which test/valid images have at least one near-copy in train?
    involved = {}
    for i, j in pairs:
        for k in (i, j):
            involved.setdefault(groups[k], set()).add(items[k][1].name)

    tiles = []
    flagged = set(pairs)
    for i, j in candidates[: args.show]:
        row = [cv2.resize(cv2.imread(str(items[k][1])), (256, 256)) for k in (i, j)]
        pair = np.hstack(row)
        flag = "FLAGGED " if (i, j) in flagged else ""
        label = f"{flag}{groups[i]} | {groups[j]}  hash {dist[i, j]}  cos {cos[i, j]:.2f}"
        cv2.putText(pair, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(pair, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(pair)
    if tiles:  # closest pairs first, flagged or not
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
        cv2.imwrite(str(out / "pairs.jpg"), sheet)

    print(f"\n{len(pairs)} suspicious pairs (hash dist <= {args.hash_dist} or cosine >= {args.cos})")
    for key, n in sorted(counts.items()):
        print(f"  {key}: {n} pairs")
    print("Images involved, per split:")
    for g, names in sorted(involved.items()):
        total = sum(1 for x in groups if x == g)
        print(f"  {g}: {len(names)} of {total}")
    print(f"Saved to {out.relative_to(REPO)}/ (pairs.csv, pairs.jpg)")


if __name__ == "__main__":
    main()
