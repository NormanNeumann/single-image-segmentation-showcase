"""Select and extract our image-disjoint ADEChallenge pilot from the official archive."""
import argparse
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ade_pilot"
RESULTS = ROOT / "experiments/multi_image_results"
# Both training and reference use these quotas; validation uses its own quotas.
QUOTAS = {"building_facade": (8, 23), "street": (10, 24),
          "apartment_building_outdoor": (6, 6), "plaza": (3, 3),
          "courtyard": (2, 1), "palace": (2, 1), "backstairs": (1, 1)}


def image_hash(data):
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    thumbnail = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coeffs = cv2.dct(thumbnail.astype(np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(coeffs > np.median(coeffs)).tobytes(), "big")


def prepare(archive_path, scene_path):
    catalog = dict(line.split() for line in scene_path.read_text().splitlines())
    rng = random.Random(20261124)
    seen = []
    rows = []
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        for role in ("train", "reference", "heldout"):
            test = role == "heldout"
            split, prefix = ("validation", "ADE_val_") if test else ("training", "ADE_train_")
            for category, counts in QUOTAS.items():
                candidates = sorted(k for k in catalog if k.startswith(prefix) and catalog[k] == category)
                rng.shuffle(candidates)
                count = 0
                for key in candidates:
                    if key in {row["id"] for row in rows}:
                        continue
                    img = archive.read(f"ADEChallengeData2016/images/{split}/{key}.jpg")
                    signature = image_hash(img)
                    if any((old ^ signature).bit_count() <= 5 for old in seen):
                        continue
                    (DATA / f"{key}.jpg").write_bytes(img)
                    if role != "train":
                        mask = archive.read(f"ADEChallengeData2016/annotations/{split}/{key}.png")
                        (DATA / f"{key}.png").write_bytes(mask)
                    seen.append(signature)
                    rows.append(dict(role=role, id=key, scene=category, sha256=hashlib.sha256(img).hexdigest()))
                    count += 1
                    if count == counts[int(test)]:
                        break
                if count != counts[int(test)]:
                    raise ValueError(f"Insufficient distinct images for {role}/{category}: {count}")
    with (RESULTS / "manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(Counter(row["role"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("scenes", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.scenes)
