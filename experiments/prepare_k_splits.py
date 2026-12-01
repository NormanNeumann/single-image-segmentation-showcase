"""Draw two held-aside outdoor splits, disjoint from the previous ADE pilot."""
import argparse
import hashlib
import io
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.multi_image import DATA, manifest, write_csv
from experiments.prepare_ade import ROOT, image_hash

OUT = ROOT / "experiments/k_results"
QUOTAS = {"street": 20, "building_facade": 20, "apartment_building_outdoor": 6, "plaza": 2}


def prepare(archive_path, scene_path):
    rng = random.Random(93611)
    catalog = dict(line.split() for line in scene_path.read_text().splitlines())
    used = {r["id"] for role in ("train", "reference", "heldout") for r in manifest(role)}
    hashes = [image_hash((DATA / f"{key}.jpg").read_bytes()) for key in sorted(used)]
    rows = []
    with ZipFile(archive_path) as archive:
        for role in ("selection", "confirmation"):
            # Supplement the scene quotas with rare-class-positive images in both splits.
            groups = [*QUOTAS.items(), ("window", 4), ("stairs", 4)]
            for group, count in groups:
                candidates = sorted(k for k, scene in catalog.items()
                                    if k.startswith("ADE_train_") and scene in QUOTAS and
                                    (group not in QUOTAS or group == scene) and k not in used)
                rng.shuffle(candidates)
                picked = 0
                for key in candidates:
                    mask = archive.read(f"ADEChallengeData2016/annotations/training/{key}.png")
                    if group in ("window", "stairs"):
                        with Image.open(io.BytesIO(mask)) as im:
                            if not np.isin(np.asarray(im), [9] if group == "window" else [54, 60]).any():
                                continue
                    data = archive.read(f"ADEChallengeData2016/images/training/{key}.jpg")
                    signature = image_hash(data)
                    if any((signature ^ old).bit_count() <= 5 for old in hashes):
                        continue
                    (DATA / f"{key}.jpg").write_bytes(data)
                    (DATA / f"{key}.png").write_bytes(mask)
                    hashes.append(signature)
                    used.add(key)
                    rows.append(dict(role=role, id=key, scene=catalog[key], quota=group,
                                     sha256=hashlib.sha256(data).hexdigest()))
                    picked += 1
                    if picked == count:
                        break
                if picked != count:
                    raise ValueError(f"Insufficient distinct examples for {group}")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "manifest.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("scenes", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.scenes)
