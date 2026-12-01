"""Rank two-stage cluster counts on selection data, then confirm the locked pair."""
import argparse
import csv
import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import torch

from experiments.evaluate_multi_image import (
    NAMES, encode, fit_centers, ious, load_encoder, nearest, pooled, resize_labels, truth,
)
from experiments.multi_image import DATA, RESULTS, SEEDS, image_for, manifest, write_csv
from experiments.prepare_k_splits import OUT


def split_ids(role):
    if role in ("reference", "heldout"):
        return [r["id"] for r in manifest(role)]
    with (OUT / "manifest.csv").open() as f:
        return [r["id"] for r in csv.DictReader(f) if r["role"] == role]


@dataclass
class Sample:
    key: str
    grid: np.ndarray
    # Native-resolution GT pixels per grid cell: four classes, dark and bright building.
    weights: np.ndarray


def samples(encoder, role):
    items = []
    for key in split_ids(role):
        grid = encode(encoder, image_for(key))
        h, w = grid.shape[:2]
        gt = truth(key)
        indices = resize_labels(np.arange(h*w, dtype=np.float32).reshape(h,w), gt.shape).astype(int)
        building = gt == 0
        masks = [gt == c for c in range(len(NAMES))]
        if building.any():
            gray = cv2.imread(str(DATA / f"{key}.jpg"), cv2.IMREAD_GRAYSCALE)
            lo, hi = np.percentile(gray[building], [25, 75])
            masks.extend((building & (gray <= lo), building & (gray >= hi)))
        else:
            masks.extend((building, building))
        weights = np.stack([np.bincount(indices[mask], minlength=h*w) for mask in masks])
        items.append(Sample(key, grid, weights))
    return items


def cluster_counts(items, features, centers):
    total = np.zeros((6, len(centers)), dtype=np.int64)
    for item, feat in zip(items, features):
        labels = nearest(feat, centers)
        for i, weights in enumerate(item.weights):
            total[i] += np.bincount(labels, weights, minlength=len(centers)).astype(np.int64)
    return total


@lru_cache(maxsize=None)
def possible_mappings(n):
    # Exact enumeration is small for the supported four-to-eight region clusters.
    assignments = np.indices((4,) * n, dtype=np.uint8).reshape(n, -1).T
    return assignments[np.logical_and.reduce([(assignments == i).any(axis=1) for i in range(4)])]


def calibrate(counts):
    mappings = possible_mappings(counts.shape[1])
    scores = np.zeros(len(mappings))
    for c in range(4):
        includes = (mappings == c).astype(np.int64)
        tp = includes @ counts[c]
        union = counts[c].sum() + includes @ (counts.sum(axis=0) - counts[c])
        scores += np.divide(tp, union, out=np.zeros(len(mappings)), where=union > 0)
    return mappings[scores.argmax()]


def metrics(counts, mapping):
    semantic = np.stack([counts[:, mapping == c].sum(axis=1) for c in range(4)], axis=1)
    per_class = ious(semantic[:4])
    return dict(miou=per_class.mean(), **dict(zip(NAMES, per_class)),
                dark_recall=semantic[4,0]/semantic[4].sum(),
                bright_recall=semantic[5,0]/semantic[5].sum())


def reference_indices(ref):
    budget = min(512, *(s.grid.shape[0]*s.grid.shape[1] for s in ref))
    rng = np.random.default_rng(0)
    return [rng.choice(s.grid.shape[0]*s.grid.shape[1], budget, replace=False) for s in ref]


def fit_appearance(ref, indices, k):
    return fit_centers([s.grid.reshape(-1,s.grid.shape[-1])[i] for s,i in zip(ref,indices)], k)


def fit_regions(ref, ref_hist, indices, k):
    centers = fit_centers([h[i] for h,i in zip(ref_hist,indices)], k)
    counts = cluster_counts(ref, ref_hist, centers)
    return centers, calibrate(counts[:4])


def rank(appearance_values, region_values):
    rows, models = [], {}
    for seed in SEEDS:
        encoder = load_encoder("multi", seed)
        ref, selection = samples(encoder, "reference"), samples(encoder, "selection")
        indices = reference_indices(ref)
        for a in appearance_values:
            appearance = fit_appearance(ref, indices, a)
            ref_hist = [pooled(s.grid, appearance) for s in ref]
            sel_hist = [pooled(s.grid, appearance) for s in selection]
            for r in region_values:
                context, mapping = fit_regions(ref, ref_hist, indices, r)
                models[seed,a,r] = dict(appearance=appearance, context=context, mapping=mapping)
                scores = metrics(cluster_counts(selection, sel_hist, context), mapping)
                rows.append(dict(seed=seed, appearance=a, region=r, **scores))
            print(f"selection seed={seed}, appearances={a}", flush=True)
    write_csv(OUT / "selection_by_seed.csv", rows)
    ranking = []
    for a in appearance_values:
        for r in region_values:
            group = [row for row in rows if (row["appearance"],row["region"]) == (a,r)]
            scores = {k: np.mean([x[k] for x in group]) for k in group[0] if k not in ("seed","appearance","region")}
            ranking.append(dict(appearance=a, region=r, **scores))
    ranking.sort(key=lambda x: (-x["miou"], x["region"], x["appearance"]))
    write_csv(OUT / "ranking.csv", ranking)
    a, r = ranking[0]["appearance"], ranking[0]["region"]
    for seed in SEEDS:
        np.savez(OUT / f"multi_{seed}_centers.npz", **models[seed,a,r])
    (OUT / "selected.json").write_text(json.dumps(dict(appearance=a, region=r,
        metric="selection four-class mIoU averaged over three multi-image seeds"), indent=2))
    return a, r


def confirm(a, r):
    rows = []
    for arm in ("multi", "single"):
        for seed in SEEDS:
            encoder = load_encoder(arm, seed)
            if arm == "single":
                ref = samples(encoder, "reference")
                indices = reference_indices(ref)
                appearance = fit_appearance(ref, indices, a)
                context, mapping = fit_regions(ref, [pooled(s.grid, appearance) for s in ref], indices, r)
                np.savez(OUT / f"single_{seed}_centers.npz", appearance=appearance,
                         context=context, mapping=mapping)
            for role in ("confirmation", "heldout"):
                items = samples(encoder, role)
                for label, path in (("baseline", RESULTS), ("selected", OUT)):
                    with np.load(path / f"{arm}_{seed}_centers.npz") as model:
                        hist = [pooled(s.grid, model["appearance"]) for s in items]
                        counts = cluster_counts(items, hist, model["context"])
                        result = metrics(counts, model["mapping"])
                    rows.append(dict(role=role, arm=arm, seed=seed, config=label, **result))
    write_csv(OUT / "confirmation.csv", rows)


def interval(value):
    lo, hi = map(int, value.split(":"))
    if lo > hi:
        raise argparse.ArgumentTypeError("expected inclusive min:max")
    return range(lo, hi+1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--appearance", type=interval, default=range(3,9))
    parser.add_argument("--region", type=interval, default=range(4,9))
    args = parser.parse_args()
    if min(args.appearance)<2 or max(args.appearance)>255 or min(args.region)<4 or max(args.region)>8:
        parser.error("appearance centers: 2..255; exact four-class region calibration: 4..8")
    torch.set_num_threads(4)
    confirm(*rank(args.appearance, args.region))
