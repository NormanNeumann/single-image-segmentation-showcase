"""Run from the project root with python -m experiments.position_weights."""

import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from clustering import cluster_pixels
from config import K
from data_utils import load_image
from feature_extractor import extract_features


WEIGHTS = (0, 0.25, 0.5, 0.75, 1, 1.25, 2, 4)
RECHECK_WEIGHTS = (0, 0.75, 1, 1.25)
RESULTS = Path(__file__).parent / "position_results"
# Hand-picked diagnostic windows for data/input.jpg on a 900 x 600 reference.
WINDOWS = {
    "sky": [(20, 20, 170, 160), (700, 35, 850, 175)],
    "light": [(280, 112, 350, 210)],
    "dark": [(420, 110, 454, 195)],
    "steps": [(320, 405, 680, 500)],
}
PALETTE = np.array([(241, 182, 90), (83, 169, 141), (151, 111, 183),
                    (93, 155, 211)], dtype=np.uint8)


def window_histogram(labels, boxes):
    h, w = labels.shape
    counts = np.zeros(K)
    for x0, y0, x1, y1 in boxes:
        patch = labels[round(y0*h/600):round(y1*h/600),
                       round(x0*w/900):round(x1*w/900)]
        counts += np.bincount(patch.ravel(), minlength=K)
    return counts / counts.sum()


def diagnostics(labels):
    hist = {name: window_histogram(labels, boxes) for name, boxes in WINDOWS.items()}
    horizontal = labels[:, 1:] != labels[:, :-1]
    vertical = labels[1:] != labels[:-1]
    return {
        "light_dark_same": hist["light"] @ hist["dark"],
        "light_steps_same": hist["light"] @ hist["steps"],
        "light_sky_same": hist["light"] @ hist["sky"],
        "sky_dominant": hist["sky"].max(),
        "neighbor_disagreement": (horizontal.sum() + vertical.sum()) /
                                 (horizontal.size + vertical.size),
    }


def colored_labels(labels, baseline):
    # Align display colors only. All measurements use the original cluster IDs.
    pairs = K * labels.astype(np.int32) + baseline
    overlap = np.bincount(pairs.ravel(), minlength=K*K).reshape(K, K)
    rows, cols = linear_sum_assignment(overlap, maximize=True)
    colors = np.empty_like(PALETTE)
    colors[rows] = PALETTE[cols]
    return colors[labels]


def panel(image, caption):
    thumbnail = cv2.resize(image, (450, 300), interpolation=cv2.INTER_NEAREST)
    tile = cv2.copyMakeBorder(thumbnail, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(tile, caption, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def run(image, fmap):
    if K != 4:
        raise ValueError("This comparison uses the four-cluster building baseline")
    RESULTS.mkdir(parents=True, exist_ok=True)
    reference = cv2.resize(image, (900, 600), interpolation=cv2.INTER_AREA)
    for name, boxes in WINDOWS.items():
        for x0, y0, x1, y1 in boxes:
            cv2.rectangle(reference, (x0, y0), (x1, y1), (255, 68, 68), 3)
            cv2.putText(reference, name, (x0, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 68, 68), 2)
    panels = [panel(reference, "Input / diagnostic windows")]
    rows = []
    h, w = fmap.shape[1:]
    for weight in WEIGHTS:
        labels = cluster_pixels(fmap, (w, h), position_weight=weight, random_state=0, context_radius=0)
        if weight == 0:
            baseline = labels
        rows.append({"seed": 0, "weight": weight, **diagnostics(labels)})
        panels.append(panel(colored_labels(labels, baseline), f"XY weight = {weight:g}"))
        print(rows[-1], flush=True)

    grid = np.vstack([np.hstack(panels[i:i+3]) for i in range(0, len(panels), 3)])
    path = RESULTS / "comparison.png"
    if not cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")
    for seed in (1, 42):
        for weight in RECHECK_WEIGHTS:
            labels = cluster_pixels(fmap, (w, h), position_weight=weight, random_state=seed, context_radius=0)
            rows.append({"seed": seed, "weight": weight, **diagnostics(labels)})
            print(rows[-1], flush=True)
    with (RESULTS / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    image = load_image()
    run(image, extract_features(image))
