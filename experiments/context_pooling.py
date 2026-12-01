"""Compare neighborhood radii on the repository's building photo and encoder."""

import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

from clustering import cluster_neighborhoods, cluster_pixels
from config import K
from data_utils import load_image
from experiments.position_weights import WINDOWS, colored_labels, diagnostics, panel, window_histogram
from feature_extractor import extract_features


RADII = (0, 4, 12, 32, 64, 96, 128)
SEEDS = (0, 1, 42)
RESULTS = Path(__file__).parent / "context_results"
# Sloping roof edge on the 900 x 600 reference, sampled away from its corners.
ROOF_X = np.arange(282, 461)
ROOF_Y = 101 - (ROOF_X - 272) * (65 / 204)
GLASS = [(370, 112, 398, 185)]


def measure(labels):
    result = diagnostics(labels)
    sky = window_histogram(labels, WINDOWS["sky"])
    glass = window_histogram(labels, GLASS)
    dark = window_histogram(labels, WINDOWS["dark"])
    result["glass_sky_same"] = glass @ sky
    result["dark_steps_same"] = dark @ window_histogram(labels, WINDOWS["steps"])
    h, w = labels.shape
    x = (ROOF_X * w / 900).astype(int)
    above = labels[((ROOF_Y - 6) * h / 600).astype(int), x]
    below = labels[((ROOF_Y + 6) * h / 600).astype(int), x]
    sky_id = sky.argmax()
    result["roof_pair_correct"] = ((above == sky_id) & (below != sky_id)).mean()
    return result


def annotated_panel(image):
    preview = cv2.resize(image, (900, 600), interpolation=cv2.INTER_AREA)
    for name, boxes in {**WINDOWS, "glass": GLASS}.items():
        for x0, y0, x1, y1 in boxes:
            cv2.rectangle(preview, (x0, y0), (x1, y1), (225, 60, 30), 3)
            cv2.putText(preview, name, (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (225, 60, 30), 2)
    for offset in (-6, 6):
        points = np.column_stack((ROOF_X, ROOF_Y + offset)).astype(np.int32)
        cv2.polylines(preview, [points], False, (30, 250, 95), 2)
    return panel(preview, "Input / diagnostic windows and roof")


def split_context(appearance, radius, seed):
    """Ablation: preserve above/below order inside the coarse window."""
    fine = 2 * max(1, radius // 3) + 1
    one_hot = np.eye(K, dtype=np.float32)[appearance]
    histograms = [cv2.blur(one_hot, (fine, fine))]
    for anchor_y in (radius, 0):
        half = cv2.blur(one_hot, (2 * radius + 1, radius + 1), anchor=(-1, anchor_y))
        histograms.append(half / np.sqrt(np.float32(2)))
    features = np.concatenate(histograms, axis=2).reshape(appearance.size, 3 * K)
    ids = KMeans(n_clusters=K, random_state=seed).fit_predict(features)
    return ids.reshape(appearance.shape).astype(np.uint8)


def run(image, fmap):
    RESULTS.mkdir(parents=True, exist_ok=True)
    panels = [annotated_panel(image)]
    rows = []
    h, w = fmap.shape[1:]
    for seed in SEEDS:
        appearance = cluster_pixels(fmap, (w, h), position_weight=0,
                                    random_state=seed, context_radius=0)
        for radius in RADII:
            labels = cluster_neighborhoods(appearance, radius, seed)
            rows.append({"layout": "square", "seed": seed, "radius": radius, **measure(labels)})
            if seed == 0:
                colors = colored_labels(labels, appearance)
                panels.append(panel(colors, f"Radius = {radius}"))
                if radius == 32:
                    full = cv2.resize(colors, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                    path = RESULTS / "selected.png"
                    if not cv2.imwrite(str(path), cv2.cvtColor(full, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Could not save {path}")
        for radius in (32, 64, 96, 128):
            labels = split_context(appearance, radius, seed)
            rows.append({"layout": "above_below", "seed": seed, "radius": radius, **measure(labels)})

    grid = np.vstack([np.hstack(panels[i:i+2]) for i in range(0, len(panels), 2)])
    if not cv2.imwrite(str(RESULTS / "comparison.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not save context comparison")
    with (RESULTS / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    image = load_image()
    run(image, extract_features(image))
