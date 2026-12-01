"""Fit shared centers on reference images; evaluate locked predictions on ADE validation."""
import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from clustering import neighborhood_features
from config import CONTEXT_RADIUS_FRACTION, K
from experiments.multi_image import DATA, RESULTS, SEEDS, image_for, manifest, write_csv
from train import SimpleAE

NAMES = ("building", "sky", "window", "stairs")
LUT = np.full(256, 255, dtype=np.uint8)
LUT[[2, 3, 9, 54, 60]] = [0, 1, 2, 3, 3]
PALETTE = np.array([[204, 141, 67], [78, 160, 218], [175, 96, 184], [70, 170, 115]], np.uint8)


def truth(key):
    with Image.open(DATA / f"{key}.png") as mask:
        return LUT[np.asarray(mask)]


@torch.inference_mode()
def encode(encoder, rgb):
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    return encoder(x)[0].permute(1, 2, 0).contiguous().numpy()


def nearest(features, centers):
    return cdist(features, centers, metric="sqeuclidean").argmin(axis=1).astype(np.uint8)


def pooled(grid, appearance):
    h, w, c = grid.shape
    labels = nearest(grid.reshape(-1, c), appearance).reshape(h, w)
    return neighborhood_features(labels, round(min(h, w) * CONTEXT_RADIUS_FRACTION), len(appearance))


def fit_centers(samples, n_clusters=K):
    return KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(np.concatenate(samples)).cluster_centers_


def confusion(gt, pred):
    valid = gt != 255
    return np.bincount(K * gt[valid].astype(int) + pred[valid], minlength=K*K).reshape(K, K)


def resize_labels(labels, shape):
    return cv2.resize(labels, shape[::-1], interpolation=cv2.INTER_NEAREST)


def fit_reference(encoder):
    refs = manifest("reference")
    grids = [encode(encoder, image_for(row["id"])) for row in refs]
    budget = min(512, *(g.shape[0] * g.shape[1] for g in grids))
    rng = np.random.default_rng(0)
    indices = [rng.choice(g.shape[0]*g.shape[1], budget, replace=False) for g in grids]
    appearance = fit_centers([g.reshape(-1, g.shape[-1])[i] for g, i in zip(grids, indices)])
    neighborhoods = [pooled(g, appearance) for g in grids]
    context = fit_centers([n[i] for n, i in zip(neighborhoods, indices)])
    counts = np.zeros((K, K), np.int64)
    for row, g, n in zip(refs, grids, neighborhoods):
        gt = truth(row["id"])
        ids = nearest(n, context).reshape(g.shape[:2])
        counts += confusion(gt, resize_labels(ids, gt.shape))
    unions = counts.sum(axis=1)[:, None] + counts.sum(axis=0)[None, :] - counts
    scores = np.divide(counts, unions, out=np.zeros_like(counts, float), where=unions>0)
    classes, clusters = linear_sum_assignment(scores, maximize=True)
    mapping = np.empty(K, np.uint8)
    mapping[clusters] = classes
    return appearance, context, mapping, counts, budget


def predict(encoder, rgb, frozen, shape):
    grid = encode(encoder, rgb)
    ids = nearest(pooled(grid, frozen["appearance"]), frozen["context"]).reshape(grid.shape[:2])
    return resize_labels(frozen["mapping"][ids], shape)


def ious(counts):
    unions = counts.sum(axis=0) + counts.sum(axis=1) - counts.diagonal()
    return np.divide(counts.diagonal(), unions, out=np.full(K, np.nan), where=unions>0)


def load_encoder(arm, seed):
    encoder = SimpleAE().encoder
    encoder.load_state_dict(torch.load(RESULTS / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True))
    return encoder.eval()


def evaluate(arm, seed):
    encoder = load_encoder(arm, seed)
    appearance, context, mapping, ref_counts, budget = fit_reference(encoder)
    path = RESULTS / f"{arm}_{seed}_centers.npz"
    np.savez(path, appearance=appearance, context=context, mapping=mapping, calibration=ref_counts)
    total = np.zeros((K, K), np.int64)
    light_counts = np.zeros((2, 2), np.int64)
    rows = []
    with np.load(path) as frozen:
        for row in manifest("heldout"):
            key = row["id"]
            gt = truth(key)
            pred = predict(encoder, image_for(key), frozen, gt.shape)
            counts = confusion(gt, pred)
            total += counts
            by_class = ious(counts)
            support = counts.sum(axis=1)
            present = support > 0
            record = dict(seed=seed, arm=arm, id=key, scene=row["scene"],
                          miou_present=by_class[present].mean() if present.any() else "",
                          image_pixels=gt.size)
            for i, name in enumerate(NAMES):
                record[f"{name}_pixels"] = support[i]
                record[f"{name}_iou"] = by_class[i] if present[i] else ""
            rows.append(record)
            building = gt == 0
            if building.any():
                gray = cv2.imread(str(DATA / f"{key}.jpg"), cv2.IMREAD_GRAYSCALE)
                lo, hi = np.percentile(gray[building], [25, 75])
                for idx, selection in enumerate((building & (gray<=lo), building & (gray>=hi))):
                    light_counts[idx] += [(pred[selection]==0).sum(), selection.sum()]
    values = ious(total)
    summary = dict(seed=seed, arm=arm, miou=values.mean(), **dict(zip(NAMES, values)),
                   dark_building_recall=light_counts[0,0]/light_counts[0,1],
                   light_building_recall=light_counts[1,0]/light_counts[1,1],
                   window_to_sky=total[2,1]/total[2].sum())
    details = dict(confusion_gt_by_prediction=total.tolist(), reference_gt_by_cluster=ref_counts.tolist(),
                   class_for_cluster=mapping.tolist(), samples_per_reference=budget,
                   luminance_hits_totals=light_counts.tolist())
    return summary, rows, details


def color(labels):
    out = np.full((*labels.shape, 3), 45, np.uint8)
    valid = labels != 255
    out[valid] = PALETTE[labels[valid]]
    return Image.fromarray(out)


def comparison(records):
    # Show the weakest, median and strongest per-image change of seed 0.
    single = {r["id"]: r["miou_present"] for r in records if r["seed"] == 0 and r["arm"] == "single"}
    delta = sorted((r["miou_present"] - single[r["id"]], r["id"]) for r in records
                   if r["seed"] == 0 and r["arm"] == "multi" and r["miou_present"] != "")
    canvas = Image.new("RGB", (1120, 785), (249, 248, 246))
    draw = ImageDraw.Draw(canvas)
    for col, header in enumerate(("ADE20K image", "Ground truth", "Single image", "32 images")):
        draw.text((col*280+8, 8), header, fill="black")
    for i, (change, key) in enumerate([delta[0], delta[len(delta)//2], delta[-1]]):
        gt = truth(key)
        with Image.open(DATA / f"{key}.jpg") as img:
            pictures = [img.convert("RGB"), color(gt)]
        for arm in ("single", "multi"):
            with np.load(RESULTS / f"{arm}_0_centers.npz") as frozen:
                pred = predict(load_encoder(arm, 0), image_for(key), frozen, gt.shape)
            pred[gt==255] = 255
            pictures.append(color(pred))
        y = 28 + i*242
        draw.text((8,y), f"{key}   change {100*change:+.1f} pp", fill="black")
        for col, picture in enumerate(pictures):
            picture.thumbnail((274,215), Image.Resampling.LANCZOS if col==0 else Image.Resampling.NEAREST)
            canvas.paste(picture,(280*col+(280-picture.width)//2,y+18))
    for i, (name, rgb) in enumerate(zip((*NAMES,"ignored"),[*PALETTE,(45,45,45)])):
        x=12+150*i
        draw.rectangle((x,760,x+18,776),fill=tuple(rgb))
        draw.text((x+24,761),name,fill="black")
    canvas.save(RESULTS / "examples.jpg", quality=94)


if __name__ == "__main__":
    torch.set_num_threads(4)
    summaries, records, details = [], [], {}
    for seed in SEEDS:
        for arm in ("single", "multi"):
            summary, rows, detail = evaluate(arm, seed)
            summaries.append(summary)
            records.extend(rows)
            details[f"{arm}_{seed}"] = detail
            print(summary, flush=True)
    write_csv(RESULTS / "metrics.csv", summaries)
    write_csv(RESULTS / "per_image.csv", records)
    (RESULTS / "confusions.json").write_text(json.dumps(details, indent=2))
    comparison(records)
