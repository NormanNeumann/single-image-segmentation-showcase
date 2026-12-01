"""Audit building prevalence and visualize the locked multi-image K comparison."""
import json

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.evaluate_multi_image import NAMES, PALETTE, color, confusion, ious, load_encoder, predict, truth
from experiments.multi_image import DATA, RESULTS, SEEDS, image_for, resize_rgb, write_csv
from experiments.prepare_ade import ROOT
from experiments.rerank_k import OUT, split_ids


def masks(encoder, seed, rgb, shape):
    predictions = []
    for path in (RESULTS, OUT):
        with np.load(path / f"multi_{seed}_centers.npz") as model:
            predictions.append(predict(encoder, rgb, model, shape))
    return predictions


def run():
    ids = split_ids("confirmation")
    diagnostics, per_image = [], []
    for seed in SEEDS:
        encoder = load_encoder("multi", seed)
        totals = np.zeros((2,4,4), dtype=np.int64)
        for key in ids:
            gt = truth(key)
            predictions = masks(encoder, seed, image_for(key), gt.shape)
            image_scores = []
            for i, p in enumerate(predictions):
                c = confusion(gt,p)
                totals[i] += c
                present = c.sum(axis=1)>0
                image_scores.append(ious(c)[present].mean() if present.any() else np.nan)
            per_image.append(dict(seed=seed, id=key, baseline=image_scores[0], selected=image_scores[1],
                                  change=image_scores[1]-image_scores[0]))
        for label, c in zip(("baseline","selected"), totals):
            diagnostics.append(dict(seed=seed, config=label,
                                    true_building_share=c[0].sum()/c.sum(),
                                    pred_building_share=c[:,0].sum()/c.sum(),
                                    building_precision=c[0,0]/c[:,0].sum(),
                                    building_recall=c[0,0]/c[0].sum(),
                                    miou=ious(c).mean()))
    write_csv(OUT / "building_audit.csv", diagnostics)
    write_csv(OUT / "confirmation_images.csv", per_image)
    ranked = sorted((r["change"],r["id"]) for r in per_image if r["seed"]==0 and np.isfinite(r["change"]))
    examples = [ranked[0], ranked[len(ranked)//2], ranked[-1]]
    selected = json.loads((OUT / "selected.json").read_text())
    encoder = load_encoder("multi",0)
    canvas = Image.new("RGB",(1120,1020),"white")
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(("RGB", "Ground truth", "K=(4,4)",
                              f"K=({selected['appearance']},{selected['region']})")):
        draw.text((i*280+8,8), name, fill="black")
    for idx, (delta,key) in enumerate([*examples,(0,"input.jpg")]):
        external = idx==3
        with Image.open(ROOT/"data"/key if external else DATA/f"{key}.jpg") as image:
            rgb = np.array(image.convert("RGB"))
        pics = [Image.fromarray(rgb)]
        gt = None if external else truth(key)
        pics.append(None if external else color(gt))
        for pred in masks(encoder,0,resize_rgb(rgb),rgb.shape[:2] if gt is None else gt.shape):
            if gt is not None:
                pred[gt==255]=255
            pics.append(color(pred))
        y=28+idx*238
        draw.text((8,y), f"{key} / no ground truth" if external else f"{key} / {delta*100:+.1f} pp",fill="black")
        for col, pic in enumerate(pics):
            if pic is not None:
                pic.thumbnail((274,213),Image.Resampling.LANCZOS if col==0 else Image.Resampling.NEAREST)
                canvas.paste(pic,(280*col+(280-pic.width)//2,y+18))
    for i,(name,rgb) in enumerate(zip((*NAMES,"ignored"),[*PALETTE,(45,45,45)])):
        draw.rectangle((8+150*i,991,27+150*i,1007),fill=tuple(rgb))
        draw.text((32+150*i,992), name, fill="black")
    canvas.save(OUT/"comparison.jpg",quality=92)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
