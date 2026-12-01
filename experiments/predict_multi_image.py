"""Apply the saved encoder, centers and reference mapping to a new RGB image."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.evaluate_multi_image import color, load_encoder, predict, NAMES, PALETTE
from experiments.multi_image import RESULTS, SEEDS, resize_rgb


def compare(path, destination, seed, centers_dir=RESULTS):
    torch.set_num_threads(4)
    with Image.open(path) as image:
        rgb = resize_rgb(np.array(image.convert("RGB")))
    h, w = rgb.shape[:2]
    sheet = Image.new("RGB", (3*w, h+68), "white")
    sheet.paste(Image.fromarray(rgb), (0, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), path.name, fill="black")
    for i, arm in enumerate(("single", "multi"), 1):
        with np.load(centers_dir / f"{arm}_{seed}_centers.npz") as frozen:
            labels = predict(load_encoder(arm, seed), rgb, frozen, (h,w))
        sheet.paste(color(labels), (i*w,26))
        draw.text((i*w+8,6), f"{arm} / seed {seed}", fill="black")
    for i, (name, rgb_color) in enumerate(zip(NAMES, PALETTE)):
        x = 8 + i*125
        draw.rectangle((x,h+40,x+18,h+56),fill=tuple(rgb_color))
        draw.text((x+24,h+40), name, fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--centers-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    compare(args.image, args.destination, args.seed, args.centers_dir)
