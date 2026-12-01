"""Train paired single-image and multi-image autoencoders on the ADE pilot."""
import csv
import hashlib

import cv2
import numpy as np
import torch

from config import AE_LR, BATCH_SIZE, PATCH_SIZE
from experiments.prepare_ade import DATA, RESULTS
from train import SimpleAE

SEEDS = (0, 1, 42)
STEPS = 512
MAX_SIDE = 640


def manifest(role):
    with (RESULTS / "manifest.csv").open() as f:
        return [row for row in csv.DictReader(f) if row["role"] == role]


def image_for(key):
    return resize_rgb(cv2.cvtColor(cv2.imread(str(DATA / f"{key}.jpg")), cv2.COLOR_BGR2RGB))


def resize_rgb(image):
    h, w = image.shape[:2]
    scale = min(1., MAX_SIDE / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train_pair_arm(images, seed, arm, device):
    torch.manual_seed(seed)
    ae = SimpleAE()
    digest = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in ae.parameters())).hexdigest()
    ae.to(device).train()
    optimizer = torch.optim.Adam(ae.parameters(), lr=AE_LR)
    crop_rng = np.random.default_rng(seed)
    order_rng = np.random.default_rng(seed)
    visits = np.concatenate([order_rng.permutation(len(images)) for _ in
                             range((STEPS * BATCH_SIZE + len(images) - 1) // len(images))])
    observations = []
    losses = []
    for step in range(STEPS):
        batch = []
        for idx in visits[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]:
            img = images[idx]
            y, x = (crop_rng.random(2) * (np.array(img.shape[:2]) - PATCH_SIZE + 1)).astype(int)
            batch.append(img[y:y+PATCH_SIZE, x:x+PATCH_SIZE])
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device, torch.float32) / 255.
        optimizer.zero_grad(set_to_none=True)
        _, recon = ae(x)
        loss = torch.nn.functional.l1_loss(recon, x)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
        if (step + 1) % 128 == 0:
            mean = torch.stack(losses).mean().item()
            if not np.isfinite(mean):
                raise RuntimeError("Nonfinite reconstruction loss")
            print(seed, arm, step + 1, round(mean, 5), flush=True)
            observations.append(dict(seed=seed, arm=arm, step=step+1, mean_l1=mean,
                                     init_sha256=digest, device=str(device)))
            losses.clear()
    path = RESULTS / f"{arm}_{seed}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(ae.encoder.cpu().state_dict(), tmp)
    tmp.replace(path)
    return observations


if __name__ == "__main__":
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    images = [image_for(row["id"]) for row in manifest("train")]
    assert all(min(img.shape[:2]) >= PATCH_SIZE for img in images)
    logs = []
    for seed in SEEDS:
        for arm, pool in (("single", images[:1]), ("multi", images)):
            logs.extend(train_pair_arm(pool, seed, arm, device))
            write_csv(RESULTS / "training.csv", logs)
