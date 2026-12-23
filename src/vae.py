# Second générateur : VAE conditionnel sur des patchs couleur + masque.
import copy
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from detector import set_seed
from synthesis import blend, crop, foreground_mask, window_around

PATCH = 128       # côté des patchs, en pixels
CONTEXT = 1.3     # marge autour du défaut dans un patch
MIN_SIDE = 64
DEFAULT_CONFIG = {"steps": 6000, "batch_size": 60, "lr": 1e-3, "latent": 64,
                  "width": 32, "beta": 1.0, "warmup": 0.3, "mask_weight": 10.0}


def patch_box(mask):
    return window_around(mask, MIN_SIDE, CONTEXT)


def to_patch(image, mask, box):
    rgb = cv2.resize(crop(image, box), (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    m = cv2.resize(crop(mask, box).astype(np.float32), (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    return np.dstack([rgb, (m * 255).round().astype(np.uint8)])


def defect_patches(image, mask, n, rng):
    # Patchs augmentés autour d'un défaut réel ; renvoie aussi le côté de chaque fenêtre.
    height, width = mask.shape
    patches, sides = [], []
    for _ in range(n):
        if rng.random() < 0.5:
            img, msk = np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])
        else:
            img, msk = image, mask
        ys, xs = np.nonzero(msk)
        matrix = cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())),
                                         rng.uniform(0, 360), rng.uniform(0.85, 1.15))
        warped = cv2.warpAffine(img, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
        wmask = cv2.warpAffine(msk, matrix, (width, height), flags=cv2.INTER_NEAREST)
        if wmask.sum() == 0:
            continue
        x0, y0, side = patch_box(wmask)
        dx, dy = rng.uniform(-0.1, 0.1, 2) * side
        x0 = int(np.clip(x0 + dx, 0, width - side))
        y0 = int(np.clip(y0 + dy, 0, height - side))
        patches.append(to_patch(warped, wmask, (x0, y0, side)))
        sides.append(side)
    return patches, sides


def normal_patches(image, sides, n, rng):
    # Patchs de coque saine, de tailles tirées parmi celles des patchs de défauts.
    fg = foreground_mask(image)
    height, width = fg.shape
    ys, xs = np.nonzero(fg)
    empty = np.zeros_like(fg)
    patches = []
    for _ in range(n):
        side = int(min(rng.choice(sides), height, width))
        k = rng.integers(len(xs))
        x0 = int(np.clip(xs[k] - side // 2, 0, width - side))
        y0 = int(np.clip(ys[k] - side // 2, 0, height - side))
        patches.append(to_patch(image, empty, (x0, y0, side)))
    return patches


class CVAE(nn.Module):
    def __init__(self, n_classes, latent=64, width=32):
        super().__init__()
        self.n_classes, self.latent = n_classes, latent
        channels = [width, 2 * width, 4 * width, 8 * width]
        layers, c_in = [], 4 + n_classes
        for c_out in channels:   # 128 -> 8
            layers += [nn.Conv2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2)]
            c_in = c_out
        self.encoder = nn.Sequential(*layers)
        self.shape = (channels[-1], PATCH // 16, PATCH // 16)
        features = int(np.prod(self.shape))
        self.to_stats = nn.Linear(features, 2 * latent)
        self.from_latent = nn.Linear(latent + n_classes, features)
        layers = []
        ups = channels[::-1]
        for c_in, c_out in zip(ups, ups[1:] + [width]):   # 8 -> 128
            layers += [nn.ConvTranspose2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2)]
        layers.append(nn.Conv2d(width, 4, 3, padding=1))
        self.decoder = nn.Sequential(*layers)

    def encode(self, x, y):
        onehot = F.one_hot(y, self.n_classes).float()
        maps = onehot[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        mu, logvar = self.to_stats(self.encoder(torch.cat([x, maps], 1)).flatten(1)).chunk(2, 1)
        return mu, logvar.clamp(-10, 10)

    def decode(self, z, y):
        onehot = F.one_hot(y, self.n_classes).float()
        return self.decoder(self.from_latent(torch.cat([z, onehot], 1)).view(-1, *self.shape))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z, y), mu, logvar


def train_vae(patches, labels, n_classes, seed, config=None, device="cpu", snapshots=()):
    # Lots équilibrés entre classes ; le poids du KL (beta) croît pendant le warmup.
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if cfg["batch_size"] % n_classes:
        raise ValueError("batch_size doit être un multiple du nombre de classes")
    set_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = CVAE(n_classes, cfg["latent"], cfg["width"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    data = torch.from_numpy(patches).permute(0, 3, 1, 2)
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == k) for k in range(n_classes)]
    if any(len(g) == 0 for g in groups):
        raise ValueError("Une classe n'a aucun patch")
    per_class = cfg["batch_size"] // n_classes
    rng = np.random.default_rng(seed)
    warmup = max(1, int(cfg["warmup"] * cfg["steps"]))
    history, saved, running = [], {}, []
    for step in range(1, cfg["steps"] + 1):
        model.train()
        index = np.concatenate([rng.choice(g, per_class) for g in groups])
        x = data[index].to(device).float() / 255
        if rng.random() < 0.5:
            x = x.flip(3)
        y = torch.as_tensor(labels[index], device=device)
        logits, mu, logvar = model(x, y)
        # Le masque couvre peu de pixels : son erreur est renforcée pour qu'il ne s'efface pas.
        bce = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum((0, 2, 3)) / len(x)
        recon = bce[:3].sum() + cfg["mask_weight"] * bce[3]
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum() / len(x)
        beta = cfg["beta"] * min(1.0, step / warmup)
        loss = recon + beta * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running.append((recon.item(), kl.item()))
        if step % 100 == 0 or step == cfg["steps"]:
            r, k = np.mean(running, axis=0)
            history.append({"step": step, "reconstruction": r, "kl": k, "beta": beta})
            running = []
        if step in snapshots:
            saved[step] = copy.deepcopy(model.state_dict())
    info = {"duree_s": time.perf_counter() - start,
            "vram_pic_gio": torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0}
    return model, history, saved, info


@torch.no_grad()
def latent_stats(model, patches, labels, device, batch_size=256):
    # Moyenne et écart-type des codes latents de chaque classe, sur les patchs d'entraînement.
    model.eval()
    labels = np.asarray(labels)
    codes = []
    for i in range(0, len(patches), batch_size):
        x = torch.from_numpy(patches[i:i + batch_size]).permute(0, 3, 1, 2).to(device).float() / 255
        y = torch.as_tensor(labels[i:i + batch_size], device=device)
        codes.append(model.encode(x, y)[0].cpu())
    codes = torch.cat(codes)
    groups = [codes[torch.from_numpy(labels == k)] for k in range(model.n_classes)]
    return {"mean": torch.stack([g.mean(0) for g in groups]),
            "std": torch.stack([g.std(0) for g in groups])}


@torch.no_grad()
def sample(model, stats, class_index, seed, temperature, device):
    # Tirage dans la gaussienne de la classe plutôt que selon N(0, I) : avec si peu de
    # données, le terme KL reste élevé et les tirages a priori donnent des patchs vides.
    # Le bruit ne dépend que de la graine : un défaut et son contrôle partagent le même.
    model.eval()
    generator = torch.Generator().manual_seed(int(seed))
    noise = torch.randn(model.latent, generator=generator)
    z = (stats["mean"][class_index] + temperature * stats["std"][class_index] * noise)[None].to(device)
    y = torch.tensor([class_index], device=device)
    out = torch.sigmoid(model.decode(z, y))[0].permute(1, 2, 0).cpu().numpy()
    return (out * 255).round().astype(np.uint8)


def compose(case, shape_patch, fill_patch):
    # shape_patch donne la forme (4e canal), fill_patch la couleur collée.
    # Renvoie l'image et l'aire générée rapportée à celle du défaut placé.
    target = case["target"]
    x0, y0, side = box = patch_box(case["mask"])
    rgb = cv2.resize(fill_patch[..., :3], (side, side), interpolation=cv2.INTER_CUBIC)
    shape = cv2.resize(shape_patch[..., 3], (side, side), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    alpha = cv2.GaussianBlur(np.clip((shape - 0.25) / 0.5, 0, 1), (0, 0), max(1.0, side / 128))
    alpha *= crop(foreground_mask(target), box).astype(np.float32)
    out = target.copy()
    out[y0:y0 + side, x0:x0 + side] = blend(crop(target, box), rgb, alpha[..., None])
    return out, float(alpha.sum() / max(1, crop(case["mask"], box).sum()))
