# Placement d'un défaut réel sur une image normale, commun aux deux générateurs.
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def read_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def read_mask(path):
    with Image.open(path) as im:
        return (np.array(im.convert("L")) > 127).astype(np.uint8)


def foreground_mask(image):
    # Objet clair sur fond sombre : seuil d'Otsu puis plus grande composante.
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (0, 0), image.shape[0] / 100)
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(binary)
    cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    if not 0.10 < out.mean() < 0.90:
        raise ValueError(f"Segmentation de l'objet douteuse : {out.mean():.0%} de l'image")
    return out


def dilate(mask, pixels):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(mask, kernel)


def feather(mask, sigma):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)[..., None]


def blend(background, foreground, alpha):
    return np.clip(background * (1 - alpha) + foreground * alpha, 0, 255).round().astype(np.uint8)


def place_defect(source, source_mask, target, seed, n_tries=60):
    # Renvoie le collage et le masque du défaut dans le repère de l'image cible.
    if source.shape != target.shape:
        raise ValueError("Les images source et cible doivent avoir la même taille")
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        source, source_mask = source[:, ::-1].copy(), source_mask[:, ::-1].copy()
    height, width = source_mask.shape
    fg = foreground_mask(target)
    ys, xs = np.nonzero(source_mask)
    center = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
    fg_y, fg_x = np.nonzero(fg)

    best = (-1.0, None)
    for _ in range(n_tries):
        matrix = cv2.getRotationMatrix2D(center, rng.uniform(0, 360), rng.uniform(0.8, 1.2))
        k = rng.integers(len(fg_x))
        matrix[:, 2] += (fg_x[k] - center[0], fg_y[k] - center[1])
        mask = cv2.warpAffine(source_mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
        # Part du défaut d'origine qui tombe sur l'objet.
        area = source_mask.sum() * abs(np.linalg.det(matrix[:, :2]))
        inside = float((mask & fg).sum() / area)
        if inside > best[0]:
            best = (inside, matrix)
        if inside >= 0.98:
            break
    inside, matrix = best
    mask = cv2.warpAffine(source_mask, matrix, (width, height), flags=cv2.INTER_NEAREST) & fg
    warped = cv2.warpAffine(source, matrix, (width, height), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
    margin = max(2, width // 256)
    collage = blend(target, warped, feather(dilate(mask, margin) & fg, margin))
    return collage, mask, inside


def window_around(mask, min_size=512, context=1.6):
    # Carré contenant le défaut et son contexte : (x0, y0, côté).
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    extent = max(np.ptp(xs), np.ptp(ys)) + 1
    side = int(min(max(min_size, context * extent), height, width))
    x0 = int(np.clip((xs.min() + xs.max()) / 2 - side / 2, 0, width - side))
    y0 = int(np.clip((ys.min() + ys.max()) / 2 - side / 2, 0, height - side))
    return x0, y0, side


def crop(image, window):
    x0, y0, side = window
    return image[y0:y0 + side, x0:x0 + side]


def paste_back(target, generated, repaint_mask, window):
    # Seule la zone repeinte change, avec un raccord progressif à l'intérieur de la fenêtre.
    x0, y0, side = window
    if generated.shape[0] != side:
        generated = cv2.resize(generated, (side, side), interpolation=cv2.INTER_CUBIC)
    alpha = feather(crop(repaint_mask, window), max(2, target.shape[0] // 256))
    out = target.copy()
    out[y0:y0 + side, x0:x0 + side] = blend(crop(target, window), generated, alpha)
    return out


def make_plan(train_df, n_images, seed):
    # Plan de génération : types équilibrés, défauts sources alternés, normales distinctes.
    if set(train_df.partition) != {"train"}:
        raise ValueError("Seule la partition train peut servir à générer")
    rng = np.random.default_rng(seed)
    normals = train_df[train_df.label == 0].path.to_numpy()
    if 2 * n_images > len(normals):
        raise ValueError("Pas assez d'images normales distinctes")
    normals = rng.permutation(normals)[:2 * n_images]
    groups = {d: g for d, g in train_df[train_df.label == 1].groupby("defect")}
    kinds = sorted(groups)
    rows = []
    for i in range(n_images):
        kind = kinds[i % len(kinds)]
        source = groups[kind].iloc[(i // len(kinds)) % len(groups[kind])]
        common = {"defect": kind, "defect_path": source.path, "mask_path": source["mask"],
                  "placement_seed": seed * 100_000 + i, "gen_seed": seed * 100_000 + i}
        rows.append({"name": f"defaut_{i:03d}", "kind": "defaut", "label": 1,
                     "normal_path": normals[i], **common})
        rows.append({"name": f"controle_{i:03d}", "kind": "controle", "label": 0,
                     "normal_path": normals[n_images + i], **common})
    return pd.DataFrame(rows).sort_values(["kind", "name"], ascending=[False, True]).reset_index(drop=True)


def prepare_case(row, root):
    # Un contrôle reçoit la même zone à repeindre, mais part de l'image saine sans collage.
    root = Path(root)
    target = read_rgb(root / row.normal_path)
    collage, mask, inside = place_defect(read_rgb(root / row.defect_path),
                                         read_mask(root / row.mask_path), target, row.placement_seed)
    repaint = dilate(mask, max(3, target.shape[0] // 64))
    return {"row": row, "target": target, "start": collage if row.label else target,
            "collage": collage, "mask": mask, "repaint": repaint,
            "window": window_around(mask, min(512, target.shape[0])), "inside": inside}
