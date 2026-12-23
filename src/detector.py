# Détecteur binaire conforme / défectueux.
import copy
import random
import time

import numpy as np
import psutil
import torch
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

DEFAULT_CONFIG = {"image_size": 256, "steps": 300, "batch_size": 32, "lr": 1e-4,
                  "weight_decay": 1e-4, "eval_every": 25, "pretrained": True}

NORMALIZE = v2.Compose([v2.ToDtype(torch.float32, scale=True),
                        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
AUGMENT = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                      v2.RandomRotation(20),
                      v2.ColorJitter(brightness=0.15, contrast=0.15)])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(pretrained=True):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def to_tensor(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2)


@torch.no_grad()
def predict_logits(model, images, device, batch_size=64):
    model.eval()
    tensor = to_tensor(images)
    out = [model(NORMALIZE(tensor[i:i + batch_size].to(device))).squeeze(1).cpu()
           for i in range(0, len(tensor), batch_size)]
    return torch.cat(out)


def best_threshold(y, scores):
    # Milieux entre scores consécutifs, pour ne pas coller le seuil à une image.
    values = np.unique(scores)
    if len(values) == 1:
        return float(values[0])
    candidates = (values[:-1] + values[1:]) / 2
    f1 = [f1_score(y, scores >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1))])


def compute_metrics(y, scores, threshold):
    pred = scores >= threshold
    return {"auroc": roc_auc_score(y, scores),
            "ap": average_precision_score(y, scores),
            "precision": precision_score(y, pred, zero_division=0),
            "rappel": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0)}


def train_detector(x_train, y_train, x_val, y_val, seed, config=None, device=None):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    model = build_model(cfg["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    y_train, y_val = np.asarray(y_train), np.asarray(y_val)
    tensor = to_tensor(x_train)
    normal, defect = np.flatnonzero(y_train == 0), np.flatnonzero(y_train == 1)
    rng = np.random.default_rng(seed)
    half = cfg["batch_size"] // 2
    # Poids donnant la même importance aux deux classes dans la perte de validation.
    val_target = torch.tensor(y_val, dtype=torch.float32)
    val_weight = torch.where(val_target == 1, 0.5 / val_target.sum(),
                             0.5 / (1 - val_target).sum())

    best_loss, best_state, history, running = float("inf"), None, [], []
    for step in range(1, cfg["steps"] + 1):
        model.train()
        index = np.concatenate([rng.choice(normal, half), rng.choice(defect, half)])
        batch = torch.stack([AUGMENT(tensor[i]) for i in index]).to(device)
        target = torch.tensor(y_train[index], dtype=torch.float32, device=device)
        loss = loss_fn(model(NORMALIZE(batch)).squeeze(1), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running.append(loss.item())

        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            logits = predict_logits(model, x_val, device)
            val_loss = nn.functional.binary_cross_entropy_with_logits(
                logits, val_target, weight=val_weight, reduction="sum").item()
            history.append({"step": step, "train_loss": float(np.mean(running)),
                            "val_loss": val_loss})
            running = []
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    scores = torch.sigmoid(predict_logits(model, x_val, device).double()).numpy()
    threshold = best_threshold(y_val, scores)
    info = {"seed": seed, "seuil": threshold, **compute_metrics(y_val, scores, threshold),
            "duree_s": time.perf_counter() - start,
            "ram_processus_gio": psutil.Process().memory_info().rss / 1024**3,
            "vram_pic_gio": torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0}
    return model, info, history, scores
