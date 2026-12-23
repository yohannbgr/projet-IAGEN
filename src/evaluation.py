# Métriques rapides et bootstrap apparié pour comparer des scénarios sur le même test.
import numpy as np
import pandas as pd
from scipy.stats import rankdata

METRICS = ["auroc", "precision", "rappel", "f1"]


def fast_metrics(y, scores, threshold):
    positive = y == 1
    n1, n0 = positive.sum(), (~positive).sum()
    ranks = rankdata(scores)
    auroc = (ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    pred = scores >= threshold
    tp, fp, fn = (pred & positive).sum(), (pred & ~positive).sum(), (~pred & positive).sum()
    return {"auroc": auroc,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "rappel": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0}


def seed_average(y, items):
    # items : liste de (scores, seuil), une par graine.
    return {m: float(np.mean([fast_metrics(y, s, t)[m] for s, t in items])) for m in METRICS}


def paired_bootstrap(y, runs, n_boot=2000, seed=0):
    # Rééchantillonnage stratifié des images, identique pour tous les scénarios.
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = []
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(positive, len(positive)), rng.choice(negative, len(negative))])
        for name, items in runs.items():
            rows.append({"tirage": b, "scenario": name,
                         **seed_average(y[idx], [(s[idx], t) for s, t in items])})
    return pd.DataFrame(rows)


def summarize(point, boot, baseline):
    rows = []
    base = boot[boot.scenario == baseline].set_index("tirage")
    for name in point:
        current = boot[boot.scenario == name].set_index("tirage")
        for m in METRICS:
            diff = current[m] - base[m]
            rows.append({"scenario": name, "metrique": m, "valeur": point[name][m],
                         "ic_bas": current[m].quantile(0.025), "ic_haut": current[m].quantile(0.975),
                         "difference": point[name][m] - point[baseline][m],
                         "diff_ic_bas": diff.quantile(0.025), "diff_ic_haut": diff.quantile(0.975)})
    return pd.DataFrame(rows)
