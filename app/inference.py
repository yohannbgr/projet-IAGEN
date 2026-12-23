"""Logique de l'application, sans interface : contrôle de l'image, prédiction, export."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assistant import load_results                      # noqa: E402
from detector import build_model, predict_logits        # noqa: E402

MODEL_DIR = ROOT / "data" / "modeles"
RESULTS_PATH = ROOT / "results" / "resultats_finaux.json"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
MAX_BYTES = 20 * 1024 * 1024
MIN_SIDE = 64
MAX_PIXELS = 25_000_000


class InputError(ValueError):
    """Erreur à montrer telle quelle à l'utilisateur."""


def read_image(path):
    if not path:
        raise InputError("Aucune image fournie.")
    path = Path(path)
    if path.suffix.lower() not in EXTENSIONS:
        raise InputError(f"Format non pris en charge. Formats acceptés : {', '.join(sorted(EXTENSIONS))}.")
    if not path.is_file():
        raise InputError("Fichier introuvable.")
    if path.stat().st_size > MAX_BYTES:
        raise InputError("Fichier trop volumineux (20 Mo maximum).")
    try:
        with Image.open(path) as im:
            if im.width * im.height > MAX_PIXELS:
                raise InputError("Image trop grande (25 millions de pixels maximum).")
            image = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise InputError("Fichier illisible : image corrompue ou faux format.") from None
    if min(image.size) < MIN_SIDE:
        raise InputError(f"Image trop petite ({MIN_SIDE} pixels de côté minimum).")
    return image


def domain_warnings(image):
    """Contrôles simples. Ils ne garantissent pas que l'image montre une noisette."""
    warnings = []
    pixels = np.asarray(image.resize((256, 256)).convert("L"), dtype=float)
    border = np.concatenate([pixels[:12].ravel(), pixels[-12:].ravel(),
                             pixels[:, :12].ravel(), pixels[:, -12:].ravel()])
    if border.mean() > 90:
        warnings.append("Le fond est clair, alors que les images d'entraînement ont un fond sombre.")
    if pixels.std() < 8:
        warnings.append("L'image est presque uniforme.")
    width, height = image.size
    if max(width, height) / min(width, height) > 1.2:
        warnings.append("L'image n'est pas carrée : elle sera déformée par le redimensionnement.")
    return warnings


def available_scenarios(results, model_dir=None):
    """Scénarios dont les poids des trois graines sont présents."""
    model_dir = Path(model_dir or MODEL_DIR)
    names = results["scenarios_principaux"] + results["scenarios_secondaires"]
    return [s for s in names
            if all((model_dir / f"{s}_seed{k}.pt").is_file() for k in results["graines"])]


def thresholds(results, scenario):
    # Seuils choisis sur la validation au moment de l'entraînement.
    return {r["seed"]: r["seuil"] for r in results["test_par_graine"] if r["scenario"] == scenario}


def load_models(results, scenario, model_dir=None):
    model_dir = Path(model_dir or MODEL_DIR)
    models = {}
    for seed in results["graines"]:
        path = model_dir / f"{scenario}_seed{seed}.pt"
        if not path.is_file():
            raise InputError(f"Poids manquants : {path.name}. Les copier dans data/modeles/.")
        model = build_model(pretrained=False)
        try:
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        except Exception:
            raise InputError(f"Poids illisibles : {path.name}. Retélécharger le fichier.") from None
        models[seed] = model.eval()
    return models


def analyse(path, models, results, scenario):
    image = read_image(path)
    size = results["config_detecteur"]["image_size"]
    array = np.array(image.resize((size, size), Image.BICUBIC), dtype=np.uint8)[None]
    limits = thresholds(results, scenario)
    runs = []
    for seed, model in models.items():
        score = float(torch.sigmoid(predict_logits(model, array, "cpu").double())[0])
        runs.append({"graine": seed, "score": score, "seuil": limits[seed],
                     "decision": "défectueux" if score >= limits[seed] else "conforme"})
    defects = sum(r["decision"] == "défectueux" for r in runs)
    if defects == len(runs):
        verdict = "DÉFECTUEUX (les trois modèles sont d'accord)"
    elif defects == 0:
        verdict = "CONFORME (les trois modèles sont d'accord)"
    else:
        verdict = f"À VÉRIFIER ({defects} modèle(s) sur {len(runs)} signalent un défaut)"
    return {"fichier": Path(path).name, "scenario": scenario, "verdict": verdict, "essais": runs,
            "avertissements": domain_warnings(image), "image": image,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M")}


def image_report(analysis, decision="", reviewer="", comment=""):
    """Rapport Markdown d'une image. Brouillon tant qu'une personne n'a pas décidé et signé."""
    validated = bool(decision and reviewer and reviewer.strip())
    status = f"Validé par {reviewer.strip()}" if validated else "BROUILLON - non validé"
    lines = ["# Rapport d'inspection", "", f"**Statut : {status}**", "",
             f"- Image : {analysis['fichier']}",
             f"- Date de l'analyse : {analysis['date']}",
             f"- Modèle : ResNet18, scénario {analysis['scenario']}",
             f"- Avis automatique : {analysis['verdict']}",
             f"- Décision humaine : {decision or 'non renseignée'}",
             f"- Commentaire : {' '.join((comment or '').split()) or 'aucun'}", "",
             "| Graine | Score | Seuil | Décision |", "|---|---|---|---|"]
    lines += [f"| {r['graine']} | {r['score']:.4f} | {r['seuil']:.4f} | {r['decision']} |"
              for r in analysis["essais"]]
    lines += ["", "## Avertissements", ""]
    lines += [f"- {w}" for w in analysis["avertissements"]] or ["- Aucun avertissement automatique."]
    lines += ["", "## Limites", "",
              "- Le détecteur n'a appris que des noisettes photographiées dans les conditions de MVTec AD.",
              "- Le score n'est pas une probabilité calibrée : il se compare uniquement à son seuil.",
              "- L'accord des trois modèles n'a pas été évalué comme règle de décision.",
              "- Le défaut n'est ni localisé ni identifié.", ""]
    return "\n".join(lines)
