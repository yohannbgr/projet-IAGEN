"""Tests de la logique de l'application, avec des poids aléatoires (aucun fichier lourd requis)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import inference

results = inference.load_results(inference.RESULTS_PATH)


def expect_error(path):
    try:
        inference.read_image(path)
    except inference.InputError:
        return
    raise AssertionError(f"erreur attendue pour {path}")


with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    good = tmp / "noisette.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 80, (300, 300, 3), dtype=np.uint8)).save(good)
    (tmp / "faux.png").write_text("pas une image")
    (tmp / "notes.txt").write_text("texte")
    Image.new("RGB", (10, 10)).save(tmp / "petite.png")
    for bad in (None, tmp / "faux.png", tmp / "notes.txt", tmp / "petite.png", tmp / "absente.png"):
        expect_error(bad)

    assert inference.available_scenarios(results, tmp) == []
    for seed in results["graines"]:
        torch.save(inference.build_model(pretrained=False).state_dict(), tmp / f"reel_seul_seed{seed}.pt")
    assert inference.available_scenarios(results, tmp) == ["reel_seul"]
    models = inference.load_models(results, "reel_seul", tmp)
    analysis = inference.analyse(good, models, results, "reel_seul")
    assert len(analysis["essais"]) == 3
    assert "BROUILLON" in inference.image_report(analysis)
    assert "BROUILLON" in inference.image_report(analysis, "Conforme", "  ")
    assert "Validé par Test" in inference.image_report(analysis, "Conforme", "Test")

    (tmp / "reel_seul_seed0.pt").write_text("corrompu")
    try:
        inference.load_models(results, "reel_seul", tmp)
    except inference.InputError:
        pass
    else:
        raise AssertionError("poids corrompus non signalés")

print("Tous les tests passent.")
