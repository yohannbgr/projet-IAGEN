# Lancer l'application (Ubuntu, sans GPU)

1. Décompresser le dossier.
2. Depuis Drive, copier dans `data/modeles/` les fichiers
   `reel_seul_seed0.pt`, `reel_seul_seed1.pt` et `reel_seul_seed2.pt`.
   Les autres scénarios apparaissent dans la liste si leurs trois fichiers sont présents.
3. Copier `results/rapport_resultats.md` (rapport signé) dans `results/`. Sans lui,
   l'application affiche un brouillon reconstruit depuis `resultats_finaux.json`.
4. Dans un terminal, à la racine du dossier :

```
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt
python app/app.py
```

5. Ouvrir l'adresse affichée (http://127.0.0.1:7860).

Test : `python tests/test_app.py`
