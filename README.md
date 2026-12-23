# GenAI Quality Lab - détection de défauts sur des noisettes

Question : **des images synthétiques améliorent-elles la détection de défauts sur des images réelles inédites ?**

Réponse obtenue : **aucune amélioration démontrée**, avec 1 défaut réel par type à l'entraînement
(détails dans [le rapport technique](report/rapport_technique.md)).

## Contenu

| Dossier | Contenu |
|---|---|
| `notebooks/` | 01 partitions et référence, 02 diffusion, 03 VAE, 04 comparaison et test, 05 assistant |
| `src/` | modules écrits par les notebooks et réutilisés par l'application |
| `app/` | interface Gradio (`app.py`) et logique (`inference.py`) |
| `tests/` | tests de l'application |
| `results/` | partitions, mesures, figures, rapport signé, textes du modèle de langage |
| `report/` | rapport technique, architecture, déclaration des ressources et outils d'IA |

## Données

MVTec AD, catégorie `hazelnut` (https://www.mvtec.com/company/research/datasets/mvtec-ad), licence
CC BY-NC-SA 4.0, usage non commercial. Les images, les images synthétiques et les poids ne sont pas versionnés.

## Reproduire les expériences (Google Colab, GPU T4)

1. Créer `Mon Drive/genai_quality_lab/data/` et y déposer l'archive `hazelnut`.
2. Exécuter les notebooks **dans l'ordre**, de 01 à 05.
3. Notebooks 02 et 03 : la génération est arrêtée volontairement tant que `LANCER_GENERATION = False`.
   Réglages retenus : diffusion `STEPS = 30`, `STRENGTH = 0.4` ; VAE `TEMPERATURE = 1.0`.
4. Notebook 04 : le test reste fermé tant que `OUVRIR_TEST = False`, et toute réouverture est journalisée.

Graines : partitions 42 ; détecteur 0, 1, 2 ; VAE 0.
Un nouvel entraînement peut donner des résultats légèrement différents (constaté sur le scénario VAE).

## Lancer l'application (CPU)

Voir [LANCEMENT.md](LANCEMENT.md). Il faut les fichiers de poids `reel_seul_seed{0,1,2}.pt`
dans `data/modeles/`, produits par le notebook 04 et non fournis dans le dépôt.
