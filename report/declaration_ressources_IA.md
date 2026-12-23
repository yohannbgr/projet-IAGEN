# Déclaration des ressources externes, du code réutilisé et des outils d'IA

## Données et modèles

| Ressource | Usage | Licence |
|---|---|---|
| MVTec AD, hazelnut (Bergmann et al., CVPR 2019) | données réelles | CC BY-NC-SA 4.0 |
| `stable-diffusion-v1-5/stable-diffusion-inpainting`, révision `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` | génération, sans réentraînement | CreativeML OpenRAIL-M |
| ResNet18, poids ImageNet de torchvision | point de départ du détecteur | BSD-3 (torchvision) |
| Qwen2.5-1.5B-Instruct | synthèse textuelle évaluée puis écartée | Apache 2.0 |
| LPIPS (Zhang et al., 2018) | mesure de distance perceptuelle | BSD-2 |

Bibliothèques : PyTorch, torchvision, diffusers, transformers, scikit-learn, NumPy, pandas, Pillow,
matplotlib, Gradio.

## Code réutilisé

Le notebook de départ du cours a été lu, sans reprise directe de son code.

## Outils d'IA

**Claude (Anthropic)** a été utilisé de façon importante :

- proposition du plan et du protocole expérimental ;
- écriture du code des notebooks, des modules, de l'application et des tests ;
- aide à l'interprétation des résultats et aux choix de réglages ;
- rédaction du README, du rapport technique, du schéma et de cette déclaration.

**Ce que j'ai fait** : exécution des expériences dans Google Colab, examen visuel des images synthétiques,
validation des réglages, relecture du rapport généré et lancement de l'application.

**Qwen2.5-1.5B-Instruct** a produit des textes qui ne sont pas repris dans les conclusions.
