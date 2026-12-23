# Architecture

```mermaid
flowchart TD
    D[MVTec AD hazelnut] --> P[Partitions figées : train, validation, test]
    P -->|train seulement| G1[Diffusion : inpainting Stable Diffusion 1.5]
    P -->|train seulement| G2[VAE conditionnel]
    G1 --> S[Images synthétiques et contrôles]
    G2 --> S
    P -->|train| M[Détecteur ResNet18]
    S -->|scénarios avec synthétiques| M
    P -->|validation : seuil et meilleur état| M
    P -->|test réel| E[Évaluation : métriques et intervalles]
    M --> E
    E --> J[resultats_finaux.json]
    J --> A[Assistant : constats calculés, synthèse optionnelle, contrôle]
    A --> H{Validation humaine}
    H --> R[Rapport signé]
    U[Image envoyée] --> APP[Application Gradio]
    M -->|poids| APP
    J --> APP
    R --> APP
    APP --> X[Avis, décision humaine, export]
```

## Justification des choix

| Choix | Raison |
|---|---|
| Partitions écrites avant toute génération | empêcher que le test influence les images synthétiques |
| Inpainting | modifier une zone et conserver le reste de la noisette, sans réentraîner un grand modèle |
| VAE comme seconde famille | entraînement court sur le GPU gratuit ; un GAN aurait été plus instable avec 4 défauts sources |
| Contrôles (zones saines régénérées) | éviter que le détecteur confonde trace de génération et défaut |
| ResNet18 préentraîné | léger, utilisable sur CPU dans l'application |
| Constats calculés par le code | chiffres traçables, indépendants du modèle de langage |
| Trois graines et avis humain | rendre visible le désaccord entre modèles |
