# Rapport : apport des images synthétiques à la détection de défauts

**Statut : Validé par Yohann Bogaert le 2026-12-23**

**Question** : Les données synthétiques améliorent-elles la détection sur des images réelles inédites ?

## Protocole

- [C01] Catégorie étudiée : hazelnut. Le test réel contient 35 images avec défaut et 40 images normales.
- [C02] Défauts réels d'entraînement par type : 1.
- [C03] Détecteur : ResNet18, 300 itérations, images de 256 pixels, 3 graines.
- [C04] Lot synthétique diffusion : 100 défauts et 100 contrôles, dont 9 défauts notés ratés à l'examen visuel.
- [C05] Lot synthétique vae : 100 défauts et 100 contrôles, dont 14 défauts notés ratés à l'examen visuel.
- [C06] Nombre d'ouvertures du test : 2.

## Conclusion (règles fixes)

- reel_diffusion : aucune différence démontrée avec reel_seul.
- reel_vae : baisse (AUROC), intervalle excluant zéro.
- reel_vae : aucune amélioration démontrée.

## Résultats principaux

- [C07] Scénario reel_seul (moyenne des graines) : AUROC 0,9993, rappel 0,9905, précision 0,9467, F1 0,9678, fausses alertes 5,0 %.
- [C08] Scénario reel_seul : le F1 varie de 0,9444 à 1,0000 selon la graine.
- [C09] Scénario reel_diffusion (moyenne des graines) : AUROC 0,9964, rappel 0,9524, précision 0,9545, F1 0,9525, fausses alertes 4,2 %.
- [C10] Scénario reel_diffusion : le F1 varie de 0,9444 à 0,9577 selon la graine.
- [C11] Scénario reel_diffusion contre reel_seul, AUROC : différence -0,0029, intervalle à 95 % [-0,0114 ; 0,0019], qui contient zéro.
- [C12] Scénario reel_diffusion contre reel_seul, rappel : différence -0,0381, intervalle à 95 % [-0,1143 ; 0,0095], qui contient zéro.
- [C13] Scénario reel_diffusion contre reel_seul, précision : différence 0,0078, intervalle à 95 % [-0,0448 ; 0,0598], qui contient zéro.
- [C14] Scénario reel_diffusion contre reel_seul, F1 : différence -0,0153, intervalle à 95 % [-0,0637 ; 0,0256], qui contient zéro.
- [C15] Scénario reel_vae (moyenne des graines) : AUROC 0,9907, rappel 0,9524, précision 0,9263, F1 0,9388, fausses alertes 6,7 %.
- [C16] Scénario reel_vae : le F1 varie de 0,9167 à 0,9722 selon la graine.
- [C17] Scénario reel_vae contre reel_seul, AUROC : différence -0,0086, intervalle à 95 % [-0,0231 ; -0,0002], qui exclut zéro.
- [C18] Scénario reel_vae contre reel_seul, rappel : différence -0,0381, intervalle à 95 % [-0,1048 ; 0,0095], qui contient zéro.
- [C19] Scénario reel_vae contre reel_seul, précision : différence -0,0203, intervalle à 95 % [-0,0887 ; 0,0443], qui contient zéro.
- [C20] Scénario reel_vae contre reel_seul, F1 : différence -0,0290, intervalle à 95 % [-0,0803 ; 0,0170], qui contient zéro.

## Résultats secondaires (exploratoires)

- [C21] Scénario reel_diffusion_sans_echecs (moyenne des graines) : AUROC 0,9988, rappel 1,0000, précision 0,9820, F1 0,9907, fausses alertes 1,7 %.
- [C22] Scénario reel_diffusion_sans_echecs : le F1 varie de 0,9722 à 1,0000 selon la graine.
- [C23] Scénario reel_diffusion_sans_echecs contre reel_seul, AUROC : différence -0,0005, intervalle à 95 % [-0,0041 ; 0,0024], qui contient zéro.
- [C24] Scénario reel_diffusion_sans_echecs contre reel_seul, rappel : différence 0,0095, intervalle à 95 % [0,0000 ; 0,0286], qui contient zéro.
- [C25] Scénario reel_diffusion_sans_echecs contre reel_seul, précision : différence 0,0353, intervalle à 95 % [-0,0078 ; 0,0783], qui contient zéro.
- [C26] Scénario reel_diffusion_sans_echecs contre reel_seul, F1 : différence 0,0230, intervalle à 95 % [0,0000 ; 0,0494], qui contient zéro.
- [C27] Scénario reel_vae_sans_echecs (moyenne des graines) : AUROC 0,9957, rappel 0,9714, précision 0,9627, F1 0,9667, fausses alertes 3,3 %.
- [C28] Scénario reel_vae_sans_echecs : le F1 varie de 0,9565 à 0,9722 selon la graine.
- [C29] Scénario reel_vae_sans_echecs contre reel_seul, AUROC : différence -0,0036, intervalle à 95 % [-0,0124 ; 0,0007], qui contient zéro.
- [C30] Scénario reel_vae_sans_echecs contre reel_seul, rappel : différence -0,0190, intervalle à 95 % [-0,0762 ; 0,0190], qui contient zéro.
- [C31] Scénario reel_vae_sans_echecs contre reel_seul, précision : différence 0,0160, intervalle à 95 % [-0,0273 ; 0,0612], qui contient zéro.
- [C32] Scénario reel_vae_sans_echecs contre reel_seul, F1 : différence -0,0011, intervalle à 95 % [-0,0362 ; 0,0313], qui contient zéro.

## Rappel par type de défaut

- [C33] Rappel par type pour reel_seul : fissures 1,00, coupures 0,96, trous 1,00, marquages 1,00.
- [C34] Rappel par type pour reel_diffusion : fissures 0,93, coupures 0,88, trous 1,00, marquages 1,00.
- [C35] Rappel par type pour reel_vae : fissures 0,89, coupures 0,92, trous 1,00, marquages 1,00.
- [C36] Rappel par type pour reel_diffusion_sans_echecs : fissures 1,00, coupures 1,00, trous 1,00, marquages 1,00.
- [C37] Rappel par type pour reel_vae_sans_echecs : fissures 0,93, coupures 0,96, trous 1,00, marquages 1,00.

## Diagnostic des images synthétiques

- [C38] Détecteur reel_seul appliqué au lot diffusion, controles signales : fissures 7,0 %, coupures 8,0 %, trous 3,0 %, marquages 0,0 %.
- [C39] Détecteur reel_seul appliqué au lot diffusion, defauts detectes : fissures 100,0 %, coupures 32,0 %, trous 88,0 %, marquages 100,0 %.
- [C40] Détecteur reel_seul appliqué au lot vae, controles signales : fissures 64,0 %, coupures 17,0 %, trous 37,0 %, marquages 12,0 %.
- [C41] Détecteur reel_seul appliqué au lot vae, defauts detectes : fissures 100,0 %, coupures 37,0 %, trous 85,0 %, marquages 88,0 %.

## Limites

- Les défauts de développement viennent du test officiel MVTec AD : les scores ne se comparent pas au benchmark.
- Une seule catégorie et un petit test : un effet faible ne peut être ni démontré ni exclu.
- De nombreux intervalles sont calculés sans correction de multiplicité.
- Un intervalle réduit à un point (aucune erreur observée) ne signifie pas une certitude.
- L'examen visuel des images synthétiques est manuel et subjectif.
- Les images synthétiques dérivent de très peu de défauts réels, leur diversité est limitée.
- Données MVTec AD sous licence CC BY-NC-SA 4.0 : usage non commercial.
- Note de l'auteur : Le test a été ouvert deux fois. Le scénario reel_vae a été réentraîné entre les deux : son écart d'AUROC, dont l'intervalle contenait zéro à la première ouverture, ne le contient plus à la seconde. Ce résultat n'est pas robuste.
- Note de l'auteur : Le gain de précision de reel_diffusion_sans_echecs, significatif à la première ouverture, ne l'est plus après correction de la liste des échecs (+0,0353, intervalle contenant zéro).
- Note de l'auteur : La synthèse par Qwen2.5-1.5B-Instruct a ete évaluée puis écartée : aucune phrase retenue après relecture (absence de citations au premier essai, erreurs de sens au second). Une phrase aux chiffres exacts mais au sens faux avait passé le controle automatique.
