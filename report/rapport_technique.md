# Rapport technique - GenAI Quality Lab

Yohann Bogaert, mini-projet d'IA générative.

## 1. Problématique

Une ligne de production dispose de nombreuses images conformes et de peu d'exemples de défauts.
Question : **enrichir l'entraînement avec des défauts synthétiques améliore-t-il la détection sur des images
réelles inédites ?**

Contraintes métier supposées : un défaut manqué coûte plus qu'une fausse alerte, une personne garde la
décision, et le matériel reste modeste (GPU gratuit pour l'entraînement, CPU pour l'application).

## 2. Données

MVTec AD, catégorie noisette : 391 images normales d'entraînement officiel, 40 normales et 70 défauts de
test officiel (fissures, coupures, trous, marquages). Le train officiel ne contient aucun défaut : une partie
des défauts officiels de test sert donc au développement. **Les scores ne sont pas comparables au benchmark.**

| Partition | Normales | Fissures | Coupures | Trous | Marquages |
|---|---|---|---|---|---|
| Entraînement | 331 | 5 | 5 | 5 | 5 |
| Validation | 60 | 4 | 4 | 4 | 3 |
| Test | 40 | 9 | 8 | 9 | 9 |

Les partitions (graine 42) sont figées avant toute génération, avec une empreinte SHA-256 par image.

## 3. Méthodes

### Détecteur

ResNet18 préentraîné, images 256 x 256, 300 itérations, lots équilibrés de 32, AdamW (1e-4). L'état retenu
minimise la perte de validation et le seuil maximise le F1 de validation. Trois graines.

### Choix du nombre de défauts réels (sur la validation)

| Défauts réels par type | AUROC | Rappel | Précision | F1 |
|---|---|---|---|---|
| 1 | 0,995 | 0,956 | 0,936 | 0,946 |
| 2 | 1,000 | 1,000 | 1,000 | 1,000 |
| 5 | 1,000 | 1,000 | 1,000 | 1,000 |

Avec 2 défauts ou plus la validation est au plafond : **1 défaut par type** a été retenu.

### Génération

Un défaut réel d'entraînement est collé sur une noisette saine, puis la zone est régénérée. Chaque lot
contient 100 défauts et 100 contrôles (zones saines régénérées), avec le même plan de placement pour les
deux générateurs.

- **Diffusion** : inpainting Stable Diffusion 1.5, sans réentraînement, 30 étapes, force 0,4, guidage 7,5.
- **VAE conditionnel** : patchs 128 x 128 avec masque, 3200 patchs, 6000 itérations, latent 64 ; tirage dans
  une gaussienne ajustée par classe. Le tirage selon la loi a priori donnait des patchs sans défaut.

### Effet de la graine, des étapes et de la force (diffusion, moyennes)

| Réglage | Valeur | LPIPS avec la normale | LPIPS avec le collage | Durée (s) |
|---|---|---|---|---|
| Graine | 0 / 1 / 2 | 0,079 / 0,090 / 0,080 | 0,081 / 0,065 / 0,074 | 2,7 à 2,9 |
| Étapes | 10 / 30 / 50 | 0,086 / 0,079 / 0,078 | 0,072 / 0,081 / 0,084 | 1,33 / 2,73 / 4,53 |
| Force | 0,4 / 0,6 / 0,9 | 0,102 / 0,079 / 0,036 | 0,040 / 0,081 / 0,112 | 2,21 / 2,73 / 4,41 |

À l'oeil, une force de 0,6 efface des coupures et 0,9 efface presque tous les défauts : **0,4** a été retenu.

![Effet de la force](../results/diffusion_effet_strength.png)

### Effet des réglages du VAE

L'aire relative est le rapport entre la surface du défaut généré et celle d'un défaut réel.

| Réglage | Valeurs | Aire relative |
|---|---|---|
| Itérations | 1000 / 3000 / 6000 | 1,08 / 0,99 / 0,94 |
| Graine | 0 / 1 / 2 | 0,94 / 0,92 / 0,77 |
| Température | 0,5 / 1,0 / 1,5 | 0,67 / 0,94 / 1,25 |

![Échantillons du VAE](../results/vae_echantillons.png)

## 4. Qualité et diversité des images synthétiques

- **Diffusion** : textures réalistes, mais halo rougeâtre et défauts fins parfois effacés.
- **VAE** : images floues, formes perdues (les coupures deviennent des taches) et types confondus.
- **Diversité** (LPIPS moyen entre graines) : 0,052 pour la diffusion, mesuré à la force 0,6 de l'étude, et
  0,082 pour le VAE. Les deux valeurs ne sont pas strictement comparables, et une variabilité plus grande
  ne signifie pas une meilleure qualité.
- Tous les défauts dérivent de **4 défauts réels sources**.

Examen visuel : 9 défauts sur 100 notés ratés pour la diffusion (8 coupures, 1 trou), 14 sur 100 pour le
VAE (5 fissures, 9 coupures). **Les deux examens n'ont pas suivi un critère identique** : la règle
« défaut visible » a été appliquée à la diffusion, la liste du VAE date d'avant cette règle.

Un détecteur entraîné sur le réel seul, appliqué aux images synthétiques :

| Lot | Mesure | Fissures | Coupures | Trous | Marquages |
|---|---|---|---|---|---|
| Diffusion | défauts reconnus | 100 % | 32 % | 88 % | 100 % |
| Diffusion | contrôles signalés | 7 % | 8 % | 3 % | 0 % |
| VAE | défauts reconnus | 100 % | 37 % | 85 % | 88 % |
| VAE | contrôles signalés | 64 % | 17 % | 37 % | 12 % |

Les contrôles du VAE ressemblent souvent à des défauts : ce lot donne au détecteur un signal contradictoire.

## 5. Résultats sur le test réel (moyenne de 3 graines)

| Scénario | AUROC | Rappel | Précision | F1 | Fausses alertes |
|---|---|---|---|---|---|
| Réel seul | 0,9993 | 0,9905 | 0,9467 | 0,9678 | 5,0 % |
| Réel + diffusion | 0,9964 | 0,9524 | 0,9545 | 0,9525 | 4,2 % |
| Réel + VAE | 0,9907 | 0,9524 | 0,9263 | 0,9388 | 6,7 % |
| Réel + diffusion sans échecs (secondaire) | 0,9988 | 1,0000 | 0,9820 | 0,9907 | 1,7 % |
| Réel + VAE sans échecs (secondaire) | 0,9957 | 0,9714 | 0,9627 | 0,9667 | 3,3 % |

Écarts avec « réel seul », intervalles à 95 % (bootstrap apparié stratifié, 2000 tirages) :

| Scénario | AUROC | Rappel | F1 |
|---|---|---|---|
| Diffusion | [-0,0114 ; 0,0019] | [-0,1143 ; 0,0095] | [-0,0637 ; 0,0256] |
| VAE | [-0,0231 ; -0,0002] | [-0,1048 ; 0,0095] | [-0,0803 ; 0,0170] |

![Écarts et intervalles](../results/test_differences.png)

- Aucun scénario principal n'améliore de façon démontrée la détection.
- La baisse d'AUROC avec le VAE exclut zéro de justesse, et seulement après un réentraînement : **elle n'est
  pas robuste**.
- La variation entre graines est du même ordre que les écarts entre scénarios, ou plus grande (F1 de
  « réel seul » entre 0,944 et 1,000).
- Rappel des coupures : 0,96 (réel seul), 0,88 (diffusion), 1,00 (diffusion sans échecs). Des défauts
  effacés étiquetés « défaut » pourraient l'expliquer, sans que ce soit démontré.

### Échecs

![Erreurs les plus fréquentes](../results/test_erreurs.png)

La liste complète est dans `results/test_erreurs.csv`, avec des fausses alertes répétées sur les mêmes
noisettes saines et des défauts manqués sur des coupures et des fissures.

### Ouvertures du test

Le test a été **ouvert deux fois**. Entre les deux, la liste des échecs de la diffusion a été révisée et le
scénario VAE a été réentraîné. Le protocole et les réglages n'ont pas changé. Une révision faite après avoir
vu le test affaiblit les résultats secondaires. Le gain de précision de la diffusion sans échecs, significatif
à la première ouverture, ne l'est plus à la seconde (+0,0353, intervalle contenant zéro).

## 6. Assistant textuel

Le code calcule les constats chiffrés et la conclusion par des règles fixes. Qwen2.5-1.5B-Instruct proposait
une synthèse, contrôlée automatiquement (constats cités, chiffres, noms de scénarios) puis relue.

- Premier essai : aucune citation, et plusieurs affirmations fausses.
- Deuxième essai (citations ajoutées par le code) : erreurs d'interprétation des intervalles. Une phrase
  aux chiffres exacts mais au sens faux a passé le contrôle automatique.

**Aucune phrase du modèle n'a été retenue.** Le contrôle des chiffres ne remplace pas la relecture humaine.

## 7. Ressources consommées (Colab, Tesla T4, 14,56 Gio de VRAM, 12,67 Gio de RAM)

| Étape | Durée | Pic de VRAM |
|---|---|---|
| Entraînement d'un détecteur | environ 80 s | 1,15 Gio |
| Génération par diffusion | environ 2,3 s par image | 4,03 Gio |
| Entraînement du VAE | 551 s | 1,27 Gio |
| Génération par VAE | environ 0,05 s par image | non relevé |

RAM du processus pendant l'entraînement du détecteur de référence : environ 1,6 Gio. La RAM des étapes de
génération et le temps d'inférence de l'application sur CPU n'ont pas été mesurés.

## 8. Biais, limites et risques de fuite

- Une seule catégorie, des photos prises dans des conditions contrôlées : pas de garantie ailleurs.
- Test de 75 images : un effet faible ne peut être ni démontré ni exclu. Effet plafond.
- Nombreux intervalles sans correction de multiplicité.
- L'examen visuel est manuel, subjectif et fait par une seule personne.
- **Fuite** : la génération n'utilise que la partition d'entraînement et le test est verrouillé. L'empreinte
  SHA-256 ne détecte que les copies exactes : une même noisette photographiée deux fois pourrait se trouver
  dans deux partitions.
- Les modèles préentraînés (ImageNet, Stable Diffusion) apportent leurs propres biais.
- Dans l'application, l'accord des trois modèles n'a pas été évalué comme règle de décision, et les images
  hors domaine ne sont détectées que par des contrôles simples.

## 9. Recommandations

1. Dans ces conditions, **ne pas investir dans la génération** : un détecteur préentraîné avec quelques
   défauts réels fait aussi bien, pour un coût bien plus faible.
2. Réévaluer sur un problème plus difficile (autre catégorie, images moins contrôlées) et un test plus grand.
3. Fixer le critère d'examen visuel par écrit avant de regarder les images, idéalement avec deux relecteurs.
4. Améliorer d'abord les défauts fins (coupures) avant tout nouvel essai avec la diffusion.
5. Garder une validation humaine pour les décisions et pour tout texte produit par un modèle de langage.

## 10. Application

Exemple de fonctionnement sur `train/good/234.png`, une image **de la partition d'entraînement** : ces
captures illustrent l'interface et ne constituent pas une évaluation.

![Envoi d'une image](captures/application_image.png)

![Avis des trois modèles et validation humaine](captures/application_resultat.png)
