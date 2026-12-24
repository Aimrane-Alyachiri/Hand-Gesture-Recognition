# Geste Lab

Application locale de reconnaissance de cinq gestes par vision classique. Les deux modes
partagent la segmentation de `preprocessing.py` et le tableau de bord de `camera.py`.
La collecte et la démo fonctionnent dès l’installation. Le diaporama de `app.py` utilise le modèle final.

## Test rapide sans jeu de données

Depuis le dossier du projet, lancer `python demo.py`. Si un module manque, suivre l’installation ci-dessous.

1. Cliquer dans la fenêtre. Taper **R** pour déplacer le cadre au centre, à gauche ou à droite.
   Mettre le visage et le corps hors du cadre. Attendre que l’exposition se stabilise.
2. Devant un fond vide, taper **B**. Attendre « Aucune main ». Recalibrer après chaque déplacement.
3. Suivre le geste affiché en bas. Vérifier que le panneau 06 montre uniquement la main blanche.
   Laisser de la marge en haut et sur les côtés. Le poignet peut sortir en bas.
4. Presser puis relâcher **Espace** trois fois par geste en changeant légèrement l’angle entre les prises.
   Suivre l’ordre poing, index, deux doigts, main ouverte, pouce levé. Vérifier le compteur après chaque prise.
5. Après 15 exemples, le SVM apprend en mémoire et le diaporama s’ouvre automatiquement.
   Retirer la main entre les gestes. Pour vérifier le vote, garder deux doigts levés deux secondes.
   Une seule fiche doit avancer. Retirer la main et répéter pour avancer encore.
6. Lever l’index pour sélectionner, puis le pouce pour valider. Vérifier que le compteur passe à 1/5.
   Ouvrir la main, attendre six secondes et vérifier le changement de fiche.
   Fermer le poing puis attendre six secondes pour vérifier la pause.
7. **N** relance l’apprentissage et **Q** quitte. Les exemples disparaissent à la fermeture.
   Seule une capture volontaire avec **C** écrit une image. La démo ne produit aucun score officiel.

Le programme détecte le plus grand changement par rapport au fond. Un visage ou une ombre
peut donc remplacer la main. Si le contour suit la tête, changer de côté avec **R**, se décaler
puis taper **B** sans main. Si le contour touche le haut ou un côté, reculer la main.
Si la webcam est indisponible, fermer les autres applications vidéo, vérifier les autorisations
Windows pour les applications de bureau et essayer `python demo.py --camera 1` pour une autre caméra.

## Installation sous Windows

Ouvrir PowerShell dans le dossier du projet. Python 3.13 a servi aux essais.
Si les dépendances sont déjà installées, passer directement à la collecte.
Pour isoler le projet dans un environnement virtuel, exécuter les commandes suivantes.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si PowerShell bloque l’activation, remplacer `python` par `.\.venv\Scripts\python.exe`
dans les commandes suivantes, y compris pour l’installation.

## 1. Calibrer et collecter

```powershell
python collect_data.py --participant 01 --session 1
```

1. Fixer la caméra devant un fond uni contrasté. Si nécessaire, ajouter `--camera 1`.
2. Vider le rectangle, donner le focus à la fenêtre et taper **b** en minuscule.
   Refaire cette opération après tout déplacement de la caméra ou changement du fond.
3. Choisir le geste avec les chiffres de la rangée supérieure ou du pavé numérique.
   Sur AZERTY, utiliser Maj pour produire les chiffres si nécessaire.
4. Placer une seule main dans le cadre, poignet visible et avant-bras presque absent.
   Examiner les six vues. Le panneau 06 doit présenter une main blanche entière sur fond noir.
5. Appuyer sur **Espace** pour chaque bonne silhouette. Varier légèrement l’angle, la distance
   et la position. Le programme rejette les masques uniformes et ceux dont moins de 1 %
   des pixels diffèrent d’une image déjà conservée pour cette personne et ce geste.
   Contrôler visuellement les dossiers et écarter les erreurs de segmentation ou de classe.
6. Taper **c** pour une capture du tableau de bord et **q** pour quitter.

| Touche | Dossier | Pose | Action dans le diaporama |
|---|---|---|---|
| 1 | fist | Poing fermé | Pause |
| 2 | one_finger | Index levé | Sélectionner la fiche affichée |
| 3 | two_fingers | Index et majeur levés | Fiche suivante |
| 4 | open_hand | Main ouverte, doigts écartés | Lecture automatique toutes les 5 secondes |
| 5 | thumbs_up | Pouce levé | Valider la fiche sélectionnée |

Prévoir **25 images par geste et par session** pour deux séances distinctes.
Relancer avec `--session 2`, puis répéter les deux séances pour `--participant 02`
et `--participant 03`. Obtenir au minimum 750 images de trois volontaires consentants.
Exemple de chemin généré par la collecte
`dataset/participant_01/fist/session_01_20261221_100000_123456.png`.

### Comparaison des réglages

```powershell
python collect_data.py --participant 01 --session 1 --threshold 30 --blur 5 --kernel 3 --area 2500
```

Avant de constituer le jeu définitif, faire des captures avec **c** sans enregistrer de PNG
d’apprentissage. Sur 01 ou 02, conserver la même scène et modifier un seul facteur à la fois.
Comparer les seuils 15, 30 et 50, les flous 3 et 5 et les noyaux morphologiques 3 et 5.
Noter les zones de fond retenues, les doigts perdus et les espaces refermés.
Augmenter le seuil si le bruit domine, le réduire si la silhouette est trouée.
Le seuil d’aire est en pixels carrés dans la ROI de 300 × 300.
Réutiliser les mêmes options retenues pour la collecte et `app.py`. Le participant 03
reste indépendant de tout réglage. Les captures peuvent contenir un visage ou le décor.

## 2. Vérifier, apprendre et évaluer

```powershell
python train.py --check
python train.py
python evaluate.py
```

Le contrôle vérifie les chemins, la taille 64 × 64, les valeurs binaires, les effectifs
et la présence de deux sessions par geste et par participant. La vérification du geste
réel reste visuelle. Chaque ligne des matrices pixels et HOG provient du même fichier.
Les modèles de `models/` utilisent uniquement 01 et 02. Le fichier privé `models/test.npz`
fige les silhouettes de 03 pour les quatre mesures. Après modification des données,
relancer l’apprentissage et l’évaluation. Charger uniquement des fichiers joblib de confiance.

| Modèle | Caractéristiques | Classificateur |
|---|---|---|
| M1 | 4 096 pixels | k-NN, k = 5 |
| M2 | 4 096 pixels | SVM RBF |
| M3 | 1 764 valeurs HOG | k-NN, k = 5 |
| M4 fixé à l’avance | 1 764 valeurs HOG | SVM RBF |

`features.py` définit les descripteurs. Les deux SVM utilisent C = 10 et gamma scale.
`results/metrics.csv` donne les scores entre 0 et 1 et la durée moyenne par image,
hors segmentation. `confusion.png` présente les classes réelles en lignes,
`hog.png` illustre chaque geste et `errors.png` donne jusqu’à quatre erreurs par modèle.
Ces scores portent sur des silhouettes retenues. Mesurer séparément le système complet.

## 3. Piloter les fiches de vision artificielle

```powershell
python app.py --participant 01 --condition normal
python app.py --participant 03 --condition rotation
```

Calibrer avec **b**, maintenir un geste jusqu’à sa confirmation puis retirer la main
pour répéter la commande. Cinq prédictions sont nécessaires, dont trois identiques.
Un objet mobile suffisamment grand peut être pris pour une main. Le classificateur
attribue toujours une des cinq classes à une silhouette détectée.

Pour chaque personne (01 connue et 03 inconnue), répéter au moins trois fois chaque pose
et l’absence de main dans chaque condition parmi `normal`, `rotation`, `distance`,
`lumiere` et `fond` (nouveau fond recalibré). Définir une durée fixe, par exemple
deux secondes, puis taper **1 à 5** pour le geste **attendu** ou **0** pour l’absence.
Enregistrer aussi les échecs sans attendre une correction. Les touches consignent
le résultat affiché dans `results/trials.csv`. Le FPS est la moyenne cumulée depuis
le démarrage du flux. Utiliser la dernière ligne de chaque exécution pour son bilan.
Capturer les cinq reconnaissances et l’absence avec **c**.

## 4. Préparer le rapport

```powershell
python rapport.py
```

Le script régénère `results/brouillon.md` avec les résultats et toutes les captures.
Copier ce fichier sous un autre nom dans le même dossier avant de le compléter.
Trier les captures, remplir les passages entre crochets, ajouter les noms et les liens,
puis vérifier les images dans le document exporté. Partager le code via Git et garder
données, modèles et captures en accès privé. Chaque membre dépose individuellement
le même rapport technique. Aucun résultat réel n’est fourni avant la collecte.
