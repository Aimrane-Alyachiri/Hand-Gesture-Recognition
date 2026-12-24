import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path("results")


def table(path):
    if not path.exists():
        return "À mesurer."
    with path.open(encoding="utf-8") as source:
        header, *rows = csv.reader(source)
    return "\n".join(" | ".join(row) for row in [header, ["---"] * len(header), *rows])


def summary():
    trials = ROOT / "trials.csv"
    if not trials.exists():
        return "Aucun essai enregistré."
    groups = defaultdict(list)
    with trials.open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            groups[row["participant"], row["condition"]].append(int(row["correct"]))
    return "\n".join(f"- Participant {person}, {condition} — {sum(values)}/{len(values)} réussis"
                     for (person, condition), values in groups.items())


def report():
    ROOT.mkdir(exist_ok=True)
    figures = "\n\n".join(f"![{path.stem}]({path.relative_to(ROOT).as_posix()})"
                            for path in sorted(ROOT.glob("*.png")) + sorted(ROOT.glob("captures/*.png")))
    draft = f"""# Reconnaissance de gestes de la main en temps réel

Équipe — [noms et prénoms des 2 ou 3 membres]

Code — [URL Git] · Données et modèles — [lien privé]

## Acquisition et traitement

[Décrire les volontaires, le consentement, le matériel, les sessions et les effectifs réels.]

La caméra fournit une vue miroir de 640 × 480. Le programme extrait une région déplaçable de
300 * 300, la convertit en gris et applique un flou gaussien identique à celui du fond vide.
Le seuillage de la différence absolue isole les changements. Une ouverture réduit les parasites,
puis une fermeture comble les petits trous. Le plus grand contour externe dépassant le seuil
d’aire est rempli s’il ne touche ni le haut ni les côtés du cadre. Sans contour admissible, aucune prédiction n’est effectuée.
Le recadrage conserve les proportions et le redimensionnement au plus proche voisin
préserve les valeurs binaires. Des marges noires centrent la silhouette sur 64 × 64.

[Comparer les seuils 15, 30 et 50 et les noyaux 3 et 5 sur les participants 01 et 02.
Indiquer le réglage retenu, l’aire minimale et les défauts observés.]

## Protocole et résultats

Les participants 01 et 02 servent à l’apprentissage. Le participant 03 est réservé au test.
Les pixels divisés par 255 donnent 4 096 valeurs. HOG utilise 9 orientations, des cellules
de 8 × 8 et des blocs de 2 × 2 normalisés par L2-Hys, soit 7 × 7 × 4 × 9 = 1 764 valeurs.
Chaque représentation alimente un k-NN à 5 voisins et un SVM RBF avec C = 10 et gamma scale.
M4 est fixé avant le test. Le chronométrage inclut le descripteur et la prédiction unitaire
après échauffement, sur un thread. Les moyennes macro donnent le même poids à chaque geste.

{table(ROOT / "metrics.csv")}

[Comparer M1 à M3 et M2 à M4 pour le descripteur, puis M1 à M2 et M3 à M4 pour le classificateur.
Quantifier les confusions principales et expliquer quelques erreurs avec les silhouettes.]

## Essais en direct

Une majorité de trois voix sur cinq déclenche une action lors du changement de classe.
Le retrait de la main réinitialise le vote. Les échecs de segmentation comptent dans les essais.

{summary()}

{table(ROOT / "trials.csv")}

[Commenter le débit moyen, les essais connus et inconnus et les conditions difficiles.
Examiner les ombres, le mouvement du fond, les doigts fusionnés et les gestes hors vocabulaire.]

## Illustrations

{figures or "Ajouter les captures des étapes, des cinq gestes et de l’absence de main."}
"""
    (ROOT / "brouillon.md").write_text(draft, encoding="utf-8")


if __name__ == "__main__":
    report()
