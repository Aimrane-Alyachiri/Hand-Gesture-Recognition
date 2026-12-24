import argparse
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from features import GESTURES, PARTICIPANTS, HOG, extract, read_mask

CONFIGS = {"M1": "pixels", "M2": "pixels", "M3": "hog", "M4": "hog"}
FINAL = "M4"


def dataset():
    root = Path("dataset")
    groups = {(person, label): [] for person in PARTICIPANTS for label in GESTURES}
    for path in sorted(root.rglob("*.png")):
        parts = path.relative_to(root).parts
        if len(parts) != 3 or not parts[0].startswith("participant_"):
            raise ValueError(path)
        key = parts[0].removeprefix("participant_"), parts[1]
        match = re.fullmatch(r"session_([0-9]+)_.+\.png", path.name)
        if key not in groups or not match:
            raise ValueError(f"Classe ou session inconnue : {path}")
        groups[key].append((path, int(match[1])))
    records = []
    ready = True
    for (person, label), entries in groups.items():
        sessions = {session for _, session in entries}
        valid = len(entries) >= 50 and len(sessions) >= 2
        print(person, label.ljust(12), len(entries), sorted(sessions), "OK" if valid else "Incomplet")
        ready &= valid
        records.extend((read_mask(path), person, label) for path, _ in entries)
    if not ready:
        raise SystemExit("Collecte incomplète. Prévoir 50 images sur deux sessions par geste et personne.")
    images, people, labels = zip(*records)
    return np.stack(images), np.array(people), np.array(labels)


def train(images, people, labels):
    matrices = {kind: np.stack([extract(image, kind) for image in images])
                for kind in ("pixels", "hog")}
    training = np.isin(people, ["01", "02"])
    print("Pixels", matrices["pixels"].shape, "HOG", matrices["hog"].shape,
          "Entraînement", training.sum(), "Test", (~training).sum())
    Path("models").mkdir(exist_ok=True)
    for name, kind in CONFIGS.items():
        model = (KNeighborsClassifier(n_neighbors=5, algorithm="brute")
                 if name in ("M1", "M3") else SVC(kernel="rbf", C=10, gamma="scale"))
        model.fit(matrices[kind][training], labels[training])
        joblib.dump(dict(model=model, kind=kind, params=HOG if kind == "hog" else {}),
                    f"models/{name}.joblib")
    np.savez_compressed("models/test.npz", images=images[~training], labels=labels[~training])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    samples = dataset()
    if not options.check:
        train(*samples)
