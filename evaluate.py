import csv
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

from features import GESTURES, HOG, extract
from train import CONFIGS

OUTPUT = Path("results")


def illustrations(images, labels, errors):
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))
    for column, label in enumerate(GESTURES):
        image = images[labels == label][0]
        visualization = hog(image, visualize=True, **HOG)[1]
        axes[0, column].set_title(label)
        for axis, data in zip(axes[:, column], [image, visualization]):
            axis.imshow(data, cmap="gray")
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUTPUT / "hog.png")
    plt.close(figure)
    figure, axes = plt.subplots(4, 4, figsize=(12, 11))
    for row, (name, predictions) in enumerate(errors.items()):
        indices = np.flatnonzero(labels != predictions)[:4]
        for axis in axes[row]:
            axis.axis("off")
        if not len(indices):
            axes[row, 0].set_title(f"{name} · Aucune erreur")
        for axis, index in zip(axes[row], indices):
            axis.imshow(images[index], cmap="gray")
            axis.set_title(f"{name} · {labels[index]} → {predictions[index]}", fontsize=9)
    figure.tight_layout()
    figure.savefig(OUTPUT / "errors.png")
    plt.close(figure)


def evaluate():
    required = [Path("models/test.npz"), *(Path(f"models/{name}.joblib") for name in CONFIGS)]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Fichiers manquants : " + ", ".join(missing)
                         + ". Terminez la collecte puis lancez python train.py.")
    OUTPUT.mkdir(exist_ok=True)
    with np.load("models/test.npz") as dataset:
        images, labels = dataset["images"], dataset["labels"]
    predictions = {}
    figure, axes = plt.subplots(2, 2, figsize=(13, 12))
    with (OUTPUT / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        header = ["Modèle", "Descripteur", "Méthode", "Accuracy", "Précision macro",
                  "Rappel macro", "F1 macro", "ms/image"]
        writer.writerow(header)
        print(*header)
        for axis, name in zip(axes.flat, CONFIGS):
            bundle = joblib.load(f"models/{name}.joblib")

            def predict(image):
                vector = extract(image, bundle["kind"], bundle["params"])
                return bundle["model"].predict(vector.reshape(1, -1))[0]

            with threadpool_limits(limits=1):
                predict(images[0])
                start = perf_counter()
                predicted = [predict(image) for image in images]
                duration = 1000 * (perf_counter() - start) / len(images)
            predictions[name] = np.array(predicted)
            scores = precision_recall_fscore_support(labels, predicted, average="macro",
                                                    zero_division=0)[:3]
            metrics = [accuracy_score(labels, predicted), *scores, duration]
            method = "k-NN" if name in ("M1", "M3") else "SVM"
            row = [name, bundle["kind"], method, *[f"{value:.4f}" for value in metrics]]
            writer.writerow(row)
            print(*row)
            ConfusionMatrixDisplay.from_predictions(labels, predicted, labels=GESTURES,
                ax=axis, cmap="Blues", colorbar=False, xticks_rotation=25)
            axis.set(title=name, xlabel="Prédiction", ylabel="Geste attendu")
    figure.tight_layout()
    figure.savefig(OUTPUT / "confusion.png")
    plt.close(figure)
    illustrations(images, labels, predictions)


if __name__ == "__main__":
    evaluate()
