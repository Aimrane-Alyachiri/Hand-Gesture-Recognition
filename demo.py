import numpy as np
from sklearn.svm import SVC

from app import Viewer
from camera import arguments, run, title
from features import GESTURES, HOG, extract

POSES = ("Poing ferme", "Index leve", "Index et majeur leves", "Main ouverte", "Pouce leve")
REPEATS = 3


class Demo(Viewer):
    hint = "N  Recommencer la demo"

    def __init__(self, args):
        super().__init__(None, args)
        self.name = "DEMO / APPRENTISSAGE"
        self.notice = ""
        self.samples = []
        self.status = "Aucune main"

    def update(self, image):
        if self.bundle is not None:
            super().update(image)
        else:
            self.status = "Aucune main" if image is None else "Main visible ? Appuyez sur ESPACE"

    def draw(self, canvas):
        if self.bundle is not None:
            super().draw(canvas)
            return
        position, count = divmod(len(self.samples), REPEATS)
        title(canvas, f"Geste {position + 1}/5    {POSES[position]}    {count}/{REPEATS}", 25, 598, .75)
        title(canvas, "ESPACE  Capturer une pose    |    Variez legerement l'angle    |    N  Recommencer",
              25, 646, .55)

    def key(self, key, image, fps):
        if key == "n":
            self.__init__(self.args)
            return
        if self.bundle is not None or key != " ":
            return
        if image is None or image.min() == image.max():
            self.notice = "Capture refusee. Verifiez le cadre et le fond."
            return
        if any(np.mean(image != old) < .01 for old in self.samples):
            self.notice = "Trop similaire. Inclinez un peu la main."
            return
        self.samples.append(image.copy())
        self.notice = f"{len(self.samples)} / {REPEATS * len(POSES)} exemples en memoire"
        if len(self.samples) == REPEATS * len(POSES):
            model = SVC(kernel="rbf", C=10, gamma="scale")
            model.fit([extract(sample, "hog") for sample in self.samples],
                      np.repeat(GESTURES, REPEATS))
            self.bundle = dict(model=model, kind="hog", params=HOG)
            self.name = "DEMO / DIAPORAMA"
            self.notice = "Retirez la main puis essayez un geste."


if __name__ == "__main__":
    options = arguments().parse_args()
    run(Demo(options), options)
