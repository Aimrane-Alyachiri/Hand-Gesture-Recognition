from collections import Counter, deque
import csv
from pathlib import Path
from time import monotonic

import joblib

from camera import arguments, run, stamp, title, MINT
from features import extract, GESTURES, PARTICIPANTS
from train import FINAL

ACTIONS = ("Pause", "Selection", "Suivant", "Lecture", "Validation")
CARDS = [("01", "Texture", "Repartition des intensites dans une region."),
         ("02", "Contour", "Frontiere entre deux regions de l'image."),
         ("03", "Gradient", "Direction et amplitude de la variation locale."),
         ("04", "Ouverture", "Erosion suivie d'une dilatation."),
         ("05", "Fermeture", "Dilatation suivie d'une erosion.")]


class Viewer:
    name = "DIAPORAMA"
    notice = ""

    def __init__(self, bundle, args):
        self.bundle = bundle
        self.args = args
        self.history = deque(maxlen=5)
        self.last = None
        self.index = 0
        self.selected = None
        self.validated = set()
        self.playing = False
        self.tick = monotonic()

    def advance(self):
        self.index = (self.index + 1) % len(CARDS)
        self.tick = monotonic()

    def command(self, gesture):
        self.notice = ACTIONS[GESTURES.index(gesture)]
        if gesture == "fist":
            self.playing = False
        elif gesture == "open_hand":
            self.playing = True
            self.tick = monotonic()
        elif gesture == "two_fingers":
            self.advance()
        elif gesture == "one_finger":
            self.selected = self.index
        elif self.selected is not None:
            self.validated.add(self.selected)
            self.selected = None
        else:
            self.notice = "Selectionnez une fiche avant de valider"

    def update(self, image):
        if self.playing and monotonic() - self.tick >= 5:
            self.advance()
        if image is None:
            self.history.clear()
            self.last = None
            self.status = "Aucune main"
            return
        vector = extract(image, self.bundle["kind"], self.bundle["params"])
        self.history.append(self.bundle["model"].predict(vector.reshape(1, -1))[0])
        self.status = "En attente"
        if len(self.history) == 5:
            gesture, votes = Counter(self.history).most_common(1)[0]
            if votes >= 3:
                self.status = str(gesture)
                if gesture != self.last:
                    self.command(gesture)
                    self.last = gesture

    def draw(self, canvas):
        number, word, definition = CARDS[self.index]
        title(canvas, f"{number}  /  {word}", 25, 599, .75, MINT)
        title(canvas, definition, 25, 646, .54)
        selection = CARDS[self.selected][1] if self.selected is not None else "-"
        state = "Lecture" if self.playing else "Pause"
        title(canvas, f"{state}    Selection : {selection}    Validees : {len(self.validated)}/5",
              655, 596, .54)
        title(canvas, self.hint, 655, 646)

    hint = "Essai : 1-5 geste attendu   0 absence"

    def key(self, key, image, fps):
        if key not in "012345":
            return
        expected = GESTURES[int(key) - 1] if key != "0" else "Aucune main"
        path = Path("results/trials.csv")
        path.parent.mkdir(exist_ok=True)
        with path.open("a", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            if not output.tell():
                writer.writerow(["date", "participant", "condition", "attendu", "obtenu", "correct", "fps_moyen"])
            writer.writerow([stamp(), self.args.participant, self.args.condition, expected,
                             self.status, int(expected == self.status), round(fps, 2)])
        self.notice = f"Essai enregistre : {expected} / {self.status}"


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--participant", choices=PARTICIPANTS, default="01")
    parser.add_argument("--condition", choices=["normal", "rotation", "distance", "lumiere", "fond"],
                        default="normal")
    options = parser.parse_args()
    path = Path(f"models/{FINAL}.joblib")
    if not path.exists():
        parser.error("Modèle absent. Test rapide : python demo.py. Pour le modèle final, terminez la collecte puis lancez python train.py.")
    run(Viewer(joblib.load(path), options), options)
