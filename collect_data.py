from pathlib import Path

import numpy as np

from camera import arguments, run, stamp, title, write_image
from features import GESTURES, PARTICIPANTS, read_mask


class Collection:
    name = "COLLECTE"
    notice = ""

    def __init__(self, args):
        self.person = args.participant
        self.session = args.session
        self.select(args.gesture)

    def select(self, gesture):
        self.gesture = gesture
        self.folder = Path("dataset") / f"participant_{self.person}" / gesture
        paths = sorted(self.folder.glob("*.png"))
        self.saved = [read_mask(path) for path in paths]
        self.current = len(list(self.folder.glob(f"session_{self.session:02d}_*.png")))
        self.notice = ""

    def update(self, image):
        self.status = "Aucune main" if image is None else "Verifiez la silhouette"

    def draw(self, canvas):
        title(canvas, f"Participant {self.person}    /    Session {self.session}    /    {self.gesture}"
              f"      {self.current} cette session     {len(self.saved)} / 50 au total", 25, 598, .64)
        title(canvas, "1 Poing     2 Index     3 Deux doigts     4 Main ouverte     5 Pouce      |      ESPACE  Enregistrer",
              25, 651, .55)

    def key(self, key, image, fps):
        if key in "12345":
            self.select(GESTURES[int(key) - 1])
        elif key == " ":
            if image is None:
                self.notice = "Capture refusee. Verifiez le cadre et le fond."
                return
            if image.min() == image.max() or any(np.mean(old != image) < .01 for old in self.saved):
                self.notice = "Masque uniforme ou trop similaire. Changez de pose."
                return
            write_image(self.folder / f"session_{self.session:02d}_{stamp()}.png", image)
            self.saved.append(image.copy())
            self.current += 1
            self.notice = "Silhouette enregistree"


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--participant", choices=PARTICIPANTS, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--gesture", choices=GESTURES, default="fist")
    options = parser.parse_args()
    if options.session < 1:
        parser.error("Session positive requise")
    run(Collection(options), options)
