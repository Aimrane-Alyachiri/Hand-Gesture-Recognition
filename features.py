import cv2
import numpy as np
from skimage.feature import hog

GESTURES = ("fist", "one_finger", "two_fingers", "open_hand", "thumbs_up")
PARTICIPANTS = ("01", "02", "03")
HOG = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
           block_norm="L2-Hys")


def extract(image, kind, params=None):
    if kind == "pixels":
        return image.flatten().astype(np.float64) / 255
    if kind != "hog":
        raise ValueError(kind)
    vector = hog(image, **(params or HOG))
    if vector.size != 1764:
        raise ValueError("Dimension HOG incorrecte")
    return vector


def read_mask(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if (image is None or image.shape != (64, 64)
            or not np.array_equal(np.unique(image), [0, 255])):
        raise ValueError(f"Silhouette incorrecte : {path}")
    return image
