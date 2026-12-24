from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Steps:
    difference: np.ndarray
    binary: np.ndarray
    clean: np.ndarray
    contour: np.ndarray
    silhouette: np.ndarray | None = None
    clipped: bool = False


def preprocess(roi, blur):
    return cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (blur, blur), 0)


def normalize(mask):
    height, width = mask.shape
    scale = 64 / max(height, width)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    top, left = (64 - height) // 2, (64 - width) // 2
    return cv2.copyMakeBorder(resized, top, 64 - height - top, left, 64 - width - left,
                              cv2.BORDER_CONSTANT, value=0)


def segment(roi, background, threshold=30, blur=5, kernel=3, min_area=2500):
    difference = cv2.absdiff(preprocess(roi, blur), background)
    binary = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)[1]
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, element)
    clean = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, element)
    steps = Steps(difference, binary, clean, roi.copy())
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return steps
    hand = max(contours, key=cv2.contourArea)
    if cv2.contourArea(hand) <= min_area:
        return steps
    left, top, width, height = cv2.boundingRect(hand)
    cv2.drawContours(steps.contour, [hand], -1, (160, 245, 40), 2)
    if left == 0 or top == 0 or left + width == roi.shape[1]:
        steps.clipped = True
        return steps
    mask = np.zeros_like(clean)
    cv2.drawContours(mask, [hand], -1, 255, cv2.FILLED)
    steps.silhouette = normalize(mask[top:top + height, left:left + width])
    return steps
