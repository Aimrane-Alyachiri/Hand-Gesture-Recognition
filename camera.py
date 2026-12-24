import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from preprocessing import preprocess, segment

MINT = (181, 235, 85)
WHITE = (247, 245, 239)
GREY = (185, 166, 143)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=int, choices=(15, 30, 50), default=30)
    parser.add_argument("--blur", type=int, choices=(3, 5), default=5)
    parser.add_argument("--kernel", type=int, choices=(3, 5), default=3)
    parser.add_argument("--area", type=int, default=2500)
    return parser


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def title(canvas, message, left, top, size=.5, color=WHITE):
    cv2.putText(canvas, message, (left, top), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, 1, cv2.LINE_AA)


def dashboard(frame, roi, steps, mode, fps, args):
    canvas = np.full((730, 1200, 3), (30, 21, 15), np.uint8)
    title(canvas, "GESTE  /  LAB", 25, 40, .8, MINT)
    title(canvas, mode.name, 245, 39, .6)
    title(canvas, f"T {args.threshold}    Flou {args.blur}    Morphologie {args.kernel}    {fps:.1f} FPS",
          780, 39, .5, GREY)
    canvas[70:550, 24:664] = frame
    panels = [roi] + ([steps.difference, steps.binary, steps.clean,
                       steps.contour, steps.silhouette] if steps else [None] * 5)
    names = ["01   ROI", "02   Difference", "03   Seuil", "04   Morphologie",
             "05   Contour", "06   Silhouette"]
    for index, (name, image) in enumerate(zip(names, panels)):
        left, top = 690 + index % 3 * 165, 70 + index // 3 * 193
        tile = canvas[top:top + 153, left:left + 153]
        tile[:] = (44, 33, 24)
        if image is not None:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            tile[:] = cv2.resize(image, (153, 153), interpolation=cv2.INTER_NEAREST)
        title(canvas, name, left, top + 174, .43, GREY)
    canvas[460:550, 690:1173] = (48, 37, 27)
    status = mode.status if steps else "Retirez la main puis appuyez sur B"
    if steps and steps.clipped:
        status = "Bord touche. Recentrez la main."
    title(canvas, status, 707, 514, .66, MINT)
    mode.draw(canvas)
    title(canvas, "R  Cadre     B  Calibrer     C  Capture     Q  Quitter", 25, 708, .48, GREY)
    title(canvas, mode.notice, 540, 708, .48, MINT)
    return canvas


def run(mode, args):
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise SystemExit("Webcam indisponible. Vérifiez les autorisations ou --camera 1.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow("Geste Lab", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Geste Lab", 1080, 657)
        background = None
        positions = (170, 10, 330)
        position = 0
        start = perf_counter()
        count = 0
        while True:
            success, frame = camera.read()
            if not success or frame is None or not frame.size:
                raise SystemExit("Acquisition interrompue.")
            frame = cv2.flip(cv2.resize(frame, (640, 480)), 1)
            left = positions[position]
            roi = frame[90:390, left:left + 300].copy()
            steps = None
            if background is not None:
                steps = segment(roi, background, args.threshold, args.blur, args.kernel, args.area)
            mode.update(steps.silhouette if steps else None)
            cv2.rectangle(frame, (left - 1, 89), (left + 300, 390), MINT, 2)
            fps = count / max(perf_counter() - start, 1e-6)
            canvas = dashboard(frame, roi, steps, mode, fps, args)
            cv2.imshow("Geste Lab", canvas)
            count += 1
            key = cv2.waitKey(1) & 255
            if 65 <= key <= 90:
                key += 32
            if key == ord("q") or cv2.getWindowProperty("Geste Lab", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                position = (position + 1) % len(positions)
                background = None
                mode.update(None)
                mode.notice = "Cadre deplace. Recalibrez avec B."
            elif key == ord("b"):
                background = preprocess(roi.copy(), args.blur)
                mode.update(None)
                mode.notice = "Fond calibre"
            elif key == ord("c"):
                label = mode.name.replace(" / ", "_")
                status = mode.status.replace("?", "").replace(" ", "_")
                if not steps or steps.clipped:
                    status = "calibration" if not steps else "cadre"
                write_image(Path("results/captures") / f"{label}_{status}_{stamp()}.png", canvas)
                mode.notice = "Capture enregistree"
            elif key == ord(" ") and steps and steps.silhouette is None:
                mode.notice = ("Reculez la main. Laissez les bords libres." if steps.clipped
                               else "Aucun contour. Approchez la main ou recalibrez avec B.")
            elif key != 255 and steps:
                mode.key(chr(key), steps.silhouette, fps)
            elif key != 255:
                mode.notice = "Calibrez le fond vide avec B avant de commencer."
    finally:
        camera.release()
        cv2.destroyAllWindows()
