"""
Étape 2 — Premier test de YOLO sur une vidéo.

Affiche la vidéo avec les détections (personnes + véhicules) et le FPS,
puis donne la vitesse moyenne à la fin.

Usage :
    python core/test_yolo.py data/videos/test1.mp4
Touche Q pour arrêter.
"""
import sys
import time

import cv2
from ultralytics import YOLO

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "data/videos/test1.mp4"
CLASSES = [0, 1, 2, 3, 5, 7]  # personne, vélo, voiture, moto, bus, camion
DISPLAY_HEIGHT = 800          # hauteur de la fenêtre (la vidéo est verticale)

model = YOLO("yolo11n.pt")    # téléchargé automatiquement la 1re fois (~5 Mo)

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    sys.exit(f"Impossible d'ouvrir la vidéo : {VIDEO}")

n_frames, t_start = 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break

    t0 = time.time()
    result = model(frame, classes=CLASSES, conf=0.4, verbose=False)[0]
    fps = 1 / (time.time() - t0)
    n_frames += 1

    annotated = result.plot()
    n_persons = int((result.boxes.cls == 0).sum())
    cv2.putText(annotated, f"FPS: {fps:.1f}  |  Personnes: {n_persons}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)

    h, w = annotated.shape[:2]
    scale = DISPLAY_HEIGHT / h
    cv2.imshow("Test YOLO (Q pour quitter)", cv2.resize(annotated, (int(w * scale), DISPLAY_HEIGHT)))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
total = time.time() - t_start
print(f"{n_frames} images traitées en {total:.1f} s -> {n_frames / total:.1f} FPS en moyenne")
