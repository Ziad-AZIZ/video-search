"""
Étape 3 — Test du suivi (YOLO + ByteTrack).

Chaque personne reçoit un numéro unique (ID) qu'elle garde d'une image à l'autre.
À la fin, on affiche le nombre de personnes distinctes.

Usage :
    python core/test_tracking.py data/videos/test1.mp4
    python core/test_tracking.py data/videos/test1.mp4 trackers/botsort_reid.yaml
Touches : ESPACE = pause / reprise, Q = arrêter.
"""
import sys
import time
from collections import defaultdict

import cv2
from ultralytics import YOLO

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "data/videos/test1.mp4"
TRACKER = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
CLASSES = [0, 1, 2, 3, 5, 7]  # personne, vélo, voiture, moto, bus, camion
PROCESS_FPS = 10              # images traitées par seconde de vidéo (la vidéo est à 60 FPS)
DISPLAY_HEIGHT = 800
DELAY_MS = 200                # pause entre 2 images affichées (plus grand = plus lent)
MIN_FRAMES = 5                # un objet "fiable" est suivi pendant au moins 5 images (0,5 s)

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    sys.exit(f"Impossible d'ouvrir la vidéo : {VIDEO}")

video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
stride = max(1, round(video_fps / PROCESS_FPS))  # on saute des images pour aller plus vite
print(f"Vidéo à {video_fps:.0f} FPS -> on traite 1 image sur {stride}  |  suivi : {TRACKER}")

trails = defaultdict(list)    # ID -> instants où l'objet est vu
seen_ids = set()
frame_idx, n_processed, t_start = -1, 0, time.time()

while cap.grab():
    frame_idx += 1
    if frame_idx % stride:
        continue
    ok, frame = cap.retrieve()
    if not ok:
        break

    t0 = time.time()
    result = model.track(frame, persist=True, tracker=TRACKER,
                         classes=CLASSES, conf=0.4, verbose=False)[0]
    fps = 1 / (time.time() - t0)
    n_processed += 1

    annotated = result.plot()
    t_video = frame_idx / video_fps
    if result.boxes.id is not None:
        for (x1, y1, x2, y2), tid in zip(result.boxes.xyxy.int().tolist(),
                                         result.boxes.id.int().tolist()):
            seen_ids.add(tid)
            trails[tid].append(t_video)

    cv2.putText(annotated, f"t={t_video:5.1f}s  FPS: {fps:.1f}  IDs: {len(seen_ids)}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)

    h, w = annotated.shape[:2]
    scale = DISPLAY_HEIGHT / h
    cv2.imshow("Test suivi ByteTrack (Q pour quitter)", cv2.resize(annotated, (int(w * scale), DISPLAY_HEIGHT)))
    key = cv2.waitKey(DELAY_MS) & 0xFF
    if key == ord(" "):           # pause jusqu'à un nouvel appui sur ESPACE ou Q
        key = cv2.waitKey(0) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
total = time.time() - t_start
print(f"{n_processed} images traitées en {total:.1f} s -> {n_processed / total:.1f} FPS en moyenne")
print(f"{len(seen_ids)} objets distincts suivis")

# Durée de suivi de chaque objet (en secondes de vidéo)
durations = sorted(len(v) * stride / video_fps for v in trails.values())
reliable = [d for d in durations if d * video_fps / stride >= MIN_FRAMES]
print(f"{len(reliable)} objets suivis au moins {MIN_FRAMES * stride / video_fps:.1f} s "
      f"({len(seen_ids) - len(reliable)} détections trop brèves)")
if durations:
    print(f"Durée de suivi : médiane {durations[len(durations) // 2]:.1f} s, max {durations[-1]:.1f} s")
