"""
Extrait vidéo d'une personne, encadrée et mise en avant.

On découpe la vidéo autour du passage de la personne (1 s avant, 1 s après),
on assombrit l'image sauf la personne, on l'encadre, puis on enregistre un MP4 (H.264)
lisible dans le navigateur. Les extraits sont gardés dans data/clips/ (créés une seule fois).

Usage (test) :
    python core/clips.py data/videos/test2.mp4 2
"""
import csv
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

MARGIN_S = 1.0       # secondes avant / après le passage de la personne
OUT_HEIGHT = 960     # hauteur de l'extrait (on réduit les vidéos 4K : plus léger, plus rapide)
DIM = 0.4            # luminosité du reste de l'image (0 = noir, 1 = normal)


def person_boxes(crops_dir, pid):
    """Rectangles de la personne {t: (x1, y1, x2, y2)}, uniquement sur ses propres morceaux."""
    with open(crops_dir / "persons.csv", encoding="utf-8") as f:
        segs = [(int(r["track_id"]), float(r["t0"]), float(r["t1"]))
                for r in csv.DictReader(f) if int(r["personne"]) == pid]
    if not segs:
        return {}
    boxes = {}
    with open(crops_dir / "trajectories.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tid, t = int(r["track_id"]), float(r["t_sec"])
            for s_tid, t0, t1 in segs:
                if tid == s_tid and t0 - 1e-6 <= t <= t1 + 1e-6:
                    boxes[t] = (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
    return boxes


def make_clip(video_path, crops_dir, pid, label=None, out_dir="data/clips"):
    video_path, crops_dir = Path(video_path), Path(crops_dir)
    out = Path(out_dir) / f"{video_path.stem}_id{pid}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    boxes = person_boxes(crops_dir, pid)
    if not boxes:
        raise ValueError(f"Aucune trajectoire pour la personne {pid} (relance core/indexer.py)")
    times = np.array(sorted(boxes))

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, OUT_HEIGHT / H)
    w2, h2 = int(W * scale) // 16 * 16, int(H * scale) // 16 * 16  # tailles multiples de 16 (H.264)
    thick = max(3, H // 250)

    f0 = max(0, int((times[0] - MARGIN_S) * fps))
    f1 = int((times[-1] + MARGIN_S) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    writer = imageio_ffmpeg.write_frames(str(out), (w2, h2), fps=fps, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=7, macro_block_size=16)
    writer.send(None)
    for f in range(f0, f1 + 1):
        ok, frame = cap.read()
        if not ok:
            break
        t = f / fps
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) <= 0.25:  # position connue à moins de 0,25 s près
            x1, y1, x2, y2 = boxes[times[i]]
            dark = cv2.convertScaleAbs(frame, alpha=DIM)          # projecteur : le reste est assombri
            dark[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
            frame = dark
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), thick)
            if label:
                cv2.putText(frame, label, (x1, max(40, y1 - 15)), cv2.FONT_HERSHEY_SIMPLEX,
                            thick / 3, (0, 255, 0), thick)
        cv2.putText(frame, f"t = {t:5.1f} s", (30, 30 + 30 * thick), cv2.FONT_HERSHEY_SIMPLEX,
                    thick / 2.5, (255, 255, 255), thick)
        small = cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA)
        writer.send(np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    writer.close()
    cap.release()
    return out


if __name__ == "__main__":
    video = Path(sys.argv[1])
    pid = int(sys.argv[2])
    path = make_clip(video, Path("data/crops") / video.stem, pid, label=f"id{pid}")
    print(f"Extrait créé : {path}")
