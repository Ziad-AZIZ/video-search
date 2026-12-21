"""
Étape 4 — Indexation d'une vidéo (courte ou très longue) : images découpées + horodatages.

Pour chaque morceau de la vidéo (10 min par défaut) :
 1. Détection + suivi (YOLO + ByteTrack). YOLO n'est lancé que s'il y a du mouvement
    ou des objets déjà présents (gros gain sur les vidéos de surveillance souvent vides).
 2. Fusion des numéros (core/linking.py) : trajectoire + couleurs.
 3. Sélection des meilleures images par personne (taille, netteté, pas coupée par le bord).
 4. Écriture immédiate des résultats -> la mémoire reste stable, et on peut REPRENDRE
    après un arrêt (les morceaux déjà faits sont notés dans progress.json).

Sorties dans data/crops/<video>/ : images, metadata.csv, trajectories.csv, progress.json.

Usage :
    python core/indexer.py data/videos/test2.mp4
    python core/indexer.py data/videos/longue.mp4 --process-fps 5 --chunk-min 10
    python core/indexer.py data/videos/test2.mp4 --restart       (recommencer de zéro)
    python core/indexer.py data/videos/test2.mp4 --no-motion     (YOLO sur toutes les images)
    python core/indexer.py data/videos/test2.mp4 --no-fusion
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from linking import build_segments, color_hist, link_segments

CLASSES = {0: "personne", 1: "velo", 2: "voiture", 3: "moto", 5: "bus", 7: "camion"}
META_FIELDS = ["video", "track_id", "classe", "t_sec", "t_debut", "t_fin", "confiance", "nettete",
               "coupe_bord", "numeros_origine", "x1", "y1", "x2", "y2", "fichier"]
TRAJ_FIELDS = ["track_id", "classe", "t_sec", "x1", "y1", "x2", "y2", "confiance"]
PERS_FIELDS = ["personne", "track_id", "t0", "t1"]  # quels morceaux de trajectoire forment chaque personne
CHUNK_ID_OFFSET = 1_000_000  # identifiants uniques entre morceaux : morceau 2 -> 2000001, 2000002...


# ---------------------------------------------------------------- outils image
def rank(c):
    """Tri des candidates : d'abord les images entières, puis par score décroissant."""
    return (c["edge"], -c["score"])


def diverse_select(cands, k, t0, t1):
    """Choisit k images réparties dans le temps : la période de présence est coupée en k tranches
    et on prend la meilleure image de chaque tranche (puis on complète avec les meilleures restantes).
    Une personne fusionnée garde ainsi des images de chacun de ses morceaux de trajectoire."""
    if len(cands) <= k:
        return list(cands)
    span = max(t1 - t0, 1e-6)
    chosen = []
    for b in range(k):
        lo, hi = t0 + span * b / k, t0 + span * (b + 1) / k
        in_bin = [c for c in cands if lo <= c["t"] <= hi and c not in chosen]
        if in_bin:
            chosen.append(min(in_bin, key=rank))
    rest = sorted((c for c in cands if c not in chosen), key=rank)
    return chosen + rest[:k - len(chosen)]


def sharpness(img):
    """Netteté = variance du Laplacien, calculée sur l'image ramenée à 256 px de haut."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * 256 / h)), 256))
    return cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def small_gray(frame):
    """Image réduite (320 px), en gris et lissée : pour détecter le mouvement à faible coût."""
    h, w = frame.shape[:2]
    s = 320 / max(h, w)
    g = cv2.cvtColor(cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


def motion_ratio(prev, cur):
    """Part des pixels qui ont changé entre deux images (0 = scène figée)."""
    _, m = cv2.threshold(cv2.absdiff(prev, cur), 25, 255, cv2.THRESH_BINARY)
    return cv2.countNonZero(m) / m.size


# ---------------------------------------------------------------- un morceau
def new_chunk_state():
    return {"traj": [], "cands": [], "last_cand": defaultdict(lambda: -1e9), "n_blurry": 0}


def finalize_chunk(chunk_idx, st, video, crops_dir, fusion, min_frames, max_crops):
    """Fusion + sélection + écriture d'un morceau. Renvoie ses statistiques."""
    traj, cands = st["traj"], st["cands"]
    stats = {"numeros": len({x[0] for x in traj}), "segments": 0, "liaisons": 0, "personnes": 0,
             "fusionnees": 0, "breves": 0, "sans_image": 0, "gardees": 0, "coupees": 0,
             "floues": st["n_blurry"], "images": 0, "positions": len(traj)}
    offset = chunk_idx * CHUNK_ID_OFFSET

    rows, pers_rows = [], []
    if traj:
        segs = build_segments(traj)
        seg_of = defaultdict(list)
        for s in segs:
            seg_of[s["track_id"]].append(s)

        def seg_for(c):
            return next((s for s in seg_of[c["tid"]] if s["t0"] <= c["t"] <= s["t1"]), None)

        seg_hists = defaultdict(list)
        for c in cands:
            s = seg_for(c)
            if s is not None:
                seg_hists[s["seg"]].append((c["t"], c["hist"]))

        if fusion:
            final, links = link_segments(segs, seg_hists)
        else:
            final, links = {s["seg"]: s["track_id"] for s in segs}, []

        persons = defaultdict(lambda: {"n": 0, "t0": 1e9, "t1": -1, "cls": None, "ids": set(), "cands": [],
                                       "segs": []})
        for s in segs:
            p = persons[final[s["seg"]]]
            p["segs"].append((s["track_id"], s["t0"], s["t1"]))
            p["n"] += s["n"]
            p["t0"], p["t1"] = min(p["t0"], s["t0"]), max(p["t1"], s["t1"])
            p["cls"] = s["cls"]
            p["ids"].add(s["track_id"])
        for c in cands:
            s = seg_for(c)
            if s is not None:
                persons[final[s["seg"]]]["cands"].append(c)

        for pid0, p in sorted(persons.items()):
            if p["n"] < min_frames:
                stats["breves"] += 1
                continue
            if not p["cands"]:
                stats["sans_image"] += 1
                continue
            full = [c for c in p["cands"] if not c["edge"]]
            if full:
                best = diverse_select(full, max_crops, p["t0"], p["t1"])
            else:  # seulement des images coupées : on garde la meilleure
                best = sorted(p["cands"], key=rank)[:1]
                stats["coupees"] += 1
            pid = offset + pid0
            pers_rows += [{"personne": pid, "track_id": offset + tid, "t0": round(t0, 2), "t1": round(t1, 2)}
                          for tid, t0, t1 in p["segs"]]
            for c in sorted(best, key=lambda c: c["t"]):
                name = f"id{pid:04d}_t{c['t']:07.2f}.jpg"
                (crops_dir / name).write_bytes(c["jpg"].tobytes())
                X1, Y1, X2, Y2 = c["box"]
                rows.append({"video": video.name, "track_id": pid, "classe": p["cls"],
                             "t_sec": c["t"], "t_debut": round(p["t0"], 2), "t_fin": round(p["t1"], 2),
                             "confiance": round(c["conf"], 3), "nettete": round(c["sharp"], 1),
                             "coupe_bord": int(c["edge"]),
                             "numeros_origine": "+".join(str(offset + i) for i in sorted(p["ids"])),
                             "x1": X1, "y1": Y1, "x2": X2, "y2": Y2, "fichier": name})

        stats.update(segments=len(segs), liaisons=len(links), personnes=len(persons),
                     fusionnees=sum(1 for p in persons.values() if len(p["ids"]) > 1),
                     gardees=len({r["track_id"] for r in rows}), images=len(rows))

    # écriture en mode "ajout" : les morceaux précédents sont conservés
    for path, fields, data in ((crops_dir / "metadata.csv", META_FIELDS, rows),
                               (crops_dir / "trajectories.csv", TRAJ_FIELDS,
                                [dict(zip(TRAJ_FIELDS, (offset + x[0],) + tuple(x[1:]))) for x in traj]),
                               (crops_dir / "persons.csv", PERS_FIELDS, pers_rows)):
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerows(data)
    return stats


# ---------------------------------------------------------------- vidéo entière
def index_video(video, out_dir="data", process_fps=10, min_height=80, min_frames=5,
                blur_thresh=50.0, max_crops=5, margin=0.10, conf=0.4, cand_every=0.5,
                tracker="bytetrack.yaml", fusion=True, motion=True, motion_min=0.002,
                max_skip=2.0, chunk_min=10.0, restart=False):
    video = Path(video)
    crops_dir = Path(out_dir) / "crops" / video.stem
    crops_dir.mkdir(parents=True, exist_ok=True)
    prog_path = crops_dir / "progress.json"

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir la vidéo : {video}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, round(video_fps / process_fps))
    chunk_frames = max(stride, int(chunk_min * 60 * video_fps))
    n_chunks = max(1, -(-n_frames // chunk_frames))
    params = {"process_fps": process_fps, "chunk_min": chunk_min, "fusion": fusion, "motion": motion}

    # ---- reprise éventuelle
    prog = None
    if prog_path.exists() and not restart:
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        if prog.get("params") != params:
            print("Réglages différents de l'indexation précédente : on recommence de zéro.")
            prog = None
        elif prog.get("termine"):
            print(f"Vidéo déjà indexée ({len(prog['faits'])} morceau(x)). "
                  f"Ajoute --restart pour recommencer.")
            return
    if prog is None:
        for pattern in ("*.jpg", "metadata.csv", "trajectories.csv", "persons.csv", "embeddings.npy"):
            for f in crops_dir.glob(pattern):
                f.unlink()
        for f in (Path(out_dir) / "clips").glob(f"{video.stem}_id*.mp4"):  # anciens extraits périmés
            f.unlink()
        prog = {"video": video.name, "params": params, "faits": [], "stats": {}, "termine": False}
        prog_path.write_text(json.dumps(prog, ensure_ascii=False, indent=1), encoding="utf-8")
    start_chunk = len(prog["faits"])
    if start_chunk:
        print(f"Reprise au morceau {start_chunk + 1}/{n_chunks}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_chunk * chunk_frames)

    def save_progress():
        prog_path.write_text(json.dumps(prog, ensure_ascii=False, indent=1), encoding="utf-8")

    def end_chunk(idx, st):
        s = finalize_chunk(idx, st, video, crops_dir, fusion, min_frames, max_crops)
        for k, v in s.items():
            prog["stats"][k] = prog["stats"].get(k, 0) + v
        prog["faits"].append(idx)
        save_progress()
        print("\r" + " " * 110 + "\r", end="")  # efface la ligne de progression
        print(f"  Morceau {idx + 1}/{n_chunks} terminé : {s['gardees']} personnes, {s['images']} images")

    print(f"Vidéo : {n_frames / video_fps / 60:.1f} min à {video_fps:.0f} FPS | 1 image sur {stride} | "
          f"{n_chunks} morceau(x) de {chunk_min:g} min | détection du mouvement : "
          f"{'oui' if motion else 'non'}")

    t_start = time.time()
    frame_idx = start_chunk * chunk_frames - 1
    cur = start_chunk
    st, model = new_chunk_state(), YOLO("yolo11n.pt")
    prev_gray, had_objects, last_yolo = None, True, -1e9
    n_seen = n_yolo = 0

    while cap.grab():
        frame_idx += 1
        chunk = frame_idx // chunk_frames
        if chunk != cur:  # fin d'un morceau : on écrit tout et on repart d'un suivi neuf
            end_chunk(cur, st)
            cur, st, model = chunk, new_chunk_state(), YOLO("yolo11n.pt")
            prev_gray, had_objects, last_yolo = None, True, -1e9
        if frame_idx % stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = round(frame_idx / video_fps, 2)
        n_seen += 1

        # ---- détection du mouvement : on saute YOLO si la scène est vide et figée
        if motion:
            g = small_gray(frame)
            moving = prev_gray is None or motion_ratio(prev_gray, g) >= motion_min
            prev_gray = g
            if not moving and not had_objects and t - last_yolo < max_skip:
                continue
        last_yolo = t
        n_yolo += 1

        res = model.track(frame, persist=True, tracker=tracker,
                          classes=list(CLASSES), conf=conf, verbose=False)[0]
        had_objects = len(res.boxes) > 0
        if res.boxes.id is None:
            continue

        H, W = frame.shape[:2]
        for (x1, y1, x2, y2), tid, c, cf in zip(res.boxes.xyxy.int().tolist(),
                                                res.boxes.id.int().tolist(),
                                                res.boxes.cls.int().tolist(),
                                                res.boxes.conf.tolist()):
            st["traj"].append((tid, CLASSES[c], t, x1, y1, x2, y2, round(cf, 3)))
            bw, bh = x2 - x1, y2 - y1
            if bh < min_height or t - st["last_cand"][tid] < cand_every:
                continue
            mx, my = int(bw * margin), int(bh * margin)
            X1, Y1, X2, Y2 = max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)
            crop = frame[Y1:Y2, X1:X2]
            sharp = sharpness(crop)
            if sharp < blur_thresh:
                st["n_blurry"] += 1
                continue
            st["cands"].append({"tid": tid, "t": t, "conf": cf, "sharp": sharp, "box": (X1, Y1, X2, Y2),
                                "edge": x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2,
                                "score": cf * (bw * bh) ** 0.5,
                                "hist": color_hist(crop),
                                "jpg": cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]})
            st["last_cand"][tid] = t

        if n_seen % 50 == 0:
            el = time.time() - t_start
            done = (frame_idx - start_chunk * chunk_frames) / max(1, n_frames - start_chunk * chunk_frames)
            eta = el / max(done, 1e-6) - el
            print(f"\r  {t / 60:6.1f} min traitées ({100 * done:4.1f} %) | YOLO lancé sur "
                  f"{100 * n_yolo / n_seen:3.0f} % des images | reste ~{eta / 60:.0f} min", end="")

    cap.release()
    if cur not in prog["faits"]:
        end_chunk(cur, st)
    prog["termine"] = True
    save_progress()

    s = prog["stats"]
    dt = time.time() - t_start
    print(f"\nTerminé en {dt:.1f} s  (suivi : {Path(tracker).name}, fusion : {'oui' if fusion else 'non'})")
    if motion and n_seen:
        print(f"  Détection du mouvement   : YOLO lancé sur {n_yolo}/{n_seen} images "
              f"({100 * (1 - n_yolo / n_seen):.0f} % évitées)")
    print(f"  Numéros donnés par le suivi : {s['numeros']}  ->  {s['segments']} segments")
    print(f"  Fusions                  : {s['liaisons']} liaisons -> {s['personnes']} personnes "
          f"({s['fusionnees']} réunissent plusieurs numéros)")
    print(f"  - trop brèves (< {min_frames} images) : {s['breves']}")
    print(f"  - sans image exploitable : {s['sans_image']}  (trop petites ou floues)")
    print(f"  = personnes gardées      : {s['gardees']}")
    print(f"  - dont seulement visibles coupées par le bord : {s['coupees']}")
    print(f"  Images refusées (floues) : {s['floues']}")
    print(f"  Images enregistrées      : {s['images']}  ->  {crops_dir}")
    print(f"  Trajectoires             : {s['positions']} positions -> trajectories.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Indexe une vidéo : images découpées + horodatages.")
    p.add_argument("video")
    p.add_argument("--process-fps", type=float, default=10, help="images traitées par seconde de vidéo")
    p.add_argument("--min-height", type=int, default=80, help="hauteur min (px) d'un objet gardé")
    p.add_argument("--min-frames", type=int, default=5, help="nb min d'images où la personne est suivie")
    p.add_argument("--blur", type=float, default=50.0, help="seuil de netteté (plus haut = plus strict)")
    p.add_argument("--max-crops", type=int, default=5, help="nb max d'images gardées par personne")
    p.add_argument("--tracker", default="bytetrack.yaml",
                   help="bytetrack.yaml (défaut) ou trackers/botsort_reid.yaml")
    p.add_argument("--chunk-min", type=float, default=10, help="durée d'un morceau (minutes)")
    p.add_argument("--no-motion", action="store_true", help="YOLO sur toutes les images (pas de saut)")
    p.add_argument("--no-fusion", action="store_true", help="désactive la fusion des numéros")
    p.add_argument("--restart", action="store_true", help="recommence l'indexation de zéro")
    p.add_argument("--out-dir", default="data", help="dossier de sortie (défaut : data)")
    a = p.parse_args()
    try:
        index_video(a.video, out_dir=a.out_dir, process_fps=a.process_fps, min_height=a.min_height,
                    min_frames=a.min_frames, blur_thresh=a.blur, max_crops=a.max_crops,
                    tracker=a.tracker, fusion=not a.no_fusion, motion=not a.no_motion,
                    chunk_min=a.chunk_min, restart=a.restart)
    except KeyboardInterrupt:  # Ctrl+C : les morceaux terminés sont déjà enregistrés
        print("\n\nArrêt demandé. Les morceaux terminés sont enregistrés : "
              "relance la même commande (sans --restart) pour reprendre.")
