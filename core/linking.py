"""
Fusion des numéros de suivi (contribution du projet).

Problème : dans une foule, ByteTrack perd une personne cachée puis lui donne un nouveau numéro,
ou "ressuscite" un ancien numéro sur une autre personne.

Méthode :
 1. Découpage : la trajectoire d'un numéro est coupée en segments dès qu'il disparaît plus de
    GAP_SPLIT secondes (un numéro qui réapparaît après une longue absence n'est pas fiable).
 2. Liaison : un segment B prolonge un segment A si
      - B commence après la fin de A, au plus MAX_GAP secondes plus tard,
      - même classe, taille comparable, au moins MIN_SEG_PTS positions chacun,
      - la position de début de B est proche de la position prédite depuis A
        (mouvement rectiligne à vitesse constante), et inversement depuis B vers A,
      - les couleurs du haut du corps sont proches (histogramme de couleurs).
    L'erreur est mesurée en hauteurs de personne (indépendant de la résolution de la vidéo).
 3. Les liaisons sont choisies de la plus sûre à la moins sûre, une seule par segment.

Usage (analyse seule) :
    python core/linking.py data/crops/test2
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

GAP_SPLIT = 1.0     # s : absence au-delà de laquelle on coupe un numéro en deux segments
MAX_GAP = 3.0       # s : écart maximal entre la fin de A et le début de B
MAX_ERR = 0.8       # erreur de position max, en hauteurs de personne
SIZE_RATIO = 1.6    # rapport de taille max entre fin de A et début de B
FIT_WINDOW = 1.0    # s : durée utilisée pour estimer la vitesse
COLOR_MIN = 0.75    # similarité de couleur min (coefficient de Bhattacharyya) entre A et B
MIN_SEG_PTS = 3     # un segment de moins de 3 positions (0,3 s) n'est jamais relié :
                    # trop court pour estimer une vitesse fiable (source de fausses fusions)


def color_hist(img_bgr):
    """Histogramme de couleurs (teinte × saturation + luminosité) du haut du corps.
    On garde le centre (le haut du corps) pour limiter l'influence du fond (passage piéton...)."""
    h, w = img_bgr.shape[:2]
    c = img_bgr[int(h * .15):int(h * .50), int(w * .25):int(w * .75)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel() * 0.5
    x = np.concatenate([hs, v])
    return x / max(x.sum(), 1e-9)


def color_sim(a, b):
    """Coefficient de Bhattacharyya : 1 = couleurs identiques, 0 = rien en commun."""
    return float(np.sum(np.sqrt(a * b)))


def _seg_color(hists, end):
    """Couleur moyenne des 3 dernières (end) ou 3 premières images d'un segment."""
    if not hists:
        return None
    hs = sorted(hists, key=lambda x: x[0])
    sel = hs[-3:] if end else hs[:3]
    m = np.mean([h for _, h in sel], axis=0)
    return m / m.sum()


def build_segments(traj):
    """traj : liste de (track_id, classe, t, x1, y1, x2, y2, conf) -> liste de segments."""
    by_id = defaultdict(list)
    for tid, cls, t, x1, y1, x2, y2, *_ in traj:
        by_id[tid].append((t, (x1 + x2) / 2, y2, y2 - y1, cls))
    segs = []
    for tid, pts in sorted(by_id.items()):
        pts.sort()
        cur = [pts[0]]
        for p in pts[1:]:
            if p[0] - cur[-1][0] > GAP_SPLIT:
                segs.append((tid, cur))
                cur = []
            cur.append(p)
        segs.append((tid, cur))
    out = []
    for i, (tid, pts) in enumerate(segs):
        a = np.array([p[:4] for p in pts], dtype=float)
        out.append({"seg": i, "track_id": tid, "cls": pts[0][4], "t0": a[0, 0], "t1": a[-1, 0],
                    "pts": a, "n": len(a)})
    return out


def _fit(pts, end):
    """Position et vitesse (x, y) au début (end=False) ou à la fin (end=True) d'un segment."""
    if end:
        w = pts[pts[:, 0] >= pts[-1, 0] - FIT_WINDOW]
        t_ref = pts[-1, 0]
    else:
        w = pts[pts[:, 0] <= pts[0, 0] + FIT_WINDOW]
        t_ref = pts[0, 0]
    h = float(np.median(w[:, 3]))
    if len(w) < 3 or w[-1, 0] - w[0, 0] < 0.2:
        p = w[-1, 1:3] if end else w[0, 1:3]
        return p, np.zeros(2), h
    vx, cx = np.polyfit(w[:, 0] - t_ref, w[:, 1], 1)
    vy, cy = np.polyfit(w[:, 0] - t_ref, w[:, 2], 1)
    return np.array([cx, cy]), np.array([vx, vy]), h


def link_segments(segs, seg_hists=None):
    """Renvoie {seg -> identifiant final} et la liste des liaisons (a, b, erreur).
    seg_hists : {seg -> [(t, histogramme)]}. Si fourni, A et B doivent aussi avoir des couleurs
    proches (sinon, ou si un segment n'a aucune image exploitable, pas de liaison)."""
    ends = {s["seg"]: _fit(s["pts"], True) for s in segs}
    starts = {s["seg"]: _fit(s["pts"], False) for s in segs}
    cands = []
    for A in segs:
        pA, vA, hA = ends[A["seg"]]
        for B in segs:
            if A is B or A["cls"] != B["cls"] or A["n"] < MIN_SEG_PTS or B["n"] < MIN_SEG_PTS:
                continue
            gap = B["t0"] - A["t1"]
            if not (0 < gap <= MAX_GAP):
                continue
            pB, vB, hB = starts[B["seg"]]
            if max(hA, hB) / max(1.0, min(hA, hB)) > SIZE_RATIO:
                continue
            h = (hA + hB) / 2
            err_fwd = np.linalg.norm(pA + vA * gap - pB) / h   # A prolongé jusqu'à B
            err_bwd = np.linalg.norm(pB - vB * gap - pA) / h   # B remonté jusqu'à A
            err = (err_fwd + err_bwd) / 2
            if err > MAX_ERR:
                continue
            if seg_hists is not None:
                ca = _seg_color(seg_hists.get(A["seg"]), True)
                cb = _seg_color(seg_hists.get(B["seg"]), False)
                if ca is None or cb is None or color_sim(ca, cb) < COLOR_MIN:
                    continue
            cands.append((err, A["seg"], B["seg"]))

    cands.sort()
    has_next, has_prev, links = set(), set(), []
    parent = {s["seg"]: s["seg"] for s in segs}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for err, a, b in cands:
        if a in has_next or b in has_prev or root(a) == root(b):
            continue
        has_next.add(a)
        has_prev.add(b)
        parent[root(b)] = root(a)
        links.append((a, b, err))

    # identifiant final = numéro de suivi du premier segment de la chaîne
    seg_by_id = {s["seg"]: s for s in segs}
    chains = defaultdict(list)
    for s in segs:
        chains[root(s["seg"])].append(s["seg"])
    final = {}
    used = set()
    for r, members in chains.items():
        first = min(members, key=lambda k: seg_by_id[k]["t0"])
        pid = seg_by_id[first]["track_id"]
        while pid in used:  # un même numéro peut avoir été coupé en 2 personnes différentes
            pid += 10000
        used.add(pid)
        for m in members:
            final[m] = pid
    return final, links


def read_trajectories(path):
    with open(path, encoding="utf-8") as f:
        return [(int(r["track_id"]), r["classe"], float(r["t_sec"]), int(r["x1"]), int(r["y1"]),
                 int(r["x2"]), int(r["y2"]), float(r["confiance"])) for r in csv.DictReader(f)]


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "data/crops/test2")
    traj = read_trajectories(d / "trajectories.csv")
    segs = build_segments(traj)
    final, links = link_segments(segs)
    seg_by_id = {s["seg"]: s for s in segs}
    print(f"{len({t[0] for t in traj})} numéros -> {len(segs)} segments -> {len(set(final.values()))} personnes")
    for a, b, err in links:
        A, B = seg_by_id[a], seg_by_id[b]
        print(f"  fusion : id{A['track_id']} [{A['t0']:.1f}-{A['t1']:.1f}s] -> "
              f"id{B['track_id']} [{B['t0']:.1f}-{B['t1']:.1f}s]  erreur {err:.2f}")
