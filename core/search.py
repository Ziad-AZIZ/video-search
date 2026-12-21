"""
Étape 6b — Recherche en langage naturel dans Qdrant.

La phrase est encodée par CLIP multilingue, puis Qdrant renvoie les objets les plus proches,
regroupés par personne (1 résultat = 1 personne, avec sa meilleure image),
avec des filtres optionnels (classe, vidéo, plage horaire).

Usage :
    python core/search.py
    python core/search.py --classe personne --de 2 --a 5
    python core/search.py --video test2.mp4 --top 8
Tape q pour quitter.
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse

import cv2
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range
from sentence_transformers import SentenceTransformer

from db import COLLECTION, get_client

TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


def build_filter(classe=None, video=None, t_min=None, t_max=None):
    conds = []
    if classe:
        conds.append(FieldCondition(key="classe", match=MatchValue(value=classe)))
    if video:
        conds.append(FieldCondition(key="video", match=MatchValue(value=video)))
    if t_min is not None or t_max is not None:
        conds.append(FieldCondition(key="t_sec", range=Range(gte=t_min, lte=t_max)))
    return Filter(must=conds) if conds else None


def search(client, text_model, query, top=5, flt=None):
    vec = text_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    res = client.query_points_groups(COLLECTION, query=vec.tolist(), group_by="personne",
                                     limit=top, group_size=1, query_filter=flt, with_payload=True)
    return [(g.hits[0].score, g.hits[0].payload) for g in res.groups]


def show(results, query):
    tiles = []
    for rank, (score, p) in enumerate(results, 1):
        img = cv2.imread(p["image"])
        if img is None:
            continue
        img = cv2.resize(img, (int(img.shape[1] * 400 / img.shape[0]), 400))
        img = cv2.copyMakeBorder(img, 60, 0, 5, 5, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(img, f"#{rank} {p['personne']}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, f"{score:.3f}  t={p['t_sec']}s", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(img)
    if tiles:
        cv2.imshow(f"Resultats : {query}"[:60], cv2.hconcat(tiles))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def flush_keyboard():
    try:
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getwch()
    except ImportError:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recherche en langage naturel dans les vidéos indexées.")
    ap.add_argument("--classe", help="ex. personne, voiture")
    ap.add_argument("--video", help="ex. test2.mp4")
    ap.add_argument("--de", type=float, help="début de la plage horaire (s)")
    ap.add_argument("--a", type=float, help="fin de la plage horaire (s)")
    ap.add_argument("--top", type=int, default=5, help="nombre de personnes renvoyées")
    a = ap.parse_args()

    client = get_client()
    flt = build_filter(a.classe, a.video, a.de, a.a)
    print(f"{client.count(COLLECTION).count} images dans la base"
          + (f"  |  filtres : {', '.join(f'{k}={v}' for k, v in vars(a).items() if v is not None and k != 'top')}"
             if flt else ""))
    print("Chargement du modèle texte...")
    text_model = SentenceTransformer(TEXT_MODEL, device="cpu")

    while True:
        flush_keyboard()
        query = input("\nRecherche (q = quitter) : ").strip()
        if not query:
            continue
        if query.lower() in ("q", "quit", "quitter"):
            break
        results = search(client, text_model, query, a.top, flt)
        if not results:
            print("  Aucun résultat avec ces filtres.")
            continue
        for rank, (score, p) in enumerate(results, 1):
            print(f"  #{rank}  score {score:.3f}  |  {p['personne']} ({p['classe']})  |  "
                  f"t = {p['t_sec']} s (visible de {p['t_debut']} à {p['t_fin']} s)")
        show(results, query)
    client.close()
