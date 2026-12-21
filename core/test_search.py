"""
Étape 5b — Test de recherche en langage naturel (sans base de données).

Tu tapes une phrase en français, le script la transforme en vecteur avec CLIP multilingue,
la compare aux vecteurs des images (similarité cosinus) et affiche les 5 personnes
les plus proches (1 seule image par personne : la plus ressemblante).

Usage :
    python core/test_search.py data/crops/test2
Tape une phrase puis Entrée. Appuie sur une touche dans la fenêtre d'images pour revenir.
Tape q pour quitter.
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from sentence_transformers import SentenceTransformer

TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"  # phrases en français -> espace CLIP
TOP_K = 5

crops_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/crops/test2")
with open(crops_dir / "metadata.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
emb = np.load(crops_dir / "embeddings.npy")
print(f"{len(rows)} images chargées depuis {crops_dir}")

print(f"Chargement du modèle texte {TEXT_MODEL} (téléchargé la 1re fois, ~550 Mo)...")
text_model = SentenceTransformer(TEXT_MODEL, device="cpu")


def flush_keyboard():
    """Vide les touches tapées pendant le chargement (sinon une Entrée en attente est lue comme vide)."""
    try:
        import msvcrt  # Windows uniquement
        while msvcrt.kbhit():
            msvcrt.getwch()
    except ImportError:
        pass


def search(query):
    q = text_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    scores = emb @ q                      # similarité cosinus (vecteurs normalisés)
    best = {}                             # 1 résultat par personne : sa meilleure image
    for i in np.argsort(-scores):
        tid = rows[i]["track_id"]
        if tid not in best:
            best[tid] = (float(scores[i]), rows[i])
        if len(best) == TOP_K:
            break
    return list(best.values())


def show(results, query):
    tiles = []
    for rank, (score, r) in enumerate(results, 1):
        img = cv2.imread(str(crops_dir / r["fichier"]))
        img = cv2.resize(img, (int(img.shape[1] * 400 / img.shape[0]), 400))
        img = cv2.copyMakeBorder(img, 60, 0, 5, 5, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(img, f"#{rank} id{r['track_id']}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"{score:.3f}  t={r['t_sec']}s", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(img)
    cv2.imshow(f"Resultats : {query}"[:60], cv2.hconcat(tiles))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


while True:
    flush_keyboard()
    query = input("\nRecherche (q = quitter) : ").strip()
    if not query:
        continue
    if query.lower() in ("q", "quit", "quitter"):
        break
    results = search(query)
    for rank, (score, r) in enumerate(results, 1):
        print(f"  #{rank}  score {score:.3f}  |  personne id{r['track_id']}  |  "
              f"t = {r['t_sec']} s (visible de {r['t_debut']} à {r['t_fin']} s)  |  {r['fichier']}")
    show(results, query)
