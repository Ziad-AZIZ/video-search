"""
Étape 6a — Base de données vectorielle Qdrant (mode local).

Range dans Qdrant les vecteurs CLIP d'une vidéo (1 point = 1 image découpée),
avec leur fiche (vidéo, personne, classe, horodatages, fichier).
La base est un simple dossier : data/qdrant (pas de serveur).

Usage :
    python core/db.py data/crops/test2
Ré-exécuter pour une même vidéo remplace ses anciens points.
"""
import csv
import sys
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, FilterSelector,
                                  MatchValue, PointStruct, VectorParams)

DB_PATH = "data/qdrant"
COLLECTION = "crops"
DIM = 512  # taille des vecteurs CLIP ViT-B/32


def get_client():
    """Ouvre la base locale (un seul programme à la fois en mode local)."""
    return QdrantClient(path=DB_PATH)


def ensure_collection(client):
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION,
                                 vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
        print(f"Collection '{COLLECTION}' créée (vecteurs de {DIM}, distance cosinus)")


def add_video(client, crops_dir):
    crops_dir = Path(crops_dir)
    with open(crops_dir / "metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    emb = np.load(crops_dir / "embeddings.npy")
    if len(rows) != len(emb):
        sys.exit(f"metadata.csv ({len(rows)}) et embeddings.npy ({len(emb)}) ne correspondent pas : "
                 f"relance core/embedder.py")
    video = rows[0]["video"]

    # On supprime les anciens points de cette vidéo (ré-indexation propre)
    client.delete(COLLECTION, points_selector=FilterSelector(
        filter=Filter(must=[FieldCondition(key="video", match=MatchValue(value=video))])))

    points = []
    for r, v in zip(rows, emb):
        payload = {
            "video": video,
            "personne": f"{Path(video).stem}#{r['track_id']}",  # identifiant unique, même avec plusieurs vidéos
            "track_id": int(r["track_id"]),
            "classe": r["classe"],
            "t_sec": float(r["t_sec"]),
            "t_debut": float(r["t_debut"]),
            "t_fin": float(r["t_fin"]),
            "confiance": float(r["confiance"]),
            "nettete": float(r["nettete"]),
            "image": (crops_dir / r["fichier"]).as_posix(),
        }
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video}/{r['fichier']}"))  # même image -> même id
        points.append(PointStruct(id=pid, vector=v.tolist(), payload=payload))

    for i in range(0, len(points), 1000):  # envoi par paquets (vidéos longues)
        client.upsert(COLLECTION, points=points[i:i + 1000])
    n_persons = len({p.payload["personne"] for p in points})
    print(f"{len(points)} images ({n_persons} objets suivis) de '{video}' ajoutées à la base")


if __name__ == "__main__":
    crops_dir = sys.argv[1] if len(sys.argv) > 1 else "data/crops/test2"
    client = get_client()
    ensure_collection(client)
    add_video(client, crops_dir)
    total = client.count(COLLECTION).count
    print(f"Total dans la base : {total} images  ->  {Path(DB_PATH).resolve()}")
    client.close()
