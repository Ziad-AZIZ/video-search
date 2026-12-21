"""
Étape 5a — Encodage des images découpées avec CLIP.

Chaque image de data/crops/<video>/ devient un vecteur de 512 nombres
(normalisé, pour comparer ensuite par similarité cosinus).
Les vecteurs sont enregistrés dans embeddings.npy, dans le même ordre que metadata.csv.

Usage :
    python core/embedder.py data/crops/test2
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

IMAGE_MODEL = "clip-ViT-B-32"  # encodeur d'images CLIP (compatible avec le modèle texte multilingue)

crops_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/crops/test2")
meta_path = crops_dir / "metadata.csv"
if not meta_path.exists():
    sys.exit(f"Pas de metadata.csv dans {crops_dir} : lance d'abord core/indexer.py")

with open(meta_path, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
print(f"{len(rows)} images à encoder dans {crops_dir}")

print(f"Chargement du modèle {IMAGE_MODEL} (téléchargé la 1re fois, ~600 Mo)...")
model = SentenceTransformer(IMAGE_MODEL, device="cpu")

BATCH = 64  # on charge les images par paquets : la mémoire reste faible même avec 100 000 images
t0 = time.time()
parts = []
for i in range(0, len(rows), BATCH):
    images = [Image.open(crops_dir / r["fichier"]).convert("RGB") for r in rows[i:i + BATCH]]
    parts.append(model.encode(images, batch_size=32, convert_to_numpy=True, normalize_embeddings=True))
    done = min(i + BATCH, len(rows))
    el = time.time() - t0
    print(f"\r  {done}/{len(rows)} images | reste ~{el / done * (len(rows) - done):.0f} s", end="")
emb = np.concatenate(parts) if parts else np.zeros((0, 512), np.float32)
dt = time.time() - t0

np.save(crops_dir / "embeddings.npy", emb.astype(np.float32))
print(f"\nTerminé : {emb.shape[0]} vecteurs de {emb.shape[1]} nombres en {dt:.1f} s "
      f"({dt / len(rows) * 1000:.0f} ms par image)")
print(f"Enregistré : {crops_dir / 'embeddings.npy'}")
