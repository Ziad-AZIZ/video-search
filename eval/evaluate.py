"""
Étape 8b — Évaluation chiffrée de la recherche.

Pour chaque requête annotée (eval/queries.json), on mesure :
  - Recall@K   : part des bonnes personnes retrouvées dans les K premiers résultats (K = 1, 5, 10)
  - Top-1      : la 1re réponse est-elle bonne ?
  - MRR        : 1 / rang de la 1re bonne réponse (1 = parfait, 0,5 = 2e place...)
  - Doublons@5 : nombre moyen de résultats EN DOUBLE (même vraie personne) dans les 5 premiers
et on compare plusieurs variantes :
  - score d'une personne = sa MEILLEURE image (ce que fait Qdrant)  ou  vecteur MOYEN de ses images
  - requête seule  ou  requête enrichie (plusieurs formulations moyennées : "une photo de ...")
  - avec ou sans fusion des numéros (si un index sans fusion est fourni)

Correspondance résultat <-> bonne réponse : par morceaux de trajectoire (même numéro de suivi
ET périodes qui se chevauchent), ce qui marche quel que soit l'index (avec ou sans fusion).

Usage :
    python eval/evaluate.py --crops data/crops/test2
    python eval/evaluate.py --crops data/crops/test2 --sans-fusion data_sans_fusion/crops/test2
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
TEMPLATES = ["{}", "une photo de {}", "une photo d'une personne : {}", "image de vidéosurveillance : {}"]
KS = (1, 5, 10)
TOL = 0.05  # s


def load_segments(crops_dir):
    """{personne -> [(numéro de suivi, début, fin)]} depuis persons.csv."""
    segs = defaultdict(list)
    with open(Path(crops_dir) / "persons.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            segs[r["personne"]].append((int(r["track_id"]), float(r["t0"]), float(r["t1"])))
    return segs


def load_index(crops_dir):
    """Personnes de l'index : vecteurs de leurs images et morceaux de trajectoire."""
    crops_dir = Path(crops_dir)
    with open(crops_dir / "metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    emb = np.load(crops_dir / "embeddings.npy")
    segs = load_segments(crops_dir)
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["track_id"]].append(i)
    persons = []
    for pid, ii in idx.items():
        if rows[ii[0]]["classe"] != "personne":
            continue
        mean = emb[ii].mean(axis=0)
        persons.append({"pid": pid, "segs": segs[pid], "images": emb[ii], "moyen": mean / np.linalg.norm(mean)})
    return persons


def same_person(segs_a, segs_b):
    """Vrai si deux personnes partagent un morceau de trajectoire (même numéro, périodes communes)."""
    return any(ta == tb and a0 <= b1 + TOL and b0 <= a1 + TOL
               for ta, a0, a1 in segs_a for tb, b0, b1 in segs_b)


def encode_query(model, q, enrich):
    texts = [t.format(q) for t in TEMPLATES] if enrich else [q]
    v = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).mean(axis=0)
    return v / np.linalg.norm(v)


def rank_persons(persons, qv, mode):
    scores = [float((p["images"] @ qv).max()) if mode == "meilleure image" else float(p["moyen"] @ qv)
              for p in persons]
    return [persons[i] for i in np.argsort(scores)[::-1]]


def evaluate(persons, queries, ref_segs, model, mode, enrich):
    res = {f"R@{k}": [] for k in KS} | {"Top-1": [], "MRR": [], "Doublons@5": []}
    details = []
    for q in queries:
        gt = [ref_segs[key.split("#")[1]] for key in q["personnes"]]  # bonnes réponses (morceaux)
        ranked = rank_persons(persons, encode_query(model, q["requete"], enrich), mode)

        for k in KS:
            top = ranked[:k]
            res[f"R@{k}"].append(sum(any(same_person(p["segs"], g) for p in top) for g in gt) / len(gt))
        first = next((i for i, p in enumerate(ranked) if any(same_person(p["segs"], g) for g in gt)), None)
        res["Top-1"].append(1.0 if first == 0 else 0.0)
        res["MRR"].append(0.0 if first is None else 1 / (first + 1))
        # doublons : pour chaque bonne personne, résultats en trop qui la représentent dans le top 5
        res["Doublons@5"].append(sum(max(0, sum(same_person(p["segs"], g) for p in ranked[:5]) - 1)
                                     for g in gt))
        details.append({"requete": q["requete"], "rang_1re_bonne": "-" if first is None else first + 1,
                        "top5": " ".join(p["pid"] for p in ranked[:5])})
    return {k: float(np.mean(v)) for k, v in res.items()}, details


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/crops/test2", help="index évalué (avec fusion)")
    ap.add_argument("--sans-fusion", help="dossier crops d'un index créé avec --no-fusion")
    ap.add_argument("--queries", default="eval/queries.json")
    a = ap.parse_args()

    queries = json.loads(Path(a.queries).read_text(encoding="utf-8"))
    ref_segs = load_segments(a.crops)  # les annotations ont été faites sur l'index avec fusion
    missing = [k for q in queries for k in q["personnes"] if k.split("#")[1] not in ref_segs]
    if missing:
        print(f"Attention : personnes annotées introuvables dans l'index : {missing}")
    print(f"{len(queries)} requêtes annotées")
    model = SentenceTransformer(TEXT_MODEL, device="cpu")

    indexes = [("avec fusion", a.crops)] + ([("sans fusion", a.sans_fusion)] if a.sans_fusion else [])
    table, all_details = [], []
    for fusion_name, crops in indexes:
        persons = load_index(crops)
        for mode in ("meilleure image", "vecteur moyen"):
            for enrich in (False, True):
                m, det = evaluate(persons, queries, ref_segs, model, mode, enrich)
                name = f"{fusion_name} | {mode} | {'requête enrichie' if enrich else 'requête seule'}"
                table.append({"variante": name, **{k: round(v, 3) for k, v in m.items()}})
                all_details += [{"variante": name, **d} for d in det]

    cols = ["variante"] + [f"R@{k}" for k in KS] + ["Top-1", "MRR", "Doublons@5"]
    w = max(len(r["variante"]) for r in table)
    print("\n" + "  ".join(c.ljust(w) if c == "variante" else c.rjust(10) for c in cols))
    for r in table:
        print("  ".join(str(r[c]).ljust(w) if c == "variante" else f"{r[c]:10.3f}" for c in cols))

    out = Path("eval")
    for name, data in (("results.csv", table), ("details.csv", all_details)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            wr.writeheader()
            wr.writerows(data)
    print("\nRésultats : eval/results.csv  |  détail par requête : eval/details.csv")
