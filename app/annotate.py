"""
Étape 8a — Outil d'annotation pour l'évaluation.

Pour chaque requête, tu coches les personnes qui correspondent vraiment (la « vérité terrain »).
Les annotations sont enregistrées dans eval/queries.json.

Lancer depuis la racine du projet (Streamlit de l'interface arrêté, ou sur un autre port) :
    streamlit run app/annotate.py --server.port 8502
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "eval" / "queries.json"

st.set_page_config(page_title="Annotation", page_icon="✅", layout="wide")


@st.cache_data
def load_persons(crops_dir):
    """Une fiche par personne : son image du milieu, ses horodatages, ses numéros d'origine."""
    with open(Path(crops_dir) / "metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(list)
    for r in rows:
        by[r["track_id"]].append(r)
    persons = []
    for pid, rs in sorted(by.items(), key=lambda kv: int(kv[0])):
        r = rs[len(rs) // 2]
        persons.append({"cle": f"{Path(r['video']).stem}#{pid}", "classe": r["classe"],
                        "image": str(Path(crops_dir) / r["fichier"]),
                        "t": f"{float(r['t_debut']):.1f}–{float(r['t_fin']):.1f} s",
                        "origines": [int(x) for x in r["numeros_origine"].split("+")]})
    return persons


def load_queries():
    return json.loads(QUERIES.read_text(encoding="utf-8")) if QUERIES.exists() else []


def save_queries(q):
    QUERIES.parent.mkdir(exist_ok=True)
    QUERIES.write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")


crops_dirs = sorted(p for p in (ROOT / "data" / "crops").iterdir() if (p / "metadata.csv").exists())
crops_dir = st.sidebar.selectbox("Vidéo indexée", crops_dirs, format_func=lambda p: p.name)
persons = [p for p in load_persons(str(crops_dir))]
only_persons = st.sidebar.checkbox("Seulement les personnes", value=True)
if only_persons:
    persons = [p for p in persons if p["classe"] == "personne"]
queries = load_queries()

st.title("✅ Annotation des requêtes")
st.caption("1) Écris une requête  2) Coche TOUTES les personnes qui correspondent  3) Enregistre")

query = st.text_input("Requête", placeholder="ex. homme avec une veste en jean et un sac à dos noir")
checked = []
per_row = 8
for i in range(0, len(persons), per_row):
    cols = st.columns(per_row)
    for col, p in zip(cols, persons[i:i + per_row]):
        with col:
            st.image(p["image"], width="stretch")
            if st.checkbox(f"#{p['cle'].split('#')[1]}", key=f"{query}|{p['cle']}", help=p["t"]):
                checked.append(p)

if st.button("💾 Enregistrer cette requête", type="primary", disabled=not (query.strip() and checked)):
    queries = [q for q in queries if q["requete"] != query.strip()]
    queries.append({"requete": query.strip(), "video": crops_dir.name + ".mp4",
                    "personnes": [p["cle"] for p in checked],
                    "origines": [p["origines"] for p in checked]})
    save_queries(queries)
    st.success(f"Enregistrée : « {query.strip()} » -> {len(checked)} personne(s)")

st.sidebar.header(f"{len(queries)} requête(s) annotée(s)")
for i, q in enumerate(queries):
    c1, c2 = st.sidebar.columns([5, 1])
    c1.write(f"**{q['requete']}**  \n{', '.join(q['personnes'])}")
    if c2.button("🗑", key=f"del{i}"):
        save_queries([x for x in queries if x is not q])
        st.rerun()
