"""
Étape 7 — Interface web (Streamlit) du moteur de recherche vidéo.

Lancer depuis la racine du projet :
    streamlit run app/ui.py
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import sys
import time
from pathlib import Path

import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
from db import COLLECTION, get_client          # noqa: E402
from search import TEXT_MODEL, build_filter, search  # noqa: E402
from clips import make_clip                           # noqa: E402

VIDEOS_DIR = ROOT / "data" / "videos"
CLASSES = ["Toutes", "personne", "voiture", "velo", "moto", "bus", "camion"]

st.set_page_config(page_title="Recherche vidéo", page_icon="🔎", layout="wide")


# ---------- Ressources chargées une seule fois ----------
@st.cache_resource(show_spinner="Ouverture de la base Qdrant...")
def load_client():
    os.chdir(ROOT)  # la base locale est dans data/qdrant
    return get_client()


@st.cache_resource(show_spinner="Chargement du modèle CLIP multilingue...")
def load_text_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(TEXT_MODEL, device="cpu")


@st.cache_data
def video_duration(path):
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return max(1.0, n / fps)


client = load_client()
text_model = load_text_model()
videos = sorted(p.name for p in VIDEOS_DIR.glob("*.mp4"))

# ---------- Barre latérale : filtres ----------
st.sidebar.header("Filtres")
video = st.sidebar.selectbox("Vidéo", ["Toutes"] + videos)
classe = st.sidebar.selectbox("Classe", CLASSES, index=1)
t_range = None
if video != "Toutes":
    dur = video_duration(VIDEOS_DIR / video)
    t_range = st.sidebar.slider("Plage horaire (s)", 0.0, round(dur, 1), (0.0, round(dur, 1)), step=0.5)
top = st.sidebar.slider("Nombre de résultats", 1, 20, 5)
st.sidebar.caption(f"{client.count(COLLECTION).count} images indexées")

# ---------- Recherche ----------
st.title("🔎 Recherche vidéo en langage naturel")
st.caption("Décris une personne ou un véhicule : « homme avec une veste en jean et un sac à dos noir »")

with st.form("recherche"):
    c1, c2 = st.columns([5, 1])
    query = c1.text_input("Recherche", placeholder="ex. femme avec un jean bleu", label_visibility="collapsed")
    go = c2.form_submit_button("Rechercher", width="stretch")

if go and query.strip():
    flt = build_filter(None if classe == "Toutes" else classe,
                       None if video == "Toutes" else video,
                       t_range[0] if t_range else None, t_range[1] if t_range else None)
    t0 = time.time()
    st.session_state.results = search(client, text_model, query.strip(), top, flt)
    st.session_state.duration = time.time() - t0
    st.session_state.query = query.strip()
    st.session_state.pop("play", None)

# ---------- Lecteur vidéo (après un clic sur « Voir ») ----------
if "play" in st.session_state:
    p = st.session_state.play
    st.subheader(f"▶ {p['personne']}  —  {p['video']}, présent de {p['t_debut']:.1f} à {p['t_fin']:.1f} s")
    left, right = st.columns([1, 1])
    with left:
        try:
            with st.spinner("Préparation de l'extrait (personne encadrée)..."):
                clip = make_clip(VIDEOS_DIR / p["video"], (ROOT / p["image"]).parent,
                                 int(p["track_id"]), label=p["personne"],
                                 out_dir=ROOT / "data" / "clips")
            st.caption("Extrait : la personne est encadrée, le reste de l'image est assombri")
            st.video(str(clip), autoplay=True)
        except Exception as e:  # ex. index ancien sans persons.csv
            st.warning(f"Extrait indisponible ({e}). Vidéo complète :")
            st.video(str(VIDEOS_DIR / p["video"]), start_time=int(p["t_sec"]))
    with right:
        st.caption("Vidéo complète, au moment du passage")
        st.video(str(VIDEOS_DIR / p["video"]), start_time=int(p["t_debut"]))

# ---------- Résultats ----------
results = st.session_state.get("results")
if results is not None:
    st.write(f"**{len(results)} résultat(s)** pour « {st.session_state.query} » "
             f"en {st.session_state.duration * 1000:.0f} ms")
    if not results:
        st.info("Aucun résultat avec ces filtres.")
    per_row = 5
    for i in range(0, len(results), per_row):
        cols = st.columns(per_row)
        for col, (rank, (score, p)) in zip(cols, enumerate(results[i:i + per_row], i + 1)):
            with col:
                st.image(str(ROOT / p["image"]), width="stretch")
                st.markdown(f"**#{rank} · {p['personne']}**  \n"
                            f"score {score:.3f}  \n"
                            f"vu à {p['t_sec']:.1f} s (présent {p['t_debut']:.1f}–{p['t_fin']:.1f} s)")
                if st.button("▶ Voir dans la vidéo", key=f"play_{rank}", width="stretch"):
                    st.session_state.play = p
                    st.rerun()
