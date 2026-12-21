# 🔎 Recherche vidéo en langage naturel

Retrouver une personne ou un véhicule dans des heures de vidéo de surveillance **en tapant une simple description en français** — « homme avec une veste en jean et un sac à dos noir » — et revoir le moment exact où elle apparaît, **encadrée dans la vidéo**.

Projet du module **Vision Artificielle** — EHEIM Oujda, Génie Informatique (5ᵉ année).

> Fonctionne **sur CPU** (aucun GPU nécessaire), entièrement en local.

---

## Fonctionnement

```
Vidéo ─► YOLO11 (détection) ─► ByteTrack (suivi) ─► fusion des numéros (trajectoire + couleurs)
      ─► sélection des meilleures images ─► CLIP (images → vecteurs) ─► Qdrant (base vectorielle)

Requête en français ─► CLIP multilingue (texte → vecteur) ─► recherche + filtres ─► résultats
                                                                       ─► extrait vidéo, personne encadrée
```

| Étape | Outil | Rôle |
|---|---|---|
| Détection | **YOLO11n** (Ultralytics) | Trouver les personnes et véhicules dans chaque image |
| Suivi | **ByteTrack** | Garder le même numéro à une personne d'une image à l'autre |
| Fusion des numéros | **algorithme du projet** (`core/linking.py`) | Réunir une personne perdue puis retrouvée sous un autre numéro |
| Qualité des images | OpenCV | Marge, taille minimale, netteté (variance du Laplacien), rejet des personnes coupées par le bord, images réparties dans le temps |
| Vision-langage | **CLIP ViT-B/32** + **CLIP multilingue** (sentence-transformers) | Images et phrases (en français) dans le même espace de vecteurs |
| Base vectorielle | **Qdrant** (mode local) | Recherche par similarité, regroupée par personne, avec filtres (classe, vidéo, horaire) |
| Interface | **Streamlit** | Recherche, filtres, résultats, extrait vidéo avec la personne encadrée |

### Contribution : fusion des numéros de suivi

Dans une foule, le suivi perd une personne cachée puis lui donne un **nouveau numéro** — ou réutilise un ancien numéro **sur une autre personne**. `core/linking.py` corrige cela :

1. chaque numéro est **coupé en morceaux** dès qu'il disparaît plus d'1 s ;
2. un morceau B est **rattaché** à un morceau A s'il démarre ≤ 3 s après la fin de A, **là où A devait arriver** (direction et vitesse constantes, erreur mesurée en hauteurs de personne), avec une **taille** et des **couleurs du haut du corps** (histogramme HSV, coefficient de Bhattacharyya ≥ 0,75) comparables ;
3. les morceaux trop courts (< 0,3 s) ne sont jamais rattachés (vitesse non fiable).

Sur la vidéo de test : **35 → 32 personnes**, 4 fusions, toutes vérifiées visuellement (0 fausse fusion).

### Vidéos longues

- **Détection du mouvement** : YOLO n'est pas lancé quand la scène est vide et figée.
- **Traitement par morceaux** (10 min) : mémoire stable, résultats écrits au fur et à mesure.
- **Reprise** après interruption (`progress.json`).

---

## Résultats

Évaluation sur 15 requêtes annotées à la main (`eval/queries.json`), vidéo de foule filmée d'en haut :

| Variante | R@1 | R@5 | R@10 | Top-1 | MRR | Doublons@5 |
|---|---|---|---|---|---|---|
| **Avec fusion, meilleure image, requête enrichie** | **0,42** | **0,73** | **0,93** | **0,53** | **0,67** | **0** |
| Avec fusion, meilleure image, requête seule | 0,36 | 0,77 | 0,92 | 0,47 | 0,63 | 0 |
| Avec fusion, vecteur moyen, requête enrichie | 0,29 | 0,53 | 0,83 | 0,40 | 0,57 | 0 |
| Sans fusion, meilleure image, requête enrichie | 0,42 | 0,86 | 0,90 | 0,53 | 0,68 | 0,07 |

- Noter une personne par sa **meilleure image** est toujours meilleur que par son vecteur moyen.
- La **requête enrichie** (plusieurs formulations moyennées) améliore la 1re place.
- La **fusion** supprime les doublons et donne un comptage juste ; sur le classement, l'effet est dans la marge d'erreur.
- ⚠️ 15 requêtes : une requête = 6,7 points ; les écarts < 7 points ne sont pas significatifs.

**Performances (CPU Intel i7 10ᵉ gén., 16 Go RAM)** : détection ~10-13 FPS · encodage CLIP ~100 ms/image · recherche < 100 ms.

---

## Installation (Windows)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Utilisation

```powershell
# 1. Indexer une vidéo (placée dans data\videos\)
python core\indexer.py data\videos\ma_video.mp4
python core\embedder.py data\crops\ma_video
python core\db.py data\crops\ma_video

# 2. Interface web
streamlit run app\ui.py
```

Options utiles de l'indexeur : `--process-fps 5` (plus rapide), `--chunk-min 10`, `--restart`, `--no-fusion`, `--no-motion`.

Évaluation :
```powershell
streamlit run app\annotate.py --server.port 8502      # annoter des requêtes
python eval\evaluate.py --crops data\crops\ma_video
```

## Structure

```
core/   indexer.py · linking.py · clips.py · embedder.py · db.py · search.py
        test_yolo.py · test_tracking.py · test_search.py   (tests des étapes)
app/    ui.py (interface) · annotate.py (annotation)
eval/   evaluate.py · queries.json · results.csv
trackers/botsort_reid.yaml   (essai BoT-SORT + ReID, moins bon que ByteTrack ici)
```

## Limites et perspectives

- CLIP n'est pas fait pour reconnaître **un individu précis** : la similarité entre deux personnes différentes reste élevée (≈ 0,92) sur une vidéo vue d'en haut.
- Une personne présente pile à la jonction de deux morceaux de 10 min est comptée deux fois.
- Perspectives : évaluation sur un benchmark public (CUHK-PEDES, RSTPReid), indexation sur GPU pour les très longues vidéos, Qdrant en mode serveur (Docker), API FastAPI.

## Licence

MIT — voir [LICENSE](LICENSE).
