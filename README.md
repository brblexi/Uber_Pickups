# Uber Pickups NYC

Projet de clustering non-supervisé du bloc 3 — certification *Concepteur Développeur en Science des Données* (Jedha).

Objectif : identifier les *hot zones* de pickups Uber à New York en utilisant deux algorithmes de clustering (KMeans et DBSCAN), puis restituer les résultats dans un dashboard Streamlit interactif.

## Données

Dataset FiveThirtyEight — Uber pickups NYC d'avril à septembre 2014, environ 4.5 millions de courses.
Source : https://github.com/fivethirtyeight/uber-tlc-foil-response

Colonnes : `Date/Time`, `Lat`, `Lon`, `Base`.

## Structure du projet

```
├── data/           CSV bruts (non versionnés, à télécharger)
├── notebooks/      3 notebooks (EDA, prototype, généralisation)
├── src/            Module clustering_pipeline.py réutilisable
└── app/            Dashboard Streamlit
```

## Démarche

L'approche suit une logique *start small, then generalize* :

1. **EDA** (`01_EDA.ipynb`) — Exploration temporelle et spatiale sur avril 2014.
2. **Prototype** (`02_Prototype_clustering.ipynb`) — Comparaison KMeans / DBSCAN sur une fenêtre réduite (Vendredi 4 avril 18h).
3. **Généralisation** (`03_Generalisation.ipynb`) — Validation du pipeline sur plusieurs fenêtres temporelles.
4. **Dashboard** (`app/streamlit_app.py`) — Application interactive permettant d'explorer toute fenêtre jour × heure.

## Principaux résultats

- **KMeans (k=7)** : Silhouette = 0.40, clusters interprétables (Midtown, Lower Manhattan, Brooklyn, aéroports).
- **DBSCAN (Haversine, eps adaptatif)** : identifie environ 4 clusters + ~10% de bruit stable sur toutes les fenêtres testées.
- **KMeans retenu comme algorithme principal** (tous les points assignés, centroïdes GPS interprétables), DBSCAN utilisé en complément pour détecter les zones atypiques.

## Installation

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1 # Powershell
# .venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Les CSV ne sont pas versionnés (~270 Mo). À télécharger depuis le dépôt FiveThirtyEight et à placer dans `data/`.

## Utilisation

Pour les notebooks :

```bash
jupyter lab
```

Pour le dashboard :

```bash
streamlit run app/streamlit_app.py
```
