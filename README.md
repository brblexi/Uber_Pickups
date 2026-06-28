# Uber Pickups NYC — Projet bloc 3 (Jedha CDSD)

Projet du bloc 3 de la certification *Concepteur Développeur en Science des Données* (Jedha), volet **apprentissage non-supervisé**.

À partir du dataset Uber NYC 2014 (~4.5 millions de courses, FiveThirtyEight), identification des *hot zones* de demande via clustering géographique, avec deux volets :

- une analyse comparative de deux algorithmes (KMeans et DBSCAN) restituée dans trois notebooks ;
- un dashboard interactif Streamlit permettant d'explorer les zones par jour de la semaine et par heure.

## Données

Dataset FiveThirtyEight — Uber pickups NYC, avril à septembre 2014.
Source : https://github.com/fivethirtyeight/uber-tlc-foil-response

Variables : `Date/Time`, `Lat`, `Lon`, `Base` (code TLC affilié). Pas de cible — d'où le recours au clustering non-supervisé.

## Organisation du dépôt

```
uber-pickups-nyc/
├── data/           CSV bruts (à télécharger, exclus de Git)
├── notebooks/      EDA, prototype clustering, généralisation
├── src/            Module ML réutilisable (clustering_pipeline.py)
└── app/            Dashboard Streamlit interactif
```

## Approche méthodologique

Démarche *start small, then generalize* :

1. **EDA** sur avril 2014 pour caractériser le terrain (560k pickups).
2. **Prototype** du clustering sur une fenêtre réduite (Vendredi 4 avril 18h, ~2 445 pickups) pour itérer rapidement et valider les choix d'hyperparamètres.
3. **Généralisation** via un module Python réutilisable validé sur 6 fenêtres temporelles différentes.
4. **Industrialisation** dans un dashboard Streamlit qui peut traiter n'importe quelle fenêtre.

## Partie 1 — EDA

Exploration temporelle et spatiale sur avril 2014. L'analyse révèle un piège classique : Mercredi semble être le jour le plus chargé en comptage brut, mais c'est un artefact calendaire (5 mercredis dans avril 2014 vs 4 vendredis). Après normalisation par occurrence, **Vendredi est le vrai pic** (~22 600 pickups/jour contre 12 800 le dimanche).

Profil horaire : double pic (commute matinal 7-8h, sortie bureau + soirée 16-21h), ratio pic/creux de **9.3×** entre 17h et 2h. Géographiquement, Manhattan domine massivement, avec des signatures distinctes des aéroports JFK et LaGuardia. Les outliers GPS (1 861 points hors NYC élargi, 0.33%) ont été retirés.

## Partie 2 — Prototype clustering

Comparaison rigoureuse de KMeans et DBSCAN sur la fenêtre prototype.

**KMeans** : choix du k via **4 métriques croisées** (Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz). Les métriques ne convergent pas (typique de données urbaines à structure quasi-continue), tranchage par interprétation métier : **k=7** (granularité quartier). Résultats : Silhouette = 0.40, Davies-Bouldin = 0.642, centroïdes interprétables (Midtown, Lower Manhattan, Upper East/West, Brooklyn, aéroports).

**DBSCAN** : utilisation de la distance **Haversine** (sphérique réelle, en km). Choix de `eps` via **k-distance graph**, coude à 0.5 km — cohérent métier (zone de chalandise d'un chauffeur). Avec `min_samples=10` : 4 clusters, 7.6% de bruit. Identifie naturellement les zones atypiques (aéroports, courses isolées) mais forme un méga-cluster pour tout Manhattan (zone trop dense pour être sub-segmentée).

**Décision** : KMeans retenu comme algorithme principal (tous les points assignés, centroïdes exploitables pour le positionnement opérationnel), DBSCAN conservé comme outil complémentaire pour la détection des zones atypiques.

```
cd notebooks
jupyter lab
```

## Partie 3 — Généralisation

Encapsulation du pipeline dans `src/clustering_pipeline.py` (9 fonctions, API unifiée `run_clustering(df, day_of_week, hour, algo, params)`).

Validation sur 6 fenêtres temporelles (Vendredi 18h, Lundi 8h, Samedi 23h, Dimanche 3h, Mardi 12h, Mercredi 17h) :

- **KMeans (k=7)** : Silhouette stable 0.40-0.52 sur toutes les fenêtres. Hyperparamètres réutilisables tels quels.
- **DBSCAN avec eps fixe** : le % de bruit varie de 5% (Vendredi 18h) à 24% (Dimanche 3h). Ne généralise pas.
- **DBSCAN avec eps adaptatif** (90e percentile du k-distance graph par fenêtre) : % de bruit stabilisé à ~7-10% partout. L'eps varie naturellement de 0.15 km (zone dense) à 1.18 km (zone éparse), s'adaptant à la densité locale.

Trade-off documenté : l'eps adaptatif rend la comparaison inter-fenêtres délicate (échelles différentes), mais c'est acceptable pour un dashboard où chaque fenêtre est analysée indépendamment.

## Partie 4 — Dashboard Streamlit

Application interactive avec sélecteurs jour × heure, toggle d'algorithme, et carte Plotly + tuiles OpenStreetMap. Optimisations performance via `@st.cache_data` (chargement des 4.5M pickups en ~30s la première fois puis instantané) et sampling intelligent à 8 000 points pour le rendu (clustering effectué sur l'intégralité).

Fonctionnalités notables :

- **Mini-heatmap 7×24** dans la sidebar (rappel visuel des pics, marqueur sur la cellule sélectionnée).
- **Mode comparaison** KMeans vs DBSCAN côte à côte sur la même fenêtre.
- **Section méthodologique** déroulable documentant les choix techniques.

Pour lancer en local :

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Insights métier identifiés

- **Identité du quartier** = driver dominant : les centroïdes restent stables géographiquement à travers les heures.
- **Brooklyn ressort fortement le samedi 23h** (signature nightlife), absent en semaine.
- **Aéroports** = micro-clusters structurels constants → flotte dédiée pertinente.
- **Ratio pic/creux de 9.3×** → justifie une stratégie de tarification dynamique et un repositionnement horaire des chauffeurs.

## Limites assumées

- Silhouette modéré (~0.40) : structure clusterable faible, inhérente aux données urbaines quasi-continues. C'est une caractéristique des données, pas un défaut du modèle.
- DBSCAN avec eps adaptatif sur Manhattan en heure de pointe fragmente excessivement (eps devient trop petit sur zone ultra-dense). Limite à connaître, contournée par l'usage de KMeans comme algo principal.
- Données 2014 : la méthodologie est transférable mais les patterns spécifiques peuvent avoir évolué.

Pour aller plus loin : HDBSCAN (densités variables), grilles hexagonales H3 (système open-sourcé par Uber lui-même), datasets plus récents.

## Installation

```
python -m venv .venv
.venv\Scripts\activate          # Windows
.venv/bin/activate              # Mac/Linux
pip install -r requirements.txt
```

Les CSV ne sont pas versionnés (270 Mo). À télécharger depuis le dépôt FiveThirtyEight et à placer dans `data/`.
