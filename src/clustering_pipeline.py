"""
Uber Pickups NYC - Clustering Pipeline
=======================================

Module réutilisable pour identifier les hot zones de pickups Uber via clustering
non-supervisé (KMeans / DBSCAN) sur une fenêtre temporelle paramétrable.

Conçu pour être appelé depuis :
- Un notebook d'analyse (Phase 3 - généralisation)
- Une application Streamlit (Phase 4 - dashboard)

Auteur : Projet certification Concepteur Développeur en Science des Données (Jedha)
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors

# ============================================================
# CONSTANTES
# ============================================================

# utilisée pour convertir radians ↔ km (Haversine). Le mettre en constante évite de retaper "6371" à plusieurs endroits
EARTH_RADIUS_KM = 6371.0

# zone géographique de référence - si on veut un jour changer (ex: tester sur Chicago), un seul endroit à modifier
NYC_BBOX = {
    'lat_min': 40.5, 'lat_max': 41.0,
    'lon_min': -74.3, 'lon_max': -73.7
}

# ordre canonique des jours de la semaine pour les visualisations
DOW_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday',
             'Friday', 'Saturday', 'Sunday']


# ============================================================
# CHARGEMENT & PREPROCESSING
# ============================================================

# encapsulation du preprocessing initial, avec 'filepaths' qui accepte aussi bien un seul chemin qu'une liste  
def load_uber_data(filepaths):
    """
    Charge et concatène un ou plusieurs CSV Uber 2014.

    Parameters
    ----------
    filepaths : str or list of str
        Chemin(s) vers les fichiers CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame avec colonnes ['Date/Time', 'Lat', 'Lon', 'Base'] +
        features temporelles dérivées ['day_of_week', 'hour', 'date'].
    """
    if isinstance(filepaths, str):
        filepaths = [filepaths]

    dfs = [pd.read_csv(fp) for fp in filepaths]
    df = pd.concat(dfs, ignore_index=True)

    # Parsing des dates au format pandas 'datetime'
    df['Date/Time'] = pd.to_datetime(df['Date/Time'], format='%m/%d/%Y %H:%M:%S')

    # Optimisation dtypes
    df['Lat'] = df['Lat'].astype('float32')
    df['Lon'] = df['Lon'].astype('float32')
    df['Base'] = df['Base'].astype('category')

    # Features temporelles dérivées
    df['day_of_week'] = df['Date/Time'].dt.day_name()
    df['hour'] = df['Date/Time'].dt.hour
    df['date'] = df['Date/Time'].dt.date

    return df


def clean_gps_outliers(df, bbox=None):
    """
    Retire les pickups dont les coordonnées GPS sont hors d'une bounding box 
    géographique (par défaut, NYC élargi : 5 boroughs + aéroports)
    (puisque les outliers déformeraient les centroïdes KMeans et écraseraient les visualisations)


    Parameters
    ----------
    df : pd.DataFrame
        Données avec colonnes 'Lat', 'Lon'.
    bbox : dict, optional
        Bounding box {'lat_min', 'lat_max', 'lon_min', 'lon_max'}.

    Returns
    -------
    pd.DataFrame
        DataFrame filtré.
    """
    if bbox is None:
        bbox = NYC_BBOX   # Par défaut : NYC élargi, mais on peut tester d'autres zones sans modifier le module

    mask = (
        df['Lat'].between(bbox['lat_min'], bbox['lat_max']) &
        df['Lon'].between(bbox['lon_min'], bbox['lon_max'])
    )
    return df[mask].copy()


def filter_time_window(df, day_of_week=None, hour=None, date=None):
    """
    Filtre le DataFrame par fenêtre temporelle (jour de la semaine, heure, 
    et/ou date précise). Tous les filtres sont optionnels et combinables

    C'est le cœur de la généralisation
    isoler n'importe quelle fenêtre temporelle pour l'analyser
    Flexibilité (single value ou liste) est essentielle pour le dashboard Streamlit 
    qui pourrait offrir des sélecteurs multiples
    
    La fonction accepte indifféremment un int (hour=18) ou une liste (hour=[17, 18])
    Grace à isinstance(hour, int) qui détecte le type et le transforme en liste si besoin

    Parameters
    ----------
    df : pd.DataFrame
        Données nettoyées.
    day_of_week : str or list, optional
        Jour(s) de la semaine (ex: 'Friday' ou ['Friday', 'Saturday']).
    hour : int or list, optional
        Heure(s) (ex: 18 ou [17, 18, 19]).
    date : str or pd.Timestamp, optional
        Date calendaire précise (ex: '2014-04-04').

    Returns
    -------
    pd.DataFrame
        Sous-ensemble filtré.
    """
    result = df

    if day_of_week is not None:
        days = [day_of_week] if isinstance(day_of_week, str) else day_of_week
        result = result[result['day_of_week'].isin(days)]

    if hour is not None:
        hours = [hour] if isinstance(hour, int) else hour
        result = result[result['hour'].isin(hours)]

    if date is not None:
        date_obj = pd.Timestamp(date).date()
        result = result[result['date'] == date_obj]

    return result.copy()


# ============================================================
# CLUSTERING
# ============================================================
def fit_kmeans(X, n_clusters=7, random_state=42, n_init=10):
    """
    Ajuste un modèle KMeans avec les hyperparamètres par défaut validés en phase 2 
    sur des coordonnées GPS ('X') et renvoie un dictionnaire structuré (pareil pour dbscan ensuite) 
    contenant le modèle, les labels, les centroïdes, et quelques métadonnées

    ! Interface unifiée permet à run_clustering() de gérer indifféremment KMeans ou DBSCAN sans logique conditionnelle complexe ! 


    Parameters
    ----------
    X : np.ndarray, shape (n, 2)
        Coordonnées [Lat, Lon] en degrés.
    n_clusters : int
        Nombre de clusters (k).
    random_state : int
        Graine pour reproductibilité.
    n_init : int
        Nombre d'initialisations différentes.

    Returns
    -------
    dict
        {'model', 'labels', 'centroids', 'n_clusters', 'n_noise'}
    """
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init).fit(X)
    return {
        'model': model,
        'labels': model.labels_,
        'centroids': model.cluster_centers_,  # (n_clusters, 2) en [Lat, Lon]
        'n_clusters': n_clusters,
        'n_noise': 0  # KMeans n'a pas de bruit - mais on le garde ici pour avoir la même structure en sortie que pour dbscan
    }


def fit_dbscan(X, eps_km=0.5, min_samples=10, adaptive_eps=False, eps_percentile=90):
    """
    Ajuste un modèle DBSCAN avec distance Haversine sur des coordonnées GPS ("X"), 
    avec option d'eps adaptatif (calculé via k-distance graph) pour la robustesse 
    sur fenêtres de densités variables

    EPS adaptatif:
    pour le formation de clusters sur densité variable 
    DBSCAN tolère des clusters plus "lâches" sur ces données peu denses
    (lorsque moins de densité, le 90e percentile est plus éloigné → eps grand, DBSCAN forme quand même un cluster
    points seraient définis comme du bruit sans çà - mais on garde tout de même ~10% de bruit !!!)

    Parameters
    ----------
    X : np.ndarray, shape (n, 2)
        Coordonnées [Lat, Lon] en degrés.
    eps_km : float
        Rayon de voisinage en kilomètres (ignoré si adaptive_eps=True).
    min_samples : int
        Nombre minimum de voisins pour être un core point.
    adaptive_eps : bool
        Si True, calcule eps comme le `eps_percentile`-ème percentile
        des distances au min_samples-ième voisin. Plus robuste sur des
        fenêtres temporelles de densités très variables.
    eps_percentile : int
        Percentile à utiliser pour eps adaptatif (90 par défaut).

    Returns
    -------
    dict
        {'model', 'labels', 'centroids', 'n_clusters', 'n_noise', 'eps_used_km'}
    """
    if adaptive_eps:
        k_dists = k_distance_diagnostic(X, k=min_samples)
        eps_km = float(np.percentile(k_dists, eps_percentile))

    X_rad = np.radians(X)
    eps_rad = eps_km / EARTH_RADIUS_KM

    model = DBSCAN(eps=eps_rad, min_samples=min_samples, metric='haversine').fit(X_rad)
    labels = model.labels_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()

    # Centroïdes = moyenne des points par cluster (en degrés)
    centroids = []
    for cluster_id in sorted(set(labels)):
        if cluster_id == -1:
            continue
        pts = X[labels == cluster_id]
        centroids.append(pts.mean(axis=0))
    centroids = np.array(centroids) if centroids else np.empty((0, 2))

    return {
        'model': model,
        'labels': labels,
        'centroids': centroids,
        'n_clusters': n_clusters,
        'n_noise': int(n_noise),
        'eps_used_km': eps_km
    }


"""
    EPS adaptatif
    Question type du jury : "Si vous comparez Vendredi 18h (eps=0.3) à Dimanche 3h (eps=1.18)
    comment justifier que les résultats sont comparables ?"

    Réponse : "Les résultats ne sont pas directement comparables au sens des distances absolues
    mais ils le sont au sens de la structure relative de densité. C'est exactement ce qu'on cherche:
    identifier les hot zones par rapport à leur contexte temporel, pas par rapport à une référence fixe arbitraire. 
    Un dimanche 3h, une zone avec 10 pickups dans 500 m est déjà chaude pour ce contexte."

    eps s'adapte à la densité de chaque fenêtre, garantissant un taux de bruit stable (~10%) 
    au lieu de varier de 5% à 24% avec un eps fixe
"""


# ============================================================
# ÉVALUATION
# ============================================================
def compute_metrics(X, labels):
    """
    Calcule les métriques de qualité du clustering (Silhouette, Davies-Bouldin) 
    en excluant automatiquement les points de bruit (-1) du calcul si présents

    Pour DBSCAN, exclut les points de bruit pour le calcul (sinon biaisé)

    Parameters
    ----------
    X : np.ndarray, shape (n, 2)
        Coordonnées originales.
    labels : np.ndarray, shape (n,)
        Labels de cluster (-1 pour bruit).

    Returns
    -------
    dict
        {'silhouette', 'davies_bouldin', 'n_clusters', 'n_noise', 'pct_noise'}
    """
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    pct_noise = n_noise / len(labels) * 100

    # Métriques uniquement si au moins 2 clusters
    if n_clusters < 2:
        return {
            'silhouette': float('nan'),
            'davies_bouldin': float('nan'),
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'pct_noise': pct_noise
        }

    # Exclure le bruit si présent
    if -1 in labels:
        mask = labels != -1
        X_eval, labels_eval = X[mask], labels[mask]
    else:
        X_eval, labels_eval = X, labels

    # sample_size pour accélérer sur grands datasets
    sample_size = min(2000, len(X_eval))
    sil = silhouette_score(X_eval, labels_eval, sample_size=sample_size, random_state=42)
    db = davies_bouldin_score(X_eval, labels_eval)

    return {
        'silhouette': round(sil, 3),
        'davies_bouldin': round(db, 3),
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'pct_noise': round(pct_noise, 1)
    }


# ============================================================
# PIPELINE INTÉGRÉ
# ============================================================
def run_clustering(df, day_of_week=None, hour=None, date=None,
                   algo='kmeans', params=None):
    """
    Pipeline end-to-end de clustering : filtrage temporel + ajustement de 
    l'algorithme choisi (kmeans/dbscan) + calcul des métriques. Renvoie un dict 
    contenant data, labels, centroïdes, métriques et config utilisée

    Parameters
    ----------
    df : pd.DataFrame
        Dataset complet (déjà nettoyé via clean_gps_outliers).
    day_of_week : str or list, optional
        Filtrage jour de la semaine.
    hour : int or list, optional
        Filtrage heure.
    date : str, optional
        Filtrage date précise (prioritaire sur day_of_week).
    algo : {'kmeans', 'dbscan'}
        Algorithme de clustering.
    params : dict, optional
        Paramètres spécifiques à l'algo :
        - kmeans : {'n_clusters': int}
        - dbscan : {'eps_km': float, 'min_samples': int}

    Returns
    -------
    dict
        {'data', 'labels', 'centroids', 'metrics', 'config'}
    """
    # Filtrage
    sub = filter_time_window(df, day_of_week=day_of_week, hour=hour, date=date)

    if len(sub) < 10:
        return {
            'data': sub,
            'labels': np.array([]),
            'centroids': np.empty((0, 2)),
            'metrics': {'error': f'Not enough data ({len(sub)} points)'},
            'config': {'algo': algo, 'params': params}
        }

    X = sub[['Lat', 'Lon']].values

    # Clustering
    params = params or {}
    if algo == 'kmeans':
        params.setdefault('n_clusters', 7)
        result = fit_kmeans(X, **params)
    elif algo == 'dbscan':
        params.setdefault('eps_km', 0.5)
        params.setdefault('min_samples', 10)
        result = fit_dbscan(X, **params)
    else:
        raise ValueError(f"Unknown algo: {algo}. Use 'kmeans' or 'dbscan'.")

    # Évaluation
    metrics = compute_metrics(X, result['labels'])

    return {
        'data': sub.assign(cluster=result['labels']),
        'labels': result['labels'],
        'centroids': result['centroids'],
        'metrics': metrics,
        'config': {
            'algo': algo,
            'params': params,
            'filter': {'day_of_week': day_of_week, 'hour': hour, 'date': date},
            'n_input': len(sub)
        }
    }


# ============================================================
# OUTILS DE DIAGNOSTIC
# ============================================================
def k_distance_diagnostic(X, k=10):
    """
    Calcule la distance au k-ième voisin pour chaque point (k-distance graph).

    Parameters
    ----------
    X : np.ndarray, shape (n, 2)
        Coordonnées [Lat, Lon] en degrés.
    k : int
        k-ième voisin à considérer (typiquement = min_samples).

    Returns
    -------
    np.ndarray
        Distances triées en kilomètres.
    """
    X_rad = np.radians(X)
    nn = NearestNeighbors(n_neighbors=k, metric='haversine').fit(X_rad)
    distances, _ = nn.kneighbors(X_rad)
    k_distances_km = np.sort(distances[:, -1]) * EARTH_RADIUS_KM
    return k_distances_km


def summarize_clusters(result):
    """
    Renvoie un résumé tabulaire des clusters d'un résultat.

    Parameters
    ----------
    result : dict
        Sortie de run_clustering().

    Returns
    -------
    pd.DataFrame
        Tableau avec id, taille, lat/lon centre, % du total.
    """
    if 'cluster' not in result['data'].columns:
        return pd.DataFrame()

    df = result['data']
    total = len(df)
    summary = df.groupby('cluster').agg(
        n_pickups=('Lat', 'size'),
        lat_center=('Lat', 'mean'),
        lon_center=('Lon', 'mean')
    ).round(4)
    summary['pct_total'] = (summary['n_pickups'] / total * 100).round(1)
    summary = summary.sort_values('n_pickups', ascending=False)

    # Renommage : -1 (bruit) en "noise"
    summary.index = ['noise' if i == -1 else f'C{i}' for i in summary.index]
    return summary
