"""
Uber Pickups NYC - Hot Zones Dashboard (v2)
============================================

Dashboard Streamlit pour explorer interactivement les hot zones de pickups Uber
à New York via clustering non-supervisé (KMeans / DBSCAN).

Nouveautés v2 :
- Mini-heatmap horaire dans la sidebar (vue d'ensemble des pics)
- Mode comparaison KMeans vs DBSCAN côte à côte (toggle)

Usage :
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Permet d'importer clustering_pipeline depuis src/
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from clustering_pipeline import (
    load_uber_data,
    clean_gps_outliers,
    run_clustering,
    summarize_clusters,
    DOW_ORDER,
)


# ============================================================
# CONFIGURATION DE LA PAGE
# ============================================================
st.set_page_config(
    page_title="Uber Hot Zones NYC",
    page_icon="🚖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CHARGEMENT DES DONNÉES (avec cache)
# ============================================================
@st.cache_data(show_spinner="Chargement des données Uber (4.5M pickups)... ⏳")
def load_full_dataset():
    """Charge les 6 mois de données 2014 et applique le nettoyage NYC.
    Mis en cache : ne s'exécute qu'une seule fois par session."""
    data_dir = ROOT / 'data'
    files = sorted([
        str(f) for f in data_dir.glob('uber-raw-data-*14.csv')
    ])
    if not files:
        st.error(f"❌ Aucun CSV trouvé dans {data_dir}")
        st.stop()

    df = load_uber_data(files)
    df = clean_gps_outliers(df)
    return df


@st.cache_data(show_spinner=False)
def get_global_stats(df):
    """Statistiques globales pour la sidebar (mis en cache)."""
    return {
        'n_total': len(df),
        'date_min': df['Date/Time'].min(),
        'date_max': df['Date/Time'].max(),
        'n_days': df['date'].nunique()
    }


@st.cache_data(show_spinner=False)
def compute_heatmap_data(df):
    """
    Pré-calcule la matrice jour × heure avec MOYENNE par occurrence.
    On normalise pour corriger le biais calendaire (certains jours apparaissent
    5 fois sur 6 mois, d'autres 4).
    """
    # Comptage par date calendaire (chaque (jour de semaine, heure) compté par jour)
    counts_by_date = df.groupby(['date', 'day_of_week', 'hour']).size().reset_index(name='n')
    # Moyenne par jour-de-semaine × heure
    avg = counts_by_date.groupby(['day_of_week', 'hour'])['n'].mean().reset_index()
    # Pivot pour obtenir matrice 7×24
    matrix = avg.pivot(index='day_of_week', columns='hour', values='n')
    # Réordonner les jours
    matrix = matrix.reindex(DOW_ORDER)
    return matrix


# ============================================================
# CALLBACK : exécution du clustering (avec cache)
# ============================================================
@st.cache_data(show_spinner=False)
def cached_clustering(_df_hash, day_of_week, hour, algo, params_tuple):
    """
    Wrapper cacheable autour de run_clustering.
    """
    df = st.session_state['df']
    params = dict(params_tuple)
    return run_clustering(
        df, day_of_week=day_of_week, hour=hour,
        algo=algo, params=params
    )


# ============================================================
# SIDEBAR — HEATMAP (vue d'ensemble des pics)
# ============================================================
def render_sidebar_heatmap(heatmap_data, selected_day, selected_hour):
    """
    Mini-heatmap ambiante dans la sidebar pour rappeler les pics jour×heure.
    Marqueur sur la cellule actuellement sélectionnée.
    """
    st.sidebar.markdown("### 🗓️ Vue d'ensemble jour × heure")
    st.sidebar.caption("Moyenne de pickups par fenêtre (sur 6 mois)")

    # Construction du heatmap Plotly compact
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=list(heatmap_data.columns),
        y=[d[:3] for d in heatmap_data.index],  # Mon, Tue, Wed, ...
        colorscale='YlOrRd',
        showscale=False,
        hovertemplate='%{y} à %{x}h<br>%{z:.0f} pickups<extra></extra>'
    ))

    # Marqueur : croix rouge sur la cellule sélectionnée
    selected_y = DOW_ORDER.index(selected_day)
    fig.add_trace(go.Scatter(
        x=[selected_hour],
        y=[selected_y],
        mode='markers',
        marker=dict(symbol='x-thin', size=14, color='blue',
                    line=dict(width=3, color='blue')),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.update_layout(
        height=200,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(
            tickmode='array',
            tickvals=[0, 6, 12, 18, 23],
            ticktext=['0h', '6h', '12h', '18h', '23h'],
            tickfont=dict(size=9),
            showgrid=False
        ),
        yaxis=dict(
            tickfont=dict(size=9),
            showgrid=False,
            autorange='reversed'  # Lundi en haut
        ),
        plot_bgcolor='white'
    )

    st.sidebar.plotly_chart(fig, use_container_width=True,
                            config={'displayModeBar': False})


# ============================================================
# SIDEBAR — FILTRES & PARAMÈTRES
# ============================================================
def render_sidebar_controls(stats, heatmap_data):
    st.sidebar.title("🎛️ Contrôles")

    st.sidebar.markdown("### 📅 Fenêtre temporelle")
    day_of_week = st.sidebar.selectbox(
        "Jour de la semaine",
        options=DOW_ORDER,
        index=4,  # Friday par défaut
        help="Filtre les pickups pour ce jour, agrégés sur les 6 mois"
    )
    hour = st.sidebar.slider(
        "Heure (24h)",
        min_value=0, max_value=23, value=18,
        help="Tranche horaire à analyser"
    )

    # Affichage de la mini-heatmap juste après les sélecteurs
    render_sidebar_heatmap(heatmap_data, day_of_week, hour)

    st.sidebar.markdown("---")

    # Toggle vue simple / comparaison
    st.sidebar.markdown("### 👁️ Mode d'affichage")
    view_mode = st.sidebar.radio(
        "Vue",
        options=['simple', 'comparison'],
        format_func=lambda x: {
            'simple': '📍 Vue simple (un algo)',
            'comparison': '⚖️ Comparaison KMeans vs DBSCAN'
        }[x],
        help="Vue simple = focus sur un algo. Comparaison = deux cartes côte à côte."
    )

    # Choix de l'algo et paramètres (uniquement en vue simple)
    if view_mode == 'simple':
        st.sidebar.markdown("### 🧠 Algorithme")
        algo = st.sidebar.radio(
            "Algorithme de clustering",
            options=['kmeans', 'dbscan'],
            format_func=lambda x: {'kmeans': '📍 KMeans', 'dbscan': '🌐 DBSCAN'}[x],
            horizontal=True
        )

        st.sidebar.markdown("### ⚙️ Hyperparamètres")
        if algo == 'kmeans':
            n_clusters = st.sidebar.slider(
                "Nombre de clusters (k)",
                min_value=2, max_value=20, value=7,
                help="Valeur optimale identifiée en Phase 2 : k=7"
            )
            params = {'n_clusters': n_clusters}
        else:
            adaptive = st.sidebar.checkbox(
                "eps adaptatif (recommandé)", value=True,
                help="Calcule eps automatiquement via k-distance graph (90e percentile)"
            )
            min_samples = st.sidebar.slider(
                "min_samples", min_value=3, max_value=30, value=10,
                help="Nombre minimum de voisins pour former un cluster"
            )
            if adaptive:
                params = {'adaptive_eps': True, 'min_samples': min_samples}
            else:
                eps_km = st.sidebar.slider(
                    "eps (km)", min_value=0.1, max_value=2.0, value=0.5, step=0.1,
                    help="Rayon de voisinage en kilomètres"
                )
                params = {'eps_km': eps_km, 'min_samples': min_samples}
        algo_params = {'algo': algo, 'params': params}
    else:
        # En vue comparaison, params figés (les valeurs optimales)
        st.sidebar.markdown("### ⚙️ Hyperparamètres (figés)")
        st.sidebar.caption("Valeurs optimales identifiées en Phases 2 & 3 :")
        st.sidebar.markdown(
            "- **KMeans** : k=7\n"
            "- **DBSCAN** : eps adaptatif (90e perc.), min_samples=10"
        )
        algo_params = {
            'kmeans_params': {'n_clusters': 7},
            'dbscan_params': {'adaptive_eps': True, 'min_samples': 10}
        }

    # Stats globales en bas
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Dataset global")
    st.sidebar.metric("Total pickups", f"{stats['n_total']:,}")
    st.sidebar.metric("Jours couverts", stats['n_days'])
    st.sidebar.caption(
        f"Du {stats['date_min'].strftime('%d/%m/%Y')} "
        f"au {stats['date_max'].strftime('%d/%m/%Y')}"
    )

    return day_of_week, hour, view_mode, algo_params


# ============================================================
# KPIs en haut (vue simple)
# ============================================================
def render_kpis(result):
    metrics = result['metrics']
    n_input = result['config']['n_input']

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Pickups analysés", f"{n_input:,}")
    col2.metric("Hot zones détectées", metrics['n_clusters'])

    if metrics['n_noise'] > 0:
        col3.metric("Points atypiques", f"{metrics['n_noise']:,}",
                    delta=f"{metrics['pct_noise']}%", delta_color="off")
    else:
        col3.metric("Points atypiques", "0",
                    help="KMeans force tous les points dans un cluster")

    sil = metrics.get('silhouette', float('nan'))
    if not pd.isna(sil):
        col4.metric("Silhouette score", f"{sil:.3f}",
                    help="Qualité du clustering (entre -1 et 1, plus haut = mieux)")
    else:
        col4.metric("Silhouette score", "N/A")


# ============================================================
# CARTE INTERACTIVE
# ============================================================
def build_map_figure(result, sample_size=8000, height=600):
    """Construit la figure Plotly de la carte (réutilisable)."""
    data = result['data']
    centroids = result['centroids']

    # Échantillonnage si trop de points
    if len(data) > sample_size:
        data_display = data.sample(sample_size, random_state=42)
    else:
        data_display = data

    data_display = data_display.copy()
    data_display['cluster_label'] = data_display['cluster'].apply(
        lambda c: 'noise' if c == -1 else f'C{c}'
    )

    # Mapping couleurs : gris pour bruit, palette Plotly pour les clusters
    color_seq = px.colors.qualitative.Plotly
    unique_labels = sorted(
        data_display['cluster_label'].unique(),
        key=lambda x: (-1 if x == 'noise' else int(x[1:]))
    )
    color_map = {}
    cluster_idx = 0
    for label in unique_labels:
        if label == 'noise':
            color_map[label] = 'lightgray'
        else:
            color_map[label] = color_seq[cluster_idx % len(color_seq)]
            cluster_idx += 1

    fig = px.scatter_mapbox(
        data_display,
        lat='Lat', lon='Lon',
        color='cluster_label',
        color_discrete_map=color_map,
        category_orders={'cluster_label': unique_labels},
        zoom=10.5,
        center={'lat': 40.75, 'lon': -73.97},
        height=height,
        opacity=0.6,
        labels={'cluster_label': 'Cluster'}
    )

    # Centroïdes en étoiles rouges
    if len(centroids) > 0:
        centroid_df = pd.DataFrame(centroids, columns=['Lat', 'Lon'])
        centroid_df['label'] = [f'C{i}' for i in range(len(centroids))]

        fig.add_trace(go.Scattermapbox(
            lat=centroid_df['Lat'], lon=centroid_df['Lon'],
            mode='markers+text',
            marker=dict(size=18, color='red', symbol='star'),
            text=centroid_df['label'],
            textposition='top center',
            textfont=dict(size=14, color='black', family='Arial Black'),
            name='Centroïdes',
            hovertemplate='<b>%{text}</b><br>Lat: %{lat:.4f}<br>Lon: %{lon:.4f}<extra></extra>'
        ))

    fig.update_layout(
        mapbox_style="open-street-map",
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01,
                    bgcolor='rgba(255,255,255,0.8)')
    )
    return fig


def render_map_single(result):
    """Affichage simple : une seule carte."""
    data = result['data']
    fig = build_map_figure(result)

    if len(data) > 8000:
        st.caption(
            f"ℹ️ Affichage d'un échantillon de 8 000 points sur {len(data):,} "
            "pour la lisibilité (clustering effectué sur tout)."
        )
    st.plotly_chart(fig, use_container_width=True)


def render_map_comparison(result_km, result_db):
    """Vue comparaison : 2 cartes côte à côte."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📍 KMeans (k=7)")
        fig_km = build_map_figure(result_km, height=500)
        st.plotly_chart(fig_km, use_container_width=True)
        _render_mini_kpis(result_km)

    with col2:
        st.markdown("#### 🌐 DBSCAN (eps adaptatif)")
        fig_db = build_map_figure(result_db, height=500)
        st.plotly_chart(fig_db, use_container_width=True)
        _render_mini_kpis(result_db)


def _render_mini_kpis(result):
    """Mini-KPIs sous chaque carte en vue comparaison."""
    m = result['metrics']
    sil = m.get('silhouette', float('nan'))
    db_idx = m.get('davies_bouldin', float('nan'))

    c1, c2, c3 = st.columns(3)
    c1.metric("Clusters", m['n_clusters'])
    if m['n_noise'] > 0:
        c2.metric("Bruit", f"{m['pct_noise']}%")
    else:
        c2.metric("Bruit", "0%")
    c3.metric("Silhouette", f"{sil:.3f}" if not pd.isna(sil) else "N/A")


# ============================================================
# TABLEAU RÉCAP DES CLUSTERS
# ============================================================
def render_cluster_table(result, title="📋 Détail des hot zones identifiées"):
    summary = summarize_clusters(result)
    if summary.empty:
        st.info("Aucun cluster à afficher.")
        return

    st.subheader(title)
    st.dataframe(
        summary.style.format({
            'lat_center': '{:.4f}',
            'lon_center': '{:.4f}',
            'pct_total': '{:.1f}%'
        }),
        use_container_width=True
    )


def render_cluster_tables_comparison(result_km, result_db):
    """Tableaux récap côte à côte en vue comparaison."""
    col1, col2 = st.columns(2)
    with col1:
        render_cluster_table(result_km, title="📋 KMeans — détail")
    with col2:
        render_cluster_table(result_db, title="📋 DBSCAN — détail")


# ============================================================
# SECTION MÉTHODOLOGIQUE
# ============================================================
def render_methodology():
    with st.expander("📚 Méthodologie & justification des choix"):
        st.markdown("""
        ### Pipeline appliqué
        1. **Chargement** des 6 mois de données 2014 (~4.5M pickups)
        2. **Nettoyage** : suppression des outliers GPS (hors bounding box NYC élargi)
        3. **Filtrage temporel** : jour de la semaine + heure sélectionnés
        4. **Clustering** sur les coordonnées (Lat, Lon)
        5. **Évaluation** : Silhouette + Davies-Bouldin

        ### KMeans (k=7)
        - **Distance** : Euclidienne sur coordonnées brutes
        - **Initialisation** : k-means++ (défaut sklearn)
        - **n_init = 10** : 10 initialisations pour robustesse
        - **random_state = 42** : reproductibilité
        - **Choix de k** : justifié en Phase 2 via Elbow + Silhouette + Davies-Bouldin + Calinski-Harabasz
        - **Centroïdes** : directement interprétables en coordonnées GPS

        ### DBSCAN
        - **Distance** : Haversine (sphérique réelle, en km)
        - **min_samples = 10** : densité minimale d'une zone
        - **eps adaptatif** : 90e percentile du k-distance graph par fenêtre
        - **Points isolés** : marqués comme bruit (label -1) plutôt que forcés dans un cluster
        - **Cohérence inter-fenêtres** : eps adaptatif maintient ~10% de bruit stable

        ### Métriques utilisées
        - **Silhouette score** ∈ [-1, 1] : cohésion intra + séparation inter (plus haut = mieux)
        - **Davies-Bouldin index** : ratio dispersion/séparation (plus bas = mieux)
        """)


# ============================================================
# APP PRINCIPALE
# ============================================================
def main():
    st.title("🚖 Uber Hot Zones NYC")
    st.markdown(
        "Identification des zones de forte demande Uber via "
        "**clustering non-supervisé** (KMeans / DBSCAN). "
        "Sélectionnez une fenêtre temporelle dans la sidebar 👈"
    )

    # Chargement
    df = load_full_dataset()
    st.session_state['df'] = df
    stats = get_global_stats(df)
    heatmap_data = compute_heatmap_data(df)

    # Sidebar
    day_of_week, hour, view_mode, algo_params = render_sidebar_controls(
        stats, heatmap_data
    )

    # Sous-titre dynamique
    st.markdown(f"### 📍 {day_of_week} à {hour}h")

    # ============================================================
    # MODE SIMPLE : 1 algo, 1 carte
    # ============================================================
    if view_mode == 'simple':
        algo = algo_params['algo']
        params = algo_params['params']
        params_tuple = tuple(sorted(params.items()))

        with st.spinner(f"Clustering {algo.upper()} en cours..."):
            result = cached_clustering(len(df), day_of_week, hour, algo, params_tuple)

        if 'error' in result.get('metrics', {}):
            st.warning(f"⚠️ {result['metrics']['error']}")
            return

        st.markdown(f"**Algorithme** : {algo.upper()}")
        render_kpis(result)
        st.markdown("---")
        st.subheader("🗺️ Carte des hot zones")
        render_map_single(result)
        render_cluster_table(result)

    # ============================================================
    # MODE COMPARAISON : 2 algos, 2 cartes côte à côte
    # ============================================================
    else:
        st.markdown("**Mode comparaison** : KMeans et DBSCAN sur la même fenêtre")

        km_params = algo_params['kmeans_params']
        db_params = algo_params['dbscan_params']

        with st.spinner("Calcul KMeans + DBSCAN..."):
            result_km = cached_clustering(
                len(df), day_of_week, hour, 'kmeans',
                tuple(sorted(km_params.items()))
            )
            result_db = cached_clustering(
                len(df), day_of_week, hour, 'dbscan',
                tuple(sorted(db_params.items()))
            )

        if 'error' in result_km.get('metrics', {}) or 'error' in result_db.get('metrics', {}):
            st.warning("⚠️ Pas assez de données pour cette fenêtre.")
            return

        # Carte unique pour le nombre de pickups (commun aux deux)
        st.info(
            f"📊 **{result_km['config']['n_input']:,} pickups** analysés "
            f"(identique pour les deux algos — même fenêtre)"
        )

        render_map_comparison(result_km, result_db)
        st.markdown("---")
        render_cluster_tables_comparison(result_km, result_db)

        # Insight comparatif
        st.markdown("---")
        with st.expander("🔍 Lecture comparative — points clés"):
            st.markdown(f"""
            **KMeans** crée toujours 7 clusters, force tous les points à appartenir
            à l'un d'eux. Utile pour positionner systématiquement des chauffeurs.

            **DBSCAN** détecte {result_db['metrics']['n_clusters']} clusters et isole
            {result_db['metrics']['pct_noise']}% de points comme atypiques (bruit).
            Reflète la structure de densité réelle.

            - **Si l'objectif est "où poster mes chauffeurs ?"** → KMeans
            - **Si l'objectif est "quelles sont les zones vraiment denses ?"** → DBSCAN
            - **Combiner les deux** donne une vision complète : KMeans pour l'allocation
              opérationnelle, DBSCAN pour identifier les zones atypiques nécessitant
              une stratégie dédiée (ex: aéroports).
            """)

    st.markdown("---")
    render_methodology()

    st.markdown("---")
    st.caption(
        "Projet Uber Pickups NYC — Certification Concepteur Développeur en "
        "Science des Données (Jedha) | Bloc 3 : Analyse prédictive"
    )


if __name__ == "__main__":
    main()