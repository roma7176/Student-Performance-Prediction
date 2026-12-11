import pandas as pd
import streamlit as st

from utils.charts import cluster_scatter, silhouette_sweep
from utils.config import SUBJECT_NAMES
from utils.loaders import get_models
from utils.ml_core import cluster_profile
from utils.ui import finding, fmt, interpretation, page_header, show_chart, show_table

page_header("Clustering", "Group similar students without using the final grade.")

subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True)
cl = get_models()["clustering"][subject]
df, labels, db = cl["data"], cl["labels"], cl["dbscan"]

interpretation("The groups are made from 13 standardised features: age, study time, failures, absences, travel time, family relations, "
               "free time, going out, workday and weekend alcohol use, health, G1 and G2. <strong>G3 is not used</strong> to form the "
               "groups. It is only used afterwards to describe them. Cluster numbers are arbitrary names.")

# ---------------------------------------------------------------- 1. how many clusters?
st.markdown("## 1. How many clusters?")
best_km = int(cl["kmeans_sweep"].loc[cl["kmeans_sweep"]["Silhouette"].idxmax(), "K"])
best_ag = int(cl["agglo_sweep"].loc[cl["agglo_sweep"]["Silhouette"].idxmax(), "K"])
show_chart(silhouette_sweep(cl["kmeans_sweep"], cl["agglo_sweep"], f"{subject}: silhouette score for K = 2 to 7"))
finding(f"The silhouette score is highest at K = {best_km} for K-Means and K = {best_ag} for Agglomerative clustering. "
        "Our notebook uses K = 2 for both.")

# ---------------------------------------------------------------- 2. results of the three algorithms
st.markdown("## 2. Results of the three algorithms")
rows = []
for name in ["K-Means", "Agglomerative", "DBSCAN"]:
    sizes = pd.Series(labels[name]).value_counts().sort_index()
    rows.append({"Algorithm": name,
                 "Clusters": len(set(labels[name]) - {-1}),
                 "Students per cluster": " / ".join(str(int(v)) for k, v in sizes.items() if k != -1),
                 "Noise points": int((labels[name] == -1).sum()),
                 "Silhouette": fmt(cl["scores"][name], 3)})
show_table(pd.DataFrame(rows))
st.caption(f"DBSCAN settings found by our notebook's search: eps = {db['eps']}, min_samples = {db['min_samples']}. "
           "Its silhouette is calculated on non-noise students only. "
           f"Agreement between K-Means and Agglomerative (ARI): {cl['ari']:.3f}.")
if db["n_clusters"] < 2:
    interpretation("DBSCAN found only one cluster here, so a silhouette score between clusters cannot be calculated (n/a).")

# ---------------------------------------------------------------- 3. look at the groups
st.markdown("## 3. Look at the groups")
algo = st.radio("Algorithm", ["K-Means", "Agglomerative", "DBSCAN"], horizontal=True)
show_chart(cluster_scatter(cl["coords"], labels[algo], f"{subject}: {algo} (two PCA components)"))
st.caption(f"PCA squeezes the 13 features into 2 axes so we can draw them ({cl['pca_variance']:.0%} of the variation is kept). "
           "The plot is only a flat view, so groups can overlap on it even if they differ in the full data.")
profile = cluster_profile(df, labels[algo])
if len(profile):
    st.markdown("**Average values in each cluster** (original, unscaled values; noise points excluded)")
    show_table(profile.reset_index(), digits=2)
    if len(profile) == 2:
        hi, lo = (profile["G3"].idxmax(), profile["G3"].idxmin())
        p = profile
        finding(f"Cluster {hi} has the higher average final grade ({p.loc[hi, 'G3']:.2f} against {p.loc[lo, 'G3']:.2f}), "
                f"with G1 and G2 of {p.loc[hi, 'G1']:.1f} and {p.loc[hi, 'G2']:.1f} against {p.loc[lo, 'G1']:.1f} and {p.loc[lo, 'G2']:.1f}.")

interpretation(f"The silhouette scores are low (K-Means {cl['scores']['K-Means']:.2f}, Agglomerative {cl['scores']['Agglomerative']:.2f}), "
               "so the groups overlap. They are broad patterns, not clearly separated types of students. Our notebook does not "
               "label any group as at-risk, and we do not either.")

with st.expander("What do these numbers mean?"):
    st.markdown(
        "- **Silhouette score** (from -1 to 1): how well each student fits its own cluster compared with the nearest other cluster. "
        "Close to 1 means clearly separated groups, close to 0 means overlapping groups.\n"
        "- **ARI** (adjusted Rand index): how similar two groupings are. 1 means identical, 0 means no more similar than random. "
        "It compares two algorithms; it is not a quality score.\n"
        "- **Noise points** (DBSCAN only): students that do not belong to any dense group.\n"
        "- **K-Means / Agglomerative** need us to choose K. **DBSCAN** finds the number of groups itself from eps and min_samples.")
