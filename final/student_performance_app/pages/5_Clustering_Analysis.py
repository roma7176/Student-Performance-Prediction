import pandas as pd
import streamlit as st

from utils.config import SUBJECT_NAMES
from utils.ml_core import cluster_profile
from utils.model_loader import get_artifacts
from utils.ui import callout, fmt, page_header, show_chart, show_table, stat_cards
from utils.visualizations import cluster_scatter, cluster_sizes, silhouette_sweep

page_header("Clustering", "Group similar students with K-Means, Agglomerative clustering and DBSCAN (Part 5 of the notebook).")

art = get_artifacts()
subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True, key="clu_subject")
cl = art["clustering"][subject]
df, coords, labels = cl["data"], cl["coords"], cl["labels"]

callout("<strong>How the groups were formed.</strong> 13 standardised features (age, study time, failures, absences, travel time, family "
        "relations, free time, going out, workday and weekend alcohol use, health, G1 and G2). G3 is <strong>not</strong> used to "
        "form clusters; it only appears in the profile tables to describe the groups afterwards. Cluster numbers are arbitrary labels.", "steel")


def describe(profile: pd.DataFrame) -> str:
    """Neutral comparison of two cluster profiles, written from the numbers only."""
    if len(profile) != 2:
        return ""
    a, b = profile.index[0], profile.index[1]
    hi, lo = (a, b) if profile.loc[a, "G3"] >= profile.loc[b, "G3"] else (b, a)
    p = profile
    return (f"Cluster {hi} has the higher average final grade ({p.loc[hi, 'G3']:.2f} against {p.loc[lo, 'G3']:.2f}) "
            f"and higher G1 and G2 ({p.loc[hi, 'G1']:.1f} and {p.loc[hi, 'G2']:.1f} against {p.loc[lo, 'G1']:.1f} and {p.loc[lo, 'G2']:.1f}). "
            f"Average failures are {p.loc[hi, 'failures']:.2f} against {p.loc[lo, 'failures']:.2f}, and average absences "
            f"{p.loc[hi, 'absences']:.1f} against {p.loc[lo, 'absences']:.1f}. These are broad similarity groups, not verified student types.")


def algorithm_view(name: str, note: str):
    lab = labels[name]
    sizes = pd.Series(lab).value_counts().sort_index()
    stat_cards([("Silhouette score", fmt(cl["scores"][name], 4), "all students"),
                ("Clusters", f"{len(set(lab)) - (1 if -1 in lab else 0)}"),
                ("Cluster sizes", " / ".join(str(int(v)) for v in sizes.values))])
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1:
        show_chart(cluster_scatter(coords, lab, f"{subject}: {name} on two PCA components"))
    with c2:
        show_chart(cluster_sizes(lab, "Students per cluster", height=420))
    st.caption(f"{note} PCA keeps {cl['pca_variance']:.1%} of the variance in 2 dimensions, so the plot is only a projection of the 13 features.")
    prof = cluster_profile(df, lab)
    st.markdown("**Cluster profile (average of the original, unscaled values)**")
    show_table(prof.reset_index(), digits=2)
    text = describe(prof)
    if text:
        callout(text)


tab_km, tab_ag, tab_db, tab_cmp = st.tabs(["K-Means", "Agglomerative", "DBSCAN", "Compare algorithms"])

with tab_km:
    algorithm_view("K-Means", "K = 2 had the highest silhouette score among K = 2 to 7.")
with tab_ag:
    algorithm_view("Agglomerative", "Ward linkage with K = 2, the same K as K-Means.")
    st.metric("Agreement with K-Means (Adjusted Rand Index)", f"{cl['ari']:.4f}")
    st.caption("ARI measures how similar two algorithms' groupings are. It is not a quality score.")

with tab_db:
    db = cl["dbscan"]
    sil = cl["scores"]["DBSCAN"]
    stat_cards([("eps", f"{db['eps']}"), ("min_samples", f"{db['min_samples']}"), ("Clusters found", f"{db['n_clusters']}"),
                ("Noise points", f"{db['noise']}", f"{db['noise_pct']}% of students"),
                ("Silhouette", fmt(sil, 4), "non-noise students only" if db["n_clusters"] >= 2 else "needs 2 or more clusters")])
    st.caption(f"Parameter choice: {db['reason']}")
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1:
        show_chart(cluster_scatter(coords, labels["DBSCAN"], f"{subject}: DBSCAN on two PCA components"))
    with c2:
        show_chart(cluster_sizes(labels["DBSCAN"], "Students per cluster and noise", height=420))
    if db["n_clusters"] == 1:
        callout("DBSCAN found <strong>one</strong> cluster here, so a silhouette score between clusters is not defined. "
                "The remaining points are noise.")
    prof = cluster_profile(df, labels["DBSCAN"])
    if len(prof):
        st.markdown("**Cluster profile, noise excluded**")
        show_table(prof.reset_index(), digits=2)
        text = describe(prof)
        if text:
            callout(text)
    with st.expander("All DBSCAN parameter combinations tested"):
        show_table(db["search"].drop(columns=["Score note"]), digits=3)

with tab_cmp:
    rows = []
    for s in SUBJECT_NAMES:
        c = art["clustering"][s]
        rows.append({"Dataset": s, "K-Means": c["scores"]["K-Means"], "Agglomerative": c["scores"]["Agglomerative"],
                     "DBSCAN (non-noise only)": c["scores"]["DBSCAN"], "DBSCAN clusters": c["dbscan"]["n_clusters"],
                     "DBSCAN noise %": c["dbscan"]["noise_pct"], "ARI (K-Means vs Agglomerative)": c["ari"]})
    show_table(pd.DataFrame(rows), digits=4, best_max=["K-Means", "Agglomerative", "DBSCAN (non-noise only)"])
    show_chart(silhouette_sweep(cl["kmeans_sweep"], cl["agglo_sweep"], f"{subject}: silhouette score for K = 2 to 7"))
    km, ag, dbs = cl["scores"]["K-Means"], cl["scores"]["Agglomerative"], cl["scores"]["DBSCAN"]
    noise_pct = cl["dbscan"]["noise_pct"]
    if pd.notna(dbs):
        db_text = (f"DBSCAN reaches {dbs:.3f} on non-noise students, but {noise_pct}% of students are labelled noise, "
                   "so the score covers only part of the data.")
    else:
        db_text = f"DBSCAN found a single cluster, so no between-cluster score exists, and {noise_pct}% of students are noise."
    st.markdown("**What clustering reveals**")
    st.markdown(
        f"- K-Means scores {km:.3f} and Agglomerative {ag:.3f}. Values this low mean the groups overlap; they are broad "
        "similarity patterns, not clearly separated student types.\n"
        f"- {db_text}\n"
        "- The notebook does not label any cluster as at-risk, and this app does not either. Use the profile tables to see how groups differ.")
