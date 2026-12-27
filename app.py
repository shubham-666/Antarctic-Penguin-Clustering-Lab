import io
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Antarctic Penguin Clustering Lab",
    page_icon="🐧",
    layout="wide",
)

DATA_URL = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

st.title("🐧 Antarctic Penguin Species Clustering")
st.caption("An interactive machine learning lab using K-Means, PCA, and the Palmer Penguins dataset.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload a penguins CSV (optional)", type=["csv"])
    st.divider()
    st.header("K-Means settings")
    k = st.slider("Number of clusters (K)", min_value=2, max_value=8, value=3)
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    show_species = st.toggle("Show species comparison (evaluation only)", value=True)
    run = st.button("Run clustering", type="primary", use_container_width=True)

@st.cache_data(show_spinner=False)
def load_default_data():
    return pd.read_csv(DATA_URL)

def load_data(file):
    if file is None:
        return load_default_data()
    return pd.read_csv(file)

try:
    raw = load_data(uploaded)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.info("Upload a CSV containing the four required numeric columns.")
    st.stop()

missing_cols = [c for c in FEATURES if c not in raw.columns]
if missing_cols:
    st.error("Your CSV is missing required columns: " + ", ".join(missing_cols))
    st.stop()

st.subheader("Dataset overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows", f"{len(raw):,}")
m2.metric("Features used", len(FEATURES))
m3.metric("Missing feature values", int(raw[FEATURES].isna().sum().sum()))
m4.metric("Species labels available", int(raw["species"].nunique()) if "species" in raw.columns else "—")

with st.expander("Preview dataset", expanded=False):
    st.dataframe(raw.head(20), use_container_width=True)

numeric = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(numeric)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

if "cluster_results" not in st.session_state:
    st.session_state.cluster_results = None

if run or st.session_state.cluster_results is None:
    with st.spinner("Training K-Means and preparing visualizations..."):
        model = KMeans(n_clusters=int(k), random_state=int(random_state), n_init=10)
        labels = model.fit_predict(X_scaled)
        pca = PCA(n_components=2, random_state=int(random_state))
        components = pca.fit_transform(X_scaled)

        result = raw.copy()
        result["cluster"] = labels.astype(int)
        result["PCA 1"] = components[:, 0]
        result["PCA 2"] = components[:, 1]

        inertias = []
        ks = list(range(1, 11))
        for candidate_k in ks:
            km = KMeans(n_clusters=candidate_k, random_state=int(random_state), n_init=10)
            km.fit(X_scaled)
            inertias.append(float(km.inertia_))

        sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 and len(labels) > k else float("nan")
        st.session_state.cluster_results = {
            "data": result,
            "inertia": inertias,
            "ks": ks,
            "silhouette": sil,
            "variance": pca.explained_variance_ratio_,
            "k": int(k),
            "seed": int(random_state),
        }

res = st.session_state.cluster_results
if res:
    data = res["data"]
    if res["k"] != int(k) or res["seed"] != int(random_state):
        st.info("Settings changed. Click **Run clustering** to update the results.")

    st.subheader("Clustering performance")
    a, b, c = st.columns(3)
    a.metric("Clusters", res["k"])
    b.metric("Silhouette score", f"{res['silhouette']:.3f}" if np.isfinite(res["silhouette"]) else "N/A")
    c.metric("PCA variance explained", f"{res['variance'].sum()*100:.1f}%")

    left, right = st.columns(2)
    with left:
        st.markdown("#### PCA cluster visualization")
        fig_pca = px.scatter(
            data, x="PCA 1", y="PCA 2", color=data["cluster"].astype(str),
            hover_data=[c for c in ["species", "island"] if c in data.columns],
            title="Penguins projected into two PCA dimensions",
            labels={"color": "Cluster"},
        )
        st.plotly_chart(fig_pca, use_container_width=True)
    with right:
        st.markdown("#### Elbow method")
        elbow_df = pd.DataFrame({"K": res["ks"], "Inertia": res["inertia"]})
        fig_elbow = px.line(elbow_df, x="K", y="Inertia", markers=True, title="Inertia by number of clusters")
        st.plotly_chart(fig_elbow, use_container_width=True)

    st.markdown("#### Cluster sizes")
    counts = data["cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Penguins")
    fig_counts = px.bar(counts, x="Cluster", y="Penguins", color="Cluster", title="Number of penguins in each cluster")
    st.plotly_chart(fig_counts, use_container_width=True)

    if show_species and "species" in data.columns:
        st.markdown("#### Species composition by cluster")
        composition = pd.crosstab(data["cluster"], data["species"]).reset_index().melt(
            id_vars="cluster", var_name="Species", value_name="Count"
        )
        fig_species = px.bar(
            composition, x="cluster", y="Count", color="Species", barmode="stack",
            title="Species distribution across discovered clusters",
        )
        st.plotly_chart(fig_species, use_container_width=True)
        st.caption("Species labels are used only to compare clusters after training; they are not included as model features.")

    st.markdown("#### Feature profile by cluster")
    profile = data.groupby("cluster")[FEATURES].mean().round(2)
    st.dataframe(profile, use_container_width=True)

    st.markdown("#### Clustered dataset")
    st.dataframe(data, use_container_width=True, height=350)
    csv_bytes = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download clustering results (CSV)",
        data=csv_bytes,
        file_name="penguin_clustering_results.csv",
        mime="text/csv",
        type="primary",
    )

st.divider()
st.caption("Learning note: K-Means is unsupervised. Species labels, when present, are reserved for post-clustering comparison.")
