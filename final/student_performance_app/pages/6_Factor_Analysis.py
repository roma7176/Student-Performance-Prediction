"""Exploratory factor analysis for the required project section."""
import pandas as pd
import streamlit as st
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

from utils.config import SUBJECT_NAMES
from utils.data_loader import get_data
from utils.ui import callout, page_header, show_table, stat_cards

page_header(
    "Factor Analysis",
    "Explore whether several student characteristics can be represented by a smaller number of underlying factors.",
)

callout(
    "<strong>Important:</strong> Factor Analysis is shown here as an exploratory analysis. "
    "The supplied project ZIP did not include the original notebook section or its factor-selection procedure, "
    "so this page does not claim to reproduce notebook results. The number of factors is selected by the user and "
    "should be justified in the project report.",
    "steel",
)

subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True, key="factor_subject")
df = get_data(subject)

# Exclude identifiers/targets and nominal category codes; use the ordinal/numeric student attributes.
features = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
X = df[features].copy()
n_factors = st.slider("Number of factors", min_value=2, max_value=6, value=3)

scaled = StandardScaler().fit_transform(X)
model = FactorAnalysis(n_components=n_factors, random_state=42)
scores = model.fit_transform(scaled)
loadings = pd.DataFrame(
    model.components_.T,
    index=features,
    columns=[f"Factor {i + 1}" for i in range(n_factors)],
)

stat_cards([
    ("Students", f"{len(df):,}"),
    ("Input variables", str(len(features))),
    ("Factors extracted", str(n_factors)),
])

st.markdown("### Factor loadings")
st.caption("A loading indicates how strongly a variable is associated with a factor. Larger absolute values indicate stronger associations; the sign indicates direction.")
show_table(loadings.reset_index(names="Variable"), digits=3)

st.markdown("### Variables most associated with each factor")
for i, col in enumerate(loadings.columns):
    strongest = loadings[col].abs().sort_values(ascending=False).head(3).index.tolist()
    labels = ", ".join(f"{name} ({loadings.loc[name, col]:+.2f})" for name in strongest)
    st.markdown(f"**{col}:** {labels}")

with st.expander("Model details"):
    st.write("Estimator: sklearn FactorAnalysis")
    st.write(f"Random state: 42 | Input data: {len(X)} rows × {len(features)} standardized variables")
    st.write("The factor scores are exploratory representations, not student grades or performance predictions.")
    st.write("This implementation does not calculate KMO, Bartlett's test, or a formal factor-retention test.")
