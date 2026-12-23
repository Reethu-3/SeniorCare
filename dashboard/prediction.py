"""Interactive models trained exclusively on generated demonstration data."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             r2_score, silhouette_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@st.cache_resource
def demo_models():
    rng = np.random.default_rng(42)
    labels = np.repeat(["Walking", "Sitting", "Standing", "Lying"], 250)
    centers = np.repeat([[1.8, 1.7, .8], [.15, .05, .25], [.25, .08, .85], [.10, .03, .08]], 250, axis=0)
    x = np.clip(centers + rng.normal(0, [.14, .10, .10], (1000, 3)), 0, None)
    y = np.clip(.18 * x[:, 0] + .07 * x[:, 1] + rng.normal(0, .015, 1000), 0, None)
    train, test = train_test_split(np.arange(len(x)), test_size=.25, random_state=42, stratify=labels)
    classifier = RandomForestClassifier(n_estimators=80, random_state=42).fit(x[train], labels[train])
    regressor = GradientBoostingRegressor(random_state=42).fit(x[train], y[train])
    cluster = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=42)).fit(x[train])
    predicted = regressor.predict(x[test])
    classified = classifier.predict(x[test])
    groups = cluster.predict(x[test])
    metrics = (accuracy_score(labels[test], classified),
               mean_absolute_error(y[test], predicted), len(test))
    evidence = {
        "regression": pd.DataFrame({"Actual": y[test], "Predicted": predicted}),
        "classification": pd.DataFrame({"Actual": labels[test], "Predicted": classified}),
        "clusters": pd.DataFrame({"Cluster": [f"Cluster {i}" for i in groups], "Activity": labels[test]}),
        "r2": r2_score(y[test], predicted),
        "rmse": float(np.sqrt(mean_squared_error(y[test], predicted))),
        "f1": f1_score(labels[test], classified, average="macro"),
        "silhouette": silhouette_score(x[test], groups) if len(set(groups)) > 1 else None,
    }
    return classifier, regressor, cluster, metrics, evidence


def render_demo_metrics():
    _, _, _, metrics, evidence = demo_models()
    st.caption("Synthetic test results · Generated examples for demonstration only.")

    with st.container(border=True):
        st.caption("MEMBER 1 · REGRESSION")
        st.subheader("Movement intensity")
        a, b, c = st.columns(3)
        a.metric("MAE", f"{metrics[1]:.3f}")
        b.metric("RMSE", f"{evidence['rmse']:.3f}")
        c.metric("R²", f"{evidence['r2']:.3f}")
        points = alt.Chart(evidence["regression"]).mark_circle(size=42, opacity=.65, color="#55c2b5").encode(
            x=alt.X("Actual:Q", title="Actual demo intensity"),
            y=alt.Y("Predicted:Q", title="Predicted demo intensity"),
            tooltip=["Actual:Q", "Predicted:Q"])
        limit = float(evidence["regression"][["Actual", "Predicted"]].max().max())
        line = alt.Chart(pd.DataFrame({"x": [0, limit], "y": [0, limit]})).mark_line(
            strokeDash=[5, 5], color="#839fae").encode(x="x:Q", y="y:Q")
        st.altair_chart((points + line).properties(height=270), width="stretch")
        st.caption("The dashed line represents perfect agreement.")

    with st.container(border=True):
        st.caption("MEMBER 2 · CLASSIFICATION")
        st.subheader("Activity recognition")
        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{metrics[0]:.1%}")
        b.metric("Macro F1", f"{evidence['f1']:.3f}")
        c.metric("Test windows", metrics[2])
        matrix = (evidence["classification"].groupby(["Actual", "Predicted"])
                  .size().reset_index(name="Windows"))
        heat = alt.Chart(matrix).mark_rect(cornerRadius=4).encode(
            x="Predicted:N", y="Actual:N",
            color=alt.Color("Windows:Q", scale=alt.Scale(scheme="tealblues")),
            tooltip=["Actual:N", "Predicted:N", "Windows:Q"])
        st.altair_chart(heat.properties(height=260), width="stretch")
        st.caption("Darker cells show more test examples in that actual and predicted category.")

    with st.container(border=True):
        st.caption("MEMBER 3 · CLUSTERING")
        st.subheader("Activity profile clusters")
        a, b = st.columns(2)
        a.metric("Clusters", 4)
        b.metric("Test silhouette", f"{evidence['silhouette']:.3f}" if evidence["silhouette"] is not None else "N/A")
        groups = (evidence["clusters"].groupby(["Cluster", "Activity"]).size().reset_index(name="Windows"))
        bars = alt.Chart(groups).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Cluster:N", title=None), y="Windows:Q",
            color=alt.Color("Activity:N", scale=alt.Scale(range=["#55c2b5", "#789ac0", "#a99acb", "#839fae"])),
            tooltip=["Cluster:N", "Activity:N", "Windows:Q"])
        st.altair_chart(bars.properties(height=250), width="stretch")
        st.caption("Clusters group similar synthetic measurements. IDs are arbitrary.")
    st.caption("Synthetic scores do not establish performance with older adults.")


def render_prediction():
    st.info("Explore the models with synthetic feature values. These are not real phone readings.")
    a = st.slider("Movement magnitude · demo units", 0.0, 3.0, 1.8, .05)
    b = st.slider("Rhythm · demo units", 0.0, 3.0, 1.7, .05)
    c = st.slider("Upright orientation · demo units", 0.0, 1.2, .8, .05)
    if st.button("Run demo prediction", type="primary"):
        classifier, regressor, cluster, _, _ = demo_models()
        row = np.array([[a, b, c]])
        probs = classifier.predict_proba(row)[0]
        left, middle, right = st.columns(3)
        left.metric("Activity", classifier.classes_[probs.argmax()])
        middle.metric("Intensity · demo", f"{regressor.predict(row)[0]:.3f}")
        right.metric("Cluster", int(cluster.predict(row)[0]))
        st.caption(f"Classifier confidence: {probs.max():.1%} on this synthetic input.")
