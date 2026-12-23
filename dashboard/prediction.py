"""Interactive models trained exclusively on generated demonstration data."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error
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
    metrics = (accuracy_score(labels[test], classifier.predict(x[test])),
               mean_absolute_error(y[test], regressor.predict(x[test])), len(test))
    return classifier, regressor, cluster, metrics


def render_demo_metrics():
    _, _, _, metrics = demo_models()
    st.info("All training and test examples in this public version are generated artificially.")
    a, b, c = st.columns(3)
    a.metric("Demo classification accuracy", f"{metrics[0]:.1%}")
    b.metric("Demo intensity MAE", f"{metrics[1]:.3f}")
    c.metric("Synthetic test windows", metrics[2])
    st.caption("Four clusters are fitted on the synthetic training features. These scores do not validate use with people.")


def render_prediction():
    st.info("Explore the models with synthetic feature values. These are not real phone readings.")
    a = st.slider("Movement magnitude · demo units", 0.0, 3.0, 1.8, .05)
    b = st.slider("Rhythm · demo units", 0.0, 3.0, 1.7, .05)
    c = st.slider("Upright orientation · demo units", 0.0, 1.2, .8, .05)
    if st.button("Run demo prediction", type="primary"):
        classifier, regressor, cluster, _ = demo_models()
        row = np.array([[a, b, c]])
        probs = classifier.predict_proba(row)[0]
        left, middle, right = st.columns(3)
        left.metric("Activity", classifier.classes_[probs.argmax()])
        middle.metric("Intensity · demo", f"{regressor.predict(row)[0]:.3f}")
        right.metric("Cluster", int(cluster.predict(row)[0]))
        st.caption(f"Classifier confidence: {probs.max():.1%} on this synthetic input.")
