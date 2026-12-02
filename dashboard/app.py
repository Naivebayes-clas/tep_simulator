"""TEP Fault Detection Dashboard with model monitoring."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="TEP Fault Detection", layout="wide")
st.title("Tennessee Eastman Process — Fault Detection")
st.caption("Simulated chemical plant benchmark (Downs & Vogel 1993). Not real plant data.")

base = Path(__file__).parent.parent


@st.cache_data
def load_data():
    normal = pd.read_csv(base / "data" / "tep_normal.csv")
    faulty = pd.read_csv(base / "data" / "tep_faulty.csv")
    return normal, faulty


normal, faulty = load_data()

tab1, tab2, tab3, tab4 = st.tabs(
    ["Sensor Trends", "Anomaly Scores", "Per-Fault Results", "Model Monitoring"]
)

# ─── Tab 1: Sensor Trends ───
with tab1:
    st.subheader("Sensor Trends")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Normal Operation**")
        fig = go.Figure()
        for col in ["XMEAS_21", "XMEAS_22", "XMEAS_23"]:
            fig.add_trace(go.Scatter(x=normal["TIME"], y=normal[col], name=col, mode="lines"))
        fig.update_layout(height=400, title="Reactor T / P / Level", xaxis_title="Time (min)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Fault Operation**")
        fault_choice = st.selectbox("Fault", sorted(faulty["fault"].unique()), index=3)
        fdf = faulty[faulty["fault"] == fault_choice]
        fig = go.Figure()
        for col in ["XMEAS_21", "XMEAS_22", "XMEAS_23"]:
            fig.add_trace(go.Scatter(x=fdf["TIME"], y=fdf[col], name=col, mode="lines"))
        fig.add_vline(x=300, line_dash="dash", line_color="red", annotation_text="Fault onset")
        fig.update_layout(height=400, title=f"Fault {int(fault_choice)}", xaxis_title="Time (min)")
        st.plotly_chart(fig, use_container_width=True)

# ─── Tab 2: Anomaly Scores ───
with tab2:
    st.subheader("Anomaly Detection Scores")

    @st.cache_data
    def compute_scores():
        from src.features import build_features, get_feature_columns
        from src.models.baseline import PCABaseline
        from src.models.detector import IsolationForestDetector

        n_feat = build_features(normal, window=10)
        f_feat = build_features(faulty, window=10)
        cols = get_feature_columns(n_feat)
        X_n = n_feat[cols].fillna(0).values
        X_f = f_feat[cols].fillna(0).values

        pca = PCABaseline(n_components=10).fit(X_n)
        iforest = IsolationForestDetector(n_estimators=200, contamination=0.03).fit(X_n)

        return {
            "pca_normal": pca.scores(X_n),
            "pca_faulty": pca.scores(X_f),
            "iforest_normal": iforest.scores(X_n),
            "iforest_faulty": iforest.scores(X_f),
            "pca_threshold": pca.threshold,
        }

    st.info("Computing scores (cached after first load)...")
    scores = compute_scores()

    fault_choice2 = st.selectbox("Fault", sorted(faulty["fault"].unique()), index=8)
    mask = faulty["fault"] == fault_choice2
    idx = np.arange(mask.sum())  # local index 0..479

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=normal.index, y=scores["pca_normal"],
        name="PCA (normal)", mode="lines", line=dict(width=1)
    ))
    fig.add_trace(go.Scatter(
        x=idx, y=scores["pca_faulty"][np.where(mask)[0]],
        name=f"PCA (fault {int(fault_choice2)})", mode="lines", line=dict(width=1)
    ))
    fig.add_hline(
        y=scores["pca_threshold"], line_dash="dash",
        annotation_text=f"99th pct threshold"
    )
    fig.update_layout(height=400, title="PCA Reconstruction Error", xaxis_title="Sample")
    st.plotly_chart(fig, use_container_width=True)

    far_pca = (scores["pca_normal"] > scores["pca_threshold"]).mean()
    far_if = (scores["iforest_normal"] > np.percentile(scores["iforest_normal"], 95)).mean()
    c1, c2 = st.columns(2)
    c1.metric("PCA False Alarm Rate (normal)", f"{far_pca:.2%}")
    c2.metric("IF False Alarm Rate (normal)", f"{far_if:.2%}")

# ─── Tab 3: Per-Fault Results ───
with tab3:
    st.subheader("Per-Fault Performance")
    reports_dir = base / "reports"

    for csv_name in ["per_fault_pca.csv", "per_fault_isolationforest.csv"]:
        path = reports_dir / csv_name
        if path.exists():
            df = pd.read_csv(path)
            st.markdown(f"**{path.stem.replace('per_fault_', '').upper()}**")
            st.dataframe(df, use_container_width=True, hide_index=True)

    cls_path = reports_dir / "per_fault_classification.csv"
    if cls_path.exists():
        st.markdown("**XGBoost Classification (temporal 70/30 split)**")
        st.dataframe(pd.read_csv(cls_path), use_container_width=True, hide_index=True)

    aug_path = reports_dir / "augmented_comparison.csv"
    if aug_path.exists():
        st.markdown("**Augmented Data (sensor imperfections)**")
        st.dataframe(pd.read_csv(aug_path), use_container_width=True, hide_index=True)

# ─── Tab 4: Model Monitoring ───
with tab4:
    st.subheader("Model Monitoring — Sliding Window PSI")
    st.caption(
        "PSI > 0.2 indicates significant data drift. "
        "Flag rate > 10% indicates the model is over-alerting."
    )

    monitor_path = reports_dir / "model_monitoring.csv"
    if monitor_path.exists():
        mon = pd.read_csv(monitor_path)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mon["window_start"], y=mon["psi"],
            name="PSI", mode="lines", line=dict(width=1)
        ))
        fig.add_hline(y=0.2, line_dash="dash", line_color="red",
                      annotation_text="PSI threshold (0.2)")
        fig.update_layout(height=350, title="Data Drift (PSI)", xaxis_title="Sample")
        st.plotly_chart(fig, use_container_width=True)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=mon["window_start"], y=mon["flag_rate"],
            name="Flag Rate", mode="lines", line=dict(width=1)
        ))
        fig2.add_hline(y=0.10, line_dash="dash", line_color="orange",
                       annotation_text="FAR threshold (10%)")
        fig2.update_layout(height=350, title="Flag Rate Over Time", xaxis_title="Sample")
        st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(mon, use_container_width=True, hide_index=True)
    else:
        st.info("Run `python -m src.train` first to generate monitoring data.")

st.divider()
st.markdown("""
**Limitations:** Simulated data (no real sensors, no network latency).
Hyperparameters tuned on drift-fault missed rate (PCA k=20, IF cont=0.03).
Sensor imperfections (0.5% noise, drift, 0.5% missing, spikes, stuck)
injected to approximate real DCS conditions. Fault onset at sample 100
(standard TEP convention). Closed-set classification. Cost model uses
assumed values ($200 FA, $5000 missed).
""")     
