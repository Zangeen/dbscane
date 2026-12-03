
import streamlit as st
import pickle
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DBSCAN & K-Means Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}

h1, h2, h3 {
    color: #60A5FA;
}

.metric-card {
    background: linear-gradient(135deg, #1e3a5f, #312e81);
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #475569;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #38BDF8;
}

.metric-label {
    font-size: 15px;
    color: #E2E8F0;
}

.status-card {
    background-color: #183B36;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #22C55E;
}

div[data-testid="stMetric"] {
    background: #1E293B;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #334155;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD PKL FILE
# ==========================================

st.sidebar.title("⚙️ Dashboard Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload PKL Evaluation File",
    type=["pkl"]
)

pkl_path = "dbscan_kmeans_evaluation.pkl"

try:
    if uploaded_file is not None:
        results = pickle.load(uploaded_file)

    elif os.path.exists(pkl_path):
        with open(pkl_path, "rb") as file:
            results = pickle.load(file)

    else:
        st.warning("Please upload your PKL evaluation file.")
        st.stop()

except Exception as e:
    st.error(f"Error loading PKL file: {e}")
    st.stop()

# ==========================================
# EXTRACT RESULTS
# ==========================================

try:
    km = results["K-Means"]
    db = results["DBSCAN"]

    km_sil = float(km["Silhouette Score"])
    km_db = float(km["Davies-Bouldin Index"])
    km_ch = float(km["Calinski-Harabasz Index"])

    db_sil = float(db["Silhouette Score"])
    db_db = float(db["Davies-Bouldin Index"])
    db_ch = float(db["Calinski-Harabasz Index"])

    noise = int(db.get("Noise Points", 0))

except (KeyError, TypeError, ValueError) as e:
    st.error(f"Invalid evaluation file structure: {e}")
    st.stop()

# ==========================================
# HEADER
# ==========================================

st.title("📊 Clustering Algorithm Dashboard")

st.markdown(
    "### DBSCAN vs K-Means | Machine Learning Evaluation"
)

st.markdown(
    "Analyze clustering performance using statistical "
    "evaluation metrics and interactive visualizations."
)

st.divider()

# ==========================================
# MODEL STATUS
# ==========================================

st.subheader("🟢 Evaluation Status")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="status-card">
    <h4>Evaluation File</h4>
    <h3>Loaded Successfully</h3>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="status-card">
    <h4>K-Means</h4>
    <h3>Results Available</h3>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="status-card">
    <h4>DBSCAN</h4>
    <h3>Results Available</h3>
    </div>
    """, unsafe_allow_html=True)

st.info(
    "Training status: The PKL file contains evaluation results only. "
    "Actual model training status and training progress are not stored."
)

st.divider()

# ==========================================
# KEY PERFORMANCE METRICS
# ==========================================

st.subheader("📈 Key Performance Indicators")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric(
        "K-Means Silhouette",
        f"{km_sil:.3f}"
    )

with c2:
    st.metric(
        "DBSCAN Silhouette",
        f"{db_sil:.3f}"
    )

with c3:
    st.metric(
        "DBSCAN Noise Points",
        noise
    )

with c4:
    st.metric(
        "K-Means CH Index",
        f"{km_ch:.3f}"
    )

st.divider()

# ==========================================
# COMPARISON DATAFRAME
# ==========================================

st.subheader("📋 Complete Model Comparison")

df = pd.DataFrame({
    "Metric": [
        "Silhouette Score",
        "Davies-Bouldin Index",
        "Calinski-Harabasz Index"
    ],
    "K-Means": [
        km_sil,
        km_db,
        km_ch
    ],
    "DBSCAN": [
        db_sil,
        db_db,
        db_ch
    ]
})

st.dataframe(
    df.style.format({
        "K-Means": "{:.3f}",
        "DBSCAN": "{:.3f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.divider()

# ==========================================
# SILHOUETTE SCORE CHART
# ==========================================

st.subheader("📊 Silhouette Score Comparison")

sil_df = pd.DataFrame({
    "Algorithm": ["K-Means", "DBSCAN"],
    "Score": [km_sil, db_sil]
})

fig1 = px.bar(
    sil_df,
    x="Algorithm",
    y="Score",
    color="Algorithm",
    color_discrete_map={
        "K-Means": "#38BDF8",
        "DBSCAN": "#A78BFA"
    },
    text_auto=".3f",
    title="Silhouette Score"
)

fig1.update_layout(
    template="plotly_dark",
    plot_bgcolor="#101827",
    paper_bgcolor="#101827",
    yaxis_title="Silhouette Score"
)

st.plotly_chart(fig1, use_container_width=True)

# ==========================================
# DAVIES BOULDIN CHART
# ==========================================

st.subheader("📉 Davies-Bouldin Index Comparison")

dbi_df = pd.DataFrame({
    "Algorithm": ["K-Means", "DBSCAN"],
    "Index": [km_db, db_db]
})

fig2 = px.bar(
    dbi_df,
    x="Algorithm",
    y="Index",
    color="Algorithm",
    color_discrete_map={
        "K-Means": "#34D399",
        "DBSCAN": "#F87171"
    },
    text_auto=".3f",
    title="Davies-Bouldin Index"
)

fig2.update_layout(
    template="plotly_dark",
    plot_bgcolor="#101827",
    paper_bgcolor="#101827"
)

st.plotly_chart(fig2, use_container_width=True)

# ==========================================
# CALINSKI HARABASZ CHART
# ==========================================

st.subheader("📈 Calinski-Harabasz Index Comparison")

ch_df = pd.DataFrame({
    "Algorithm": ["K-Means", "DBSCAN"],
    "Index": [km_ch, db_ch]
})

fig3 = px.bar(
    ch_df,
    x="Algorithm",
    y="Index",
    color="Algorithm",
    color_discrete_map={
        "K-Means": "#FBBF24",
        "DBSCAN": "#C084FC"
    },
    text_auto=".3f",
    title="Calinski-Harabasz Index"
)

fig3.update_layout(
    template="plotly_dark",
    plot_bgcolor="#101827",
    paper_bgcolor="#101827"
)

st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ==========================================
# HISTOGRAM
# ==========================================

st.subheader("📊 Evaluation Metrics Histogram")

hist_df = pd.DataFrame({
    "Metric": [
        "Silhouette Score",
        "Davies-Bouldin Index",
        "Calinski-Harabasz Index"
    ] * 2,
    "Algorithm": [
        "K-Means", "K-Means", "K-Means",
        "DBSCAN", "DBSCAN", "DBSCAN"
    ],
    "Value": [
        km_sil, km_db, km_ch,
        db_sil, db_db, db_ch
    ]
})

selected_algorithm = st.selectbox(
    "Select Algorithm",
    ["K-Means", "DBSCAN"]
)

filtered_hist = hist_df[
    hist_df["Algorithm"] == selected_algorithm
]

fig4 = px.histogram(
    filtered_hist,
    x="Value",
    color="Metric",
    nbins=5,
    title=f"{selected_algorithm} Saved Metric Values",
    color_discrete_sequence=[
        "#38BDF8",
        "#F472B6",
        "#A78BFA"
    ]
)

fig4.update_layout(
    template="plotly_dark",
    plot_bgcolor="#101827",
    paper_bgcolor="#101827",
    xaxis_title="Raw Metric Value",
    yaxis_title="Frequency"
)

st.plotly_chart(fig4, use_container_width=True)

st.caption(
    "Note: This histogram displays the saved metric values, "
    "not the distribution of your original dataset. "
    "The three metrics have different scales."
)

st.divider()

# ==========================================
# NOISE POINT ANALYSIS
# ==========================================

st.subheader("🔍 DBSCAN Noise Analysis")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Total Noise Points",
        noise
    )

with col2:
    st.metric(
        "DBSCAN Silhouette Score",
        f"{db_sil:.3f}"
    )

if noise == 0:
    st.success("No noise points were recorded in your saved results.")
else:
    st.warning(f"{noise} noise points were recorded.")

# ==========================================
# MODEL PERFORMANCE SUMMARY
# ==========================================

st.divider()

st.subheader("🏆 Performance Summary")

if km_sil > db_sil:
    st.success(
        "K-Means has the higher Silhouette Score, "
        "indicating better cluster separation according to this metric."
    )
else:
    st.success(
        "DBSCAN has the higher Silhouette Score."
    )

if km_db < db_db:
    st.info(
        "K-Means has a lower Davies-Bouldin Index."
    )
else:
    st.info(
        "DBSCAN has a lower Davies-Bouldin Index."
    )

if km_ch > db_ch:
    st.info(
        "K-Means has a higher Calinski-Harabasz Index."
    )
else:
    st.info(
        "DBSCAN has a higher Calinski-Harabasz Index."
    )

st.warning(
    "The DBSCAN Davies-Bouldin value is extremely high and its "
    "Calinski-Harabasz value is very low. Review the clustering "
    "results and cluster labels before drawing a final conclusion."
)

# ==========================================
# DOWNLOAD REPORT
# ==========================================

st.divider()

st.subheader("📥 Download Evaluation Report")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Results as CSV",
    data=csv,
    file_name="clustering_evaluation_report.csv",
    mime="text/csv"
)

st.markdown("---")

st.markdown(
    "<center>Built with ❤️ using Python, Streamlit and Plotly"
    "</center>",
    unsafe_allow_html=True
)
