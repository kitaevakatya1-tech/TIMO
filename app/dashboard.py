import streamlit as st
import pandas as pd
import sqlite3

DB = "data/recsys.db"
con = sqlite3.connect(DB)

st.set_page_config(
    page_title="🎀 RecSys Monitor",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stMetric {
        background-color: #FFE4E1;
        padding: 15px;
        border-radius: 10px;
        border: 2px solid #FF69B4;
    }
    .stMetric label {
        color: #FF1493 !important;
    }
    .stMetric div[data-testid="stMetricValue"] {
        color: #FF1493 !important;
    }
    .stDataFrame {
        border: 2px solid #FF69B4;
        border-radius: 10px;
    }
    .stAlert {
        background-color: #FFB6C1 !important;
        border: 2px solid #FF1493 !important;
    }
    h1, h2, h3 {
        color: #FF1493 !important;
    }
    .stButton > button {
        background-color: #FF69B4;
        color: white;
        border: none;
        border-radius: 5px;
        padding: 8px 16px;
    }
    .stButton > button:hover {
        background-color: #FF1493;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎀 Мониторинг рекомендательной системы")

metrics = pd.read_sql("SELECT * FROM metrics_history", con)
pivot = metrics.pivot(index="batch", columns="metric", values="value")

last = pivot.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("🌸 RMSE", f"{last['rmse']:.3f}")
c2.metric("💖 NDCG@10", f"{last['ndcg@10']:.3f}")
c3.metric("✨ Coverage@10", f"{last['coverage@10']:.3f}")
c4.metric("📊 Строк обработано", f"{int(last['rows']):,}")

st.subheader("⚠️ Предупреждения")
warnings_found = False
if last["rmse"] > 1.00:
    st.error(f"🚨 RMSE = {last['rmse']:.3f} выше порога 1.00")
    warnings_found = True
if last["ndcg@10"] < 0.70:
    st.error(f"🚨 NDCG@10 = {last['ndcg@10']:.3f} ниже порога 0.70")
    warnings_found = True
if last.get("psi_user_mean_rating", 0) > 0.25:
    st.warning(f"⚠️ PSI user_mean_rating = {last['psi_user_mean_rating']:.3f} > 0.25 — сигнал к переобучению")
    warnings_found = True
if last.get("psi_movie_mean_smoothed", 0) > 0.25:
    st.warning(f"⚠️ PSI movie_mean_smoothed = {last['psi_movie_mean_smoothed']:.3f} > 0.25 — сигнал к переобучению")
    warnings_found = True
if not warnings_found:
    st.success("✅ Все показатели в норме!")

st.subheader("📈 История по порциям")
st.dataframe(pivot.round(3))

chart = pivot[["rmse", "ndcg@10"]].reset_index().melt(
    id_vars="batch", var_name="metric", value_name="value"
)
st.line_chart(chart, x="batch", y="value", color="metric")

st.markdown("---")
st.caption("🎀 Powered by Pink ML Dashboard")