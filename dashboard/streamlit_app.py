"""
dashboard/streamlit_app.py
───────────────────────────
Real-time Fraud Detection Dashboard using Streamlit.
Auto-refreshes every 5 seconds to show live pipeline metrics.

Sections:
  1. KPI header row (transactions/min, fraud rate, alerts today, model AUC)
  2. Live transaction feed (last 20, color-coded by risk level)
  3. Fraud rate over time chart (line chart)
  4. Geographic fraud heatmap (Plotly scatter_geo)
  5. Model performance panel (AUC trend, version)
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main { background: #0a0a1a; }
  .stApp { background: linear-gradient(135deg, #0a0a1a 0%, #0d1527 100%); }

  .kpi-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #2a2a5e;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
  }
  .kpi-value { font-size: 2.4rem; font-weight: 700; color: #e2e8f0; }
  .kpi-label { font-size: 0.85rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; }
  .kpi-delta { font-size: 0.8rem; margin-top: 4px; }
  .kpi-delta.up { color: #10b981; }
  .kpi-delta.down { color: #ef4444; }

  .risk-LOW    { color: #10b981; }
  .risk-MEDIUM { color: #f59e0b; }
  .risk-HIGH   { color: #ef4444; }
  .risk-CRITICAL { color: #9333ea; font-weight: 700; }

  .header-glow {
    text-align: center;
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #7c3aed, #2563eb, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
  }
  .subheader { text-align: center; color: #475569; font-size: 0.95rem; margin-bottom: 32px; }

  .alert-row { border-left: 3px solid #ef4444; padding-left: 12px; margin: 6px 0; background: rgba(239,68,68,0.05); border-radius: 4px; }
  .critical-row { border-left: 3px solid #9333ea; padding-left: 12px; margin: 6px 0; background: rgba(147,51,234,0.08); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Database connection ────────────────────────────────────────────────────────
DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://fraud_user:fraud_secure_pass_2024@localhost:5432/fraud_detection",
)

@st.cache_resource
def get_engine():
    return create_engine(DB_URL, pool_pre_ping=True, pool_size=3)


def query_df(sql: str) -> pd.DataFrame:
    try:
        with get_engine().connect() as conn:
            return pd.read_sql(text(sql), conn)
    except Exception as e:
        st.error(f"Database error: {e}")
        return pd.DataFrame()


# ── Data fetching ──────────────────────────────────────────────────────────────
def get_kpis() -> dict:
    df = query_df("""
        SELECT
            (SELECT COUNT(*) FROM transactions WHERE ingested_at >= NOW() - INTERVAL '1 minute')
                AS txn_per_minute,
            (SELECT COUNT(*) FROM fraud_alerts WHERE created_at >= NOW() - INTERVAL '24 hours')
                AS alerts_today,
            (SELECT COUNT(*) FROM fraud_predictions WHERE predicted_at >= NOW() - INTERVAL '24 hours')
                AS predictions_today,
            (SELECT ROUND(
                COUNT(*) FILTER (WHERE fraud_probability >= 0.75)::NUMERIC
                / NULLIF(COUNT(*), 0) * 100, 3
            ) FROM fraud_predictions WHERE predicted_at >= NOW() - INTERVAL '24 hours')
                AS fraud_rate_pct,
            (SELECT MAX(auc_roc) FROM model_registry_metadata WHERE stage = 'Production')
                AS model_auc
    """)
    if df.empty:
        return {}
    return df.iloc[0].to_dict()


def get_recent_transactions() -> pd.DataFrame:
    return query_df("""
        SELECT
            t.transaction_id,
            t.user_id,
            t.amount,
            t.merchant,
            t.location,
            t.timestamp,
            fp.fraud_probability,
            fp.risk_level,
            fp.model_version
        FROM transactions t
        JOIN fraud_predictions fp ON fp.transaction_id = t.transaction_id
        ORDER BY t.timestamp DESC
        LIMIT 30
    """)


def get_fraud_rate_timeseries() -> pd.DataFrame:
    return query_df("""
        SELECT
            DATE_TRUNC('minute', predicted_at) AS minute,
            COUNT(*) AS total,
            SUM(CASE WHEN fraud_probability >= 0.75 THEN 1 ELSE 0 END) AS fraud_count,
            ROUND(
                SUM(CASE WHEN fraud_probability >= 0.75 THEN 1 ELSE 0 END)::NUMERIC
                / NULLIF(COUNT(*), 0) * 100, 3
            ) AS fraud_rate_pct
        FROM fraud_predictions
        WHERE predicted_at >= NOW() - INTERVAL '1 hour'
        GROUP BY 1
        ORDER BY 1
    """)


def get_geo_fraud_data() -> pd.DataFrame:
    return query_df("""
        SELECT
            t.latitude, t.longitude, t.location,
            t.amount, fp.fraud_probability, fp.risk_level
        FROM transactions t
        JOIN fraud_predictions fp ON fp.transaction_id = t.transaction_id
        WHERE
            fp.fraud_probability >= 0.75
            AND t.latitude IS NOT NULL
            AND predicted_at >= NOW() - INTERVAL '6 hours'
        LIMIT 200
    """)


# ── Dashboard Layout ───────────────────────────────────────────────────────────
def render_dashboard():
    # Header
    st.markdown('<div class="header-glow">🛡️ Real-Time Fraud Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subheader">Live monitoring dashboard — Kafka + Spark + XGBoost pipeline</div>',
        unsafe_allow_html=True,
    )

    # ── KPI Cards ────────────────────────────────────────────────────────────
    kpis = get_kpis()
    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value">{int(kpis.get('txn_per_minute', 0)):,}</div>
          <div class="kpi-label">Txn / Minute</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value">{int(kpis.get('predictions_today', 0)):,}</div>
          <div class="kpi-label">Scored Today</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        fraud_rate = kpis.get('fraud_rate_pct', 0) or 0
        color = "#ef4444" if float(fraud_rate) > 5 else "#10b981"
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value" style="color:{color}">{float(fraud_rate):.3f}%</div>
          <div class="kpi-label">Fraud Rate (24h)</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value" style="color:#ef4444">{int(kpis.get('alerts_today', 0)):,}</div>
          <div class="kpi-label">Alerts Today</div>
        </div>
        """, unsafe_allow_html=True)
    with k5:
        auc = kpis.get('model_auc', 0) or 0
        auc_color = "#10b981" if float(auc) >= 0.95 else "#f59e0b"
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value" style="color:{auc_color}">{float(auc):.4f}</div>
          <div class="kpi-label">Model AUC-ROC</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Main content: left (feed) + right (charts) ────────────────────────────
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.markdown("#### 🔴 Live Transaction Feed")
        recent = get_recent_transactions()
        if not recent.empty:
            for _, row in recent.head(15).iterrows():
                risk = row.get("risk_level", "LOW")
                prob = float(row.get("fraud_probability", 0))
                amount = float(row.get("amount", 0))
                css_class = f"risk-{risk}"
                if risk in ("HIGH", "CRITICAL"):
                    container_class = "critical-row" if risk == "CRITICAL" else "alert-row"
                else:
                    container_class = ""
                st.markdown(
                    f'<div class="{container_class}">'
                    f'<span class="{css_class}">●</span> '
                    f'<b>${amount:,.2f}</b> — {row.get("location","?")}<br>'
                    f'<small style="color:#64748b">{row.get("merchant","?")} | '
                    f'Score: <span class="{css_class}">{prob:.3f}</span></small>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Waiting for transactions...")

    with col_right:
        # Fraud rate time series
        st.markdown("#### 📈 Fraud Rate — Last 60 Minutes")
        ts_df = get_fraud_rate_timeseries()
        if not ts_df.empty:
            fig = px.area(
                ts_df,
                x="minute",
                y="fraud_rate_pct",
                color_discrete_sequence=["#7c3aed"],
                template="plotly_dark",
                labels={"minute": "", "fraud_rate_pct": "Fraud Rate (%)"},
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=0, r=0, t=0, b=0),
                height=260,
                showlegend=False,
            )
            fig.update_traces(fill="tozeroy", opacity=0.7)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Building time series...")

        # Geo map
        st.markdown("#### 🌍 Fraud Hotspot Map (Last 6h)")
        geo_df = get_geo_fraud_data()
        if not geo_df.empty:
            geo_df["fraud_probability"] = geo_df["fraud_probability"].astype(float)
            fig = px.scatter_geo(
                geo_df,
                lat="latitude",
                lon="longitude",
                size="fraud_probability",
                color="risk_level",
                color_discrete_map={
                    "MEDIUM": "#f59e0b",
                    "HIGH": "#ef4444",
                    "CRITICAL": "#9333ea",
                },
                hover_data={"location": True, "amount": ":.2f", "fraud_probability": ":.4f"},
                template="plotly_dark",
                size_max=20,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                geo=dict(bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#1a1a2e", showocean=True, oceancolor="#0d1527"),
                margin=dict(l=0, r=0, t=0, b=0),
                height=280,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No fraud-level transactions in the last 6 hours.")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center;color:#475569;font-size:0.8rem'>"
        "Real-Time Fraud Detection Pipeline • Kafka + Spark + XGBoost + PostgreSQL"
        "</p>",
        unsafe_allow_html=True,
    )


# ── Auto-refresh loop ──────────────────────────────────────────────────────────
def main():
    sidebar = st.sidebar
    with sidebar:
        st.markdown("### ⚙️ Settings")
        refresh_rate = st.slider("Refresh interval (s)", 3, 30, 5)
        threshold = st.slider("Alert threshold", 0.5, 1.0, 0.75, 0.01)
        st.markdown("---")
        st.markdown("**Services**")
        st.markdown("🟢 Kafka: `localhost:9092`")
        st.markdown("🟢 Spark: [UI](http://localhost:8085)")
        st.markdown("🟢 MLflow: [UI](http://localhost:5001)")
        st.markdown("🟢 Airflow: [UI](http://localhost:8080)")
        st.markdown("🟢 Grafana: [UI](http://localhost:3000)")

    placeholder = st.empty()

    while True:
        with placeholder.container():
            render_dashboard()
        time.sleep(refresh_rate)
        st.rerun()


if __name__ == "__main__":
    main()
