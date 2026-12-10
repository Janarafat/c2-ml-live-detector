import time
from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title="Live C2 Alert Dashboard", layout="wide")
ALERTS_PATH = Path("testing/reports/live_alerts.csv")
TRAFFIC_PATH = Path("testing/reports/live_predictions.csv")
def load_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()
st.title("🛡️ Live C2 Detection Dashboard")
alerts = load_csv(ALERTS_PATH)
traffic = load_csv(TRAFFIC_PATH)
# =========================
# Alert Status
# =========================
st.header("🚨 Alert Status")
if alerts.empty:
    st.success("No C2 alerts detected yet.")
else:
    latest = alerts.iloc[-1]
    st.error("⚠️ C2 ALERT DETECTED")
    st.write(f"**Time:** {latest.get('timestamp', 'N/A')}")
    st.write(f"**Source:** {latest.get('src_ip', 'N/A')}:{latest.get('src_port', 'N/A')}")
    st.write(f"**Destination:** {latest.get('dst_ip', 'N/A')}:{latest.get('dst_port', 'N/A')}")
    st.write(f"**Protocol:** {latest.get('protocol', 'N/A')}")
    st.write(f"**Alert Type:** {latest.get('alert_type', 'N/A')}")
    # Confidence
    raw_conf = latest.get("confidence", None)
    try:
        conf_float = float(raw_conf)
        conf_pct   = int(conf_float * 100)
        filled     = int(conf_float * 10)
        conf_bar   = "█" * filled + "░" * (10 - filled)
        if conf_float >= 0.75:
            conf_color = "🔴"
        elif conf_float >= 0.50:
            conf_color = "🟠"
        else:
            conf_color = "🟡"
        conf_display = f"{conf_color} `{conf_bar}` **{conf_pct}%**"
    except (TypeError, ValueError):
        conf_display = str(raw_conf)
    st.markdown(f"**Confidence:** {conf_display}")
# =========================
# Live Network Traffic
# =========================
st.header("📋 Live Network Traffic")
if traffic.empty:
    st.info("Waiting for traffic data...")
else:
    cols = [
        "timestamp",
        "src_ip",
        "src_port",
        "dst_ip",
        "dst_port",
        "protocol",
        "service",
        "prediction",
        "confidence",
        "alert_type",
    ]
    available_cols = [c for c in cols if c in traffic.columns]
    st.dataframe(
        traffic[available_cols].tail(50),
        use_container_width=True
    )
# Auto refresh every 2 seconds
time.sleep(2)
st.rerun()
