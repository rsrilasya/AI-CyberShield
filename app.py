
import streamlit as st
import pandas as pd
import plotly.express as px
import json

from pathlib import Path
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

from src.detection import detect_threats
from src.database import (
    initialize_database,
    save_alerts,
    get_alert_history,
    clear_alert_history
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    COLUMNS_WITH_DIFFICULTY,
    COLUMNS_WITHOUT_DIFFICULTY,
    load_dataset
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cybershield_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(
    page_title="AI CyberShield",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
[data-testid="stMetric"] {
    background-color: #1b2430;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as file:
            return json.load(file)
    return {}


def prepare_upload(uploaded_file):
    filename = uploaded_file.name.lower()

    if filename.endswith((".txt", ".tsv")):
        df = pd.read_csv(uploaded_file, sep="\t", header=None)
    else:
        df = pd.read_csv(uploaded_file)

        # Support raw comma-separated NSL-KDD files too.
        if df.shape[1] in (42, 43) and not set(
            FEATURE_COLUMNS
        ).issubset(df.columns):
            df.columns = (
                COLUMNS_WITH_DIFFICULTY
                if df.shape[1] == 43
                else COLUMNS_WITHOUT_DIFFICULTY
            )

    if df.shape[1] == 43 and not set(FEATURE_COLUMNS).issubset(df.columns):
        df.columns = COLUMNS_WITH_DIFFICULTY

    if df.shape[1] == 42 and not set(FEATURE_COLUMNS).issubset(df.columns):
        df.columns = COLUMNS_WITHOUT_DIFFICULTY

    # Remove labels and difficulty when raw NSL-KDD is uploaded.
    for column in ["label", "difficulty"]:
        if column in df.columns:
            df = df.drop(columns=column)

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]

    if missing:
        raise ValueError(
            "CSV is missing required network features: "
            + ", ".join(missing)
        )

    df = df[FEATURE_COLUMNS].copy()

    for column in ["protocol_type", "service", "flag"]:
        df[column] = df[column].astype("string").str.strip()

    for column in df.columns:
        if column not in ["protocol_type", "service", "flag"]:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if df.isna().any().any():
        raise ValueError(
            "Uploaded data contains missing or invalid feature values."
        )

    return df


def create_pdf(results):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph("AI CyberShield - Security Report", styles["Title"])
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            f"Total records analysed: {len(results)}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Attacks detected: {(results['prediction'] == 'Attack').sum()}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Anomalies detected: {results['anomaly'].sum()}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    summary = results["severity"].value_counts().reset_index()
    summary.columns = ["Severity", "Count"]

    table_data = [["Severity", "Count"]]
    table_data.extend(summary.values.tolist())

    table = Table(table_data)

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    detail_data = [[
        "Prediction", "Confidence", "Anomaly", "Severity", "Risk"
    ]]

    for _, row in results.head(100).iterrows():
        detail_data.append([
            str(row["prediction"]),
            f"{row['confidence']:.2%}",
            str(row["anomaly"]),
            str(row["severity"]),
            f"{row['risk_score']:.2f}"
        ])

    detail_table = Table(detail_data, repeatRows=1)

    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8)
    ]))

    elements.append(detail_table)

    elements.append(Spacer(1, 10))

    elements.append(
        Paragraph(
            "This report contains predictions from a dataset-based "
            "machine-learning prototype. Findings require security "
            "analyst verification.",
            styles["Italic"]
        )
    )

    document.build(elements)

    return buffer.getvalue()


initialize_database()

st.sidebar.title("🛡️ AI CyberShield")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Threat Scanner",
        "Model Performance",
        "Security Alerts",
        "Reports"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("AI-Powered Network Threat Detection")
st.sidebar.caption("Dataset-based prototype")


# OVERVIEW
if page == "Overview":

    st.title("🛡️ AI CyberShield")
    st.subheader("AI-Powered Network Threat Detection Platform")

    history = get_alert_history()

    total = len(history)
    attacks = (
        int((history["prediction"] == "Attack").sum())
        if total else 0
    )
    anomalies = (
        int(history["anomaly"].sum())
        if total else 0
    )
    high_risk = (
        int((history["severity"] == "High").sum())
        if total else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Analysed Records", total)
    c2.metric("Attacks Detected", attacks)
    c3.metric("Anomalies", anomalies)
    c4.metric("High Risk Alerts", high_risk)

    st.markdown("---")

    st.subheader("Recent Security Alerts")

    if not history.empty:
        st.dataframe(history.head(10), use_container_width=True)

        chart = px.pie(
            history,
            names="prediction",
            title="Traffic Classification Distribution"
        )
        st.plotly_chart(chart, use_container_width=True)

    else:
        st.info("No alerts yet. Open Threat Scanner to analyse traffic.")

    st.warning(
        "This prototype analyses uploaded datasets. "
        "It does not capture or block live network traffic."
    )


# THREAT SCANNER
elif page == "Threat Scanner":

    st.title("Network Threat Scanner")

    st.write(
        "Upload an NSL-KDD dataset or a CSV containing all 41 "
        "network traffic features."
    )

    upload = st.file_uploader(
        "Upload network traffic file",
        type=["csv", "txt", "tsv"]
    )

    use_sample = st.checkbox(
        "Use built-in NSL-KDD testing dataset"
    )

    if st.button("Run AI Threat Detection", type="primary"):

        try:
            if upload is not None:
                data = prepare_upload(upload)

            elif use_sample:
                sample_path = ROOT / "data" / "processed" / "demo_sample.csv"
                data = pd.read_csv(sample_path)

            else:
                st.error("Upload a dataset or select the sample dataset.")
                st.stop()

            with st.spinner("Analysing network traffic..."):
                results = detect_threats(data)

            save_alerts(results)

            st.session_state["latest_results"] = results
            st.session_state["latest_data"] = data

            st.success(
                f"Analysis completed: {len(results)} records processed."
            )

        except Exception as error:
            st.error(f"Detection failed: {error}")

    if "latest_results" in st.session_state:

        results = st.session_state["latest_results"]

        st.markdown("---")
        st.subheader("Detection Summary")

        attacks = int((results["prediction"] == "Attack").sum())
        normal = int((results["prediction"] == "Normal").sum())
        anomalies = int(results["anomaly"].sum())

        c1, c2, c3 = st.columns(3)

        c1.metric("Attacks", attacks)
        c2.metric("Normal Traffic", normal)
        c3.metric("Anomalies", anomalies)

        chart = px.histogram(
            results,
            x="severity",
            color="severity",
            title="Threat Severity Distribution"
        )

        st.plotly_chart(chart, use_container_width=True)

        st.subheader("Detection Results")

        st.dataframe(
            results,
            use_container_width=True
        )

        st.download_button(
            "Download Detection CSV",
            results.to_csv(index=False).encode("utf-8"),
            file_name="cybershield_detection.csv",
            mime="text/csv"
        )


# MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    metrics = get_metrics()

    if metrics:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        c2.metric("Precision", f"{metrics['precision']:.2%}")
        c3.metric("Recall", f"{metrics['recall']:.2%}")
        c4.metric("F1 Score", f"{metrics['f1_score']:.2%}")

        st.subheader("Performance Metrics")

        metric_df = pd.DataFrame({
            "Metric": list(metrics.keys()),
            "Score": list(metrics.values())
        })

        chart = px.bar(
            metric_df,
            x="Metric",
            y="Score",
            title="Random Forest Evaluation Metrics",
            range_y=[0, 1]
        )

        st.plotly_chart(chart, use_container_width=True)

        st.caption(
            "Metrics are from evaluation on the NSL-KDD test dataset. "
            "Isolation Forest is not evaluated by these four metrics."
        )

    else:
        st.warning("Model metrics file not found. Train the model first.")


# SECURITY ALERTS
elif page == "Security Alerts":

    st.title("Security Alert History")

    history = get_alert_history()

    if not history.empty:

        st.dataframe(history, use_container_width=True)

        st.subheader("Alert Severity Distribution")

        chart = px.pie(
            history,
            names="severity",
            title="Security Alerts by Severity"
        )

        st.plotly_chart(chart, use_container_width=True)

        if st.button("Clear Alert History"):
            clear_alert_history()
            st.success("Alert history cleared.")
            st.rerun()

    else:
        st.info("No security alerts recorded yet.")


# REPORTS
elif page == "Reports":

    st.title("Security Reports")

    if "latest_results" in st.session_state:

        results = st.session_state["latest_results"]

        st.subheader("Latest Analysis Report")

        st.write(f"Records analysed: {len(results)}")

        st.write(
            f"Attacks detected: "
            f"{(results['prediction'] == 'Attack').sum()}"
        )

        st.download_button(
            "Download CSV Report",
            results.to_csv(index=False).encode("utf-8"),
            file_name="AI_CyberShield_Report.csv",
            mime="text/csv"
        )

        pdf = create_pdf(results)

        st.download_button(
            "Download PDF Report",
            pdf,
            file_name="AI_CyberShield_Report.pdf",
            mime="application/pdf"
        )

    else:
        st.info("Run a scan first to generate downloadable reports.")
