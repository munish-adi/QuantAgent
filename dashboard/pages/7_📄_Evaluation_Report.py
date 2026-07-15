import os

import streamlit as st

st.set_page_config(page_title="Evaluation Report", page_icon="📄", layout="wide")

st.title("Strategy Performance Evaluation Report")

report_path = "reports/evaluation_report.md"

if not os.path.exists(report_path):
    st.info("No compiled performance report found. Run report compilation phase first.")
else:
    with open(report_path, "r") as f:
        report_md = f.read()

    st.markdown(report_md, unsafe_allow_html=True)
