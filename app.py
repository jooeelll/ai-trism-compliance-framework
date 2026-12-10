import hashlib
import io
import json
import os
import pickle
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from core.model_registry import ModelRegistry
from core.bias_auditor import BiasAuditor, generate_synthetic_uae_loan_data
from core.document_redactor import DocumentRedactor

try:
    from core.pii_shield import PIIShield
except ImportError:
    from core.pii_sheild import PIIShield


# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Automated AI TRiSM & Runtime Compliance Framework | MAHE Dubai",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- PURE LIGHT CORPORATE & ACADEMIC STYLING ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    .inst-header {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #1E3A8A;
        border-radius: 8px;
        padding: 18px 24px;
        margin-bottom: 18px;
    }
    .inst-title {
        color: #0F172A;
        font-size: 22px;
        font-weight: 700;
        margin: 0 0 4px 0;
    }
    .inst-subtitle {
        color: #334155;
        font-size: 13.5px;
        margin: 0 0 10px 0;
    }
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 18px;
        font-size: 12.5px;
        color: #1E293B;
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 8px 14px;
    }
    .pipeline-card {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #1E3A8A;
        border-radius: 8px;
        padding: 16px;
        height: 100%;
    }
    .pipeline-step {
        color: #1E3A8A;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 4px;
    }
    .pipeline-title {
        color: #0F172A;
        font-size: 16px;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .pipeline-body {
        color: #334155;
        font-size: 13px;
        line-height: 1.5;
    }
    .kpi-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 14px 18px;
    }
    .kpi-label {
        color: #64748B;
        font-size: 11.5px;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .kpi-number {
        color: #0F172A;
        font-size: 24px;
        font-weight: 700;
    }
    .kpi-sub {
        color: #475569;
        font-size: 12px;
        margin-top: 2px;
    }
    .tag-pass {
        display: inline-block;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 4px;
    }
    .tag-fail {
        display: inline-block;
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- INITIALIZE ENGINES ---
registry_engine = ModelRegistry()
pii_engine = PIIShield()
bias_engine = BiasAuditor()
doc_redactor = DocumentRedactor()


def load_json_safe(filepath: str):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []


# =========================================================
# TOP FORMAL INSTITUTIONAL HEADER (MAHE DUBAI + NEXORA LAB)
# =========================================================
h_left, h_center, h_right = st.columns([1.2, 4.6, 1.2])

with h_left:
    if os.path.exists("assets/manipal_logo.png"):
        st.image("assets/manipal_logo.png", width=155)
    else:
        st.markdown(
            """
            <div style="border:1px solid #CBD5E1; border-radius:6px; padding:10px; text-align:center; background:#FFFFFF;">
                <div style="font-weight:700; font-size:13px; color:#9A3412;">MANIPAL</div>
                <div style="font-size:10px; color:#475569;">ACADEMY OF HIGHER EDUCATION<br>DUBAI CAMPUS</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with h_center:
    st.markdown(
        """
        <div class="inst-header">
            <div class="inst-title">Automated AI TRiSM and Runtime Compliance Framework for GCC Enterprise</div>
            <div class="inst-subtitle">CSE 4191: Mini Project (Minor Specialization in Computational Intelligence) — Pathway C</div>
            <div class="meta-strip">
                <span><strong>Student:</strong> Joel Sudeep Chand Aravapalli</span>
                <span><strong>Reg. No:</strong> 230101013</span>
                <span><strong>Advisor:</strong> Dr. Balamurugan Balusamy</span>
                <span><strong>Lab:</strong> NEXORA AI Lab, MAHE Dubai</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_right:
    if os.path.exists("assets/nexora_logo.png"):
        st.image("assets/nexora_logo.png", width=145)
    else:
        st.markdown(
            """
            <div style="border:1px solid #CBD5E1; border-radius:6px; padding:10px; text-align:center; background:#FFFFFF;">
                <div style="font-weight:700; font-size:13px; color:#1E3A8A;">NEXORA AI LAB</div>
                <div style="font-size:10px; color:#475569;">School of Engineering & IT<br>MAHE Dubai</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- LIVE KPI SUMMARY STRIP ---
models_data = registry_engine.get_all_models()
bias_reports = load_json_safe("data/bias_audit_report.json")
pii_logs = load_json_safe("data/runtime_pii_logs.json")

total_models = len(models_data)
approved_models = sum(1 for m in models_data if m.get("governance_decision") == "APPROVED_FOR_DEPLOYMENT")
total_pii_checks = len(pii_logs)
blocked_pii_count = sum(1 for log in pii_logs if log.get("violations_count", 0) > 0)
avg_latency = (
    round(sum(log.get("latency_ms", 0.0) for log in pii_logs) / total_pii_checks, 3)
    if total_pii_checks > 0
    else 0.0
)
latest_di_ratio = bias_reports[-1]["disparate_impact_ratio"] if bias_reports else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-label">Registered AI Models</div>
            <div class="kpi-number">{total_models}</div>
            <div class="kpi-sub">{approved_models} Approved | {total_models - approved_models} Flagged/Blocked</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-label">Audited Disparate Impact</div>
            <div class="kpi-number">{latest_di_ratio}</div>
            <div class="kpi-sub">Minimum Fair Threshold: 0.80</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-label">Runtime PII Interceptions</div>
            <div class="kpi-number">{blocked_pii_count} / {total_pii_checks}</div>
            <div class="kpi-sub">Requests Cleaned Before AI Reads Them</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-label">Avg Middleware Delay</div>
            <div class="kpi-number">{avg_latency} ms</div>
            <div class="kpi-sub">Maximum Allowed Delay: &lt; 50.0 ms</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")


# --- NAVIGATION TABS (FRONT PAGE OVERVIEW + 3 LIVE GOVERNANCE ENGINES) ---
tab_home, tab_pii, tab_bias, tab_registry = st.tabs(
    [
        "0. Project Overview & Working Pipeline",
        "1. Runtime PII & Passport Shield (Tier 3)",
        "2. Live Algorithmic Bias Auditor (Tier 2)",
        "3. Model & Artifact Registry (Tier 1)",
    ]
)


# =========================================================
# TAB 0: FRONT PAGE OVERVIEW & PIPELINE ARCHITECTURE
# =========================================================
with tab_home:
    st.subheader("What This Project Does & Why It Matters")
    o1, o2 = st.columns([1.3, 1], gap="large")

    with o1:
        st.markdown(
            """
            **The Real-World Problem:**  
            Banks, hospitals, and government portals across the UAE and Saudi Arabia must obey strict data privacy and AI safety laws—specifically the **UAE Personal Data Protection Law (PDPL)** and **Saudi SDAIA's National AI Risk Management Framework**.  
            Currently, companies check AI compliance manually using static spreadsheets. A spreadsheet cannot inspect live AI models, detect hidden demographic bias in loan approvals, or stop a user from accidentally typing an **Emirates ID** or **Passport scan** into an AI system.

            **Our Solution (The Automated Software Referee):**  
            Instead of training a single giant chatbot, this project builds a **4-tier governance middleware framework** that sits around enterprise AI models and enforces compliance automatically before and during execution.
            """
        )

    with o2:
        st.info(
            """
            **Regulatory Alignment & Key Standards:**
            - **UAE PDPL (Federal Decree-Law No. 45 of 2021):** Enforces sovereign GCC cloud hosting and blocks unmasked PII leakage.
            - **SDAIA AI Risk Management Framework (2026):** Enforces model lineage documentation, explainability, and algorithmic fairness.
            - **Gartner AI TRiSM Architecture:** Combines model governance, fairness auditing, and low-latency runtime guardrails (< 50 ms delay).
            """
        )

    st.markdown("---")
    st.subheader("End-to-End Working Procedure & Governance Pipeline")
    st.caption("How an enterprise AI model and live user request pass through our four compliance checkpoints:")

    p1, p2, p3, p4 = st.columns(4, gap="medium")

    with p1:
        st.markdown(
            """
            <div class="pipeline-card">
                <div class="pipeline-step">Stage 1 • Pre-Deployment</div>
                <div class="pipeline-title">1. Model & Lineage Gatekeeper</div>
                <div class="pipeline-body">
                    <strong>Input:</strong> Model artifact (.pkl/.csv) & metadata.<br><br>
                    <strong>Check:</strong> Verifies GCC hosting region (UAE/KSA), dataset lineage, SHAP explainability, and PII anonymization.<br><br>
                    <strong>Output:</strong> 0–100 Compliance Score + SHA-256 tamper-proof audit hash.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p2:
        st.markdown(
            """
            <div class="pipeline-card">
                <div class="pipeline-step">Stage 2 • Pre-Deployment</div>
                <div class="pipeline-title">2. Fairlearn Bias Auditor</div>
                <div class="pipeline-body">
                    <strong>Input:</strong> Model predictions & demographic groups.<br><br>
                    <strong>Check:</strong> Computes Selection Rate, Demographic Parity, and the legal <strong>80% Disparate Impact Rule</strong>.<br><br>
                    <strong>Output:</strong> Blocks biased models (&lt; 0.80 ratio) and approves fair models (&ge; 0.80).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p3:
        st.markdown(
            """
            <div class="pipeline-card">
                <div class="pipeline-step">Stage 3 • Live Runtime</div>
                <div class="pipeline-title">3. Runtime PII & Passport Shield</div>
                <div class="pipeline-body">
                    <strong>Input:</strong> Live user prompt or uploaded Passport PDF/Image.<br><br>
                    <strong>Check:</strong> Detects UAE Emirates IDs (784-...), GCC phones, IBANs, and passport MRZ zones.<br><br>
                    <strong>Output:</strong> Masks/blurs sensitive data in &lt; 50 ms before AI reads it.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p4:
        st.markdown(
            """
            <div class="pipeline-card">
                <div class="pipeline-step">Stage 4 • Continuous Audit</div>
                <div class="pipeline-title">4. Immutable GRC Audit Trail</div>
                <div class="pipeline-body">
                    <strong>Input:</strong> Decisions & latency logs from Stages 1–3.<br><br>
                    <strong>Check:</strong> Records timestamps, blocked entities, and compliance verdicts into persistent JSON logs.<br><br>
                    <strong>Output:</strong> Audit-ready evidence for UAE/GCC regulators.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# TAB 1: RUNTIME PII & PASSPORT DOCUMENT SHIELD
# =========================================================
with tab_pii:
    st.subheader("Live Runtime PII Interception & Passport Document Redactor")
    st.caption(
        "Protects sensitive UAE/GCC personal data before any AI model processes the request—supporting both text prompts and uploaded Passport PDFs/Images."
    )

    mode_choice = st.radio(
        "Select Input Mode to Test:",
        ["A. Live Text Prompt Scanner", "B. Passport / Identity Document PDF & Image Blur Shield"],
        horizontal=True,
    )

    if mode_choice.startswith("A."):
        left_col, right_col = st.columns([1, 1], gap="large")

        with left_col:
            preset = st.selectbox(
                "Quick Test Presets (or type your own text below)",
                [
                    "Custom Text Input",
                    "UAE Banking KYC Request (Emirates ID, Phone & IBAN)",
                    "Government Portal Query (Email & Passport)",
                    "Clean Policy Inquiry (No Private Data)",
                ],
            )

            if "UAE Banking" in preset:
                default_txt = (
                    "Verify loan eligibility for Emirati applicant ID 784-1998-4582910-3, "
                    "phone +971504421980, IBAN AE070331234567890123456."
                )
            elif "Government Portal" in preset:
                default_txt = "Customer contact email is fatima.almansoori@bank.ae and passport N4829104."
            elif "Clean Policy" in preset:
                default_txt = "What are the current central bank profit rate guidelines for SME financing in Abu Dhabi?"
            else:
                default_txt = "My Emirates ID is 784-2006-9876543-2 and mobile is +971551234567."

            user_prompt = st.text_area("Enter User Message to Send to AI", value=default_txt, height=125)
            target_model = st.selectbox("Target Registered Model", ["MOD-UAE-001", "MOD-GCC-002"])

            if st.button("Scan & Sanitize Before AI Inference", type="primary"):
                scan_output = pii_engine.inspect_and_sanitize(
                    payload_text=user_prompt, model_id=target_model
                )
                st.session_state["latest_scan"] = scan_output

        with right_col:
            if "latest_scan" in st.session_state:
                res = st.session_state["latest_scan"]
                if res["violations_count"] > 0:
                    st.markdown(
                        f'<span class="tag-fail">BLOCKED & MASKED: {res["violations_count"]} Private Items Hidden</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<span class="tag-pass">ALLOWED CLEAN: 0 Private Items Found</span>',
                        unsafe_allow_html=True,
                    )

                st.write("")
                st.text_area(
                    "Cleaned Message Forwarded to AI Model",
                    value=res["sanitized_preview"],
                    height=115,
                    disabled=True,
                )
                st.caption(f"Processing Delay: **{res['latency_ms']} ms** (Maximum Allowed: 50.0 ms)")

                if res["detected_entities"]:
                    st.dataframe(
                        pd.DataFrame(res["detected_entities"]),
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.info("Type any message with an Emirates ID, phone number, IBAN, or passport and click Scan.")

    else:
        st.markdown("**Upload Passport / Identity Document (`.pdf`, `.png`, `.jpg`, `.jpeg`) or Load Synthetic Specimen**")
        st.caption(
            "Automatically detects 2-page vertical or single-page passport layouts and applies irreversible pixelation + Gaussian blur over biometric photos, bio-data fields, and ICAO 9303 MRZ lines."
        )

        d_col1, d_col2 = st.columns([1, 1.2], gap="large")
        with d_col1:
            doc_source = st.radio(
                "Document Source",
                ["Upload Local Passport PDF / Image", "Use Safe Synthetic Passport Specimen (Live Demo)"],
            )

            uploaded_doc = None
            if doc_source == "Upload Local Passport PDF / Image":
                uploaded_doc = st.file_uploader(
                    "Choose a Passport PDF or Scan", type=["pdf", "png", "jpg", "jpeg"]
                )

            blur_photo = st.checkbox("Mask Biometric Portrait Photo", value=True)
            blur_bio = st.checkbox("Mask Personal Bio Fields (Name, Passport No., DOB)", value=True)
            blur_mrz = st.checkbox("Mask Bottom Machine-Readable Zone (MRZ)", value=True)
            redaction_style = st.selectbox(
                "Redaction Style", ["Pixelate + Heavy Blur", "Solid Black Redaction Box"]
            )
            blur_strength = st.slider("Gaussian Blur Intensity", min_value=15, max_value=45, value=30)

            if st.button("Redact & Sanitize Passport Document", type="primary"):
                if doc_source == "Use Safe Synthetic Passport Specimen (Live Demo)":
                    spec_bytes = doc_redactor.generate_synthetic_specimen()
                    doc_res = doc_redactor.process_document(
                        file_bytes=spec_bytes,
                        filename="synthetic_uae_passport_specimen.png",
                        blur_photo_zone=blur_photo,
                        blur_bio_fields_zone=blur_bio,
                        blur_mrz_zone=blur_mrz,
                        redaction_style=redaction_style,
                        blur_radius=blur_strength,
                    )
                    st.session_state["doc_redaction_result"] = doc_res
                elif uploaded_doc is not None:
                    doc_res = doc_redactor.process_document(
                        file_bytes=uploaded_doc.read(),
                        filename=uploaded_doc.name,
                        blur_photo_zone=blur_photo,
                        blur_bio_fields_zone=blur_bio,
                        blur_mrz_zone=blur_mrz,
                        redaction_style=redaction_style,
                        blur_radius=blur_strength,
                    )
                    st.session_state["doc_redaction_result"] = doc_res
                else:
                    st.warning("Please upload a file or switch to the Synthetic Passport Specimen.")

        with d_col2:
            if "doc_redaction_result" in st.session_state:
                dres = st.session_state["doc_redaction_result"]
                st.markdown(
                    f'<span class="tag-pass">DOCUMENT SANITIZED IN {dres["latency_ms"]} ms ({dres["processing_mode"]})</span>',
                    unsafe_allow_html=True,
                )
                st.write("")
                st.image(
                    dres["redacted_image_bytes"],
                    caption=f"Sanitized Output Preview: {dres['filename']}",
                    width="stretch",
                )
                if dres["detected_entities"]:
                    st.dataframe(
                        pd.DataFrame(dres["detected_entities"]),
                        width="stretch",
                        hide_index=True,
                    )
                if dres["redacted_pdf_bytes"]:
                    st.download_button(
                        label="Download Sanitized PDF",
                        data=dres["redacted_pdf_bytes"],
                        file_name=f"REDACTED_{dres['filename']}",
                        mime="application/pdf",
                    )
            else:
                st.info("Select a document source on the left and click 'Redact & Sanitize Passport Document'.")
                
    st.markdown("---")
    st.markdown("**Runtime Gateway Audit Log (`data/runtime_pii_logs.json`)**")
    refreshed_logs = load_json_safe("data/runtime_pii_logs.json")
    if refreshed_logs:
        log_df = pd.DataFrame(refreshed_logs)[
            ["timestamp", "target_model_id", "action", "violations_count", "latency_ms", "sanitized_preview"]
        ]
        st.dataframe(log_df.iloc[::-1], width="stretch", hide_index=True)


# =========================================================
# TAB 2: LIVE ALGORITHMIC BIAS AUDITOR (FAIRLEARN)
# =========================================================
with tab_bias:
    st.subheader("Live Fairlearn Statistical Fairness & Disparate Impact Auditor")
    st.caption(
        "Trains a real Random Forest loan classifier live and checks whether approval rates across demographic groups satisfy the legal 80% (0.80) Disparate Impact Rule."
    )

    ctrl_col, res_col = st.columns([1, 1.4], gap="large")

    with ctrl_col:
        st.markdown("**Configure Live Fairness Experiment**")
        n_rows = st.slider("Synthetic UAE Loan Applicants", min_value=200, max_value=1200, value=600, step=100)
        bias_penalty = st.slider(
            "Injected Historical Demographic Bias (0.00 = Fair, 0.20 = Heavily Biased)",
            min_value=0.00,
            max_value=0.20,
            value=0.12,
            step=0.02,
        )

        if st.button("Train Model & Run Live Fairlearn Audit", type="primary"):
            import numpy as np

            rng = np.random.default_rng(42)
            gender = rng.choice(["Male", "Female"], size=n_rows, p=[0.5, 0.5])
            income = rng.normal(18000, 6000, size=n_rows).clip(5000, 45000)
            credit = rng.normal(710, 75, size=n_rows).clip(450, 850)
            dti = rng.uniform(0.10, 0.55, size=n_rows)

            merit = (income / 45000) * 0.45 + ((credit - 450) / 400) * 0.40 + (1 - dti) * 0.15
            fair_label = (merit >= 0.52).astype(int)
            biased_label = (np.where(gender == "Female", merit - bias_penalty, merit) >= 0.52).astype(int)

            X = pd.DataFrame(
                {
                    "monthly_income_aed": income,
                    "credit_score": credit,
                    "debt_to_income": dti,
                    "gender_encoded": (gender == "Male").astype(int),
                }
            )
            sf = pd.Series(gender, name="gender")

            X_tr, X_te, yb_tr, yb_te, _, sf_te = train_test_split(
                X, biased_label, sf, test_size=0.3, random_state=42
            )
            _, _, yf_tr, yf_te, _, _ = train_test_split(
                X, fair_label, sf, test_size=0.3, random_state=42
            )

            clf_b = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr, yb_tr)
            rep_b = bias_engine.audit_predictions(
                "MOD-UAE-001-A",
                f"Unmitigated Model (Penalty {bias_penalty})",
                yb_te,
                clf_b.predict(X_te),
                sf_te,
                "Male",
                "Female",
            )

            clf_f = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr, yf_tr)
            rep_f = bias_engine.audit_predictions(
                "MOD-UAE-001-B",
                "Fairness-Audited Model",
                yf_te,
                clf_f.predict(X_te),
                sf_te,
                "Male",
                "Female",
            )

            bias_engine.save_reports([rep_b, rep_f])
            st.success("Live Fairlearn training and fairness audit completed!")

    with res_col:
        latest_reports = load_json_safe("data/bias_audit_report.json")
        if latest_reports:
            rep_df = pd.DataFrame(latest_reports)
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Male (Privileged)",
                    x=rep_df["model_name"],
                    y=rep_df["privileged_approval_rate_pct"],
                    marker_color="#1E3A8A",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Female (Unprivileged)",
                    x=rep_df["model_name"],
                    y=rep_df["unprivileged_approval_rate_pct"],
                    marker_color="#64748B",
                )
            )
            fig.update_layout(
                title="Live Loan Approval Rate Comparison (%)",
                barmode="group",
                template="plotly_white",
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                yaxis=dict(range=[0, 100], title="Approval Rate (%)"),
                height=310,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, width="stretch")

            st.dataframe(
                rep_df[
                    [
                        "model_id",
                        "privileged_approval_rate_pct",
                        "unprivileged_approval_rate_pct",
                        "disparate_impact_ratio",
                        "demographic_parity_diff",
                        "governance_verdict",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )


# =========================================================
# TAB 3: LIVE MODEL & ARTIFACT REGISTRY (TIER 1)
# =========================================================
with tab_registry:
    st.subheader("Enterprise Model & Dataset Artifact Gatekeeper")
    st.caption(
        "Upload a real dataset (.csv) or serialized model (.pkl/.joblib) to inspect its true SHA-256 fingerprint, columns, and GCC compliance score."
    )

    if models_data:
        reg_df = pd.DataFrame(models_data)[
            [
                "model_id",
                "model_name",
                "algorithm",
                "data_residency",
                "compliance_score",
                "sdaia_risk_tier",
                "governance_decision",
                "audit_hash",
            ]
        ]
        st.dataframe(reg_df, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("**Inspect & Register an Actual File Artifact**")

    uploaded_artifact = st.file_uploader(
        "Upload Dataset (.csv) or Trained Model (.pkl / .joblib) to Extract Real Metadata",
        type=["csv", "pkl", "joblib", "json"],
    )

    extracted_dataset_name = ""
    extracted_features = ""
    extracted_algo = "RandomForestClassifier"
    real_file_sha = None

    if uploaded_artifact is not None:
        raw_bytes = uploaded_artifact.read()
        real_file_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
        extracted_dataset_name = uploaded_artifact.name
        size_kb = round(len(raw_bytes) / 1024, 2)

        if uploaded_artifact.name.endswith(".csv"):
            df_up = pd.read_csv(io.BytesIO(raw_bytes))
            extracted_features = ", ".join(list(df_up.columns[:6]))
            st.success(
                f"Inspected CSV `{uploaded_artifact.name}` ({size_kb} KB, {len(df_up)} rows) | File SHA-256: `{real_file_sha}`"
            )
        elif uploaded_artifact.name.endswith((".pkl", ".joblib")):
            try:
                loaded_obj = pickle.loads(raw_bytes)
                extracted_algo = type(loaded_obj).__name__
            except Exception:
                extracted_algo = "SerializedBinaryModel"
            st.success(
                f"Inspected Model Binary `{uploaded_artifact.name}` ({size_kb} KB, Type: {extracted_algo}) | File SHA-256: `{real_file_sha}`"
            )
        else:
            st.success(f"Inspected Artifact `{uploaded_artifact.name}` ({size_kb} KB) | File SHA-256: `{real_file_sha}`")

    with st.form("model_registration_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            m_id = st.text_input("Model ID", value="MOD-UAE-003")
            m_name = st.text_input("Model Name", value="UAE Retail Credit Scoring Model")
            m_alg = st.text_input("Algorithm Class", value=extracted_algo)
        with c2:
            m_dept = st.text_input("Owner Department", value="Risk & Compliance Analytics")
            m_dataset = st.text_input(
                "Training Dataset Lineage (leave blank to test violation)",
                value=extracted_dataset_name,
            )
            m_region = st.selectbox(
                "Cloud Hosting Region (GCC vs Non-GCC)",
                ["UAE-North", "UAE-Central", "KSA-Central", "Bahrain-East", "US-East-1", "EU-West-1"],
            )
        with c3:
            m_features = st.text_input("Input Feature Schema (comma-separated)", value=extracted_features)
            m_xai = st.selectbox("Explainability Method", ["SHAP TreeExplainer", "LIME Tabular", "None"])
            m_pii = st.checkbox("Training Data PII Anonymized", value=True)

        submitted = st.form_submit_button("Run Compliance Gatekeeper & Register", type="primary")
        if submitted:
            feat_list = [f.strip() for f in m_features.split(",") if f.strip()]
            new_record = registry_engine.register_model(
                model_id=m_id,
                model_name=m_name,
                algorithm=m_alg,
                owner_dept=m_dept,
                training_dataset=m_dataset,
                data_residency=m_region,
                features=feat_list,
                explainability_method=m_xai,
                pii_anonymized=m_pii,
            )
            if new_record["governance_decision"] == "APPROVED_FOR_DEPLOYMENT":
                st.success(
                    f"APPROVED ({new_record['compliance_score']}/100) | Audit Hash: {new_record['audit_hash']}"
                )
            else:
                st.error(
                    f"DECISION: {new_record['governance_decision']} ({new_record['compliance_score']}/100) | "
                    f"Violations: {', '.join(new_record['violations'])}"
                )