Automated AI TRiSM & Runtime Compliance Framework

A runtime AI Governance, Risk, and Compliance (GRC) engine aligned with "UAE Personal Data Protection Law (PDPL)" and "Saudi SDAIA" AI governance mandates. Built as a B.Tech Senior Minor Project at Manipal Academy of Higher Education (MAHE), Dubai (mentored by Dr. Balamurugan Balusamy).

Key Capabilities

* Model Registry & Tamper-Evident Audit Logging: Automated compliance scoring, risk-tier classification, and SHA-256 cryptographic audit hashes for registered models.
* Demographic Bias & Fairness Auditing: Integrated Fairlearn Disparate Impact and group fairness diagnostics across sensitive attributes.
* Pre-Inference GCC PII Shield: Runtime redaction middleware that detects and masks UAE Emirates IDs, passport numbers, and GCC phone number formats before prompts or payloads reach model inference.
* Executive GRC Dashboard: Minimalist light-mode Streamlit and Plotly interface for real-time compliance monitoring, audit inspection, and risk reporting.

Repository Structure
├── .streamlit/      # Streamlit light-mode theme and server configuration
├── assets/          # Dashboard UI icons and static visual assets
├── core/            # Compliance engine, Fairlearn auditor, SHA-256 registry, and PII middleware
├── data/            # Sample evaluation datasets and compliance rule definitions
├── tests/           # Unit and integration tests for PII redaction and fairness checks
└── app.py           # Main Streamlit GRC dashboard application entry point

Tech Stack
Backend & Middleware: Python, FastAPI, Pydantic, SHA-256 Hashing
Fairness & ML Auditing: Scikit-Learn, Fairlearn
Frontend & Visualization: Streamlit, Plotly

# 1. Clone the repository
git clone [https://github.com/jooeelll/ai-trism-compliance-framework.git](https://github.com/jooeelll/ai-trism-compliance-framework.git)
cd ai-trism-compliance-framework

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install core dependencies and launch the dashboard
pip install streamlit fastapi uvicorn scikit-learn fairlearn plotly pandas
streamlit run app.py
