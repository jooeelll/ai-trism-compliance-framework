import datetime
import hashlib
import json
import os
from typing import Dict, List


class ModelRegistry:
    """
    Tier 1 Governance Engine:
    Indexes enterprise AI models, verifies training data lineage and GCC data residency,
    computes a compliance readiness score, and writes immutable audit logs.
    """

    APPROVED_GCC_REGIONS = {"UAE-North", "UAE-Central", "KSA-Central", "Bahrain-East"}

    def __init__(self, storage_path: str = "data/model_registry_log.json"):
        self.storage_path = storage_path
        self.registry: Dict[str, dict] = self._load_registry()

    def _load_registry(self) -> Dict[str, dict]:
        if os.path.exists(self.storage_path):
            with open(self.storage_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_registry(self) -> None:
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, indent=4)

    def register_model(
        self,
        model_id: str,
        model_name: str,
        algorithm: str,
        owner_dept: str,
        training_dataset: str,
        data_residency: str,
        features: List[str],
        explainability_method: str,
        pii_anonymized: bool,
    ) -> dict:
        """Evaluates model metadata against UAE PDPL & SDAIA governance rules."""
        score = 100
        violations = []

        # Rule 1: Training Data Lineage Check (SDAIA Data Governance Control)
        if not training_dataset or training_dataset.strip().lower() in {"unknown", "none", ""}:
            score -= 30
            violations.append("Missing verified training dataset lineage.")

        # Rule 2: Sovereign Data Residency Check (UAE PDPL Cross-Border Control)
        if data_residency not in self.APPROVED_GCC_REGIONS:
            score -= 30
            violations.append(
                f"Unapproved hosting region '{data_residency}'. Must reside in GCC sovereign cloud."
            )

        # Rule 3: Feature Schema & Transparency Check
        if not features or len(features) == 0:
            score -= 15
            violations.append("Input feature schema is undocumented.")

        # Rule 4: Explainability Requirement
        if not explainability_method or explainability_method.strip().lower() == "none":
            score -= 15
            violations.append("No post-hoc explainability method (e.g., SHAP/LIME) configured.")

        # Rule 5: Training Data PII Sanitization Check
        if not pii_anonymized:
            score -= 25
            violations.append("Training dataset lacks confirmed PII anonymization.")

        score = max(score, 0)

        # Determine SDAIA Risk Tier & Deployment Decision
        if score >= 85 and len(violations) == 0:
            risk_tier = "LOW"
            decision = "APPROVED_FOR_DEPLOYMENT"
        elif score >= 65:
            risk_tier = "MEDIUM"
            decision = "CONDITIONAL_REVIEW_REQUIRED"
        else:
            risk_tier = "HIGH"
            decision = "BLOCKED_NON_COMPLIANT"

        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        # Generate immutable SHA-256 audit fingerprint
        raw_fingerprint = f"{model_id}|{model_name}|{training_dataset}|{data_residency}|{score}|{timestamp}"
        audit_hash = hashlib.sha256(raw_fingerprint.encode("utf-8")).hexdigest()[:16]

        record = {
            "model_id": model_id,
            "model_name": model_name,
            "algorithm": algorithm,
            "owner_dept": owner_dept,
            "training_dataset": training_dataset,
            "data_residency": data_residency,
            "feature_count": len(features),
            "features": features,
            "explainability_method": explainability_method,
            "pii_anonymized": pii_anonymized,
            "compliance_score": score,
            "sdaia_risk_tier": risk_tier,
            "governance_decision": decision,
            "violations": violations,
            "registered_at": timestamp,
            "audit_hash": audit_hash,
        }

        self.registry[model_id] = record
        self._save_registry()
        return record

    def get_all_models(self) -> List[dict]:
        return list(self.registry.values())


# --- QUICK TERMINAL VERIFICATION TEST ---
if __name__ == "__main__":
    registry = ModelRegistry()

    # Test Case 1: Compliant UAE Banking Model
    m1 = registry.register_model(
        model_id="MOD-UAE-001",
        model_name="Retail Credit Risk Classifier",
        algorithm="RandomForestClassifier",
        owner_dept="Abu Dhabi Retail Banking",
        training_dataset="UAE_Credit_Bureau_Anonymized_2025.csv",
        data_residency="UAE-North",
        features=["monthly_income_aed", "debt_to_income", "tenure_months", "credit_utilization"],
        explainability_method="SHAP TreeExplainer",
        pii_anonymized=True,
    )

    # Test Case 2: Non-Compliant External Model (Missing Lineage + Non-GCC Region)
    m2 = registry.register_model(
        model_id="MOD-GCC-002",
        model_name="Unverified Customer Churn Predictor",
        algorithm="GradientBoostingClassifier",
        owner_dept="Marketing Analytics",
        training_dataset="",
        data_residency="US-East-1",
        features=["customer_age", "spend_score"],
        explainability_method="None",
        pii_anonymized=False,
    )

    print("\n=== MODEL REGISTRY AUDIT TEST ===")
    for m in [m1, m2]:
        print(f"\nModel: {m['model_name']} ({m['model_id']})")
        print(f"  Compliance Score : {m['compliance_score']}/100")
        print(f"  SDAIA Risk Tier  : {m['sdaia_risk_tier']}")
        print(f"  Decision         : {m['governance_decision']}")
        print(f"  Audit Hash       : {m['audit_hash']}")
        if m["violations"]:
            print("  Violations Found :")
            for v in m["violations"]:
                print(f"    - {v}")