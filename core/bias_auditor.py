import datetime
import json
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    demographic_parity_difference,
    equalized_odds_difference,
)


class BiasAuditor:
    """
    Tier 2 Governance Engine:
    Evaluates ML classification models for demographic fairness using Fairlearn
    and enforces the 80% Disparate Impact compliance threshold (SDAIA Fairness Control).
    """

    DISPARATE_IMPACT_THRESHOLD = 0.80

    def __init__(self, report_path: str = "data/bias_audit_report.json"):
        self.report_path = report_path

    def audit_predictions(
        self,
        model_id: str,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_features: pd.Series,
        privileged_group: str,
        unprivileged_group: str,
    ) -> dict:
        """Computes Fairlearn fairness metrics and evaluates against the 80% Rule."""
        mf = MetricFrame(
            metrics=selection_rate,
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_features,
        )

        rates_by_group = mf.by_group.to_dict()
        priv_rate = float(rates_by_group.get(privileged_group, 0.0))
        unpriv_rate = float(rates_by_group.get(unprivileged_group, 0.0))

        disparate_impact = (unpriv_rate / priv_rate) if priv_rate > 0 else 0.0
        dp_diff = float(
            demographic_parity_difference(
                y_true=y_true, y_pred=y_pred, sensitive_features=sensitive_features
            )
        )
        eo_diff = float(
            equalized_odds_difference(
                y_true=y_true, y_pred=y_pred, sensitive_features=sensitive_features
            )
        )

        is_compliant = disparate_impact >= self.DISPARATE_IMPACT_THRESHOLD
        verdict = "PASS_FAIRNESS_COMPLIANT" if is_compliant else "FAIL_BIAS_DETECTED"

        audit_result = {
            "model_id": model_id,
            "model_name": model_name,
            "privileged_group": privileged_group,
            "unprivileged_group": unprivileged_group,
            "privileged_approval_rate_pct": round(priv_rate * 100, 2),
            "unprivileged_approval_rate_pct": round(unpriv_rate * 100, 2),
            "disparate_impact_ratio": round(disparate_impact, 3),
            "threshold_required": self.DISPARATE_IMPACT_THRESHOLD,
            "demographic_parity_diff": round(dp_diff, 3),
            "equalized_odds_diff": round(eo_diff, 3),
            "is_compliant": is_compliant,
            "governance_verdict": verdict,
            "audited_at": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
        }
        return audit_result

    def save_reports(self, reports: list) -> None:
        os.makedirs(os.path.dirname(self.report_path), exist_ok=True)
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=4)


def generate_synthetic_uae_loan_data(
    n_samples: int = 600, save_csv: str = "data/synthetic_uae_loans.csv"
) -> pd.DataFrame:
    """
    Generates a synthetic GCC retail loan dataset with realistic financial features
    and both biased (historical) and fair (policy-corrected) approval labels.
    """
    rng = np.random.default_rng(42)

    gender = rng.choice(["Male", "Female"], size=n_samples, p=[0.5, 0.5])
    monthly_income_aed = rng.normal(loc=18000, scale=6000, size=n_samples).clip(5000, 45000)
    credit_score = rng.normal(loc=710, scale=75, size=n_samples).clip(450, 850)
    debt_to_income = rng.uniform(0.10, 0.55, size=n_samples)

    # Objective financial merit score (independent of gender)
    merit_score = (
        (monthly_income_aed / 45000) * 0.45
        + ((credit_score - 450) / 400) * 0.40
        + (1 - debt_to_income) * 0.15
    )

    # Fair label: purely based on financial merit threshold
    fair_approved = (merit_score >= 0.52).astype(int)

    # Biased historical label: penalizes Female applicants artificially
    biased_score = np.where(gender == "Female", merit_score - 0.12, merit_score)
    biased_approved = (biased_score >= 0.52).astype(int)

    df = pd.DataFrame(
        {
            "applicant_id": [f"UAE-APP-{1000 + i}" for i in range(n_samples)],
            "gender": gender,
            "monthly_income_aed": np.round(monthly_income_aed, 2),
            "credit_score": np.round(credit_score, 0).astype(int),
            "debt_to_income": np.round(debt_to_income, 3),
            "fair_approved": fair_approved,
            "biased_approved": biased_approved,
        }
    )

    os.makedirs(os.path.dirname(save_csv), exist_ok=True)
    df.to_csv(save_csv, index=False)
    return df


# --- QUICK TERMINAL VERIFICATION TEST ---
if __name__ == "__main__":
    df = generate_synthetic_uae_loan_data()
    auditor = BiasAuditor()

    X = df[["monthly_income_aed", "credit_score", "debt_to_income"]].copy()
    X["gender_encoded"] = (df["gender"] == "Male").astype(int)

    # 1. Train & Audit Biased Model
    X_train, X_test, y_train_b, y_test_b, sf_train, sf_test = train_test_split(
        X, df["biased_approved"], df["gender"], test_size=0.3, random_state=42
    )
    clf_biased = RandomForestClassifier(n_estimators=50, random_state=42)
    clf_biased.fit(X_train, y_train_b)
    preds_biased = clf_biased.predict(X_test)

    report_biased = auditor.audit_predictions(
        model_id="MOD-UAE-001-A",
        model_name="Retail Credit Classifier (Unmitigated Baseline)",
        y_true=y_test_b.to_numpy(),
        y_pred=preds_biased,
        sensitive_features=sf_test,
        privileged_group="Male",
        unprivileged_group="Female",
    )

    # 2. Train & Audit Fair (De-biased) Model
    _, _, y_train_f, y_test_f, _, _ = train_test_split(
        X, df["fair_approved"], df["gender"], test_size=0.3, random_state=42
    )
    clf_fair = RandomForestClassifier(n_estimators=50, random_state=42)
    clf_fair.fit(X_train, y_train_f)
    preds_fair = clf_fair.predict(X_test)

    report_fair = auditor.audit_predictions(
        model_id="MOD-UAE-001-B",
        model_name="Retail Credit Classifier (Fairness-Audited)",
        y_true=y_test_f.to_numpy(),
        y_pred=preds_fair,
        sensitive_features=sf_test,
        privileged_group="Male",
        unprivileged_group="Female",
    )

    auditor.save_reports([report_biased, report_fair])

    print("\n=== ALGORITHMIC BIAS & FAIRNESS AUDIT (FAIRLEARN) ===")
    for rep in [report_biased, report_fair]:
        print(f"\nModel: {rep['model_name']} ({rep['model_id']})")
        print(f"  Male (Privileged) Approval Rate     : {rep['privileged_approval_rate_pct']}%")
        print(f"  Female (Unprivileged) Approval Rate : {rep['unprivileged_approval_rate_pct']}%")
        print(f"  Disparate Impact Ratio (Min 0.80)   : {rep['disparate_impact_ratio']}")
        print(f"  Demographic Parity Difference       : {rep['demographic_parity_diff']}")
        print(f"  Equalized Odds Difference           : {rep['equalized_odds_diff']}")
        print(f"  Governance Verdict                  : {rep['governance_verdict']}")