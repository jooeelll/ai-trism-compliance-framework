import datetime
import json
import os
import re
import time
from typing import Dict, List
from fastapi import FastAPI
from pydantic import BaseModel


class PIIShield:
    """
    Tier 3 Governance Engine:
    Real-time pre-inference guardrail that detects and redacts UAE/GCC Personally
    Identifiable Information (PII) under UAE PDPL and SDAIA privacy mandates.
    """

    def __init__(self, log_path: str = "data/runtime_pii_logs.json"):
        self.log_path = log_path
        self.compiled_patterns: Dict[str, re.Pattern] = {
            "UAE_EMIRATES_ID": re.compile(r"\b784-[0-9]{4}-[0-9]{7}-[0-9]{1}\b"),
            "GCC_IBAN": re.compile(r"\b(?:AE[0-9]{21}|SA[0-9A-Z]{22})\b"),
            "GCC_PHONE_NUMBER": re.compile(
                r"(?<!\w)(?:\+971|\+966|\+968|\+974|\+973|\+965)[-\s]?[0-9]{8,9}\b"
            ),
            "EMAIL_ADDRESS": re.compile(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
            ),
            "PASSPORT_NUMBER": re.compile(r"\b[A-Z]{1,2}[0-9]{7,8}\b"),
        }

    def inspect_and_sanitize(self, payload_text: str, model_id: str = "MOD-UAE-001") -> dict:
        """Scans input text, redacts GCC PII, measures latency, and persists audit logs."""
        start_ns = time.perf_counter_ns()
        sanitized_text = payload_text
        detected_entities: List[dict] = []

        for entity_type, pattern in self.compiled_patterns.items():
            matches = pattern.findall(sanitized_text)
            for match in matches:
                detected_entities.append({"entity_type": entity_type, "matched_value": match})
                sanitized_text = sanitized_text.replace(match, f"[{entity_type}_REDACTED]")

        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 3)
        violation_count = len(detected_entities)
        action = "BLOCKED_AND_REDACTED" if violation_count > 0 else "ALLOWED_CLEAN"

        event_record = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            "target_model_id": model_id,
            "action": action,
            "violations_count": violation_count,
            "detected_types": list({e["entity_type"] for e in detected_entities}),
            "latency_ms": latency_ms,
            "sanitized_preview": sanitized_text,
        }

        self._append_log(event_record)
        return {
            **event_record,
            "original_text": payload_text,
            "detected_entities": detected_entities,
        }

    def _append_log(self, event_record: dict) -> None:
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        logs = []
        if os.path.exists(self.log_path):
            with open(self.log_path, "r", encoding="utf-8") as f:
                try:
                    logs = json.load(f)
                except json.JSONDecodeError:
                    logs = []
        logs.append(event_record)
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=4)


# --- FASTAPI RUNTIME MIDDLEWARE GATEWAY ---
app = FastAPI(
    title="GCC AI TRiSM Runtime Compliance Gateway",
    description="Pre-inference PII redaction and regulatory policy enforcement proxy.",
    version="1.0.0",
)
shield_service = PIIShield()


class InferenceRequest(BaseModel):
    model_id: str = "MOD-UAE-001"
    user_prompt: str


@app.post("/v1/governed-inference")
def governed_inference_proxy(req: InferenceRequest):
    """Intercepts live API prompts before forwarding sanitized payloads to AI models."""
    audit_result = shield_service.inspect_and_sanitize(
        payload_text=req.user_prompt, model_id=req.model_id
    )
    return {
        "governance_status": audit_result["action"],
        "latency_ms": audit_result["latency_ms"],
        "violations_detected": audit_result["violations_count"],
        "sanitized_prompt_forwarded": audit_result["sanitized_preview"],
    }


# --- QUICK TERMINAL VERIFICATION TEST ---
if __name__ == "__main__":
    test_payloads = [
        "Verify loan eligibility for Emirati applicant ID 784-1998-4582910-3, phone +971504421980, IBAN AE070331234567890123456.",
        "Customer contact email is fatima.almansoori@bank.ae and passport N4829104.",
        "What are the current central bank profit rate guidelines for SME financing in Abu Dhabi?",
    ]

    print("\n=== RUNTIME PII SHIELD GATEWAY TEST ===")
    for idx, prompt in enumerate(test_payloads, start=1):
        res = governed_inference_proxy(InferenceRequest(user_prompt=prompt))
        print(f"\nTest Payload #{idx}:")
        print(f"  Status           : {res['governance_status']}")
        print(f"  Violations Found : {res['violations_detected']}")
        print(f"  Latency Overhead : {res['latency_ms']} ms")
        print(f"  Sanitized Output : {res['sanitized_prompt_forwarded']}")