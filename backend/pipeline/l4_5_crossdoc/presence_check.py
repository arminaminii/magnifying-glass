"""Layer 4.5.3 — MISSING-AUTH-01: Mandatory Stamp/Signature Presence Check.

Flags formal documents (certificates/invoices) that completely lack any stamp or signature.
By default emits an informational structural notice (score=18.0, severity='info') so pages
that legitimately carry no stamp (e.g. continuation lab pages) never cause false-positive
high_risk alerts; if `require_stamp_or_signature=True` (configurable per claim type), escalates
to a medium warning (score=46.0).
"""
from typing import Any, Dict, List


def run_auth_presence_check(
    extracted_stamps_signatures: List[Dict[str, Any]],
    has_substantial_text: bool = True,
    require_stamp_or_signature: bool = False,
) -> Dict[str, Any]:
    has_stamp = any(x.get("kind") == "stamp" for x in (extracted_stamps_signatures or []))
    has_signature = any(x.get("kind") == "signature" for x in (extracted_stamps_signatures or []))

    if not has_substantial_text or has_stamp or has_signature:
        return {
            "score": 0.0,
            "confidence": 65.0,
            "evidences": [],
            "meta": {"has_stamp": has_stamp, "has_signature": has_signature, "missing_auth": False},
        }

    sev = "medium" if require_stamp_or_signature else "info"
    score = 46.0 if require_stamp_or_signature else 18.0
    return {
        "score": score,
        "confidence": 74.0 if require_stamp_or_signature else 62.0,
        "evidences": [{
            "rule_code": "MISSING-AUTH-01",
            "layer_name": "combined",
            "severity": sev,
            "confidence": 74.0 if require_stamp_or_signature else 62.0,
            "bbox": [],
            "role_in_graph": "standalone",
            "title_fa": "نبود مهر یا امضای احراز اصالت در سند (MISSING-AUTH-01)",
            "description_fa": (
                "در بررسی ساختاری این برگ هیچ مهر پزشکی/مرکز یا امضایی شناسایی نشد؛ "
                "در صورت الزامی‌بودن احراز اصالت برای این نوع سند (گواهی یا فاکتور)، نیاز به بررسی دارد."
            ),
            "metadata": {"require_mandatory": require_stamp_or_signature},
        }],
        "meta": {"has_stamp": False, "has_signature": False, "missing_auth": True},
    }
