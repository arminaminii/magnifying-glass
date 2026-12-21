"""Phase 6.1 — Signed Forensic Dossier Exporter (Tamper-Evident JSON + Printable RTL Persian HTML)."""
import hashlib
import hmac
import html
import json
from datetime import datetime, timezone
from typing import Any, Dict, Tuple


def _canonical_json_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sign_forensic_dossier(dossier: Dict[str, Any], secret_key: str) -> Dict[str, Any]:
    """Attach SHA-256 content digest and HMAC-SHA256 seal so exported reports are tamper-evident."""
    body = {k: v for k, v in dossier.items() if k != "integrity_seal"}
    raw = _canonical_json_bytes(body)
    digest = hashlib.sha256(raw).hexdigest()
    sig = hmac.new(secret_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    return {
        **body,
        "integrity_seal": {
            "algorithm": "HMAC-SHA256",
            "content_sha256": digest,
            "hmac_signature": sig,
            "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }


def verify_forensic_dossier(signed_dossier: Dict[str, Any], secret_key: str) -> Tuple[bool, str]:
    """Verify that an exported JSON forensic dossier has not been altered after export."""
    seal = signed_dossier.get("integrity_seal")
    if not isinstance(seal, dict):
        return False, "missing_integrity_seal"
    body = {k: v for k, v in signed_dossier.items() if k != "integrity_seal"}
    raw = _canonical_json_bytes(body)
    expected_sha = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(expected_sha, str(seal.get("content_sha256", ""))):
        return False, "content_sha256_mismatch"
    expected_sig = hmac.new(secret_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, str(seal.get("hmac_signature", ""))):
        return False, "hmac_signature_mismatch"
    return True, "valid"


def render_printable_html_report(signed_dossier: Dict[str, Any]) -> str:
    """Render a clean, self-contained RTL Persian print-to-PDF forensic report."""
    esc = lambda v: html.escape(str(v if v is not None else "—"))
    rep_fa = signed_dossier.get("forensic_report_fa") or {}
    seal = signed_dossier.get("integrity_seal") or {}
    audit = signed_dossier.get("audit_meta") or {}
    evidences = signed_dossier.get("evidences") or []
    hyps = rep_fa.get("abc_hypotheses_fa") or []
    disclaimers = rep_fa.get("disclaimers_fa") or []
    layers = rep_fa.get("layer_breakdown_fa") or []

    hyp_html = "".join(f"<li>{esc(h)}</li>" for h in hyps) or "<li>فرضیه انتقال چندناحیه‌ای ثبت نشده است.</li>"
    disc_html = "".join(f"<li>{esc(d)}</li>" for d in disclaimers)
    layer_rows = "".join(
        f"<tr><td>{esc(l.get('layer_title_fa', l.get('layer_key')))}</td><td class='ltr'>{esc(l.get('score', 0))}</td></tr>"
        for l in layers
    )
    ev_rows = "".join(
        f"<tr><td class='ltr'>{esc(e.get('rule_code'))}</td>"
        f"<td>{esc(e.get('severity'))}</td>"
        f"<td class='ltr'>{esc(e.get('confidence'))}%</td>"
        f"<td class='ltr'>{esc(e.get('bbox') or 'کل صفحه')}</td>"
        f"<td><strong>{esc(e.get('title_fa'))}</strong><br><span class='muted'>{esc(e.get('description_fa'))}</span></td></tr>"
        for e in evidences
    ) or "<tr><td colspan='5' style='text-align:center;'>شاهد مشکوکی ثبت نشده است.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <title>گزارش جرم‌شناسی سند — {esc(signed_dossier.get('page_id'))}</title>
  <style>
    @page {{ size: A4; margin: 16mm; }}
    body {{ direction: rtl; font-family: Vazirmatn, "B Nazanin", Tahoma, sans-serif; color: #0f172a; background: #fff; line-height: 1.7; font-size: 13px; }}
    .ltr {{ direction: ltr; unicode-bidi: isolate; font-family: ui-monospace, monospace; }}
    .muted {{ color: #475569; font-size: 11.5px; }}
    .header {{ border-bottom: 2px solid #1e3a8a; padding-bottom: 10px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: flex-end; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }}
    .kpi {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; text-align: center; background: #f8fafc; }}
    .kpi strong {{ display: block; font-size: 18px; color: #1e3a8a; }}
    .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 14px; margin-bottom: 14px; }}
    .card h3 {{ margin: 0 0 8px 0; font-size: 14px; color: #1e3a8a; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: right; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 700; }}
    .seal {{ background: #f8fafc; border: 1px dashed #64748b; padding: 10px; border-radius: 8px; font-size: 11px; word-break: break-all; }}
    @media print {{ .no-print {{ display: none; }} }}
  </style>
</head>
<body>
  <div class="no-print" style="margin-bottom:12px;">
    <button onclick="window.print()" style="padding:8px 16px;background:#1e3a8a;color:#fff;border:none;border-radius:6px;cursor:pointer;font-family:inherit;">چاپ / ذخیره PDF</button>
  </div>
  <div class="header">
    <div>
      <h1 style="margin:0;font-size:19px;">گزارش کارشناسی بررسی اصالت سند (DocForensics v0.7)</h1>
      <div class="muted">کد صفحه: <span class="ltr">{esc(signed_dossier.get('page_id'))}</span> | هش فایل خام: <span class="ltr">{esc(signed_dossier.get('sha256_hash'))}</span></div>
    </div>
    <div class="muted ltr">{esc(seal.get('sealed_at_utc'))}</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><strong>{esc(signed_dossier.get('risk_score'))}</strong><span>امتیاز ریسک (از ۱۰۰)</span></div>
    <div class="kpi"><strong>{esc(signed_dossier.get('confidence_score'))}%</strong><span>سطح اطمینان</span></div>
    <div class="kpi"><strong>{esc(signed_dossier.get('decision_label_fa'))}</strong><span>وضعیت تصمیم</span></div>
    <div class="kpi"><strong>{esc((audit.get('input_quality') or {}).get('quality_score', '—'))}</strong><span>کیفیت ورودی</span></div>
  </div>

  <div class="card">
    <h3>خلاصه اجرایی</h3>
    <p style="margin:0;">{esc(signed_dossier.get('persian_summary'))}</p>
  </div>

  <div class="card">
    <h3>فرضیه‌های علت‌ومعلولی (A + B → C)</h3>
    <ul style="margin:0;padding-right:18px;">{hyp_html}</ul>
  </div>

  {"<div class='card'><h3>توضیحات کیفی و ممیزی</h3><ul style='margin:0;padding-right:18px;'>" + disc_html + "</ul></div>" if disc_html else ""}

  <div class="card">
    <h3>تفکیک امتیاز لایه‌ها</h3>
    <table><thead><tr><th>لایه تحلیلی</th><th>امتیاز</th></tr></thead><tbody>{layer_rows}</tbody></table>
  </div>

  <div class="card">
    <h3>جدول شواهد استخراج‌شده ({len(evidences)})</h3>
    <table>
      <thead><tr><th>کد قانون</th><th>شدت</th><th>اطمینان</th><th>مختصات [x1,y1,x2,y2]</th><th>شرح کارشناسی</th></tr></thead>
      <tbody>{ev_rows}</tbody>
    </table>
  </div>

  <div class="seal">
    <strong>مهر دیجیتال یکپارچگی گزارش (Tamper-Evident Seal):</strong><br>
    Algorithm: <span class="ltr">{esc(seal.get('algorithm'))}</span> |
    Pipeline: <span class="ltr">{esc(audit.get('pipeline_version', '0.7.0'))}</span> |
    Policy: <span class="ltr">{esc(audit.get('policy_profile', 'balanced'))}</span><br>
    SHA-256: <span class="ltr">{esc(seal.get('content_sha256'))}</span><br>
    HMAC: <span class="ltr">{esc(seal.get('hmac_signature'))}</span>
  </div>
</body>
</html>
"""
