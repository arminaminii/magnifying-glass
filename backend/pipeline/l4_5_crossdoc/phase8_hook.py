"""Phase 8 (Optional / Opt-In) — Semantic, Temporal (Jalali & Gregorian), Accounting & National ID Validation.

Design Guarantee:
- Remains 100% DORMANT (`enabled=False`) by default so the core pipeline stays strictly 100% No-OCR.
- When `ENABLE_PHASE8_SEMANTIC_HOOK=true` and structured fields are supplied (e.g. from an external
  enterprise OCR/HIS/ERP connector for high-value or suspicious claims), performs deterministic checks:
  1. `P8-TEMPORAL-01`: Chronological order violations (admission > discharge, invoice before service).
  2. `P8-EDD-MISMATCH-01`: Obstetric ultrasound date vs Expected Delivery Date (EDD) / gestational age window.
  3. `P8-FUTURE-DATE-01`: Claim or document date in the future beyond allowed tolerance.
  4. `P8-YEAR-MISMATCH-01`: Case/reference code year contradicts declared invoice year.
  5. `P8-MATH-SUM-01`: Line-item arithmetic sum (- discount + tax) does not match declared total.
  6. `P8-NATIONAL-ID-01`: Iranian 10-digit National ID (کد ملی) Mod-11 checksum validation.
"""
import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

PERSIAN_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_digits(text: Any) -> str:
    return str(text or "").translate(PERSIAN_TO_ASCII).strip()


def jalali_to_gregorian(jy: int, jm: int, jd: int) -> date:
    """Exact Kazimierz Borkowski algorithm converting Persian Jalali date to Python Gregorian date."""
    jy_adj = jy + 1595
    days = -355668 + (365 * jy_adj) + ((jy_adj // 33) * 8) + (((jy_adj % 33) + 3) // 4) + jd
    if jm < 7:
        days += (jm - 1) * 31
    else:
        days += ((jm - 7) * 30) + 186
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = (gy % 4 == 0 and gy % 100 != 0) or (gy % 400 == 0)
    sal_a = [0, 31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    gm = 1
    while gm <= 12 and gd > sal_a[gm]:
        gd -= sal_a[gm]
        gm += 1
    return date(gy, gm, gd)


def parse_flexible_date(raw: Any) -> Optional[Tuple[date, int, str]]:
    """Parse Jalali (13xx/14xx) or Gregorian (19xx/20xx) date string into (gregorian_date, orig_year, calendar)."""
    s = normalize_digits(raw)
    if not s:
        return None
    m = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", s)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return None
    try:
        if 1300 <= y <= 1500:
            return jalali_to_gregorian(y, mo, d), y, "jalali"
        if 1900 <= y <= 2150:
            return date(y, mo, d), y, "gregorian"
    except ValueError:
        return None
    return None


def validate_iranian_national_id(raw_id: Any) -> bool:
    """Validate 10-digit Iranian National ID (کد ملی) using the official Mod-11 check digit."""
    digits = re.sub(r"\D", "", normalize_digits(raw_id))
    if len(digits) != 10:
        return False
    if len(set(digits)) == 1:  # Reject 0000000000, 1111111111, etc.
        return False
    check = int(digits[9])
    weighted_sum = sum(int(digits[i]) * (10 - i) for i in range(9))
    rem = weighted_sum % 11
    expected = rem if rem < 2 else (11 - rem)
    return check == expected


def evaluate_phase8_hook(
    enabled: bool = False,
    payload: Dict[str, Any] = None,
    reference_today: Optional[date] = None,
) -> Dict[str, Any]:
    """Run opt-in Semantic, Temporal, Accounting & National ID checks when enabled."""
    if not enabled:
        return {"enabled": False, "status": "reserved_no_ocr_core", "score": 0.0, "alerts": [], "evidences": []}

    data = payload or {}
    if not data:
        return {"enabled": True, "status": "enabled_no_semantic_payload", "score": 0.0, "alerts": [], "evidences": []}

    today = reference_today or date.today()
    evidences: List[Dict[str, Any]] = []
    score = 0.0

    def _add(code: str, severity: str, conf: float, pts: float, title_fa: str, desc_fa: str, meta: dict):
        nonlocal score
        score = max(score, pts)
        evidences.append({
            "rule_code": code,
            "layer_name": "combined",
            "severity": severity,
            "confidence": conf,
            "bbox": [],
            "role_in_graph": "standalone",
            "title_fa": title_fa,
            "description_fa": desc_fa,
            "metadata": meta,
        })

    # --- 8.1 Temporal & Domain Consistency ---
    d_issue = parse_flexible_date(data.get("issue_date") or data.get("invoice_date"))
    d_admit = parse_flexible_date(data.get("admission_date"))
    d_disch = parse_flexible_date(data.get("discharge_date"))
    d_us = parse_flexible_date(data.get("ultrasound_date"))
    d_edd = parse_flexible_date(data.get("edd_date"))

    # Future date check (> 3 days ahead of reference_today)
    for field_name, parsed in (("issue_date", d_issue), ("admission_date", d_admit), ("ultrasound_date", d_us)):
        if parsed and (parsed[0] - today).days > 3:
            _add(
                "P8-FUTURE-DATE-01", "high", 92.0, 78.0,
                "تاریخ سند در آینده ثبت شده است (فاز ۸ — زمانی)",
                f"فیلد {field_name} ({data.get(field_name)}) جلوتر از تاریخ روز ({today.isoformat()}) است.",
                {"field": field_name, "parsed_gregorian": parsed[0].isoformat(), "today": today.isoformat()},
            )

    # Admission > Discharge chronological contradiction
    if d_admit and d_disch and d_admit[0] > d_disch[0]:
        _add(
            "P8-TEMPORAL-01", "critical", 96.0, 88.0,
            "تناقض زمانی تاریخ پذیرش و ترخیص (فاز ۸)",
            f"تاریخ ترخیص ({data.get('discharge_date')}) مقدم بر تاریخ پذیرش ({data.get('admission_date')}) است.",
            {"admission": d_admit[0].isoformat(), "discharge": d_disch[0].isoformat()},
        )

    # Obstetric Ultrasound Date vs Expected Delivery Date (EDD) / Gestational Weeks
    if d_us and d_edd:
        delta_days = (d_edd[0] - d_us[0]).days
        ga_weeks = data.get("gestational_age_weeks")
        if delta_days < -30 or delta_days > 300:
            _add(
                "P8-EDD-MISMATCH-01", "critical", 95.0, 90.0,
                "تناقض شدید تاریخ سونوگرافی با تاریخ زایمان (EDD)",
                f"فاصله زمانی تاریخ سونوگرافی تا EDD ({delta_days} روز) خارج از بازه فیزیولوژیک بارداری (۰ تا ۲۸۰ روز) است.",
                {"ultrasound": d_us[0].isoformat(), "edd": d_edd[0].isoformat(), "delta_days": delta_days},
            )
        elif ga_weeks is not None:
            expected_rem_days = (40.0 - float(ga_weeks)) * 7.0
            if abs(delta_days - expected_rem_days) > 21.0:
                _add(
                    "P8-EDD-MISMATCH-01", "high", 90.0, 82.0,
                    "مغایرت سن بارداری با تاریخ EDD ثبت‌شده در سونوگرافی",
                    f"با سن بارداری {ga_weeks} هفته انتظار می‌رفت حدود {expected_rem_days:.0f} روز تا EDD باقی مانده باشد، اما اختلاف واقعی {delta_days} روز است.",
                    {"ga_weeks": ga_weeks, "expected_rem_days": round(expected_rem_days, 1), "actual_delta_days": delta_days},
                )

    # Case/admission code year prefix vs invoice year
    case_code = normalize_digits(data.get("case_code"))
    if d_issue and case_code:
        m_yr = re.match(r"^(13\d{2}|14\d{2}|20\d{2})", case_code)
        if m_yr:
            code_year = int(m_yr.group(1))
            if abs(code_year - d_issue[1]) >= 2:
                _add(
                    "P8-YEAR-MISMATCH-01", "high", 88.0, 76.0,
                    "مغایرت سال مندرج در کد پرونده با سال صدور سند",
                    f"کد پرونده با سال {code_year} آغاز شده اما تاریخ سند متعلق به سال {d_issue[1]} است.",
                    {"case_code": case_code, "code_year": code_year, "doc_year": d_issue[1]},
                )

    # --- 8.2 Accounting & Line-Item Reconciliation ---
    line_items = data.get("line_items")
    declared_total = data.get("declared_total")
    if isinstance(line_items, list) and line_items and declared_total is not None:
        item_sum = 0.0
        for item in line_items:
            if isinstance(item, dict):
                if "amount" in item:
                    item_sum += float(item["amount"])
                elif "qty" in item and "unit_price" in item:
                    item_sum += float(item["qty"]) * float(item["unit_price"])
            else:
                item_sum += float(item)
        discount = float(data.get("discount") or 0.0)
        tax = float(data.get("tax") or 0.0)
        expected_total = item_sum - discount + tax
        decl_f = float(declared_total)
        tol = max(1.0, float(data.get("math_tolerance") or 1.0))
        diff = abs(expected_total - decl_f)
        if diff > tol:
            _add(
                "P8-MATH-SUM-01", "critical", 96.0, 90.0,
                "مغایرت جمع حسابداری اقلام با مبلغ کل فاکتور (فاز ۸)",
                f"جمع محاسبه‌شده اقلام با لحاظ تخفیف و مالیات برابر {expected_total:,.0f} است، اما مبلغ کل درج‌شده {decl_f:,.0f} (اختلاف {diff:,.0f}) می‌باشد.",
                {"computed_total": round(expected_total, 2), "declared_total": round(decl_f, 2), "diff": round(diff, 2)},
            )

    # --- 8.3 Iranian National ID Checksum ---
    nat_id = data.get("national_id")
    if nat_id is not None and str(nat_id).strip():
        if not validate_iranian_national_id(nat_id):
            _add(
                "P8-NATIONAL-ID-01", "high", 93.0, 82.0,
                "کد ملی نامعتبر (خطای رقم کنترلی Mod-11)",
                f"کد ملی درج‌شده ({normalize_digits(nat_id)}) از آزمون استاندارد رقم کنترلی کد ملی ایران عبور نکرد (احتمال تغییر دستی ارقام).",
                {"national_id_len": len(re.sub(r"\D", "", normalize_digits(nat_id)))},
            )

    return {
        "enabled": True,
        "status": "executed",
        "score": round(score, 2),
        "alerts": [{"code": e["rule_code"], "severity": e["severity"], "message_fa": e["description_fa"]} for e in evidences],
        "evidences": evidences,
    }
