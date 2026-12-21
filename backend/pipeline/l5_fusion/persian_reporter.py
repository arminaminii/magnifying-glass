"""Layer 5.4 — Structured Persian Forensic NLG Reporter & Immutable Audit Trail."""
from datetime import datetime, timezone
from typing import Any, Dict, List

DECISION_HEADLINES_FA = {
    "high_risk": "اولویت بازبینی بالا — شواهد قوی دستکاری یا جعل شناسایی شد",
    "warning": "هشدار بررسی — نشانه‌های مشکوک نیازمند کنترل کارشناس",
    "review_low_confidence": "نیاز به بازبینی انسانی — سطح اطمینان یا کیفیت ورودی برای قضاوت قطعی کافی نیست",
    "low_risk": "سالم / ریسک پایین — نشانه بحرانی دستکاری مشاهده نشد",
}

LAYER_TITLES_FA = {
    "l0_audit": "لایه ۰ (ممیزی فایل، متادیتا و PDF)",
    "l2_classical": "لایه ۲ (جرم‌شناسی کلاسیک: نویز، فشرده‌سازی، کپی‌موو، زاویه/تاری)",
    "l3_deep": "لایه ۳ (یادگیری عمیق و تشخیص اعوجاج AI)",
    "l4_doc_specific": "لایه ۴ (ماژول‌های اختصاصی سند بدون OCR: رقم، هموگلاف، خط‌چین، جوهر، امضا)",
    "l4_5_crossdoc": "لایه ۴.۵ (هوش بین‌سندی و رجیستری مهر و امضا)",
}


def _fmt_box(box: List[int]) -> str:
    if not box or len(box) != 4:
        return "کل صفحه"
    return f"[{box[0]}, {box[1]} → {box[2]}, {box[3]}]"


def build_persian_forensic_report(
    decision_out: Dict[str, Any],
    graph_out: Dict[str, Any],
    ml_out: Dict[str, Any],
    input_quality: Dict[str, Any],
    layer_scores: Dict[str, float],
    all_evidences: List[Dict[str, Any]],
    geometry_meta: Dict[str, Any] = None,
    layer_versions: Dict[str, str] = None,
) -> Dict[str, Any]:
    geometry_meta = geometry_meta or {}
    decision = decision_out["decision"]
    risk = decision_out["risk_score"]
    conf = decision_out["confidence_score"]
    clusters = graph_out.get("target_clusters") or []
    g_metrics = graph_out.get("metrics") or {}

    headline = DECISION_HEADLINES_FA.get(decision, decision)
    hypotheses_fa: List[str] = []
    cluster_findings_fa: List[Dict[str, Any]] = []

    for cl in clusters:
        c_box = _fmt_box(cl.get("bbox"))
        src_a = cl.get("source_bg_nodes") or []
        src_b = cl.get("source_digit_nodes") or []
        rules_str = "، ".join(cl.get("rule_codes") or [])

        if cl.get("has_full_abc"):
            a_box = _fmt_box(src_a[0].get("bbox"))
            b_box = _fmt_box(src_b[0].get("bbox"))
            hypotheses_fa.append(
                f"فرضیه ترکیبی A+B→C در ناحیه مقصد {c_box}: "
                f"بخشی از بافت زمینه این ناحیه با قسمت خالی صفحه در مختصات {a_box} (ناحیه A) شباهت غیرعادی دارد "
                f"و هم‌زمان شکل و نویز رقم جایگزین‌شده با رقم موجود در مختصات {b_box} (ناحیه B) تطابق دارد "
                f"(قوانین هم‌زمان: {rules_str}). محل‌های منبع با کادر آبی و مقصد با کادر قرمز مشخص شده‌اند."
            )
        elif src_a:
            a_box = _fmt_box(src_a[0].get("bbox"))
            hypotheses_fa.append(
                f"فرضیه کپی زمینه (A→C) در ناحیه {c_box}: بافت این بخش با ناحیه منبع {a_box} تطابق متراکم دارد ({rules_str})."
            )
        elif src_b:
            b_box = _fmt_box(src_b[0].get("bbox"))
            hypotheses_fa.append(
                f"فرضیه انتقال رقم (B→C) در ناحیه {c_box}: رقم این فیلد با رقم موجود در مختصات {b_box} تطابق ساختاری و نویزی دارد ({rules_str})."
            )

        cluster_findings_fa.append({
            "cluster_id": cl["cluster_id"],
            "bbox": cl["bbox"],
            "bbox_label": c_box,
            "layer_count": cl["layer_count"],
            "rule_codes": cl["rule_codes"],
            "has_full_abc": cl["has_full_abc"],
            "max_confidence": cl["max_confidence"],
            "text_fa": f"ناحیه {cl['cluster_id']} در مختصات {c_box}: تایید توسط {cl['layer_count']} لایه ({rules_str}) با حداکثر اطمینان {cl['max_confidence']:.0f}٪.",
        })

    global_findings_fa: List[str] = []
    for ev in all_evidences or []:
        if not ev.get("bbox") and ev.get("severity") in {"medium", "high", "critical"}:
            desc = ev.get("description_fa") or ev.get("title_fa") or ev.get("rule_code")
            global_findings_fa.append(f"[{ev.get('rule_code')}] {desc}")

    disclaimers_fa: List[str] = []
    if decision == "review_low_confidence":
        penalties = ", ".join(input_quality.get("penalties") or []) or "تعارض سیگنال‌ها"
        disclaimers_fa.append(
            f"هشدار اطمینان پایین ({conf:.1f}٪): به دلیل افت کیفیت تصویر یا ابهام مرزی ({penalties})، "
            "سامانه از صدور حکم قطعی خودداری کرده و پرونده را به بازبینی انسانی ارجاع داده است."
        )
    elif input_quality.get("penalties"):
        disclaimers_fa.append(
            f"توجه کیفی: کیفیت ورودی {input_quality['quality_score']:.0f}/100 برآورد شد ({', '.join(input_quality['penalties'])})."
        )

    if decision_out.get("only_soft_cues") and all_evidences:
        disclaimers_fa.append(
            "شواهد مشاهده‌شده صرفاً از نوع هشدار نرم (مانند تفاوت فونت/هموگلاف بدون شاهد نویز یا فقدان EXIF) بوده‌اند "
            "و به‌تنهایی منجر به اعلام جعل قطعی نشده‌اند."
        )

    if decision_out.get("random_audit_selected"):
        disclaimers_fa.append(
            "ممیزی ضددورزدن (Anti-Evasion): این سند با وجود وضعیت سالم، در سهمیه نمونه‌گیری تصادفی جهت بازبینی کنترلی انتخاب شده است."
        )

    if hypotheses_fa:
        summary = f"{headline} (ریسک {risk:.1f} | اطمینان {conf:.1f}٪). {hypotheses_fa[0]}"
    elif decision == "review_low_confidence":
        summary = disclaimers_fa[0] if disclaimers_fa else headline
    elif cluster_findings_fa or global_findings_fa:
        top_items = [c["text_fa"] for c in cluster_findings_fa[:2]] + global_findings_fa[:2]
        summary = f"{headline} (ریسک {risk:.1f} | اطمینان {conf:.1f}٪). " + " | ".join(top_items)
    else:
        skew = geometry_meta.get("global_skew_deg", 0.0)
        extra_note = f" {disclaimers_fa[0]}" if disclaimers_fa else ""
        summary = (
            f"{headline} (ریسک {risk:.1f} | اطمینان {conf:.1f}٪). "
            f"ارزیابی تمام لایه‌های ۰ تا ۴.۵ (زاویه سراسری {skew}°) بدون نشانه بحرانی دستکاری تکمیل شد.{extra_note}"
        )

    layer_breakdown_fa = [
        {"layer_key": lk, "layer_title_fa": LAYER_TITLES_FA.get(lk, lk), "score": round(float(val), 2)}
        for lk, val in (layer_scores or {}).items()
    ]

    audit_trail = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": "0.6.0",
        "policy_profile": decision_out["policy_profile"],
        "thresholds": decision_out["thresholds"],
        "triggered_rules": decision_out["triggered_rules"],
        "fusion_engine": ml_out.get("engine", "deterministic_fallback"),
        "calibration_method": ml_out.get("calibration_method", "heuristic"),
        "calibrated_probability": ml_out.get("calibrated_probability"),
        "top_contributing_features": ml_out.get("top_contributing_features") or [],
        "graph_metrics": g_metrics,
        "input_quality": input_quality,
        "geometry": geometry_meta,
        "models": layer_versions or {
            "l0_audit": "v0.2.0",
            "l1_docsplit": "v0.2.0",
            "l2_classical": "v0.6.0",
            "l3_deep": "v0.5.0",
            "l4_doc_specific": "v0.5.1",
            "l4_5_crossdoc": "v0.5.1",
            "l5_fusion": "v0.6.0",
        },
    }

    return {
        "persian_summary": summary,
        "forensic_report_fa": {
            "headline_fa": headline,
            "decision": decision,
            "risk_score": risk,
            "confidence_score": conf,
            "abc_hypotheses_fa": hypotheses_fa,
            "cluster_findings_fa": cluster_findings_fa,
            "global_findings_fa": global_findings_fa,
            "layer_breakdown_fa": layer_breakdown_fa,
            "disclaimers_fa": disclaimers_fa,
        },
        "audit_trail": audit_trail,
    }
