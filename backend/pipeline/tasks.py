import logging
import random
from celery import chord, shared_task
from django.conf import settings
from apps.documents.models import DocumentSubmission, EvidenceItem, EvidenceLink, SplitPage, StampSignatureRegistry
from apps.documents.storage import get_storage_backend
from pipeline.l0_audit import run_l0_audit
from pipeline.l0_audit.hashing import hamming_distance
from pipeline.l1_docsplit import run_l1_docsplit
from pipeline.l2_classical import run_l2_classical
from pipeline.l3_deep import run_l3_deep
from pipeline.l4_doc_specific import run_l4_doc_specific
from pipeline.l4_5_crossdoc import run_l4_5_crossdoc
from pipeline.l4_5_crossdoc.duplicate_crop import (
    bow_cosine_similarity,
    deserialize_signature_npz,
    extract_page_visual_signature,
)
from pipeline.cascade import decide_cascade_mode
from pipeline.l5_fusion import aggregate_case_verdict, fuse_page_v06
from pipeline.raw_cache import get_cached_raw_bytes

logger = logging.getLogger(__name__)


def _refresh_submission_status(sub: DocumentSubmission):
    pages = list(sub.pages.all())
    if pages and all(p.status == SplitPage.Status.COMPLETED for p in pages):
        sub.status = DocumentSubmission.Status.COMPLETED
        sub.progress_percent = 100
        sub.save(update_fields=["status", "progress_percent"])
    elif any(p.status == SplitPage.Status.FAILED for p in pages):
        sub.status = DocumentSubmission.Status.FAILED
        sub.save(update_fields=["status"])


@shared_task(bind=True, name="pipeline.tasks.triage_submission_task")
def triage_submission_task(self, submission_id: str):
    sub = DocumentSubmission.objects.get(id=submission_id)
    sub.status = DocumentSubmission.Status.TRIAGING
    sub.progress_percent = 15
    sub.save(update_fields=["status", "progress_percent"])

    storage = get_storage_backend()
    raw_bytes = storage.read_bytes(sub.storage_key)

    l0 = run_l0_audit(raw_bytes, sub.original_filename, declared_mime=sub.mime_type)
    sha256 = l0["sha256"]
    phash = l0.get("phash", "")

    dup = DocumentSubmission.objects.filter(sha256_hash=sha256).exclude(id=sub.id).exists()
    alerts = list(l0["triage_alerts"])
    if dup:
        alerts.append({"code": "SHA256-DUP", "severity": "warning", "message_fa": "فایل دقیقاً تکراری در سامانه شناسایی شد (SHA-256 یکسان)."})
    elif phash:
        recent = DocumentSubmission.objects.exclude(id=sub.id).exclude(phash="").values_list("phash", flat=True)[:200]
        if any(hamming_distance(phash, other) <= 5 for other in recent):
            dup = True
            alerts.append({"code": "PHASH-NEAR-DUP", "severity": "warning", "message_fa": "تصویر بسیار مشابه (احتمال ارسال مجدد یا فشرده‌سازی مجدد) در آرشیو شناسایی شد."})

    sub.sha256_hash = sha256
    sub.phash = phash
    sub.mime_type = l0["detected_mime"] or sub.mime_type
    sub.is_duplicate = dup
    sub.ui_wrap_detected = l0["ui_wrap_detected"]
    sub.triage_alerts = alerts
    sub.audit_meta = {
        **(sub.audit_meta or {}),
        "l0_audit": l0["meta"],
        "phase8_semantic_hook": {"enabled": settings.ENABLE_PHASE8_SEMANTIC_HOOK, "status": "reserved"},
    }
    sub.progress_percent = 30
    sub.save(update_fields=["sha256_hash", "phash", "mime_type", "is_duplicate", "ui_wrap_detected", "triage_alerts", "audit_meta", "progress_percent"])

    if settings.CELERY_TASK_ALWAYS_EAGER:
        docsplit_submission_task(str(sub.id))
    else:
        docsplit_submission_task.delay(str(sub.id))


@shared_task(bind=True, name="pipeline.tasks.docsplit_submission_task")
def docsplit_submission_task(self, submission_id: str):
    sub = DocumentSubmission.objects.get(id=submission_id)
    sub.status = DocumentSubmission.Status.SPLITTING
    sub.progress_percent = 45
    sub.save(update_fields=["status", "progress_percent"])

    storage = get_storage_backend()
    raw_bytes = storage.read_bytes(sub.storage_key)

    splits = run_l1_docsplit(
        file_bytes=raw_bytes,
        detected_mime=sub.mime_type,
        docsplit_backend=settings.DOCSPLIT_BACKEND,
        weights_path=settings.DOCSPLIT_MODEL_WEIGHTS,
        pdf_render_dpi=settings.PDF_RENDER_DPI,
        generate_dewarp_preview=True,
    )

    sub.status = DocumentSubmission.Status.ANALYZING
    sub.progress_percent = 60
    sub.save(update_fields=["status", "progress_percent"])

    pages = []
    for item in splits:
        p_idx, d_idx = item["page_index"], item["doc_index"]
        if not item["is_multi_split"] and sub.mime_type.startswith("image/") and p_idx == 1:
            page_key = sub.storage_key
        else:
            ext = ".png" if item["content_type"] == "image/png" else ".jpg"
            page_key = f"splits/{sub.case_id}/{sub.id}/p{p_idx}_d{d_idx}_raw{ext}"
            storage.save_bytes(page_key, item["raw_bytes"], content_type=item["content_type"])

        dewarp_key = ""
        if item.get("dewarp_bytes"):
            dewarp_key = f"dewarp/{sub.case_id}/{sub.id}/p{p_idx}_d{d_idx}_aux.jpg"
            storage.save_bytes(dewarp_key, item["dewarp_bytes"], content_type="image/jpeg")

        page = SplitPage.objects.create(
            submission=sub,
            page_index=p_idx,
            doc_index=d_idx,
            raw_object_key=page_key,
            dewarp_object_key=dewarp_key,
            width=item["width"],
            height=item["height"],
            bbox_in_parent=item["bbox_in_parent"],
            med_roi_masks=item["med_roi_masks"],
            status=SplitPage.Status.RUNNING,
            random_audit_selected=(random.random() < settings.RANDOM_AUDIT_SAMPLE_RATE),
            audit_meta={"l1_detector": item["detector"], "geometry": item["geometry"]},
        )
        pages.append(page)

    for page in pages:
        pid = str(page.id)
        if settings.CELERY_TASK_ALWAYS_EAGER:
            r1 = run_classical_layer_task(pid)
            r2 = run_doc_specific_layer_task(pid)
            r3 = run_deep_layer_task(pid)
            fuse_page_results_task([r1, r2, r3], pid)
        else:
            chord([
                run_classical_layer_task.s(pid),
                run_doc_specific_layer_task.s(pid),
                run_deep_layer_task.s(pid),
            ])(fuse_page_results_task.s(pid))


@shared_task(name="pipeline.tasks.run_classical_layer_task")
def run_classical_layer_task(page_id: str):
    """Layer 2A (queue_cpu): Real ELA, JPEG Ghost/Grid, Wavelet Noise, Dense Copy-Move & Heatmap PNGs."""
    page = SplitPage.objects.select_related("submission").get(id=page_id)
    sub = page.submission
    storage = get_storage_backend()
    raw_bytes = get_cached_raw_bytes(page.raw_object_key, lambda: storage.read_bytes(page.raw_object_key))

    l0_jpeg = ((sub.audit_meta or {}).get("l0_audit") or {}).get("jpeg") or {}
    is_jpeg = bool(l0_jpeg.get("is_jpeg") or sub.mime_type == "image/jpeg")
    est_q = (l0_jpeg.get("dqt") or {}).get("estimated_quality") or 90
    recomp_q = max(75, min(95, int(est_q)))

    global_skew = float(((page.audit_meta or {}).get("geometry") or {}).get("global_skew_deg") or 0.0)
    res = run_l2_classical(
        raw_bytes=raw_bytes,
        med_roi_masks=page.med_roi_masks or [],
        is_jpeg=is_jpeg,
        recompress_quality=recomp_q,
        global_skew_deg=global_skew,
    )

    # Save generated RGBA PNG heatmaps to object storage and record URLs in layers_manifest
    manifest = dict(page.layers_manifest or {})
    manifest["original"] = {"available": True, "mode": "image"}
    for lname, png_bytes in (res.get("layer_pngs") or {}).items():
        if not png_bytes:
            continue
        obj_key = f"layers/{sub.case_id}/{sub.id}/p{page.page_index}_d{page.doc_index}_{lname}.png"
        storage.save_bytes(obj_key, png_bytes, content_type="image/png")
        manifest[lname] = {
            "available": True,
            "mode": "server_png",
            "object_key": obj_key,
            "url": f"/api/v1/pages/{page.id}/layer/{lname}/",
        }
    page.layers_manifest = manifest
    page.save(update_fields=["layers_manifest"])

    # Persist Layer 2 EvidenceItems and Copy-Move EvidenceLinks
    created_by_temp_key = {}
    for ev in res.get("evidences") or []:
        sev = ev.get("severity", "medium")
        if sev not in {"info", "low", "medium", "high", "critical"}:
            sev = "medium"
        role = ev.get("role_in_graph", "standalone")
        if role not in {"standalone", "source_bg", "source_digit", "target"}:
            role = "standalone"
        obj = EvidenceItem.objects.create(
            page=page,
            rule_code=ev.get("rule_code", "L2-ALERT"),
            layer_name=ev.get("layer_name", "combined"),
            severity=sev,
            confidence=float(ev.get("confidence", 65.0)),
            bbox=ev.get("bbox") or [],
            linked_group_id=ev.get("linked_group_id", ""),
            role_in_graph=role,
            title_fa=ev.get("title_fa", ""),
            description_fa=ev.get("description_fa", ""),
            metadata=ev.get("metadata") or {},
        )
        if ev.get("temp_key"):
            created_by_temp_key[ev["temp_key"]] = obj

    for lnk in res.get("links") or []:
        src_obj = created_by_temp_key.get(lnk.get("source_key"))
        dst_obj = created_by_temp_key.get(lnk.get("target_key"))
        if src_obj and dst_obj:
            EvidenceLink.objects.create(
                page=page,
                source_evidence=src_obj,
                target_evidence=dst_obj,
                relation_label=lnk.get("relation_label", "کپی داخلی"),
                confidence=float(lnk.get("confidence", 75.0)),
            )

    return {
        "layer": "l2_classical",
        "score": res["score"],
        "confidence": res["confidence"],
        "evidence_count": len(res.get("evidences") or []),
        "meta": res.get("meta", {}),
    }


@shared_task(name="pipeline.tasks.run_doc_specific_layer_task")
def run_doc_specific_layer_task(page_id: str):
    """Layer 4A (queue_cpu): 100% No-OCR DIG-COPY, GLYPH-CONSISTENCY & ROW-PAIR-01."""
    page = SplitPage.objects.select_related("submission").get(id=page_id)
    storage = get_storage_backend()
    raw_bytes = get_cached_raw_bytes(page.raw_object_key, lambda: storage.read_bytes(page.raw_object_key))

    res = run_l4_doc_specific(
        raw_bytes=raw_bytes,
        med_roi_masks=page.med_roi_masks or [],
    )

    created_by_temp_key = {}
    for ev in res.get("evidences") or []:
        sev = ev.get("severity", "medium")
        if sev not in {"info", "low", "medium", "high", "critical"}:
            sev = "medium"
        role = ev.get("role_in_graph", "standalone")
        if role not in {"standalone", "source_bg", "source_digit", "target"}:
            role = "standalone"
        obj = EvidenceItem.objects.create(
            page=page,
            rule_code=ev.get("rule_code", "L4-ALERT"),
            layer_name=ev.get("layer_name", "combined"),
            severity=sev,
            confidence=float(ev.get("confidence", 65.0)),
            bbox=ev.get("bbox") or [],
            linked_group_id=ev.get("linked_group_id", ""),
            role_in_graph=role,
            title_fa=ev.get("title_fa", ""),
            description_fa=ev.get("description_fa", ""),
            metadata=ev.get("metadata") or {},
        )
        if ev.get("temp_key"):
            created_by_temp_key[ev["temp_key"]] = obj

    for lnk in res.get("links") or []:
        src_obj = created_by_temp_key.get(lnk.get("source_key"))
        dst_obj = created_by_temp_key.get(lnk.get("target_key"))
        if src_obj and dst_obj:
            EvidenceLink.objects.create(
                page=page,
                source_evidence=src_obj,
                target_evidence=dst_obj,
                relation_label=lnk.get("relation_label", "انتقال رقم"),
                confidence=float(lnk.get("confidence", 78.0)),
            )

    return {
        "layer": "l4_doc_specific",
        "score": res["score"],
        "confidence": res["confidence"],
        "evidence_count": len(res.get("evidences") or []),
        "meta": res.get("meta", {}),
    }


@shared_task(name="pipeline.tasks.run_deep_layer_task")
def run_deep_layer_task(page_id: str):
    """Layer 3 (queue_gpu): TruFor, CAT-Net (JPEG+License), SAFIRE, DocTamper/ADCD, UniversalFakeDetect & AI-GLYPH-01."""
    page = SplitPage.objects.select_related("submission").get(id=page_id)
    sub = page.submission
    storage = get_storage_backend()
    raw_bytes = get_cached_raw_bytes(page.raw_object_key, lambda: storage.read_bytes(page.raw_object_key))

    l0_jpeg = ((sub.audit_meta or {}).get("l0_audit") or {}).get("jpeg") or {}
    is_jpeg = bool(l0_jpeg.get("is_jpeg") or sub.mime_type == "image/jpeg")
    trigger_safire = bool(page.random_audit_selected or sub.triage_alerts or sub.ui_wrap_detected)

    res = run_l3_deep(
        raw_bytes=raw_bytes,
        is_jpeg=is_jpeg,
        med_roi_masks=page.med_roi_masks or [],
        backend_mode=settings.INFERENCE_BACKEND,
        triton_url=settings.TRITON_URL,
        weights_dir=str(settings.WEIGHTS_DIR),
        allow_noncommercial=settings.ALLOW_NONCOMMERCIAL_WEIGHTS,
        internally_retrained_models=settings.INTERNALLY_RETRAINED_MODELS,
        trigger_safire=trigger_safire,
    )

    if res.get("deep_mask_png"):
        obj_key = f"layers/{sub.case_id}/{sub.id}/p{page.page_index}_d{page.doc_index}_deep_mask.png"
        storage.save_bytes(obj_key, res["deep_mask_png"], content_type="image/png")
        manifest = dict(page.layers_manifest or {})
        manifest["deep_mask"] = {
            "available": True,
            "mode": "server_png",
            "object_key": obj_key,
            "url": f"/api/v1/pages/{page.id}/layer/deep_mask/",
        }
        page.layers_manifest = manifest
        page.save(update_fields=["layers_manifest"])

    for ev in res.get("evidences") or []:
        sev = ev.get("severity", "high")
        if sev not in {"info", "low", "medium", "high", "critical"}:
            sev = "high"
        role = ev.get("role_in_graph", "target")
        if role not in {"standalone", "source_bg", "source_digit", "target"}:
            role = "target"
        EvidenceItem.objects.create(
            page=page,
            rule_code=ev.get("rule_code", "L3-ALERT"),
            layer_name=ev.get("layer_name", "combined"),
            severity=sev,
            confidence=float(ev.get("confidence", 78.0)),
            bbox=ev.get("bbox") or [],
            linked_group_id=ev.get("linked_group_id", ""),
            role_in_graph=role,
            title_fa=ev.get("title_fa", ""),
            description_fa=ev.get("description_fa", ""),
            metadata=ev.get("metadata") or {},
        )

    return {
        "layer": "l3_deep",
        "score": res["score"],
        "confidence": res["confidence"],
        "evidence_count": len(res.get("evidences") or []),
        "meta": res.get("meta", {}),
    }


def _load_peer_signatures(page: SplitPage, storage, max_peers: int = 12, query_bow: list = None):
    """Load precomputed SIFT .npz signatures from cache (20k/day scale) with BoW pre-filtering."""
    import cv2
    import numpy as np
    peers = []
    qs = list(
        SplitPage.objects.select_related("submission", "submission__case")
        .filter(status=SplitPage.Status.COMPLETED)
        .exclude(id=page.id)
        .order_by("-created_at")[: max_peers * 4]
    )
    # If query_bow is available, rank cached peers by 64-D BoW cosine similarity before loading .npz
    if query_bow:
        qs.sort(
            key=lambda p: bow_cosine_similarity(query_bow, p.visual_bow_vec or []),
            reverse=True,
        )

    for peer in qs[:max_peers]:
        try:
            label = f"{peer.submission.case.reference_code}/{peer.submission.original_filename} (P{peer.page_index})"
            if peer.sift_cache_key and storage.exists(peer.sift_cache_key):
                sig = deserialize_signature_npz(
                    storage.read_bytes(peer.sift_cache_key),
                    phash=peer.phash or "",
                    bow_vec=peer.visual_bow_vec or [],
                )
            else:
                if not storage.exists(peer.raw_object_key):
                    continue
                p_bytes = storage.read_bytes(peer.raw_object_key)
                img = cv2.imdecode(np.frombuffer(p_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                sig = extract_page_visual_signature(img)
            sig["page_id"] = str(peer.id)
            sig["label"] = label
            peers.append(sig)
        except Exception:
            continue
    return peers


def _load_registry_entries(page: SplitPage, storage, max_entries: int = 30):
    import cv2
    import numpy as np
    entries = []
    qs = StampSignatureRegistry.objects.exclude(source_page_id=page.id).order_by("-created_at")[:max_entries]
    for reg in qs:
        crop_gray = None
        if reg.crop_object_key and storage.exists(reg.crop_object_key):
            try:
                c_bytes = storage.read_bytes(reg.crop_object_key)
                crop_gray = cv2.imdecode(np.frombuffer(c_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            except Exception:
                crop_gray = None
        emb_meta = reg.embedding_json if isinstance(reg.embedding_json, dict) else {"embedding": reg.embedding_json or []}
        entries.append({
            "id": str(reg.id),
            "entity_label": reg.entity_label,
            "kind": reg.kind,
            "phash": reg.phash,
            "embedding": emb_meta.get("embedding", []),
            "hu": emb_meta.get("hu", []),
            "aspect_ratio": emb_meta.get("aspect_ratio", 1.0),
            "crop_gray": crop_gray,
        })
    return entries


@shared_task(name="pipeline.tasks.fuse_page_results_task")
def fuse_page_results_task(results, page_id: str):
    """Fan-In (queue_fusion): Layer 4.5 Cross-Document & Registry + Layer 5 Fusion."""
    page = SplitPage.objects.select_related("submission", "submission__case").get(id=page_id)
    sub = page.submission
    storage = get_storage_backend()
    raw_bytes = get_cached_raw_bytes(page.raw_object_key, lambda: storage.read_bytes(page.raw_object_key))

    peer_sigs = _load_peer_signatures(page, storage, max_peers=settings.CROSSDOC_MAX_ARCHIVE_PEERS)
    reg_entries = _load_registry_entries(page, storage, max_entries=30)

    crossdoc = run_l4_5_crossdoc(
        raw_bytes=raw_bytes,
        med_roi_masks=page.med_roi_masks or [],
        peer_signatures=peer_sigs,
        registry_entries=reg_entries,
        entity_label=sub.case.title or "",
        require_stamp_or_signature=settings.REQUIRE_STAMP_OR_SIGNATURE,
        enable_phase8_hook=bool(settings.ENABLE_PHASE8_SEMANTIC_HOOK or (sub.semantic_phase8_payload or {}).get("_user_enabled")),
        phase8_payload=sub.semantic_phase8_payload or {},
    )

    # Cache page visual signature (.npz + pHash + 64-D BoW) for O(1) future cross-doc lookups
    psig = crossdoc.get("page_signature") or {}
    if psig.get("npz_bytes"):
        sift_key = f"sift_cache/{sub.case_id}/{page.id}.npz"
        storage.save_bytes(sift_key, psig["npz_bytes"], content_type="application/octet-stream")
        page.phash = psig.get("phash", "")
        page.visual_bow_vec = psig.get("bow_vec") or []
        page.sift_cache_key = sift_key

    # Persist newly extracted stamps & signatures into StampSignatureRegistry
    for idx, item in enumerate(crossdoc.get("extracted_stamps_signatures") or [], start=1):
        crop_key = ""
        if item.get("crop_png"):
            crop_key = f"registry/{sub.case_id}/{page.id}_{item['kind']}_{idx}.png"
            storage.save_bytes(crop_key, item["crop_png"], content_type="image/png")
        StampSignatureRegistry.objects.create(
            entity_label=(item.get("entity_label") or sub.case.title or sub.case.reference_code)[:255],
            kind=item["kind"],
            source_page=page,
            phash=item.get("phash", ""),
            embedding_json={
                "embedding": item.get("embedding", []),
                "hu": item.get("hu", []),
                "aspect_ratio": item.get("aspect_ratio", 1.0),
            },
            crop_object_key=crop_key,
        )

    # Persist Layer 4.5 EvidenceItems
    sig_ev_count = 0
    for ev in crossdoc.get("evidences") or []:
        sev = ev.get("severity", "info")
        if sev not in {"info", "low", "medium", "high", "critical"}:
            sev = "info"
        if sev in {"medium", "high", "critical"}:
            sig_ev_count += 1
        EvidenceItem.objects.create(
            page=page,
            rule_code=ev.get("rule_code", "CROSS-DOC-01"),
            layer_name=ev.get("layer_name", "combined"),
            severity=sev,
            confidence=float(ev.get("confidence", 75.0)),
            bbox=ev.get("bbox") or [],
            role_in_graph=ev.get("role_in_graph", "standalone"),
            title_fa=ev.get("title_fa", ""),
            description_fa=ev.get("description_fa", ""),
            metadata=ev.get("metadata") or {},
        )

    crossdoc_summary = {
        "layer": "l4_5_crossdoc",
        "score": crossdoc["score"],
        "confidence": crossdoc["confidence"],
        "significant_evidence_count": sig_ev_count,
        "meta": crossdoc["meta"],
    }

    if page.page_index == 1 and page.doc_index == 1:
        existing_l0_codes = set(page.evidences.values_list("rule_code", flat=True))
        for al in sub.triage_alerts or []:
            code = al.get("code", "L0-ALERT")
            if code in existing_l0_codes:
                continue
            sev = al.get("severity", "info")
            if sev not in {"info", "low", "medium", "high", "critical"}:
                sev = "info"
            EvidenceItem.objects.create(
                page=page,
                rule_code=code,
                layer_name="combined",
                severity=sev,
                confidence=85.0 if sev in {"high", "critical"} else 65.0,
                bbox=[],
                title_fa=code,
                description_fa=al.get("message_fa", ""),
            )

    ev_objs = list(page.evidences.all())
    ev_by_id = {str(e.id): e for e in ev_objs}
    all_ev_dicts = [
        {
            "id": str(e.id),
            "rule_code": e.rule_code,
            "layer_name": e.layer_name,
            "severity": e.severity,
            "confidence": e.confidence,
            "bbox": e.bbox,
            "linked_group_id": e.linked_group_id,
            "role_in_graph": e.role_in_graph,
            "title_fa": e.title_fa,
            "description_fa": e.description_fa,
        }
        for e in ev_objs
    ]
    existing_link_dicts = [
        {
            "source_id": str(l.source_evidence_id),
            "target_id": str(l.target_evidence_id),
            "relation_label": l.relation_label,
            "confidence": l.confidence,
        }
        for l in page.evidence_links.all()
    ]

    geometry_meta = (page.audit_meta or {}).get("geometry", {})
    l0_meta = (sub.audit_meta or {}).get("l0_audit") or {}

    fused = fuse_page_v06(
        layer_results=list(results or []),
        triage_alerts=sub.triage_alerts or [],
        all_evidences=all_ev_dicts,
        existing_links=existing_link_dicts,
        ui_wrap_detected=sub.ui_wrap_detected,
        dimensions={"width": page.width, "height": page.height},
        l0_meta=l0_meta,
        geometry_meta=geometry_meta,
        existing_layers_manifest=page.layers_manifest,
        crossdoc_result=crossdoc_summary,
        policy_profile=settings.FUSION_POLICY_PROFILE,
        fusion_model_path=settings.FUSION_MODEL_PATH,
        audit_seed_key=f"{sub.sha256_hash}:{page.id}",
    )

    for nl in fused.get("new_links") or []:
        s_obj = ev_by_id.get(str(nl.get("source_id")))
        t_obj = ev_by_id.get(str(nl.get("target_id")))
        if s_obj and t_obj:
            EvidenceLink.objects.create(
                page=page,
                source_evidence=s_obj,
                target_evidence=t_obj,
                relation_label=str(nl.get("relation_label", "ارتباط شواهد"))[:120],
                confidence=float(nl.get("confidence", 75.0)),
            )

    page.risk_score = fused["risk_score"]
    page.confidence_score = fused["confidence_score"]
    page.decision = fused["decision"]
    page.random_audit_selected = fused["random_audit_selected"]
    page.persian_summary = fused["persian_summary"]
    page.forensic_report_fa = fused["forensic_report_fa"]
    page.evidence_graph = fused["evidence_graph"]
    page.feature_vector = fused["feature_vector"]
    page.layers_manifest = fused["layers_manifest"]
    page.layer_scores = fused["layer_scores"]
    page.audit_meta = {**(page.audit_meta or {}), **fused["audit_meta"]}
    page.status = SplitPage.Status.COMPLETED
    page.save()
    _refresh_submission_status(sub)

    case_pages = [
        {
            "risk_score": p.risk_score,
            "decision": p.decision,
            "has_abc_convergence": bool(((p.evidence_graph or {}).get("metrics") or {}).get("has_abc_convergence")),
        }
        for p in SplitPage.objects.filter(submission__case_id=sub.case_id, status=SplitPage.Status.COMPLETED)
    ]
    case_agg = aggregate_case_verdict(case_pages)
    sub.case.case_risk_score = case_agg["case_risk_score"]
    sub.case.case_decision = case_agg["case_decision"]
    sub.case.case_alerts = case_agg["case_alerts"]
    sub.case.save(update_fields=["case_risk_score", "case_decision", "case_alerts"])
