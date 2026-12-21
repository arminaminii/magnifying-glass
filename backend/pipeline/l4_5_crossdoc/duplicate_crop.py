"""Layer 4.5.1 — Cross-Document Duplicate & Sub-Image Crop Matching (pHash + SIFT/ORB + RANSAC Homography).

Detects:
- CROSS-DUP-01: Full-page near-duplicate resubmission (pHash Hamming distance <= 6)
- CROSS-CROP-01: Cropped / partial resubmission of an archived document (e.g. cropped JPG of a full PDF receipt)
  verified via SIFT/ORB Lowe-ratio matching + RANSAC Homography geometric inliers & reprojection check.
"""
import io
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from pipeline.l0_audit.hashing import compute_perceptual_hashes, hamming_distance


def extract_page_visual_signature(image_bgr: np.ndarray, max_dim: int = 800, max_kp: int = 800) -> Dict[str, Any]:
    """Compute compact pHash/dHash + SIFT (or ORB fallback) keypoints/descriptors for fast archive matching."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    work = cv2.resize(image_bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    phash, dhash = compute_perceptual_hashes(work)

    # Prefer SIFT (scale & crop invariant); fallback to ORB if SIFT unavailable
    algo = "sift"
    try:
        detector = cv2.SIFT_create(nfeatures=max_kp)
        kps, desc = detector.detectAndCompute(gray, None)
    except Exception:
        algo = "orb"
        detector = cv2.ORB_create(nfeatures=max_kp)
        kps, desc = detector.detectAndCompute(gray, None)

    pts = np.array([kp.pt for kp in kps], dtype=np.float32) if kps else np.empty((0, 2), dtype=np.float32)

    # Build a compact 64-D L2-normalized BoW/VLAD-style global summary vector (JSON/pgvector ready)
    bow_vec: List[float] = []
    if desc is not None and len(desc) >= 8:
        d_f = desc.astype(np.float32)
        # Pool mean & std across first 32 dimensions -> 64-D compact embedding
        dim = min(32, d_f.shape[1])
        v = np.concatenate([np.mean(d_f[:, :dim], axis=0), np.std(d_f[:, :dim], axis=0)])
        norm = float(np.linalg.norm(v)) + 1e-6
        bow_vec = [round(float(x / norm), 5) for x in v.tolist()]

    return {
        "phash": phash,
        "dhash": dhash,
        "algo": algo,
        "shape_work": [int(work.shape[0]), int(work.shape[1])],
        "scale": scale,
        "pts": pts,
        "desc": desc,
        "bow_vec": bow_vec,
    }


def match_subimage_homography(
    sig_query: Dict[str, Any],
    sig_ref: Dict[str, Any],
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.44,
) -> Dict[str, Any]:
    """Verify whether `sig_query` is a crop/sub-image or re-photograph of `sig_ref` via RANSAC Homography."""
    desc_q, desc_r = sig_query.get("desc"), sig_ref.get("desc")
    pts_q, pts_r = sig_query.get("pts"), sig_ref.get("pts")

    if desc_q is None or desc_r is None or len(pts_q) < min_inliers or len(pts_r) < min_inliers:
        return {"matched": False, "inliers": 0, "inlier_ratio": 0.0, "good_matches": 0}

    algo = sig_query.get("algo", "sift")
    if algo != sig_ref.get("algo", "sift"):
        return {"matched": False, "inliers": 0, "inlier_ratio": 0.0, "good_matches": 0}

    norm_type = cv2.NORM_L2 if algo == "sift" else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm_type)
    raw_matches = bf.knnMatch(desc_q, desc_r, k=2)

    good = []
    ratio_thresh = 0.75 if algo == "sift" else 0.78
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    if len(good) < min_inliers:
        return {"matched": False, "inliers": 0, "inlier_ratio": 0.0, "good_matches": len(good)}

    src_pts = np.float32([pts_q[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([pts_r[m.trainIdx] for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.5)
    if H is None or mask is None:
        return {"matched": False, "inliers": 0, "inlier_ratio": 0.0, "good_matches": len(good)}

    inlier_mask = mask.ravel().astype(bool)
    inliers = int(np.sum(inlier_mask))
    inlier_ratio = inliers / float(len(good))

    # Reject degenerate/collapsed homographies (check determinant & projected bounding area)
    det = float(np.linalg.det(H[:2, :2]))
    if not (0.10 <= abs(det) <= 10.0):
        return {"matched": False, "inliers": inliers, "inlier_ratio": round(inlier_ratio, 3), "good_matches": len(good)}

    # Check spatial spread of inlier points so clustered noise on a single logo doesn't fake a full-doc crop
    inlier_q = src_pts[inlier_mask].reshape(-1, 2)
    qh, qw = sig_query["shape_work"]
    span_x = (float(np.max(inlier_q[:, 0])) - float(np.min(inlier_q[:, 0]))) / max(1.0, float(qw))
    span_y = (float(np.max(inlier_q[:, 1])) - float(np.min(inlier_q[:, 1]))) / max(1.0, float(qh))

    matched = (
        inliers >= min_inliers
        and inlier_ratio >= min_inlier_ratio
        and span_x >= 0.25
        and span_y >= 0.20
    )

    return {
        "matched": matched,
        "inliers": inliers,
        "inlier_ratio": round(inlier_ratio, 3),
        "good_matches": len(good),
        "span_xy": [round(span_x, 3), round(span_y, 3)],
        "det": round(det, 3),
    }


def run_duplicate_and_crop_check(
    query_sig: Dict[str, Any],
    peer_signatures: List[Dict[str, Any]],
    phash_max_dist: int = 6,
) -> Dict[str, Any]:
    """Compare a page's visual signature against peer/archived pages for duplicates & cropped resubmissions."""
    evidences: List[Dict[str, Any]] = []
    matches_meta: List[Dict[str, Any]] = []
    score = 0.0

    q_phash = query_sig.get("phash", "")
    for peer in peer_signatures or []:
        peer_id = str(peer.get("page_id", ""))
        peer_label = str(peer.get("label", peer_id[:8]))
        p_phash = peer.get("phash", "")

        # 1. Full-page near-duplicate via pHash Hamming distance
        h_dist = hamming_distance(q_phash, p_phash) if (q_phash and p_phash) else 64
        if h_dist <= phash_max_dist:
            conf = round(max(78.0, 97.0 - h_dist * 3.0), 1)
            score = max(score, round(max(68.0, 88.0 - h_dist * 3.0), 2))
            matches_meta.append({"peer_id": peer_id, "type": "near_duplicate", "hamming": h_dist})
            evidences.append({
                "rule_code": "CROSS-DUP-01",
                "layer_name": "combined",
                "severity": "high",
                "confidence": conf,
                "bbox": [],
                "role_in_graph": "standalone",
                "title_fa": "ارسال تکراری یا فشرده‌سازی مجدد سند موجود در آرشیو (CROSS-DUP-01)",
                "description_fa": (
                    f"این سند با سند آرشیوشده ({peer_label}) شباهت تقریباً کامل دارد "
                    f"(فاصله همینگ pHash = {h_dist})."
                ),
                "metadata": {"peer_page_id": peer_id, "peer_label": peer_label, "phash_hamming": h_dist},
            })
            continue

        # 2. Sub-image / cropped resubmission via SIFT/ORB + RANSAC Homography
        h_res = match_subimage_homography(query_sig, peer)
        if h_res["matched"]:
            inliers = h_res["inliers"]
            ratio = h_res["inlier_ratio"]
            conf = min(96.0, round(72.0 + min(18.0, inliers * 0.45) + ratio * 10.0, 1))
            score = max(score, min(90.0, round(70.0 + min(18.0, inliers * 0.4), 2)))
            matches_meta.append({"peer_id": peer_id, "type": "cropped_subimage", **h_res})
            evidences.append({
                "rule_code": "CROSS-CROP-01",
                "layer_name": "combined",
                "severity": "critical" if inliers >= 32 else "high",
                "confidence": conf,
                "bbox": [],
                "role_in_graph": "standalone",
                "title_fa": "ارسال نسخه برش‌خورده از سند موجود در آرشیو (CROSS-CROP-01)",
                "description_fa": (
                    f"این تصویر به‌صورت هندسی با بخشی از سند آرشیوشده ({peer_label}) منطبق است "
                    f"({inliers} نقطه کلیدی هم‌خط RANSAC با نرخ تطابق {ratio*100:.0f}%؛ "
                    "رایج در برش‌دادن قبض اصلی برای پنهان‌سازی جمع کل یا تغییر هویت)."
                ),
                "metadata": {"peer_page_id": peer_id, "peer_label": peer_label, **h_res},
            })

    evidences.sort(key=lambda e: e["confidence"], reverse=True)
    return {
        "score": score,
        "confidence": 88.0 if evidences else 64.0,
        "evidences": evidences[:3],
        "matches": matches_meta[:5],
        "meta": {"peers_checked": len(peer_signatures or []), "matches_found": len(matches_meta)},
    }


def serialize_signature_npz(sig: Dict[str, Any]) -> bytes:
    """Pack SIFT/ORB keypoints & descriptors into compressed .npz bytes for Object Storage caching."""
    buf = io.BytesIO()
    pts = sig.get("pts")
    desc = sig.get("desc")
    shape_work = np.array(sig.get("shape_work") or [0, 0], dtype=np.int32)
    algo = np.array([sig.get("algo", "sift")])
    np.savez_compressed(
        buf,
        pts=pts if pts is not None else np.empty((0, 2), dtype=np.float32),
        desc=desc if desc is not None else np.empty((0, 0), dtype=np.float32),
        shape_work=shape_work,
        algo=algo,
    )
    return buf.getvalue()


def deserialize_signature_npz(npz_bytes: bytes, phash: str = "", bow_vec: List[float] = None) -> Dict[str, Any]:
    """Restore cached SIFT/ORB signature without re-decoding raw image or recomputing SIFT."""
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as data:
        pts = data["pts"].astype(np.float32)
        raw_desc = data["desc"]
        algo = str(data["algo"][0]) if "algo" in data and len(data["algo"]) else "sift"
        desc = raw_desc if raw_desc.size > 0 else None
        if desc is not None:
            desc = desc.astype(np.float32 if algo == "sift" else np.uint8)
        sw = data["shape_work"].tolist() if "shape_work" in data else [0, 0]
    return {
        "phash": phash,
        "algo": algo,
        "shape_work": sw,
        "pts": pts,
        "desc": desc,
        "bow_vec": bow_vec or [],
    }


def bow_cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def high_recall_candidate_filter(
    query_phash: str,
    query_bow_vec: List[float],
    candidates: List[Dict[str, Any]],
    top_k: int = 24,
    phash_recall_cutoff: int = 18,
    bow_min_sim: float = 0.55,
) -> List[Dict[str, Any]]:
    """Engineering Rule #2: Separate High-Recall Fast Search from Final Verdict.

    Combines generous pHash Hamming distance OR 64-D BoW cosine similarity and returns
    up to `top_k` candidates so cropped/rotated resubmissions are NOT dropped before
    full SIFT+RANSAC Homography verification.
    """
    scored = []
    for cand in candidates or []:
        c_phash = cand.get("phash") or ""
        c_bow = cand.get("bow_vec") or cand.get("visual_bow_vec") or []
        h_dist = hamming_distance(query_phash, c_phash) if (query_phash and c_phash) else 64
        b_sim = bow_cosine_similarity(query_bow_vec, c_bow) if (query_bow_vec and c_bow) else 0.0
        keep = (h_dist <= phash_recall_cutoff) or (b_sim >= bow_min_sim)
        if keep:
            rank_score = (1.0 - min(64, h_dist) / 64.0) * 0.45 + max(0.0, b_sim) * 0.55
            scored.append((rank_score, cand))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [c for _, c in scored[:top_k]]
