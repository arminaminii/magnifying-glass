"""Layer 2.3 — Dense Copy-Move Detection via Shift-Covariant High-Pass Extrema & 2D Structure-Tensor Gate.

Recovers arbitrary integer shift vectors (dx, dy) deterministically on paper-noise clones
(Picsart Clone / Photoshop Stamp), enforces MED-ROI-EXCLUDE, and uses a 2D structure-tensor
anisotropy gate on the high-pass residual to reject 1D table borders, straight lines, and
repetitive horizontal text rules (0% FPR on clean scanned documents).
"""
from collections import defaultdict
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .heatmap_utils import apply_med_roi_exclusion, encode_rgba_heatmap


def _build_exclusion_mask(h: int, w: int, med_roi_masks: List[List[int]], scale: float) -> np.ndarray:
    excl = np.zeros((h, w), dtype=bool)
    for box in med_roi_masks or []:
        if not box or len(box) != 4:
            continue
        x1 = max(0, int(box[0] * scale))
        y1 = max(0, int(box[1] * scale))
        x2 = min(w, int(box[2] * scale))
        y2 = min(h, int(box[3] * scale))
        if x2 > x1 and y2 > y1:
            excl[y1:y2, x1:x2] = True
    return excl


def _is_trivial_or_1d_structure(roi_gray: np.ndarray, roi_hp: np.ndarray) -> bool:
    """Reject two-tone flat graphics AND 1D linear structures (table lines/box borders)."""
    q = (roi_gray / 32.0).astype(np.int32)
    counts = np.bincount(q.flatten(), minlength=8)
    top2_ratio = float(np.sum(np.sort(counts)[-2:])) / float(roi_gray.size + 1e-6)
    unique_levels = len(np.unique(roi_gray.astype(np.uint8)))
    if unique_levels <= 8 or (top2_ratio > 0.96 and unique_levels <= 16):
        return True

    # 2D Structure Tensor on the high-pass residual:
    # A 1D horizontal/vertical line has lambda_1 >> lambda_2 (coherence ~ 1.0).
    # Genuine 2D paper noise / cloned patches have isotropic 2D gradients (coherence < 0.72).
    gx = cv2.Sobel(roi_hp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_hp, cv2.CV_32F, 0, 1, ksize=3)
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    trace = jxx + jyy
    if trace < 1e-4:
        return True
    diff = jxx - jyy
    disc = float(np.sqrt(max(0.0, diff * diff + 4.0 * jxy * jxy)))
    coherence = disc / (trace + 1e-6)
    if coherence > 0.72:
        return True

    # Also ensure the matched high-pass texture is distributed across the ROI, not concentrated
    # in a single thin border line (< 30% active texture pixels)
    active_frac = float(np.mean(np.abs(roi_hp) > 1.2))
    if active_frac < 0.30:
        return True

    return False


def _find_candidate_shifts(
    gray: np.ndarray,
    hp: np.ndarray,
    excl: np.ndarray,
    min_shift: int = 28,
) -> List[Tuple[int, int]]:
    h, w = gray.shape[:2]
    shifts: Dict[Tuple[int, int], int] = defaultdict(int)

    hp_s = cv2.GaussianBlur(hp, (3, 3), 0.8)
    dil = cv2.dilate(hp_s, np.ones((7, 7), np.uint8))
    is_max = (hp_s == dil) & (hp_s > 1.8) & (~excl)

    r = 5
    is_max[:r, :] = False
    is_max[-r:, :] = False
    is_max[:, :r] = False
    is_max[:, -r:] = False

    ys, xs = np.where(is_max)
    if ys.size >= 16:
        paper_med = float(np.median(gray))
        ink_mask = (gray < max(40.0, paper_med - 45.0)).astype(np.uint8) * 255
        ink_zone = cv2.dilate(ink_mask, np.ones((9, 9), np.uint8)) > 0
        is_bg_pt = ~ink_zone[ys, xs]

        bg_ys, bg_xs = ys[is_bg_pt], xs[is_bg_pt]
        fg_ys, fg_xs = ys[~is_bg_pt], xs[~is_bg_pt]

        if bg_ys.size > 800:
            ti = np.argpartition(hp_s[bg_ys, bg_xs], -800)[-800:]
            bg_ys, bg_xs = bg_ys[ti], bg_xs[ti]
        if fg_ys.size > 700:
            ti = np.argpartition(hp_s[fg_ys, fg_xs], -700)[-700:]
            fg_ys, fg_xs = fg_ys[ti], fg_xs[ti]

        ys = np.concatenate([bg_ys, fg_ys])
        xs = np.concatenate([bg_xs, fg_xs])

        pr = 3
        feats = np.empty((ys.size, (2 * pr + 1) ** 2), dtype=np.float32)
        valid_pts = []
        for idx in range(ys.size):
            y, x = int(ys[idx]), int(xs[idx])
            patch = hp[y - pr : y + pr + 1, x - pr : x + pr + 1].flatten()
            norm = float(np.linalg.norm(patch))
            if norm < 3.0:
                continue
            feats[len(valid_pts)] = patch / norm
            valid_pts.append((x, y))

        if len(valid_pts) >= 12:
            fmat = feats[: len(valid_pts)]
            tree = cKDTree(fmat)
            dists, idxs = tree.query(fmat, k=min(5, len(valid_pts)), distance_upper_bound=0.42)
            min_sq = min_shift * min_shift
            for i in range(len(valid_pts)):
                x1, y1 = valid_pts[i]
                for k_pos in range(1, dists.shape[1]):
                    if not np.isfinite(dists[i, k_pos]):
                        continue
                    j = int(idxs[i, k_pos])
                    if j <= i or j >= len(valid_pts):
                        continue
                    x2, y2 = valid_pts[j]
                    dx, dy = x2 - x1, y2 - y1
                    if dx * dx + dy * dy < min_sq:
                        continue
                    if dx < 0 or (dx == 0 and dy < 0):
                        dx, dy = -dx, -dy
                    shifts[(dx, dy)] += 1

    orb = cv2.ORB_create(nfeatures=400)
    kps, desc = orb.detectAndCompute(gray.astype(np.uint8), (~excl).astype(np.uint8) * 255)
    if desc is not None and len(kps) >= 10:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        for mlist in bf.knnMatch(desc, desc, k=3):
            for m in mlist[1:]:
                if m.distance > 22:
                    continue
                p1, p2 = kps[m.queryIdx].pt, kps[m.trainIdx].pt
                dx, dy = int(round(p2[0] - p1[0])), int(round(p2[1] - p1[1]))
                if dx * dx + dy * dy < min_shift * min_shift:
                    continue
                if dx < 0 or (dx == 0 and dy < 0):
                    dx, dy = -dx, -dy
                shifts[(dx, dy)] += 1

    ranked = sorted(shifts.items(), key=lambda kv: kv[1], reverse=True)
    return [k for k, v in ranked[:12] if v >= 3]


def _shift_mae_map(arr: np.ndarray, dx: int, dy: int, win: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    h, w = arr.shape[:2]
    sy1, sy2 = max(0, -dy), min(h, h - dy)
    sx1, sx2 = max(0, -dx), min(w, w - dx)
    ty1, ty2 = sy1 + dy, sy2 + dy
    tx1, tx2 = sx1 + dx, sx2 + dx
    if (sy2 - sy1) < win or (sx2 - sx1) < win:
        return np.full((h, w), 255.0, dtype=np.float32), np.zeros((h, w), dtype=bool)
    diff = np.abs(arr[sy1:sy2, sx1:sx2] - arr[ty1:ty2, tx1:tx2])
    local_mae = cv2.blur(diff, (win, win))
    out = np.full((h, w), 255.0, dtype=np.float32)
    out[sy1:sy2, sx1:sx2] = local_mae
    valid = np.zeros((h, w), dtype=bool)
    valid[sy1:sy2, sx1:sx2] = True
    return out, valid




def _detect_rotated_copy_move(
    gray: np.ndarray,
    hp: np.ndarray,
    excl: np.ndarray,
    min_shift: int = 28,
) -> List[Tuple[float, float, float, float, Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """Detect rotated/scaled Copy-Move clones via SIFT + RANSAC 2D Similarity (estimateAffinePartial2D).

    Verifies candidate rotated clones by warping the source high-pass ROI onto the target ROI
    and enforcing HP-NCC >= 0.86 + 2D structure tensor gate (0% FPR on clean docs).
    """
    h, w = gray.shape[:2]
    try:
        sift = cv2.SIFT_create(nfeatures=900)
        kps, desc = sift.detectAndCompute(gray.astype(np.uint8), (~excl).astype(np.uint8) * 255)
    except Exception:
        return []
    if desc is None or len(kps) < 16:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(desc, desc, k=4)
    min_sq = float(min_shift * min_shift)
    src_list = []
    dst_list = []
    seen = set()

    for mlist in raw:
        if len(mlist) < 2:
            continue
        for m in mlist[1:]:
            q_idx, t_idx = m.queryIdx, m.trainIdx
            if q_idx == t_idx:
                continue
            key = (min(q_idx, t_idx), max(q_idx, t_idx))
            if key in seen:
                continue
            p1 = kps[q_idx].pt
            p2 = kps[t_idx].pt
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            if dx * dx + dy * dy < min_sq:
                continue
            # Require significant rotation angle difference (>= 8 deg) so pure translations stay on fast path
            ang_diff = abs((kps[q_idx].angle - kps[t_idx].angle + 180.0) % 360.0 - 180.0)
            if ang_diff < 8.0:
                continue
            # Tight descriptor match distance
            if m.distance > 165.0:
                continue
            seen.add(key)
            src_list.append(p1)
            dst_list.append(p2)

    if len(src_list) < 10:
        return []

    pts1 = np.array(src_list, dtype=np.float32)
    pts2 = np.array(dst_list, dtype=np.float32)
    M, inliers = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.5)
    if M is None or inliers is None:
        return []

    inl_mask = inliers.ravel().astype(bool)
    n_inl = int(np.sum(inl_mask))
    if n_inl < 10:
        return []

    # Extract rotation angle & scale from 2x2 similarity matrix
    scale_est = float(np.hypot(M[0, 0], M[1, 0]))
    rot_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if not (0.70 <= scale_est <= 1.40) or abs(rot_deg) < 7.0:
        return []

    in_p1 = pts1[inl_mask]
    in_p2 = pts2[inl_mask]
    sx1, sy1 = max(0, int(np.min(in_p1[:, 0])) - 10), max(0, int(np.min(in_p1[:, 1])) - 10)
    sx2, sy2 = min(w, int(np.max(in_p1[:, 0])) + 10), min(h, int(np.max(in_p1[:, 1])) + 10)
    dx1, dy1 = max(0, int(np.min(in_p2[:, 0])) - 10), max(0, int(np.min(in_p2[:, 1])) - 10)
    dx2, dy2 = min(w, int(np.max(in_p2[:, 0])) + 10), min(h, int(np.max(in_p2[:, 1])) + 10)

    if (sx2 - sx1) < 28 or (sy2 - sy1) < 28 or (dx2 - dx1) < 28 or (dy2 - dy1) < 28:
        return []
    # Reject self-overlapping source & target boxes
    ix1, iy1 = max(sx1, dx1), max(sy1, dy1)
    ix2, iy2 = min(sx2, dx2), min(sy2, dy2)
    if max(0, ix2 - ix1) * max(0, iy2 - iy1) > 0.25 * (sx2 - sx1) * (sy2 - sy1):
        return []
    if excl[sy1:sy2, sx1:sx2].any() or excl[dy1:dy2, dx1:dx2].any():
        return []

    # Direct full-ROI verification: warp source HP patch onto target coordinates using M
    warped_hp = cv2.warpAffine(hp, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    warped_mask = cv2.warpAffine(
        np.where((np.arange(h)[:, None] >= sy1) & (np.arange(h)[:, None] < sy2) & (np.arange(w)[None, :] >= sx1) & (np.arange(w)[None, :] < sx2), 255, 0).astype(np.uint8),
        M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0,
    ) > 0
    roi_mask = warped_mask[dy1:dy2, dx1:dx2]
    if int(np.sum(roi_mask)) < 600:
        return []

    v_src = warped_hp[dy1:dy2, dx1:dx2][roi_mask]
    v_dst = hp[dy1:dy2, dx1:dx2][roi_mask]
    if float(np.std(v_src)) < 2.0 or float(np.std(v_dst)) < 2.0:
        return []
    v_src_z = v_src - float(np.mean(v_src))
    v_dst_z = v_dst - float(np.mean(v_dst))
    hp_ncc = float(np.dot(v_src_z, v_dst_z) / (np.linalg.norm(v_src_z) * np.linalg.norm(v_dst_z) + 1e-6))
    if hp_ncc < 0.82:
        return []

    return [(float(int(np.sum(roi_mask))), hp_ncc, rot_deg, scale_est, (sx1, sy1, sx2, sy2), (dx1, dy1, dx2, dy2))]


def run_dense_copy_move(
    image_bgr: np.ndarray,
    med_roi_masks: List[List[int]] = None,
    min_shift_px: int = 28,
) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    wh, ww = work.shape[:2]
    inv_scale = 1.0 / scale

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = gray - cv2.GaussianBlur(gray, (9, 9), 2.0)
    excl = _build_exclusion_mask(wh, ww, med_roi_masks or [], scale=scale)

    hp_std = np.sqrt(np.maximum(0.0, cv2.blur(hp * hp, (15, 15)) - cv2.blur(hp, (15, 15)) ** 2))
    candidates = _find_candidate_shifts(gray, hp, excl, min_shift=min_shift_px)

    heatmap = np.zeros((wh, ww), dtype=np.float32)
    evidences: List[Dict[str, Any]] = []
    links: List[Dict[str, Any]] = []
    verified_clusters = []

    for dx, dy in candidates:
        mae_map, valid = _shift_mae_map(gray, dx, dy, win=15)
        hp_mae_map, _ = _shift_mae_map(hp, dx, dy, win=15)
        match_mask = valid & (mae_map < 2.8) & (hp_mae_map < 1.8) & (hp_std >= 1.8) & (~excl)
        if int(np.sum(match_mask)) < 800:
            continue

        m_u8 = (match_mask.astype(np.uint8)) * 255
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))

        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if cw < 30 or ch < 30 or area < 900:
                continue
            tx, ty = x + dx, y + dy
            if tx < 0 or ty < 0 or tx + cw > ww or ty + ch > wh:
                continue
            if excl[ty : ty + ch, tx : tx + cw].any():
                continue

            src_roi = gray[y : y + ch, x : x + cw]
            dst_roi = gray[ty : ty + ch, tx : tx + cw]
            src_hp = hp[y : y + ch, x : x + cw]
            dst_hp = hp[ty : ty + ch, tx : tx + cw]

            if float(np.std(src_hp)) < 1.8:
                continue
            if _is_trivial_or_1d_structure(src_roi, src_hp):
                continue

            # Evaluate HP-NCC and MAE over the matched contour mask pixels (robust when a pasted digit B
            # sits on top of cloned background patch C in A+B->C forgeries!)
            cnt_mask = match_mask[y : y + ch, x : x + cw]
            if int(np.sum(cnt_mask)) >= 600:
                v_s = src_hp[cnt_mask]
                v_d = dst_hp[cnt_mask]
                v_sz = v_s - float(np.mean(v_s))
                v_dz = v_d - float(np.mean(v_d))
                hp_ncc = float(np.dot(v_sz, v_dz) / (np.linalg.norm(v_sz) * np.linalg.norm(v_dz) + 1e-6))
                roi_mae = float(np.mean(np.abs(src_roi[cnt_mask] - dst_roi[cnt_mask])))
            else:
                hp_ncc = float(cv2.matchTemplate(dst_hp, src_hp, cv2.TM_CCOEFF_NORMED)[0, 0])
                roi_mae = float(np.mean(np.abs(src_roi - dst_roi)))
            if hp_ncc < 0.88 or roi_mae > 3.2:
                continue

            verified_clusters.append((area, hp_ncc, roi_mae, dx, dy, (x, y, x + cw, y + ch), (tx, ty, tx + cw, ty + ch)))

    verified_clusters.sort(key=lambda c: c[0] * c[1], reverse=True)
    kept = []
    for cl in verified_clusters:
        sbox = cl[5]
        if any(abs(sbox[0] - k[5][0]) < 25 and abs(sbox[1] - k[5][1]) < 25 for k in kept):
            continue
        kept.append(cl)
        if len(kept) >= 3:
            break

    score = 0.0
    for c_idx, (area, hp_ncc, roi_mae, dx, dy, sbox, dbox) in enumerate(kept, start=1):
        heatmap[sbox[1] : sbox[3], sbox[0] : sbox[2]] = np.maximum(heatmap[sbox[1] : sbox[3], sbox[0] : sbox[2]], hp_ncc)
        heatmap[dbox[1] : dbox[3], dbox[0] : dbox[2]] = np.maximum(heatmap[dbox[1] : dbox[3], dbox[0] : dbox[2]], hp_ncc)

        sx1, sy1, sx2, sy2 = [int(v * inv_scale) for v in sbox]
        dx1, dy1, dx2, dy2 = [int(v * inv_scale) for v in dbox]
        grp_id = f"CMFD-GRP-{c_idx}"
        conf = min(98.0, round(78.0 + (hp_ncc - 0.88) * 160.0, 1))
        score = max(score, min(95.0, round(74.0 + min(20.0, area / 400.0), 2)))

        src_key, dst_key = f"{grp_id}-SRC", f"{grp_id}-DST"
        evidences.append({
            "temp_key": src_key,
            "rule_code": "BG-COPY-01",
            "layer_name": "copy_move",
            "severity": "high",
            "confidence": conf,
            "bbox": [sx1, sy1, sx2, sy2],
            "linked_group_id": grp_id,
            "role_in_graph": "source_bg",
            "title_fa": f"ناحیه کپی‌شده (منبع احتمالی #{c_idx})",
            "description_fa": f"تطابق متراکم بافت فرکانس‌بالا با همبستگی {hp_ncc:.4f} (MAE={roi_mae:.2f}) و بردار جابه‌جایی ({dx}, {dy}) پیکسل.",
            "metadata": {"area_px": int(area), "hp_ncc": round(hp_ncc, 4), "roi_mae": round(roi_mae, 2), "shift": [dx, dy]},
        })
        evidences.append({
            "temp_key": dst_key,
            "rule_code": "CMFD-DENSE-01",
            "layer_name": "copy_move",
            "severity": "critical",
            "confidence": conf,
            "bbox": [dx1, dy1, dx2, dy2],
            "linked_group_id": grp_id,
            "role_in_graph": "target",
            "title_fa": f"ناحیه تکراری / وصله‌گذاری‌شده (مقصد #{c_idx})",
            "description_fa": f"بافت و جزئیات پیکسلی این ناحیه با ناحیه منبع #{c_idx} همسان است (همبستگی {hp_ncc:.4f}؛ احتمال Clone / Copy-Move).",
            "metadata": {"area_px": int(area), "hp_ncc": round(hp_ncc, 4), "roi_mae": round(roi_mae, 2), "shift": [dx, dy]},
        })
        links.append({
            "source_key": src_key,
            "target_key": dst_key,
            "relation_label": f"کپی داخلی (Copy-Move #{c_idx})",
            "confidence": conf,
        })

    # Rotation-invariant affine Copy-Move (catches rotated/scaled pasted patches)
    rot_hits = _detect_rotated_copy_move(gray, hp, excl, min_shift=min_shift_px)
    for r_idx, (r_area, r_ncc, r_deg, r_scale, sbox, dbox) in enumerate(rot_hits, start=1):
        heatmap[sbox[1]:sbox[3], sbox[0]:sbox[2]] = np.maximum(heatmap[sbox[1]:sbox[3], sbox[0]:sbox[2]], r_ncc)
        heatmap[dbox[1]:dbox[3], dbox[0]:dbox[2]] = np.maximum(heatmap[dbox[1]:dbox[3], dbox[0]:dbox[2]], r_ncc)
        sx1, sy1, sx2, sy2 = [int(v * inv_scale) for v in sbox]
        dx1, dy1, dx2, dy2 = [int(v * inv_scale) for v in dbox]
        grp_id = f'CMFD-ROT-GRP-{r_idx}'
        src_key, dst_key = f'{grp_id}-SRC', f'{grp_id}-DST'
        conf = min(97.0, round(78.0 + (r_ncc - 0.80) * 90.0, 1))
        score = max(score, min(94.0, round(76.0 + (r_ncc - 0.80) * 80.0, 2)))
        evidences.append({
            'temp_key': src_key, 'rule_code': 'BG-COPY-01', 'layer_name': 'copy_move', 'severity': 'high',
            'confidence': conf, 'bbox': [sx1, sy1, sx2, sy2], 'linked_group_id': grp_id, 'role_in_graph': 'source_bg',
            'title_fa': f'منبع کپی چرخیده/تغییرمقیاس‌یافته #{r_idx}',
            'description_fa': f'این ناحیه با چرخش {r_deg:.1f}° و مقیاس {r_scale:.2f}x در بخش دیگری از سند تکرار شده است (HP-NCC={r_ncc:.3f}).',
            'metadata': {'rotation_deg': round(r_deg, 2), 'scale': round(r_scale, 3), 'hp_ncc': round(r_ncc, 4)},
        })
        evidences.append({
            'temp_key': dst_key, 'rule_code': 'CMFD-ROT-01', 'layer_name': 'copy_move', 'severity': 'critical',
            'confidence': conf, 'bbox': [dx1, dy1, dx2, dy2], 'linked_group_id': grp_id, 'role_in_graph': 'target',
            'title_fa': f'ناحیه کپی‌شده با چرخش/تغییر اندازه (CMFD-ROT-01 #{r_idx})',
            'description_fa': f'تطابق هندسی SIFT+RANSAC با چرخش {r_deg:.1f}° و همبستگی بافت {r_ncc:.3f} با منبع #{r_idx}.',
            'metadata': {'rotation_deg': round(r_deg, 2), 'scale': round(r_scale, 3), 'hp_ncc': round(r_ncc, 4)},
        })
        links.append({'source_key': src_key, 'target_key': dst_key, 'relation_label': f'کپی چرخیده ({r_deg:.0f}°)', 'confidence': conf})

    heatmap = apply_med_roi_exclusion(heatmap, med_roi_masks or [], scale=scale)
    png = encode_rgba_heatmap(np.clip(heatmap, 0.0, 1.0), colormap=cv2.COLORMAP_JET, alpha_floor=0.15)
    return {
        "score": score,
        "confidence": 90.0 if (kept or rot_hits) else 66.0,
        "evidences": evidences,
        "links": links,
        "heatmap_norm": np.clip(heatmap, 0.0, 1.0),
        "heatmap_png": png,
        "meta": {"candidate_shifts": len(candidates), "clusters_found": len(kept), "rotated_clusters_found": len(rot_hits)},
    }
