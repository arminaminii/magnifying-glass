"""Layer 5.1 — Unified Multi-Layer Directed Evidence Graph (A + B -> C Convergence)."""
from typing import Any, Dict, List
import math


def _valid_bbox(box: Any) -> bool:
    return isinstance(box, (list, tuple)) and len(box) == 4 and (box[2] > box[0]) and (box[3] > box[1])


def _bbox_iou(a: List[int], b: List[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def _bbox_containment(inner: List[int], outer: List[int]) -> float:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ai = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / float(ai)


def _bbox_edge_distance(a: List[int], b: List[int]) -> float:
    dx = max(0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _union_bbox(boxes: List[List[int]]) -> List[int]:
    return [
        int(min(b[0] for b in boxes)),
        int(min(b[1] for b in boxes)),
        int(max(b[2] for b in boxes)),
        int(max(b[3] for b in boxes)),
    ]


def _boxes_spatially_related(a: List[int], b: List[int], proximity_px: float = 34.0) -> bool:
    if not (_valid_bbox(a) and _valid_bbox(b)):
        return False
    if _bbox_iou(a, b) >= 0.08:
        return True
    if _bbox_containment(a, b) >= 0.45 or _bbox_containment(b, a) >= 0.45:
        return True
    if _bbox_edge_distance(a, b) <= proximity_px:
        return True
    return False


def _layer_family(rule_code: str) -> str:
    c = (rule_code or "").upper()
    if c.startswith(("EXIF-", "XMP-", "JPEG-DQT", "PDF-", "EXT-", "UI-WRAP", "SHA256", "PHASH", "C2PA")):
        return "l0_audit"
    if c.startswith(("ELA-", "JPEG-GRID", "NOISE-", "BG-COPY", "CMFD-", "VOID-BG", "PRN-DEFECT", "SKEW-BLUR", "RESAMP-", "CFA-", "BENFORD-")):
        return "l2_classical"
    if c.startswith(("TRUFOR-", "CATNET-", "SAFIRE-", "DOCTAMPER-", "AIGC-", "AI-GLYPH")):
        return "l3_deep"
    if c.startswith(("DIG-COPY", "GLY-", "ROW-PAIR", "DOTLINE-", "HAND-INK", "SIGN-")):
        return "l4_doc_specific"
    if c.startswith(("CROSS-", "MISSING-AUTH")):
        return "l4_5_crossdoc"
    return "other"


def build_evidence_graph(
    evidences: List[Dict[str, Any]],
    existing_links: List[Dict[str, Any]] = None,
    proximity_px: float = 36.0,
) -> Dict[str, Any]:
    existing_links = existing_links or []

    nodes: List[Dict[str, Any]] = []
    node_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, ev in enumerate(evidences or []):
        nid = str(ev.get("id") or ev.get("temp_key") or f"EV-{idx+1}")
        fam = _layer_family(ev.get("rule_code", ""))
        node = {
            "id": nid,
            "rule_code": ev.get("rule_code", "UNKNOWN"),
            "layer_family": fam,
            "layer_name": ev.get("layer_name", "combined"),
            "severity": ev.get("severity", "medium"),
            "confidence": float(ev.get("confidence", 60.0)),
            "bbox": list(ev.get("bbox") or []),
            "role_in_graph": ev.get("role_in_graph", "standalone"),
            "linked_group_id": ev.get("linked_group_id", ""),
            "title_fa": ev.get("title_fa", ""),
            "description_fa": ev.get("description_fa", ""),
        }
        nodes.append(node)
        node_by_id[nid] = node

    edges: List[Dict[str, Any]] = []
    edge_keys = set()

    def _add_edge(src_id: str, dst_id: str, label: str, conf: float, edge_type: str):
        if src_id == dst_id or src_id not in node_by_id or dst_id not in node_by_id:
            return
        k = (src_id, dst_id, edge_type)
        if k in edge_keys:
            return
        edge_keys.add(k)
        edges.append({
            "source_id": src_id,
            "target_id": dst_id,
            "relation_label": label,
            "confidence": round(float(conf), 2),
            "edge_type": edge_type,
        })

    for lnk in existing_links:
        sid = str(lnk.get("source_id") or lnk.get("source_key") or "")
        tid = str(lnk.get("target_id") or lnk.get("target_key") or "")
        if sid and tid:
            src_role = node_by_id.get(sid, {}).get("role_in_graph", "standalone")
            etype = "bg_transfer" if src_role == "source_bg" else ("digit_transfer" if src_role == "source_digit" else "causal")
            _add_edge(sid, tid, lnk.get("relation_label", "ارتباط شواهد"), float(lnk.get("confidence", 75.0)), etype)

    # Disambiguate orientation of symmetric Copy-Move pairs (A <-> C) and DIG-COPY pairs (B <-> C)
    # using corroborating spatial signals (DOTLINE, GLYPH, VOID-BG, etc.) so the node with more
    # corroboration is ALWAYS assigned as Target (C) and the donor as Source (A or B)!
    corrob_boxes = [
        n["bbox"] for n in nodes
        if _valid_bbox(n["bbox"]) and n["rule_code"] not in {"BG-COPY-01", "CMFD-DENSE-01", "CMFD-ROT-01"}
    ]
    for e in list(edges):
        if e["edge_type"] != "bg_transfer":
            continue
        s_node = node_by_id.get(e["source_id"])
        t_node = node_by_id.get(e["target_id"])
        if not s_node or not t_node or not (_valid_bbox(s_node["bbox"]) and _valid_bbox(t_node["bbox"])):
            continue
        s_hits = sum(1 for cb in corrob_boxes if _boxes_spatially_related(s_node["bbox"], cb, proximity_px=proximity_px))
        t_hits = sum(1 for cb in corrob_boxes if _boxes_spatially_related(t_node["bbox"], cb, proximity_px=proximity_px))
        if s_hits > t_hits:
            s_node["role_in_graph"], t_node["role_in_graph"] = "target", "source_bg"
            s_node["rule_code"], t_node["rule_code"] = t_node["rule_code"], s_node["rule_code"]
            e["source_id"], e["target_id"] = e["target_id"], e["source_id"]

    # Also disambiguate DIG-COPY (B <-> C) orientation if the node initially marked source_digit
    # actually sits inside a CMFD target or DOTLINE-01 gap while its partner sits in a clean printed row!
    non_dig_targets = [
        n["bbox"] for n in nodes
        if _valid_bbox(n["bbox"]) and n["role_in_graph"] == "target" and not n["rule_code"].startswith("DIG-COPY")
    ]
    for e in list(edges):
        if e["edge_type"] != "digit_transfer":
            continue
        s_node = node_by_id.get(e["source_id"])
        t_node = node_by_id.get(e["target_id"])
        if not s_node or not t_node or not (_valid_bbox(s_node["bbox"]) and _valid_bbox(t_node["bbox"])):
            continue
        s_hits = sum(1 for cb in non_dig_targets if _boxes_spatially_related(s_node["bbox"], cb, proximity_px=proximity_px))
        t_hits = sum(1 for cb in non_dig_targets if _boxes_spatially_related(t_node["bbox"], cb, proximity_px=proximity_px))
        if s_hits > t_hits:
            s_node["role_in_graph"], t_node["role_in_graph"] = "target", "source_digit"
            s_node["rule_code"], t_node["rule_code"] = t_node["rule_code"], s_node["rule_code"]
            e["source_id"], e["target_id"] = e["target_id"], e["source_id"]

    # Cluster spatially overlapping/proximate TARGET & localized STANDALONE nodes into Target Clusters (C)
    target_nodes = [
        n for n in nodes
        if _valid_bbox(n["bbox"]) and n["role_in_graph"] not in {"source_bg", "source_digit"}
    ]

    clusters: List[Dict[str, Any]] = []
    visited = set()

    for node in target_nodes:
        if node["id"] in visited:
            continue
        queue = [node]
        visited.add(node["id"])
        members = [node]
        while queue:
            cur = queue.pop(0)
            for other in target_nodes:
                if other["id"] in visited:
                    continue
                if _boxes_spatially_related(cur["bbox"], other["bbox"], proximity_px=proximity_px):
                    visited.add(other["id"])
                    queue.append(other)
                    members.append(other)

        sev_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}
        members.sort(key=lambda m: (sev_rank.get(m["severity"], 1), m["confidence"]), reverse=True)
        anchor = members[0]
        cluster_bbox = _union_bbox([m["bbox"] for m in members])
        member_ids = {m["id"] for m in members}
        layer_fams = sorted({m["layer_family"] for m in members})
        rule_codes = sorted({m["rule_code"] for m in members})

        member_groups = {m["linked_group_id"] for m in members if m["linked_group_id"]}
        sources_a: List[Dict[str, Any]] = []
        sources_b: List[Dict[str, Any]] = []

        for e in list(edges):
            if e["target_id"] in member_ids:
                src = node_by_id.get(e["source_id"])
                if not src:
                    continue
                if src["role_in_graph"] == "source_bg" and src not in sources_a:
                    sources_a.append(src)
                elif src["role_in_graph"] == "source_digit" and src not in sources_b:
                    sources_b.append(src)
                if e["target_id"] != anchor["id"]:
                    _add_edge(
                        src["id"],
                        anchor["id"],
                        "کپی زمینه (A→C)" if src["role_in_graph"] == "source_bg" else "انتقال رقم (B→C)",
                        e["confidence"],
                        "abc_convergence",
                    )

        for n in nodes:
            if n["linked_group_id"] and n["linked_group_id"] in member_groups:
                if n["role_in_graph"] == "source_bg" and n not in sources_a:
                    sources_a.append(n)
                    _add_edge(n["id"], anchor["id"], "کپی زمینه (A→C)", n["confidence"], "bg_transfer")
                elif n["role_in_graph"] == "source_digit" and n not in sources_b:
                    sources_b.append(n)
                    _add_edge(n["id"], anchor["id"], "انتقال رقم (B→C)", n["confidence"], "digit_transfer")

        for secondary in members[1:]:
            if secondary["layer_family"] != anchor["layer_family"] or secondary["rule_code"] != anchor["rule_code"]:
                _add_edge(
                    secondary["id"],
                    anchor["id"],
                    f"تایید هم‌مکانی ({secondary['rule_code']})",
                    min(secondary["confidence"], anchor["confidence"]),
                    "spatial_corroboration",
                )

        has_a = len(sources_a) > 0
        has_b = len(sources_b) > 0
        has_full_abc = has_a and has_b
        has_composite_transfer = (has_a or has_b) and (len(layer_fams) >= 2 or len(rule_codes) >= 2)

        clusters.append({
            "cluster_id": f"CLUSTER-C{len(clusters)+1}",
            "anchor_id": anchor["id"],
            "bbox": cluster_bbox,
            "member_ids": [m["id"] for m in members],
            "rule_codes": rule_codes,
            "layer_families": layer_fams,
            "layer_count": len(layer_fams),
            "source_bg_nodes": [{"id": s["id"], "rule_code": s["rule_code"], "bbox": s["bbox"]} for s in sources_a],
            "source_digit_nodes": [{"id": s["id"], "rule_code": s["rule_code"], "bbox": s["bbox"]} for s in sources_b],
            "has_full_abc": has_full_abc,
            "has_composite_transfer": has_composite_transfer,
            "max_confidence": round(max(m["confidence"] for m in members), 2),
        })

    max_in_degree = 0
    connected_components = 0
    try:
        import networkx as nx  # type: ignore
        G = nx.DiGraph()
        for n in nodes:
            G.add_node(n["id"], rule_code=n["rule_code"], role=n["role_in_graph"])
        for e in edges:
            G.add_edge(e["source_id"], e["target_id"], label=e["relation_label"], weight=e["confidence"])
        if G.number_of_nodes() > 0:
            max_in_degree = max((deg for _, deg in G.in_degree()), default=0)
            connected_components = nx.number_weakly_connected_components(G)
        graph_engine = "networkx"
    except Exception:
        in_deg: Dict[str, int] = {}
        for e in edges:
            in_deg[e["target_id"]] = in_deg.get(e["target_id"], 0) + 1
        max_in_degree = max(in_deg.values(), default=0)
        connected_components = len(clusters)
        graph_engine = "pure_python"

    has_abc_convergence = any(c["has_full_abc"] for c in clusters)
    has_composite_cluster = any(c["has_composite_transfer"] for c in clusters)
    max_cluster_layers = max((c["layer_count"] for c in clusters), default=0)
    corroborated_clusters = sum(1 for c in clusters if c["layer_count"] >= 2)

    existing_pairs = {
        (str(l.get("source_id") or l.get("source_key") or ""), str(l.get("target_id") or l.get("target_key") or ""))
        for l in existing_links
    }
    new_links = [e for e in edges if (e["source_id"], e["target_id"]) not in existing_pairs]

    return {
        "engine": graph_engine,
        "nodes": nodes,
        "edges": edges,
        "new_links": new_links,
        "target_clusters": clusters,
        "metrics": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "cluster_count": len(clusters),
            "max_in_degree": max_in_degree,
            "connected_components": connected_components,
            "max_cluster_layers": max_cluster_layers,
            "corroborated_clusters": corroborated_clusters,
            "has_abc_convergence": has_abc_convergence,
            "has_composite_transfer": has_composite_cluster,
        },
    }
