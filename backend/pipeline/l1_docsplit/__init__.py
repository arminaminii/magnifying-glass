"""Layer 1 — Multi-Document Separation, Raw Master Lock & Auxiliary Geometry Orchestrator (v0.2)."""
from typing import Any, Dict, List
from .doc_splitter import split_documents_in_image
from .geometry import analyze_document_geometry
from .med_roi import detect_medical_roi_masks
from .raw_extractor import encode_lossless_png, extract_raw_pages


def run_l1_docsplit(
    file_bytes: bytes,
    detected_mime: str,
    docsplit_backend: str = "opencv",
    weights_path: str = "",
    pdf_render_dpi: int = 200,
    generate_dewarp_preview: bool = True,
) -> List[Dict[str, Any]]:
    raw_pages = extract_raw_pages(
        file_bytes=file_bytes,
        detected_mime=detected_mime,
        pdf_render_dpi=pdf_render_dpi,
    )

    results: List[Dict[str, Any]] = []
    for page_item in raw_pages:
        img_bgr = page_item["image_bgr"]
        splits = split_documents_in_image(img_bgr, backend=docsplit_backend, weights_path=weights_path)
        is_multi_split = len(splits) > 1

        for sp in splits:
            x1, y1, x2, y2 = sp["bbox_in_parent"]
            if is_multi_split:
                crop = img_bgr[y1:y2, x1:x2]
                doc_bytes = encode_lossless_png(crop)
                content_type = "image/png"
                doc_w, doc_h = crop.shape[1], crop.shape[0]
            else:
                # Single full-frame document: preserve exact untouched Raw Master bytes!
                crop = img_bgr
                doc_bytes = page_item["raw_bytes"]
                content_type = page_item["content_type"]
                doc_w, doc_h = page_item["width"], page_item["height"]

            med_roi = detect_medical_roi_masks(crop)
            geom = analyze_document_geometry(crop, generate_dewarp_preview=generate_dewarp_preview)
            dewarp_bytes = geom.pop("dewarp_bytes", None)

            results.append({
                "page_index": page_item["page_index"],
                "doc_index": sp["doc_index"],
                "width": doc_w,
                "height": doc_h,
                "bbox_in_parent": [x1, y1, x2, y2],
                "detector": sp["detector"],
                "is_multi_split": is_multi_split,
                "raw_bytes": doc_bytes,
                "content_type": content_type,
                "dewarp_bytes": dewarp_bytes,
                "med_roi_masks": med_roi["med_roi_masks"],
                "geometry": geom,
            })

    return results
