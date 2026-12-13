"""Downloadable reports. Text reports reuse the original module's own HTML / Markdown renderers;
image and video reports are self-contained HTML files (images embedded as data URIs)."""

from __future__ import annotations

import base64
import html
import json
from typing import Any, Dict, List, Optional, Tuple

from ..core.errors import InvalidInputError, NotFoundError
from ..schemas.common import AnalysisRecord
from ..utils.artifacts import resolve_artifact
from . import text_service

_CSS = """
body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;margin:0;background:#f6f7f9;color:#111827}
main{max-width:980px;margin:32px auto;background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:32px 40px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 10px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}
.muted{color:#6b7280;font-size:13px} table{border-collapse:collapse;width:100%;font-size:14px}
td,th{border-bottom:1px solid #f0f1f3;padding:7px 8px;text-align:left;vertical-align:top} th{width:34%;color:#374151;font-weight:600}
.badge{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:14px;color:#fff}
.grid{display:flex;gap:16px;flex-wrap:wrap} figure{margin:0;flex:1;min-width:220px} figure img{width:100%;border-radius:10px;border:1px solid #e5e7eb}
figcaption{font-size:12px;color:#6b7280;margin-top:6px} ul{padding-left:20px} li{margin:4px 0;font-size:14px}
.note{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:10px 14px;font-size:13px}
"""


def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _data_uri(analysis_id: str, url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    name = url.rsplit("/", 1)[-1]
    p = resolve_artifact(analysis_id, name)
    if p is None:
        return None
    mime = "image/png" if name.endswith(".png") else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def _rows(pairs: List[Tuple[str, Any]]) -> str:
    return "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in pairs) + "</table>"


def _list(items: List[str]) -> str:
    return "<ul>" + "".join(f"<li>{_e(i)}</li>" for i in items) + "</ul>" if items else "<p class='muted'>None.</p>"


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>{_e(title)}</title><style>{_CSS}</style></head><body><main>{body}</main></body></html>")


def _header(rec: AnalysisRecord, title: str) -> str:
    m = rec.model
    return (f"<h1>{_e(title)}</h1><p class='muted'>Analysis {_e(rec.analysis_id)} &middot; "
            f"{_e(rec.created_at.strftime('%Y-%m-%d %H:%M UTC'))} &middot; "
            f"model {_e(m.name if m else '')} ({_e(m.version if m else '')})</p>")


def image_html(rec: AnalysisRecord) -> str:
    r = rec.result or {}
    color = "#c62828" if r.get("label") == "FAKE" else "#1b8a3a"
    imgs = r.get("images", {})
    figs = []
    for key, cap in (("model_input", "Input as seen by the model (224x224)"),
                     ("gradcam_overlay", "Grad-CAM overlay (layer4, fake logit)"),
                     ("gradcam_heatmap", "Grad-CAM heatmap")):
        uri = _data_uri(rec.analysis_id, imgs.get(key))
        if uri:
            figs.append(f"<figure><img src='{uri}' alt='{_e(cap)}'><figcaption>{_e(cap)}</figcaption></figure>")
    body = _header(rec, "Image deepfake detection report")
    body += f"<p><span class='badge' style='background:{color}'>{_e(r.get('label'))}</span></p>"
    body += _rows([
        ("File", rec.input.get("filename")), ("Dimensions", f"{rec.input.get('width')} x {rec.input.get('height')}"),
        ("Format", rec.input.get("format")), ("Fake probability (sigmoid)", f"{r.get('fake_probability', 0):.6f}"),
        ("Confidence in the label", f"{r.get('confidence', 0) * 100:.2f}%"),
        ("Classification threshold", r.get("threshold")), ("Decision rule", r.get("decision_rule")),
        ("Raw logit", r.get("logit")), ("SHA-256", rec.input.get("sha256")),
    ])
    body += "<h2>Original and Grad-CAM</h2><div class='grid'>" + "".join(figs) + "</div>"
    body += f"<p class='note'>{_e((r.get('gradcam') or {}).get('explanation'))}</p>"
    body += "<h2>Warnings</h2>" + _list(rec.warnings) + "<h2>Limitations</h2>" + _list(rec.limitations)
    return _page("Image analysis report", body)


def _svg_chart(probs: List[float], alpha: List[float], threshold: float) -> str:
    w, h, pad = 760, 220, 34
    n = max(1, len(probs))
    amax = max(alpha) if alpha else 1.0

    def x(i):
        return pad + (w - 2 * pad) * (i / max(1, n - 1))

    def y(v):
        return h - pad - (h - 2 * pad) * v

    bars = "".join(
        f"<rect x='{x(i) - 9:.1f}' y='{y(a / amax * 0.9):.1f}' width='18' height='{(h - pad) - y(a / amax * 0.9):.1f}' "
        f"fill='#93c5fd' opacity='.7'/>" for i, a in enumerate(alpha))
    line = " ".join(f"{x(i):.1f},{y(p):.1f}" for i, p in enumerate(probs))
    dots = "".join(f"<circle cx='{x(i):.1f}' cy='{y(p):.1f}' r='3.5' fill='#dc2626'/>" for i, p in enumerate(probs))
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='Frame probabilities and attention'>"
            f"<line x1='{pad}' x2='{w - pad}' y1='{y(threshold):.1f}' y2='{y(threshold):.1f}' stroke='#6b7280' "
            f"stroke-dasharray='5 4'/><text x='{w - pad}' y='{y(threshold) - 5:.1f}' font-size='11' text-anchor='end' "
            f"fill='#6b7280'>threshold {threshold:.3f}</text>{bars}<polyline points='{line}' fill='none' "
            f"stroke='#dc2626' stroke-width='2'/>{dots}<text x='{pad}' y='{h - 8}' font-size='11' fill='#6b7280'>"
            f"red line: per-frame P(fake) &middot; blue bars: temporal attention (scaled)</text></svg>")


def video_html(rec: AnalysisRecord) -> str:
    r = rec.result or {}
    color = "#c62828" if r.get("label") == "MANIPULATED" else "#1b8a3a"
    v = r.get("video", {})
    body = _header(rec, "Video deepfake detection report")
    body += f"<p><span class='badge' style='background:{color}'>{_e(r.get('label'))}</span></p>"
    body += _rows([
        ("File", rec.input.get("filename")), ("Suspicion score", f"{r.get('suspicion_score', 0):.4f}"),
        ("Classification threshold", r.get("threshold")), ("Scorer", r.get("scorer")),
        ("Decision rule", r.get("decision_rule")), ("Per-clip scores", ", ".join(f"{s:.3f}" for s in r.get("per_clip_scores", []))),
        ("Clips evaluated", r.get("clips_evaluated")), ("Frames analysed", r.get("frames_analysed")),
        ("Video", f"{v.get('width')}x{v.get('height')}, {v.get('num_frames')} frames @ {v.get('fps')} fps, "
                  f"{(v.get('duration') or 0):.1f} s"),
        ("Face crop", f"found={((r.get('face') or {}).get('found'))}, detector={((r.get('face') or {}).get('detector'))}"),
        ("Degenerate clip", r.get("degenerate_clip")), ("SHA-256", rec.input.get("sha256")),
    ])
    pc = r.get("primary_clip", {})
    body += "<h2>Frame-level probabilities and temporal attention (clip 0)</h2>"
    body += _svg_chart(pc.get("frame_probabilities", []), pc.get("attention_weights", []), r.get("threshold", 0.5))
    body += f"<p class='muted'>{_e((r.get('explainability') or {}).get('temporal_attention'))}</p>"
    figs = []
    for t in r.get("most_suspicious_frames", []):
        uri = _data_uri(rec.analysis_id, t.get("image_url"))
        cam = _data_uri(rec.analysis_id, t.get("gradcam_url"))
        cap = f"frame {t['frame_index']} ({t['time_seconds']:.2f} s) P(fake)={t['p_fake']:.2f}, attention={t['attention']:.3f}"
        if uri:
            figs.append(f"<figure><img src='{uri}' alt='{_e(cap)}'><figcaption>{_e(cap)}</figcaption></figure>")
        if cam:
            figs.append(f"<figure><img src='{cam}' alt='Grad-CAM'><figcaption>Grad-CAM (frame head), frame "
                        f"{t['frame_index']}</figcaption></figure>")
    body += "<h2>Most suspicious sampled frames</h2><div class='grid'>" + "".join(figs) + "</div>"
    body += "<h2>Warnings</h2>" + _list(rec.warnings) + "<h2>Limitations</h2>" + _list(rec.limitations)
    return _page("Video analysis report", body)


def crossmodal_html(rec: AnalysisRecord) -> str:
    r = rec.result or {}
    f = r.get("final_assessment") or {}
    fa, ia, rel = r.get("article_factuality") or {}, r.get("image_authenticity") or {}, r.get("relationship") or {}
    body = _header(rec, "Cross-modal verification report (article + image)")
    body += f"<h2>{_e(f.get('headline'))}</h2><p>{_e(f.get('summary'))}</p>"
    body += "<h2>Three separate findings</h2>" + _rows([
        ("Article factuality", f"{fa.get('label')}: {fa.get('explanation')}"),
        ("Image authenticity", f"{ia.get('label')} (classifier {ia.get('classifier_label')}, fake probability "
                               f"{float(ia.get('fake_probability') or 0):.3f}, threshold {ia.get('threshold')})"),
        ("Article-image relationship", f"{rel.get('label')}: {rel.get('explanation')}"
                                       + (f" ({rel.get('reason')})" if rel.get("reason") else "")),
    ])
    figs = []
    for key, cap in (("original", "Uploaded image"), ("gradcam_overlay", "Grad-CAM overlay (layer4, fake logit)")):
        uri = _data_uri(rec.analysis_id, (ia.get("images") or {}).get(key))
        if uri:
            figs.append(f"<figure><img src='{uri}' alt='{_e(cap)}'><figcaption>{_e(cap)}</figcaption></figure>")
    if figs:
        body += "<div class='grid'>" + "".join(figs) + "</div>"
    body += "<h2>Claim-to-image comparison</h2>"
    comps = r.get("claim_image_comparisons") or []
    if comps:
        body += ("<table><tr><th>Article claim</th><th>Visual evidence</th><th>Comparison result</th><th>Explanation</th></tr>"
                 + "".join(f"<tr><td>{_e(c['claim_id'])}: {_e(c['claim_text'])}</td><td>{_e(c['visual_evidence'])}</td>"
                           f"<td>{_e(c['relation_label'])}</td><td>{_e(c['explanation'])}</td></tr>" for c in comps)
                 + "</table>")
    else:
        body += "<p class='note'>No comparison is available: " + _e(rel.get("reason") or "visual understanding did not complete") + "</p>"
    desc = r.get("image_description")
    if desc:
        body += "<h2>What the vision model saw</h2><p>" + _e(desc.get("summary")) + "</p>"
        body += _list([f"{e['element_id']}: {e['description']} ({e['certainty']})" for e in r.get("extracted_visual_elements", [])])
    body += "<h2>Article claims</h2>"
    rows = []
    for c in r.get("article_claims", []):
        links = " ".join(f"<a href='{_e(s['url'])}'>[{_e(s['source_id'])}]</a>" for s in c.get("sources", [])
                         if str(s.get("url", "")).startswith(("http://", "https://")))
        rows.append(f"<li><b>{_e(c['claim_id'])}</b> {_e(c['text'])}: {_e(c.get('verdict') or 'not verified')} {links}</li>")
    body += "<ul>" + "".join(rows) + "</ul>"
    body += "<h2>Warnings</h2>" + _list(rec.warnings) + "<h2>Limitations</h2>" + _list(rec.limitations)
    return _page("Cross-modal verification report", body)


def build_report(rec: Optional[AnalysisRecord], fmt: str) -> Tuple[str, str, str]:
    """Returns (content, media_type, filename)."""
    if rec is None:
        raise NotFoundError("Analysis not found.")
    fmt = (fmt or "html").lower()
    if fmt not in rec.report_formats:
        raise InvalidInputError(f"Report format '{fmt}' is not available for this analysis "
                                f"(available: {', '.join(rec.report_formats) or 'none until it completes'}).")
    stem = f"{rec.modality}_analysis_{rec.analysis_id[:8]}"
    if fmt == "json":
        return json.dumps(rec.model_dump(mode="json"), indent=2), "application/json", f"{stem}.json"
    if rec.modality == "text":
        if fmt == "md":
            return text_service.render_report(rec.result or {}, "md"), "text/markdown", f"{stem}.md"
        return text_service.render_report(rec.result or {}, "html"), "text/html", f"{stem}.html"
    if rec.modality == "image":
        return image_html(rec), "text/html", f"{stem}.html"
    if rec.modality == "crossmodal":
        return crossmodal_html(rec), "text/html", f"{stem}.html"
    return video_html(rec), "text/html", f"{stem}.html"
