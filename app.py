from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pymupdf
import streamlit as st

# -----------------------------------------------------------------------------
# InvoiceIQ Streamlit UI
# Run from the InvoiceIQ project root: streamlit run app.py
# Uses the existing extraction/ and ai/ modules; does not replace them.
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="InvoiceIQ | Invoice Intelligence",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp, [data-testid="stAppViewContainer"] {
        background: #0b1020;
        color: #f1f5f9;
      }
      [data-testid="stHeader"] {
        background: rgba(11, 16, 32, .96);
        color: #f1f5f9;
      }
      [data-testid="stSidebar"] {
        background: #111a2e;
        border-right: 1px solid #293650;
      }
      [data-testid="stSidebar"] * { color: #e5edf8; }
      .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1500px;
      }
      .hero {
        padding: 1.4rem 1.6rem;
        border: 1px solid #344563;
        border-radius: 18px;
        background: linear-gradient(115deg, #1b2942 0%, #151f33 58%, #1b2b43 100%);
        color: #f8fafc;
      }
      .hero h1 { color: #ffffff !important; margin: .35rem 0 .25rem; font-size: 2.05rem; letter-spacing: -.04em; }
      .eyebrow { color: #a9c7f5 !important; font-size: .75rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 700; }
      .muted, .small-note { color: #c0ccdc !important; }
      .small-note { font-size: .88rem; }
      .metric-card {
        border: 1px solid #344563;
        border-radius: 14px;
        padding: 1rem 1.05rem;
        background: #17243a;
      }
      .metric-label { color: #c0ccdc !important; font-size: .78rem; }
      .metric-value { color: #ffffff !important; font-size: 1.55rem; font-weight: 750; margin-top: .2rem; }
      .section-title { color: #f8fafc; font-size: 1.12rem; font-weight: 700; margin: .35rem 0 .8rem; }

      /* Make Streamlit's native text readable against the dark surfaces. */
      html, body, [class*="st-"], p, label, span, li, small,
      [data-testid="stMarkdownContainer"] { color: #e5edf8; }
      h1, h2, h3, h4, h5, h6 { color: #f8fafc !important; }
      [data-testid="stCaptionContainer"] { color: #b8c5d8 !important; }
      [data-testid="stAlert"] { border-radius: 12px; }

      /* Inputs and selectors */
      [data-baseweb="input"] > div,
      [data-baseweb="textarea"] > div,
      [data-baseweb="select"] > div,
      [data-testid="stFileUploader"] section {
        background: #17243a !important;
        border-color: #526581 !important;
        color: #f8fafc !important;
      }
      input, textarea { color: #f8fafc !important; -webkit-text-fill-color: #f8fafc !important; }
      [data-baseweb="select"] *, [role="listbox"] *, [role="option"] {
        color: #f8fafc !important;
      }
      [data-testid="stFileUploader"] { border: 1px dashed #7186a5; border-radius: 14px; padding: .4rem; }
      [data-testid="stFileUploader"] button { color: #ffffff !important; }

      /* Buttons */
      .stButton button, .stDownloadButton button {
        background: #2563eb !important;
        border: 1px solid #4f83f1 !important;
        color: #ffffff !important;
        border-radius: 10px;
        font-weight: 650;
      }
      .stButton button:hover, .stDownloadButton button:hover {
        background: #1d4ed8 !important;
        border-color: #93b4ff !important;
      }
      .stButton button:disabled { background: #334155 !important; color: #cbd5e1 !important; }

      /* Tabs, expanders and separators */
      [data-baseweb="tab-list"] { gap: .35rem; }
      [data-baseweb="tab"] { color: #cbd5e1 !important; }
      [aria-selected="true"][data-baseweb="tab"] { color: #93c5fd !important; }
      [data-testid="stExpander"] { border: 1px solid #344563; border-radius: 10px; background: #111a2e; }
      hr { border-color: #344563 !important; }

      /* Dataframes and tables use the app's dark palette; config.toml below
         sets the actual dataframe canvas colors as well. */
      [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid #344563;
        border-radius: 10px;
        overflow: hidden;
      }
      [data-testid="stJson"] { background: #111a2e; border: 1px solid #344563; border-radius: 10px; }
      code, pre { color: #e2e8f0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)



def json_safe(value: Any):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "as_tuple") and value.__class__.__name__ == "Decimal":
        return str(value)
    return value


def merge_metadata(page_metadata: list[dict]) -> dict:
    fields = [
        "clinic_name", "invoice_number", "invoice_date", "client_name",
        "client_id", "pet_name", "patient_id",
    ]
    merged = {}
    for field in fields:
        merged[field] = next(
            (item.get(field) for item in page_metadata if item.get(field) not in (None, "", [], {})),
            None,
        )
    pets = []
    for item in page_metadata:
        for pet in item.get("pets", []) or []:
            if pet and str(pet).casefold() not in {str(x).casefold() for x in pets}:
                pets.append(pet)
    merged["pets"] = pets
    return merged


def resolve_selection(selection: dict, evidence_index: dict, resolver):
    resolved = {"metadata": {}, "line_items": []}
    metadata = selection.get("metadata", {}) if isinstance(selection, dict) else {}
    for field, ids in metadata.items():
        resolved["metadata"][field] = resolver(ids, evidence_index)
    for item in selection.get("line_items", []) if isinstance(selection, dict) else []:
        resolved_item = {}
        for field, ids in item.items():
            resolved_item[field] = resolver(ids, evidence_index)
        resolved["line_items"].append(resolved_item)
    return resolved


@st.cache_resource(show_spinner="Initializing RapidOCR on CPU...")
def load_rapidocr():
    from rapidocr import RapidOCR
    return RapidOCR()


@st.cache_resource(show_spinner="Loading NuExtract model on CPU (one-time load)...")
def load_nuextract(n_ctx: int, n_threads: int, max_tokens: int):
    from ai.nuextract_client import NuExtractClient
    return NuExtractClient(n_ctx=n_ctx, n_threads=n_threads, max_tokens=max_tokens)


def rapidocr_words(engine, image: np.ndarray) -> list[dict]:
    result = engine(image)
    if hasattr(result, "txts"):
        texts = result.txts if result.txts is not None else []
        boxes = result.boxes if result.boxes is not None else []
        scores = result.scores if result.scores is not None else []
    elif isinstance(result, tuple):
        raw = result[0] if result else None
        texts, boxes, scores = [], [], []
        if raw is not None:
            for item in raw:
                boxes.append(item[0])
                texts.append(item[1])
                scores.append(item[2])
    else:
        texts, boxes, scores = [], [], []

    words = []
    for i, detected_text in enumerate(texts):
        try:
            confidence = float(scores[i]) if i < len(scores) and scores[i] is not None else None
        except (TypeError, ValueError):
            confidence = None
        try:
            box = np.asarray(boxes[i], dtype=float).tolist() if i < len(boxes) and boxes[i] is not None else None
        except (TypeError, ValueError):
            box = None
        words.append({"text": str(detected_text), "confidence": confidence, "box": box})
    return words


def run_invoice(upload, use_llm: bool, dpi: int, engine, modules: dict, llm_client=None) -> dict:
    started = time.perf_counter()
    timings = {
        "render_and_rapidocr_seconds": 0.0,
        "row_reconstruction_seconds": 0.0,
        "metadata_extraction_seconds": 0.0,
        "line_items_and_pet_context_seconds": 0.0,
        "evidence_index_seconds": 0.0,
        "nuextract_inference_seconds": 0.0,
        "evidence_validation_and_resolution_seconds": 0.0,
    }
    page_results = []
    page_metadata = []
    all_line_items = []
    errors = []

    data = upload.getvalue()
    doc = pymupdf.open(stream=data, filetype="pdf")
    page_count = len(doc)

    try:
        for page_number, page in enumerate(doc, start=1):
            page_start = time.perf_counter()
            # 1. Render and OCR (single pass; no orientation classifier)
            t = time.perf_counter()
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            words = rapidocr_words(engine, image)
            ocr_time = time.perf_counter() - t
            timings["render_and_rapidocr_seconds"] += ocr_time
            if not words:
                errors.append({"page_number": page_number, "stage": "ocr", "error": "No text regions detected"})
                page_results.append({"page_number": page_number, "ocr_word_count": 0, "error": "No text regions detected", "timings": {"render_and_rapidocr_seconds": round(ocr_time, 3)}})
                continue

            # 2. Reconstruct rows
            t = time.perf_counter()
            rows = modules["reconstruct_rows"](words)
            row_time = time.perf_counter() - t
            timings["row_reconstruction_seconds"] += row_time

            # 3. Metadata extraction
            t = time.perf_counter()
            metadata = modules["extract_metadata"](rows)
            page_metadata.append(metadata)
            metadata_time = time.perf_counter() - t
            timings["metadata_extraction_seconds"] += metadata_time

            # 4. Line items and pet context
            t = time.perf_counter()
            line_items = modules["extract_line_items"](rows)
            pet_context = modules["extract_pet_context"](rows, line_items)
            line_time = time.perf_counter() - t
            timings["line_items_and_pet_context_seconds"] += line_time
            all_line_items.extend(line_items)

            # 5. Evidence index
            t = time.perf_counter()
            evidence_index = modules["build_evidence_index"](rows, page_number=page_number)
            evidence_time = time.perf_counter() - t
            timings["evidence_index_seconds"] += evidence_time

            raw_selection = None
            validated = None
            resolved = None
            llm_error = None
            validation_time = 0.0
            inference_time = 0.0

            # 6-7. Optional NuExtract evidence selection and validation
            if use_llm and llm_client is not None:
                t = time.perf_counter()
                try:
                    raw_selection = llm_client.extract_evidence_ids(evidence_index)
                except Exception as exc:
                    llm_error = f"{type(exc).__name__}: {exc}"
                    errors.append({"page_number": page_number, "stage": "nuextract", "error": llm_error})
                inference_time = time.perf_counter() - t
                timings["nuextract_inference_seconds"] += inference_time

                t = time.perf_counter()
                if raw_selection is not None:
                    try:
                        validated = modules["validate_evidence_selection"](raw_selection, evidence_index)
                        resolved = resolve_selection(validated, evidence_index, modules["resolve_evidence_ids"])
                    except Exception as exc:
                        errors.append({"page_number": page_number, "stage": "validation", "error": f"{type(exc).__name__}: {exc}"})
                validation_time = time.perf_counter() - t
                timings["evidence_validation_and_resolution_seconds"] += validation_time

            page_results.append({
                "page_number": page_number,
                "ocr_word_count": len(words),
                "reconstructed_rows": rows,
                "deterministic_metadata": metadata,
                "pet_context": pet_context,
                "deterministic_line_items": line_items,
                "evidence_index": evidence_index,
                "raw_nuextract_selection": raw_selection,
                "validated_evidence_selection": validated,
                "resolved_evidence": resolved,
                "nuextract_error": llm_error,
                "timings": {
                    "render_and_rapidocr_seconds": round(ocr_time, 3),
                    "row_reconstruction_seconds": round(row_time, 3),
                    "metadata_extraction_seconds": round(metadata_time, 3),
                    "line_items_and_pet_context_seconds": round(line_time, 3),
                    "evidence_index_seconds": round(evidence_time, 3),
                    "nuextract_inference_seconds": round(inference_time, 3),
                    "evidence_validation_and_resolution_seconds": round(validation_time, 3),
                    "page_total_seconds": round(time.perf_counter() - page_start, 3),
                },
            })
    finally:
        doc.close()

    timings["total_invoice_seconds"] = round(time.perf_counter() - started, 3)
    timings = {k: round(v, 3) for k, v in timings.items()}
    return {
        "input_file": upload.name,
        "page_count": page_count,
        "metadata": merge_metadata(page_metadata),
        "line_items": all_line_items,
        "pages": page_results,
        "timings": timings,
        "errors": errors,
        "human_review_required": True,
        "ocr_engine": "RapidOCR CPU, single pass; orientation correction disabled",
        "llm_enabled": use_llm,
    }


def metric(label: str, value: str):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# Header
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">CPU-first document intelligence</div>
      <h1>🧾 InvoiceIQ</h1>
      <div class="muted">Extract invoice metadata and billed line items, validate OCR evidence, and measure every processing stage.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.markdown("## Processing settings")
    use_llm = st.toggle("Enable NuExtract evidence selection", value=True)
    dpi = st.select_slider("PDF render resolution", options=[150, 180, 200, 220, 250], value=200)
    n_ctx = st.selectbox("NuExtract context size", [2048, 4096, 8192], index=1, disabled=not use_llm)
    default_threads = max(1, min(6, os.cpu_count() or 1))
    n_threads = st.slider("CPU threads", min_value=1, max_value=max(1, min(16, os.cpu_count() or 1)), value=default_threads, disabled=not use_llm)
    max_tokens = st.select_slider("NuExtract max tokens", options=[1000, 1500, 2000, 2500], value=2000, disabled=not use_llm)
    st.divider()
    st.caption(f"Project root: `{PROJECT_ROOT}`")
    st.caption(f"Python: `{sys.executable}`")
    st.caption("Orientation correction is disabled in this baseline demo. Upload upright invoices.")

# Dependency / project checks
required_files = [
    PROJECT_ROOT / "extraction" / "row_reconstructor.py",
    PROJECT_ROOT / "extraction" / "metadata_extractor.py",
    PROJECT_ROOT / "extraction" / "line_item_extractor.py",
    PROJECT_ROOT / "ai" / "evidence_mapper.py",
]
missing = [str(p.relative_to(PROJECT_ROOT)) for p in required_files if not p.exists()]
if missing:
    st.error("Some InvoiceIQ modules are missing from the project root: " + ", ".join(missing))
    st.stop()

st.markdown("### Upload invoices")
st.markdown('<div class="small-note">Upload one or more PDF invoices. You can process up to 5 invoices in one run.</div>', unsafe_allow_html=True)
uploads = st.file_uploader("Choose invoice PDF files", type=["pdf"], accept_multiple_files=True, help="Select up to five PDF invoices.")
if uploads and len(uploads) > 5:
    st.warning("Only the first five uploaded PDFs will be processed.")
    uploads = uploads[:5]

run_clicked = st.button("▶  Process invoices", type="primary", disabled=not uploads, use_container_width=False)

if run_clicked and uploads:
    try:
        with st.spinner("Importing InvoiceIQ extraction modules..."):
            from extraction.row_reconstructor import reconstruct_rows
            from extraction.metadata_extractor import extract_metadata, extract_pet_context
            from extraction.line_item_extractor import extract_line_items
            from ai.evidence_mapper import build_evidence_index, resolve_evidence_ids, validate_evidence_selection
            modules = {
                "reconstruct_rows": reconstruct_rows,
                "extract_metadata": extract_metadata,
                "extract_pet_context": extract_pet_context,
                "extract_line_items": extract_line_items,
                "build_evidence_index": build_evidence_index,
                "resolve_evidence_ids": resolve_evidence_ids,
                "validate_evidence_selection": validate_evidence_selection,
            }
        engine = load_rapidocr()
        llm_client = None
        if use_llm:
            model_path = PROJECT_ROOT / "models" / "NuExtract-v1.5-Q4_K_M.gguf"
            if not model_path.exists():
                st.error(f"NuExtract model not found: `{model_path}`. Add the GGUF file or disable NuExtract in the sidebar.")
                st.stop()
            llm_client = load_nuextract(n_ctx, n_threads, max_tokens)

        results = []
        progress = st.progress(0, text="Starting invoice processing...")
        status = st.empty()
        batch_start = time.perf_counter()
        for index, upload in enumerate(uploads, start=1):
            status.info(f"Processing {index}/{len(uploads)}: {upload.name}")
            result = run_invoice(upload, use_llm, dpi, engine, modules, llm_client)
            results.append(result)
            progress.progress(index / len(uploads), text=f"Completed {index}/{len(uploads)} invoices")
        batch_seconds = time.perf_counter() - batch_start
        progress.empty()
        status.success(f"Finished processing {len(results)} invoice(s) in {batch_seconds:.2f} seconds.")

        payload = {
            "project": "InvoiceIQ",
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "python_executable": sys.executable,
            "invoice_count": len(results),
            "batch_processing_seconds": round(batch_seconds, 3),
            "ocr_engine": "RapidOCR CPU, single pass",
            "llm": "NuExtract-v1.5-Q4_K_M.gguf" if use_llm else None,
            "invoices": results,
        }
        st.session_state["invoiceiq_results"] = json_safe(payload)
        st.session_state["invoiceiq_batch_seconds"] = batch_seconds
    except Exception as exc:
        st.exception(exc)

# Results area
payload = st.session_state.get("invoiceiq_results")
if payload:
    results = payload["invoices"]
    total_items = sum(len(x.get("line_items", [])) for x in results)
    total_errors = sum(len(x.get("errors", [])) for x in results)
    total_pages = sum(x.get("page_count", 0) for x in results)

    st.divider()
    st.markdown("## Processing overview")
    cols = st.columns(4)
    with cols[0]: metric("INVOICES PROCESSED", str(len(results)))
    with cols[1]: metric("TOTAL PAGES", str(total_pages))
    with cols[2]: metric("BILLED LINE ITEMS", str(total_items))
    with cols[3]: metric("PROCESSING ERRORS", str(total_errors))

    summary_rows = []
    for item in results:
        meta, timing = item.get("metadata", {}), item.get("timings", {})
        summary_rows.append({
            "Invoice": item.get("input_file"),
            "Pages": item.get("page_count"),
            "Invoice number": meta.get("invoice_number"),
            "Invoice date": meta.get("invoice_date"),
            "Client": meta.get("client_name"),
            "Pet": meta.get("pet_name"),
            "Line items": len(item.get("line_items", [])),
            "OCR (s)": timing.get("render_and_rapidocr_seconds"),
            "NuExtract (s)": timing.get("nuextract_inference_seconds"),
            "Total (s)": timing.get("total_invoice_seconds"),
            "Errors": len(item.get("errors", [])),
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("## Invoice details")
    selected_name = st.selectbox("Choose an invoice", [x["input_file"] for x in results])
    selected = next(x for x in results if x["input_file"] == selected_name)
    tab_overview, tab_items, tab_evidence, tab_timing, tab_json = st.tabs(
        ["Extracted fields", "Line items", "Evidence & OCR", "Timing", "Structured JSON"]
    )
    with tab_overview:
        meta = selected.get("metadata", {})
        field_cols = st.columns(3)
        for i, (field, value) in enumerate(meta.items()):
            with field_cols[i % 3]:
                st.markdown(f"**{field.replace('_', ' ').title()}**")
                st.write(value if value not in (None, "") else "—")
        if selected.get("errors"):
            st.warning("Some stages reported errors. Review the details below.")
            st.json(selected["errors"])
        st.caption("All extracted fields require human verification before downstream use.")
    with tab_items:
        items = selected.get("line_items", [])
        if items:
            st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
        else:
            st.info("No billed line items were detected for this invoice.")
    with tab_evidence:
        pages = selected.get("pages", [])
        if not pages:
            st.info("No page diagnostics available.")
        else:
            page_labels = [f"Page {p.get('page_number')}" for p in pages]
            page_choice = st.selectbox("Evidence page", page_labels, key="evidence_page_choice")
            page = pages[page_labels.index(page_choice)]
            st.write(f"OCR text regions: **{page.get('ocr_word_count', 0)}** · Reconstructed rows: **{len(page.get('reconstructed_rows', []))}** · Evidence IDs: **{len(page.get('evidence_index', {}))}**")
            if page.get("validated_evidence_selection") is not None:
                st.markdown("**Validated NuExtract evidence selection**")
                st.json(page["validated_evidence_selection"])
                with st.expander("Resolved evidence (original OCR text + coordinates)"):
                    st.json(page.get("resolved_evidence"))
            elif selected.get("llm_enabled"):
                st.info(page.get("nuextract_error") or "No validated evidence selection available for this page.")
            with st.expander("Reconstructed OCR rows"):
                row_table = [{"row": r.get("row_number"), "text": r.get("text"), "tokens": len(r.get("items", []))} for r in page.get("reconstructed_rows", [])]
                st.dataframe(pd.DataFrame(row_table), use_container_width=True, hide_index=True)
            with st.expander("Evidence index"):
                evidence_rows = []
                for eid, ev in page.get("evidence_index", {}).items():
                    evidence_rows.append({"Evidence ID": eid, "Text": ev.get("text"), "Row": ev.get("row_number"), "Token": ev.get("token_number"), "Confidence": ev.get("confidence")})
                st.dataframe(pd.DataFrame(evidence_rows), use_container_width=True, hide_index=True)
    with tab_timing:
        timing = selected.get("timings", {})
        timing_df = pd.DataFrame([{"Stage": k.replace("_", " ").title(), "Seconds": v} for k, v in timing.items() if k.endswith("seconds")])
        st.dataframe(timing_df, use_container_width=True, hide_index=True)
        if not timing_df.empty:
            st.bar_chart(timing_df.set_index("Stage"))
    with tab_json:
        invoice_json = json.dumps(selected, indent=2, ensure_ascii=False)
        st.code(invoice_json, language="json")
        st.download_button("Download this invoice JSON", invoice_json, file_name=f"{Path(selected_name).stem}_structured.json", mime="application/json")

    consolidated_json = json.dumps(payload, indent=2, ensure_ascii=False)
    st.download_button(
        "Download all invoice results (JSON)",
        consolidated_json,
        file_name="five_invoices_structured.json",
        mime="application/json",
        type="primary",
    )
    st.caption("InvoiceIQ is a prototype extraction workflow. Review OCR evidence and extracted values before using the output operationally.")
else:
    st.markdown("### How it works")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("**01 · OCR**\n\nRapidOCR detects text and coordinates.")
    c2.markdown("**02 · Structure**\n\nOCR regions are grouped into visual rows.")
    c3.markdown("**03 · Extract**\n\nMetadata and billed line items are extracted.")
    c4.markdown("**04 · Validate**\n\nNuExtract selects evidence IDs; Python validates them.")
    st.info("Upload up to five invoice PDFs, choose whether to run NuExtract, and click Process invoices.")
