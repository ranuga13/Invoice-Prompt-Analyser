from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import streamlit as st
from dotenv import load_dotenv
from PIL import Image


ROOT = Path(__file__).resolve().parent
from src.convert import InvoiceConversionError, invoice_to_base64
from src.extract import (
    InvalidJSONResponseError,
    extract_json_from_response,
    get_provider_adapter,
    get_provider_name_for_model,
    load_model_registry,
)


OPENAI_PROMPT_PATH = ROOT / "prompts" / "openai.txt"
GEMINI_PROMPT_PATH = ROOT / "prompts" / "gemini.txt"
RESULTS_DIR = ROOT / "results"
ENV_PATH = ROOT / ".env"
TMP_DIR = ROOT / ".tmp_uploads"

CORE_FIELDS = [
    "vendorName",
    "vendorAddress",
    "vendorTaxId",
    "invoiceNumber",
    "invoiceDate",
    "dueDate",
    "currency",
    "subtotal",
    "taxAmount",
    "totalAmount",
    "overallConfidence",
]

HEADER_FIELDS = [
    "vendorName",
    "vendorAddress",
    "vendorTaxId",
    "invoiceNumber",
    "invoiceDate",
    "dueDate",
    "currency",
    "subtotal",
    "taxAmount",
    "totalAmount",
    "overallConfidence",
    "extractionNotes",
]


load_dotenv(ENV_PATH)


@st.cache_data
def load_registry() -> dict[str, Any]:
    return load_model_registry()


@st.cache_data
def read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def pick_prompt(mode: str, provider: str, shared: str, openai_prompt: str, gemini_prompt: str) -> str:
    if mode == "shared":
        return shared
    if mode == "provider":
        return openai_prompt if provider == "openai" else gemini_prompt
    return read_text(str(OPENAI_PROMPT_PATH if provider == "openai" else GEMINI_PROMPT_PATH))


def save_uploaded_file(uploaded_file: Any) -> Path:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix.lower() or ".pdf"
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{suffix}"
    out_path = TMP_DIR / filename
    out_path.write_bytes(uploaded_file.getvalue())
    return out_path


def save_result(model_id: str, source_name: str, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    source_stem = Path(source_name).stem
    output = RESULTS_DIR / f"{timestamp}_{model_id}_{source_stem}.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def build_export_filename(model_id: str, source_name: str) -> str:
    source_stem = Path(source_name).stem
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{timestamp}_{model_id}_{source_stem}.json"


def preview_invoice(invoice_path: Path) -> None:
    suffix = invoice_path.suffix.lower()
    if suffix == ".pdf":
        pdf = pdfium.PdfDocument(str(invoice_path))
        if len(pdf) == 0:
            st.warning("PDF has no pages.")
            return
        page = pdf[0]
        image = page.render(scale=1.8).to_pil()
        st.image(image, caption=invoice_path.name, use_container_width=True)
        return

    with Image.open(invoice_path) as image:
        st.image(image, caption=invoice_path.name, use_container_width=True)


def flatten(value: Any, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            out.update(flatten(child, new_prefix))
        return out

    if isinstance(value, list):
        for idx, child in enumerate(value):
            new_prefix = f"{prefix}[{idx}]"
            out.update(flatten(child, new_prefix))
        if not value and prefix:
            out[prefix] = "[]"
        return out

    if value is None:
        out[prefix] = "null"
    elif isinstance(value, (dict, list)):
        out[prefix] = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        out[prefix] = str(value)
    return out


def compare_expected(expected: dict[str, Any], actual: dict[str, Any]) -> tuple[list[dict[str, Any]], int, int, float]:
    exp_flat = flatten(expected)
    act_flat = flatten(actual)
    fields = sorted(set(exp_flat.keys()) | set(act_flat.keys()))

    rows: list[dict[str, Any]] = []
    matched = 0
    for field in fields:
        exp_val = exp_flat.get(field, "<missing>")
        act_val = act_flat.get(field, "<missing>")
        ok = exp_val == act_val
        if ok:
            matched += 1
        rows.append(
            {
                "field": field,
                "expected": exp_val,
                "extracted": act_val,
                "match": "YES" if ok else "NO",
            }
        )

    total = len(fields)
    pct = (matched / total * 100.0) if total else 0.0
    return rows, matched, total, pct


def maybe_save_env_keys(openai_key: str, gemini_key: str) -> None:
    existing: dict[str, str] = {}
    original_lines: list[str] = []

    if ENV_PATH.exists():
        original_lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
        for line in original_lines:
            if not line or line.strip().startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            existing[key.strip()] = value

    if openai_key:
        existing["OPENAI_API_KEY"] = openai_key
    if gemini_key:
        existing["GEMINI_API_KEY"] = gemini_key

    used_keys = set()
    output_lines: list[str] = []

    for line in original_lines:
        if not line or line.strip().startswith("#") or "=" not in line:
            output_lines.append(line)
            continue

        key, _ = line.split("=", 1)
        clean_key = key.strip()
        if clean_key in existing:
            output_lines.append(f"{clean_key}={existing[clean_key]}")
            used_keys.add(clean_key)
        else:
            output_lines.append(line)

    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        if key in existing and key not in used_keys:
            output_lines.append(f"{key}={existing[key]}")

    ENV_PATH.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def build_comparison_table(results: dict[str, dict[str, Any] | None]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in CORE_FIELDS:
        row: dict[str, Any] = {"field": field}
        values = []
        for model_id, payload in results.items():
            if payload is None:
                value = "FAILED"
            else:
                raw_value = payload.get(field)
                value = "null" if raw_value is None else str(raw_value)
            values.append(value)
            row[model_id] = value

        non_failed = [v for v in values if v != "FAILED"]
        row["all_agree"] = "YES" if non_failed and len(set(non_failed)) == 1 else "NO"
        rows.append(row)

    return rows


def header_rows(payload: dict[str, Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for field in HEADER_FIELDS:
        value = payload.get(field)
        rows.append({"field": field, "value": "null" if value is None else str(value)})
    return rows


def line_item_rows(payload: dict[str, Any]) -> list[dict[str, str]]:
    line_items = payload.get("lineItems") or []
    rows: list[dict[str, str]] = []
    for idx, item in enumerate(line_items, start=1):
        rows.append(
            {
                "#": str(idx),
                "description": str(item.get("description", "")),
                "quantity": str(item.get("quantity", "")),
                "unitPrice": str(item.get("unitPrice", "")),
                "total": str(item.get("total", "")),
            }
        )
    return rows


def main() -> None:
    st.set_page_config(page_title="Invoice Extraction UI", layout="wide")
    st.title("Invoice Extraction Prompt Tester")

    if "run_data" not in st.session_state:
        st.session_state["run_data"] = None
    if "saved_paths" not in st.session_state:
        st.session_state["saved_paths"] = {}

    registry = load_registry()
    model_ids = list(registry.keys())

    st.sidebar.header("Configuration")

    run_all = st.sidebar.checkbox("Run all models", value=False)
    default_models = model_ids if run_all else [model_ids[0]] if model_ids else []
    selected_models = st.sidebar.multiselect(
        "Models",
        options=model_ids,
        default=default_models,
        format_func=lambda m: f"{m} ({registry[m].provider})",
        disabled=run_all,
    )
    if run_all:
        selected_models = model_ids

    prompt_mode = st.sidebar.radio(
        "Prompt mode",
        options=["defaults", "shared", "provider"],
        format_func=lambda x: {
            "defaults": "Use prompt files (openai.txt and gemini.txt)",
            "shared": "Use one shared prompt for all models",
            "provider": "Use custom prompt per provider",
        }[x],
    )

    default_openai_prompt = read_text(str(OPENAI_PROMPT_PATH)) if OPENAI_PROMPT_PATH.exists() else ""
    default_gemini_prompt = read_text(str(GEMINI_PROMPT_PATH)) if GEMINI_PROMPT_PATH.exists() else ""

    shared_prompt = st.sidebar.text_area(
        "Shared prompt",
        value=default_openai_prompt,
        height=220,
        disabled=prompt_mode != "shared",
    )
    custom_openai_prompt = st.sidebar.text_area(
        "OpenAI prompt",
        value=default_openai_prompt,
        height=220,
        disabled=prompt_mode != "provider",
    )
    custom_gemini_prompt = st.sidebar.text_area(
        "Gemini prompt",
        value=default_gemini_prompt,
        height=220,
        disabled=prompt_mode != "provider",
    )

    st.sidebar.subheader("API Keys")
    openai_key = st.sidebar.text_input("OPENAI_API_KEY", type="password")
    gemini_key = st.sidebar.text_input("GEMINI_API_KEY", type="password")
    persist_keys = st.sidebar.checkbox("Save entered API keys to .env", value=False)

    uploaded_invoice = st.file_uploader(
        "Upload invoice (PDF or image)",
        type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
    )
    uploaded_expected = st.file_uploader("Optional expected JSON", type=["json"])

    run_clicked = st.button("Run Extraction", type="primary", use_container_width=True)

    if run_clicked:
        if not selected_models:
            st.error("Select at least one model.")
            return

        if uploaded_invoice is None:
            st.error("Upload an invoice file first.")
            return

        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key
        if gemini_key:
            os.environ["GEMINI_API_KEY"] = gemini_key
        if persist_keys and (openai_key or gemini_key):
            maybe_save_env_keys(openai_key=openai_key, gemini_key=gemini_key)
            st.success("Saved API key values to .env")

        invoice_path = save_uploaded_file(uploaded_invoice)
        expected_payload: dict[str, Any] | None = None
        if uploaded_expected is not None:
            try:
                expected_payload = json.loads(uploaded_expected.getvalue().decode("utf-8"))
            except Exception as exc:
                st.error(f"Expected JSON is invalid: {exc}")
                return

        try:
            image_base64, mime_type = invoice_to_base64(invoice_path)
        except InvoiceConversionError as exc:
            st.error(f"Failed to convert invoice: {exc}")
            return

        results: dict[str, dict[str, Any] | None] = {}
        errors: dict[str, str] = {}

        with st.spinner("Running extraction..."):
            for model_id in selected_models:
                provider_name = get_provider_name_for_model(model_id, registry)
                system_prompt = pick_prompt(
                    mode=prompt_mode,
                    provider=provider_name,
                    shared=shared_prompt,
                    openai_prompt=custom_openai_prompt,
                    gemini_prompt=custom_gemini_prompt,
                )

                try:
                    provider = get_provider_adapter(provider_name)
                    raw = provider.extract(
                        image_base64=image_base64,
                        mime_type=mime_type,
                        system_prompt=system_prompt,
                        model_id=model_id,
                    )
                    parsed = extract_json_from_response(raw_response=raw, model_id=model_id)
                    results[model_id] = parsed

                except InvalidJSONResponseError as exc:
                    results[model_id] = None
                    errors[model_id] = (
                        f"Model returned non-JSON output after cleanup.\n\nRaw response:\n{exc.raw_response}"
                    )
                except Exception as exc:
                    results[model_id] = None
                    errors[model_id] = str(exc)

        st.session_state["run_data"] = {
            "invoice_path": str(invoice_path),
            "invoice_name": uploaded_invoice.name,
            "selected_models": selected_models,
            "results": results,
            "errors": errors,
            "expected_payload": expected_payload,
        }
        st.session_state["saved_paths"] = {}

    run_data = st.session_state.get("run_data")
    if run_data is None:
        st.info("Upload an invoice, configure settings, then click Run Extraction.")
        return

    invoice_path = Path(run_data["invoice_path"])
    selected_models = run_data["selected_models"]
    results = run_data["results"]
    errors = run_data["errors"]
    expected_payload = run_data["expected_payload"]

    st.subheader("Model Runs")
    tabs = st.tabs(selected_models)
    for idx, model_id in enumerate(selected_models):
        with tabs[idx]:
            left, right = st.columns(2)
            with left:
                st.markdown("### Invoice")
                preview_invoice(invoice_path)

            with right:
                st.markdown(f"### Extracted Fields: {model_id}")
                if model_id in errors:
                    st.error(errors[model_id])
                else:
                    payload = results[model_id]
                    st.markdown("#### Header Info")
                    st.dataframe(header_rows(payload), use_container_width=True, hide_index=True)

                    st.markdown("#### Line Info")
                    line_rows = line_item_rows(payload)
                    if line_rows:
                        st.dataframe(line_rows, use_container_width=True, hide_index=True)
                    else:
                        st.info("No line items returned.")

                    if st.button(f"Save {model_id} result to results/", key=f"save-{model_id}", use_container_width=True):
                        out_path = save_result(model_id=model_id, source_name=run_data["invoice_name"], payload=payload)
                        st.session_state["saved_paths"][model_id] = str(out_path)

                    if model_id in st.session_state["saved_paths"]:
                        st.success(f"Saved: {st.session_state['saved_paths'][model_id]}")

                    st.download_button(
                        label=f"Download {model_id} JSON",
                        data=json.dumps(payload, indent=2, ensure_ascii=False),
                        file_name=build_export_filename(model_id=model_id, source_name=run_data["invoice_name"]),
                        mime="application/json",
                        key=f"download-{model_id}",
                        use_container_width=True,
                    )

            st.markdown("### Raw JSON")
            if model_id in errors:
                st.info("No JSON to display for failed run.")
            else:
                st.json(results[model_id])

    st.subheader("Cross-Model Field Comparison")
    comparison_rows = build_comparison_table(results)
    st.download_button(
        label="Download comparison JSON",
        data=json.dumps(comparison_rows, indent=2, ensure_ascii=False),
        file_name=f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_comparison.json",
        mime="application/json",
        key="download-comparison",
    )
    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)

    if expected_payload is not None:
        st.subheader("Expected vs Extracted")
        for model_id in selected_models:
            payload = results.get(model_id)
            if payload is None:
                st.error(f"{model_id}: FAILED (no extracted payload)")
                continue

            rows, matched, total, pct = compare_expected(expected_payload, payload)
            st.markdown(f"#### {model_id} Accuracy: {matched}/{total} ({pct:.2f}%)")
            st.dataframe(rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
