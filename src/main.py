from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import click
from dotenv import load_dotenv
from rich.table import Table

from compare import compare_dicts, load_expected_json, print_multi_model_diff, print_single_model_diff
from convert import InvoiceConversionError, invoice_to_base64
from display import (
    console,
    print_batch_summary,
    print_error,
    print_model_failure,
    print_model_result_panel,
    print_models_table,
    print_multi_model_comparison,
    print_saved_file,
    print_warning,
)
from extract import (
    InvalidJSONResponseError,
    InvalidModelError,
    extract_json_from_response,
    get_provider_adapter,
    get_provider_name_for_model,
    load_model_registry,
    resolve_model_ids,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENAI_PROMPT_PATH = PROJECT_ROOT / "prompts" / "openai.txt"
GEMINI_PROMPT_PATH = PROJECT_ROOT / "prompts" / "gemini.txt"
RESULTS_DIR = PROJECT_ROOT / "results"

load_dotenv(PROJECT_ROOT / ".env")


def load_prompt(prompt_path: Path) -> str:
    return prompt_path.read_text(encoding="utf-8")


def _default_prompt_path_for_provider(provider_name: str) -> Path:
    if provider_name == "openai":
        return OPENAI_PROMPT_PATH
    if provider_name == "gemini":
        return GEMINI_PROMPT_PATH
    raise RuntimeError(f"No default prompt path configured for provider: {provider_name}")


def load_prompt_map(prompt_map_path: Path | None) -> dict[str, Any] | None:
    if prompt_map_path is None:
        return None

    payload = json.loads(prompt_map_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("Prompt map must be a JSON object.")

    for key in ("providers", "models"):
        block = payload.get(key)
        if block is not None and not isinstance(block, dict):
            raise RuntimeError(f"Prompt map '{key}' must be an object.")

    return payload


def _resolve_prompt_path(path_value: str, prompt_map_path: Path) -> Path:
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return (prompt_map_path.parent / candidate).resolve()


def pick_system_prompt(
    model_id: str,
    provider_name: str,
    prompt_override: Path | None,
    prompt_map: dict[str, Any] | None,
    prompt_map_path: Path | None,
    prompt_cache: dict[Path, str],
) -> str:
    def read_cached(path: Path) -> str:
        resolved = path.resolve()
        if resolved not in prompt_cache:
            prompt_cache[resolved] = load_prompt(resolved)
        return prompt_cache[resolved]

    if prompt_override is not None:
        return read_cached(prompt_override)

    if prompt_map is not None and prompt_map_path is not None:
        models_block = prompt_map.get("models", {}) or {}
        providers_block = prompt_map.get("providers", {}) or {}

        mapped_value = (
            models_block.get(model_id)
            or providers_block.get(provider_name)
            or prompt_map.get("default")
        )

        if mapped_value is not None:
            if not isinstance(mapped_value, str):
                raise RuntimeError("Prompt map values must be file paths as strings.")
            mapped_path = _resolve_prompt_path(mapped_value, prompt_map_path)
            return read_cached(mapped_path)

    return read_cached(_default_prompt_path_for_provider(provider_name))


def save_result(model_id: str, invoice_path: Path, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{timestamp}_{model_id}_{invoice_path.stem}.json"
    out_path = RESULTS_DIR / filename
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def run_extraction_for_models(
    invoice_path: Path,
    model_arg: str,
    prompt_path: Path | None,
    prompt_map_path: Path | None,
    save: bool,
) -> tuple[dict[str, dict[str, Any] | None], dict[str, str], dict[str, str]]:
    if prompt_path is not None and prompt_map_path is not None:
        raise RuntimeError("Use either --prompt or --prompt-map, not both.")

    registry = load_model_registry()
    model_ids = resolve_model_ids(model_arg, registry)
    prompt_map = load_prompt_map(prompt_map_path)
    prompt_cache: dict[Path, str] = {}

    image_base64, mime_type = invoice_to_base64(invoice_path)

    results: dict[str, dict[str, Any] | None] = {}
    providers_by_model: dict[str, str] = {}
    errors_by_model: dict[str, str] = {}

    for model_id in model_ids:
        provider_name = get_provider_name_for_model(model_id, registry)
        providers_by_model[model_id] = provider_name
        system_prompt = pick_system_prompt(
            model_id=model_id,
            provider_name=provider_name,
            prompt_override=prompt_path,
            prompt_map=prompt_map,
            prompt_map_path=prompt_map_path,
            prompt_cache=prompt_cache,
        )

        try:
            provider = get_provider_adapter(provider_name)
            raw = provider.extract(
                image_base64=image_base64,
                mime_type=mime_type,
                system_prompt=system_prompt,
                model_id=model_id,
            )
            parsed = extract_json_from_response(raw, model_id=model_id)
            results[model_id] = parsed
            print_model_result_panel(model_id=model_id, provider_name=provider_name, data=parsed)

            if save:
                output_path = save_result(model_id=model_id, invoice_path=invoice_path, payload=parsed)
                print_saved_file(str(output_path))

        except InvalidJSONResponseError as exc:
            results[model_id] = None
            message = (
                f"Model '{model_id}' returned non-JSON output after cleanup attempt."
                f"\nRaw response:\n{exc.raw_response}"
            )
            errors_by_model[model_id] = message
            print_model_failure(model_id, message)
        except Exception as exc:
            results[model_id] = None
            errors_by_model[model_id] = str(exc)
            print_model_failure(model_id, str(exc))

    return results, providers_by_model, errors_by_model


@click.group()
def cli() -> None:
    """Invoice extraction prompt tester CLI."""


@cli.command("models")
def models_command() -> None:
    registry = load_model_registry()
    print_models_table(registry)


@cli.command("extract")
@click.option("--invoice", "invoice_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--model", "model_arg", type=str, required=True)
@click.option("--prompt", "prompt_path", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--prompt-map", "prompt_map_path", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--save", is_flag=True, default=False)
@click.option("--compare", "compare_path", type=click.Path(path_type=Path), default=None)
def extract_command(
    invoice_path: Path,
    model_arg: str,
    prompt_path: Path | None,
    prompt_map_path: Path | None,
    save: bool,
    compare_path: Path | None,
) -> None:
    try:
        results, _, _ = run_extraction_for_models(
            invoice_path=invoice_path,
            model_arg=model_arg,
            prompt_path=prompt_path,
            prompt_map_path=prompt_map_path,
            save=save,
        )
    except InvalidModelError as exc:
        print_error(str(exc))
        raise click.exceptions.Exit(1)
    except InvoiceConversionError as exc:
        print_error(f"PDF/image conversion failed: {exc}")
        raise click.exceptions.Exit(1)
    except FileNotFoundError as exc:
        print_error(str(exc))
        raise click.exceptions.Exit(1)
    except RuntimeError as exc:
        print_error(str(exc))
        raise click.exceptions.Exit(1)

    successful = {k: v for k, v in results.items() if v is not None}

    if len(results) > 1:
        print_multi_model_comparison(results)

    if compare_path is not None:
        if not compare_path.exists():
            print_warning(f"Compare file not found: {compare_path}")
        else:
            expected = load_expected_json(compare_path)
            if len(results) == 1:
                model_id = next(iter(results.keys()))
                payload = results[model_id]
                if payload is None:
                    print_error(f"Cannot compare failed model '{model_id}'.")
                else:
                    print_single_model_diff(model_id, expected, payload)
            else:
                print_multi_model_diff(expected, results)

    if not successful:
        raise click.exceptions.Exit(1)


@cli.command("batch")
@click.option("--dir", "input_dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--model", "model_arg", type=str, required=True)
@click.option("--prompt", "prompt_path", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--prompt-map", "prompt_map_path", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--save", is_flag=True, default=False)
@click.option("--compare", "compare_dir", type=click.Path(file_okay=False, path_type=Path), default=None)
def batch_command(
    input_dir: Path,
    model_arg: str,
    prompt_path: Path | None,
    prompt_map_path: Path | None,
    save: bool,
    compare_dir: Path | None,
) -> None:
    invoice_files = sorted(
        [
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
        ]
    )

    if not invoice_files:
        print_warning(f"No supported invoice files found in: {input_dir}")
        return

    summary_rows: list[dict[str, Any]] = []
    aggregate_scores: dict[str, list[int]] = {}

    for invoice_path in invoice_files:
        console.rule(f"Processing: {invoice_path.name}")
        try:
            results, _, _ = run_extraction_for_models(
                invoice_path=invoice_path,
                model_arg=model_arg,
                prompt_path=prompt_path,
                prompt_map_path=prompt_map_path,
                save=save,
            )
        except InvalidModelError as exc:
            print_error(str(exc))
            raise click.exceptions.Exit(1)
        except InvoiceConversionError as exc:
            print_error(f"PDF/image conversion failed for {invoice_path.name}: {exc}")
            continue
        except RuntimeError as exc:
            print_error(str(exc))
            raise click.exceptions.Exit(1)

        if len(results) > 1:
            print_multi_model_comparison(results)

        if compare_dir is not None:
            expected_path = compare_dir / f"{invoice_path.stem}.json"
            if not expected_path.exists():
                print_warning(f"Expected JSON not found for {invoice_path.name}: {expected_path}")
            else:
                expected = load_expected_json(expected_path)
                if len(results) == 1:
                    model_id = next(iter(results.keys()))
                    payload = results[model_id]
                    if payload is not None:
                        matched, total, _ = print_single_model_diff(model_id, expected, payload)
                        aggregate_scores.setdefault(model_id, [0, 0])
                        aggregate_scores[model_id][0] += matched
                        aggregate_scores[model_id][1] += total
                else:
                    model_stats = print_multi_model_diff(expected, results)
                    for model_id, (matched, total, _) in model_stats.items():
                        aggregate_scores.setdefault(model_id, [0, 0])
                        aggregate_scores[model_id][0] += matched
                        aggregate_scores[model_id][1] += total

        for model_id, payload in results.items():
            vendor = "FAILED"
            inv_no = "FAILED"
            total = "FAILED"
            confidence = "FAILED"
            saved_to = ""

            if payload is not None:
                vendor = str(payload.get("vendorName", ""))
                inv_no = str(payload.get("invoiceNumber", ""))
                total = str(payload.get("totalAmount", ""))
                confidence = payload.get("overallConfidence", "")
                if save:
                    # This mirrors extraction output naming for summary discoverability.
                    latest = sorted(RESULTS_DIR.glob(f"*_{model_id}_{invoice_path.stem}.json"))
                    if latest:
                        saved_to = str(latest[-1])

            summary_rows.append(
                {
                    "file": invoice_path.name,
                    "model": model_id,
                    "vendor": vendor,
                    "invoice_number": inv_no,
                    "total": total,
                    "confidence": confidence,
                    "saved_to": saved_to,
                }
            )

    print_batch_summary(summary_rows)

    if aggregate_scores:
        score_table = Table(title="Aggregate Accuracy by Model", header_style="bold cyan")
        score_table.add_column("Model")
        score_table.add_column("Matched")
        score_table.add_column("Total")
        score_table.add_column("Accuracy")

        for model_id, (matched, total) in aggregate_scores.items():
            pct = (matched / total * 100.0) if total else 0.0
            score_table.add_row(model_id, str(matched), str(total), f"{pct:.2f}%")

        console.print(score_table)


if __name__ == "__main__":
    cli()
