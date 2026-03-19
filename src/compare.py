from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.table import Table
from rich.text import Text

from display import console


def load_expected_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _canonical(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


def _flatten(prefix: str, value: Any, out: dict[str, str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            _flatten(new_prefix, child, out)
        return

    if isinstance(value, list):
        for idx, child in enumerate(value):
            new_prefix = f"{prefix}[{idx}]"
            _flatten(new_prefix, child, out)
        if not value:
            out[prefix] = "[]"
        return

    out[prefix] = _canonical(value)


def compare_dicts(expected: dict[str, Any], extracted: dict[str, Any]) -> tuple[list[dict[str, str]], int, int, float]:
    expected_flat: dict[str, str] = {}
    extracted_flat: dict[str, str] = {}

    _flatten("", expected, expected_flat)
    _flatten("", extracted, extracted_flat)

    fields = sorted(set(expected_flat) | set(extracted_flat))
    rows: list[dict[str, str]] = []
    matched = 0

    for field in fields:
        exp_val = expected_flat.get(field, "<missing>")
        ext_val = extracted_flat.get(field, "<missing>")
        ok = exp_val == ext_val
        if ok:
            matched += 1
        rows.append(
            {
                "field": field,
                "expected": exp_val,
                "extracted": ext_val,
                "match": "✓" if ok else "✗",
            }
        )

    total = len(fields)
    pct = (matched / total * 100.0) if total else 0.0
    return rows, matched, total, pct


def print_single_model_diff(model_id: str, expected: dict[str, Any], extracted: dict[str, Any]) -> tuple[int, int, float]:
    rows, matched, total, pct = compare_dicts(expected, extracted)

    table = Table(title=f"Expected vs Extracted ({model_id})", header_style="bold cyan")
    table.add_column("Field")
    table.add_column("Expected")
    table.add_column("Extracted")
    table.add_column("Match")

    for row in rows:
        mark = row["match"]
        style = "green" if mark == "✓" else "red"
        table.add_row(row["field"], row["expected"], row["extracted"], Text(mark, style=style))

    console.print(table)
    console.print(f"Accuracy: {matched}/{total} fields matched ({pct:.2f}%)")
    return matched, total, pct


def print_multi_model_diff(
    expected: dict[str, Any],
    extracted_by_model: dict[str, dict[str, Any] | None],
) -> dict[str, tuple[int, int, float]]:
    expected_flat: dict[str, str] = {}
    _flatten("", expected, expected_flat)

    model_flats: dict[str, dict[str, str] | None] = {}
    for model_id, payload in extracted_by_model.items():
        if payload is None:
            model_flats[model_id] = None
            continue
        flat_payload: dict[str, str] = {}
        _flatten("", payload, flat_payload)
        model_flats[model_id] = flat_payload

    fields = sorted(
        set(expected_flat.keys())
        | set(
            k
            for data in model_flats.values()
            if data is not None
            for k in data.keys()
        )
    )

    table = Table(title="Expected vs Multi-Model", header_style="bold cyan")
    table.add_column("Field")
    table.add_column("Expected")
    for model_id in extracted_by_model.keys():
        table.add_column(model_id)

    score = {model_id: [0, 0] for model_id in extracted_by_model.keys()}

    for field in fields:
        row = [field, expected_flat.get(field, "<missing>")]
        for model_id in extracted_by_model.keys():
            model_data = model_flats[model_id]
            if model_data is None:
                row.append(Text("FAILED", style="bold red"))
                continue

            actual = model_data.get(field, "<missing>")
            expected_val = expected_flat.get(field, "<missing>")
            score[model_id][1] += 1
            if actual == expected_val:
                score[model_id][0] += 1
                row.append(Text(actual, style="green"))
            else:
                row.append(Text(actual, style="red"))

        table.add_row(*row)

    console.print(table)

    summary_table = Table(title="Per-Model Accuracy", header_style="bold cyan")
    summary_table.add_column("Model")
    summary_table.add_column("Matched")
    summary_table.add_column("Total")
    summary_table.add_column("Accuracy")

    result: dict[str, tuple[int, int, float]] = {}
    for model_id, (matched, total) in score.items():
        pct = (matched / total * 100.0) if total else 0.0
        result[model_id] = (matched, total, pct)
        summary_table.add_row(model_id, str(matched), str(total), f"{pct:.2f}%")

    console.print(summary_table)
    return result
