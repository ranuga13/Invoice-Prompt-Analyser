from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


console = Console()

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
]


def confidence_style(value: Any) -> str:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return "red"

    if score >= 0.85:
        return "green"
    if score >= 0.60:
        return "yellow"
    return "red"


def print_models_table(registry: dict[str, Any]) -> None:
    table = Table(title="Available Models", header_style="bold cyan")
    table.add_column("Model ID", style="white")
    table.add_column("Provider", style="magenta")
    table.add_column("Label", style="green")

    for model_id, entry in registry.items():
        table.add_row(model_id, entry.provider, entry.label)

    console.print(table)


def print_model_result_panel(model_id: str, provider_name: str, data: dict[str, Any]) -> None:
    top_table = Table(show_header=False, box=None)
    top_table.add_column("Field", style="bold")
    top_table.add_column("Value")

    for field in CORE_FIELDS:
        value = data.get(field)
        rendered = "null" if value is None else str(value)
        top_table.add_row(field, rendered)

    confidence_table = Table(title="Field Confidence", header_style="bold")
    confidence_table.add_column("Field")
    confidence_table.add_column("Score")
    for field in CORE_FIELDS:
        score = (data.get("fieldConfidence") or {}).get(field)
        style = confidence_style(score)
        confidence_table.add_row(field, Text(str(score), style=style))

    line_items = data.get("lineItems") or []
    line_items_table = Table(title="Line Items", header_style="bold")
    line_items_table.add_column("#")
    line_items_table.add_column("Description")
    line_items_table.add_column("Qty")
    line_items_table.add_column("Unit Price")
    line_items_table.add_column("Total")

    if line_items:
        for idx, item in enumerate(line_items, start=1):
            line_items_table.add_row(
                str(idx),
                str(item.get("description", "")),
                str(item.get("quantity", "")),
                str(item.get("unitPrice", "")),
                str(item.get("total", "")),
            )
    else:
        line_items_table.add_row("-", "No line items", "-", "-", "-")

    overall = data.get("overallConfidence")
    notes = data.get("extractionNotes")
    footer = Table(show_header=False, box=None)
    footer.add_column("K")
    footer.add_column("V")
    footer.add_row("overallConfidence", Text(str(overall), style=confidence_style(overall)))
    footer.add_row("extractionNotes", str(notes or ""))

    container = Table.grid(padding=(0, 1))
    container.add_row(top_table)
    container.add_row(line_items_table)
    container.add_row(confidence_table)
    container.add_row(footer)

    panel_title = f"Model: {model_id} | Provider: {provider_name}"
    console.print(Panel(container, title=panel_title, border_style="cyan"))


def print_model_failure(model_id: str, message: str) -> None:
    console.print(Panel(message, title=f"Model Failed: {model_id}", border_style="red"))


def print_multi_model_comparison(results: dict[str, dict[str, Any] | None]) -> None:
    model_ids = list(results.keys())
    table = Table(title="Multi-Model Field Comparison", header_style="bold cyan")
    table.add_column("Field")
    for model_id in model_ids:
        table.add_column(model_id)

    for field in CORE_FIELDS:
        values = []
        for model_id in model_ids:
            payload = results[model_id]
            if payload is None:
                values.append("FAILED")
            else:
                value = payload.get(field)
                values.append("null" if value is None else json.dumps(value, ensure_ascii=False))

        non_failed = [v for v in values if v != "FAILED"]
        all_agree = len(set(non_failed)) <= 1 if non_failed else False
        label = f"{field} {'✓' if all_agree else ''}".strip()

        rendered_values = []
        for value in values:
            if value == "FAILED":
                rendered_values.append(Text("FAILED", style="bold red"))
            elif all_agree:
                rendered_values.append(Text(value, style="green"))
            else:
                rendered_values.append(Text(value, style="yellow"))

        table.add_row(label, *rendered_values)

    summary_row = []
    for model_id in model_ids:
        payload = results[model_id]
        if payload is None:
            summary_row.append(Text("FAILED", style="bold red"))
        else:
            score = payload.get("overallConfidence")
            summary_row.append(Text(str(score), style=confidence_style(score)))

    table.add_row("overallConfidence", *summary_row)
    console.print(table)


def print_saved_file(path: str) -> None:
    console.print(f"[green]Saved:[/green] {path}")


def print_warning(message: str) -> None:
    console.print(f"[yellow]Warning:[/yellow] {message}")


def print_error(message: str) -> None:
    console.print(f"[red]Error:[/red] {message}")


def print_batch_summary(rows: list[dict[str, Any]]) -> None:
    table = Table(title="Batch Summary", header_style="bold cyan")
    table.add_column("File")
    table.add_column("Model")
    table.add_column("Vendor")
    table.add_column("Invoice #")
    table.add_column("Total")
    table.add_column("Confidence")
    table.add_column("Saved To")

    for row in rows:
        conf = row.get("confidence")
        table.add_row(
            str(row.get("file", "")),
            str(row.get("model", "")),
            str(row.get("vendor", "")),
            str(row.get("invoice_number", "")),
            str(row.get("total", "")),
            Text(str(conf), style=confidence_style(conf)),
            str(row.get("saved_to", "")),
        )

    console.print(table)
