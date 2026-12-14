from __future__ import annotations

from pathlib import Path

import pandas as pd

from .regression import OLSResult


def result_table(result: OLSResult) -> pd.DataFrame:
    """Return a copy of a model's coefficient table."""
    return result.coefficients.copy()


def export_table(result: OLSResult, path: str | Path, *, format: str | None = None) -> Path:
    """Export coefficients to CSV, Markdown or HTML based on suffix or format."""
    destination = Path(path)
    selected = (format or destination.suffix.lstrip(".")).lower()
    table = result_table(result)
    if selected == "csv":
        table.to_csv(destination)
    elif selected in {"md", "markdown"}:
        destination.write_text(table.to_markdown(), encoding="utf-8")
    elif selected == "html":
        destination.write_text(table.to_html(), encoding="utf-8")
    else:
        raise ValueError("format must be csv, markdown, md or html")
    return destination


def render_report(results: dict[str, OLSResult], path: str | Path) -> Path:
    """Write a deterministic Markdown report containing model summaries."""
    destination = Path(path)
    sections = ["# openstata report", "", "This report was generated from the supplied model results.", ""]
    for name, result in results.items():
        sections.extend([f"## {name}", "", f"```text\n{result.summary()}\n```", ""])
    destination.write_text("\n".join(sections), encoding="utf-8")
    return destination
