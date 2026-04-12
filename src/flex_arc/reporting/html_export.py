"""HTML export for FELIX reports."""
from __future__ import annotations
import base64
from pathlib import Path
from typing import Any


def _img_tag(path: Path, alt: str = "", width: int = 700) -> str:
    if not path.exists():
        return f'<p class="missing">[missing: {path.name}]</p>'
    data = base64.b64encode(path.read_bytes()).decode()
    ext = path.suffix.lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "svg": "image/svg+xml"}.get(ext, "image/png")
    return f'<img src="data:{mime};base64,{data}" alt="{alt}" width="{width}" style="max-width:100%;">'


def figures_to_html(
    figures: list[Path],
    title: str = "FELIX Report",
    summary_md: Path | None = None,
    output_path: Path | None = None,
) -> str:
    _CSS = """
    body { font-family: sans-serif; max-width: 1100px; margin: 0 auto; padding: 20px; background: #fafafa; }
    h1 { color: #2a2a4a; border-bottom: 2px solid #ddd; }
    h2 { color: #3a3a5a; margin-top: 2em; }
    figure { margin: 1.5em 0; }
    figcaption { font-size: 0.9em; color: #555; margin-top: 4px; }
    .missing { color: #c00; font-style: italic; }
    table { border-collapse: collapse; }
    td, th { border: 1px solid #ccc; padding: 6px 12px; }
    """
    body_parts = [f"<h1>{title}</h1>"]

    if summary_md and summary_md.exists():
        md_text = summary_md.read_text()
        body_parts.append("<section><pre style='background:#f4f4f4;padding:1em;overflow-x:auto;'>" + md_text + "</pre></section>")

    for fig_path in figures:
        if not fig_path.exists():
            continue
        tag = _img_tag(fig_path)
        caption = fig_path.stem.replace("_", " ").title()
        body_parts.append(f"<figure>{tag}<figcaption>{caption}</figcaption></figure>")

    html = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>{title}</title>
<style>{_CSS}</style>
</head>
<body>
{''.join(body_parts)}
</body>
</html>"""

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html)
    return html


def report_to_html(report_dir: Path) -> Path:
    figs = sorted((report_dir / "figures").rglob("*.png"))
    md = report_dir / "summary.md"
    out = report_dir / "summary.html"
    figures_to_html(figs, title=f"FELIX Report: {report_dir.name}", summary_md=md, output_path=out)
    return out
