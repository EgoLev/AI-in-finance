"""Offline standalone HTML export using only the executed notebook and standard library."""

from __future__ import annotations

import html
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def inline(text: str) -> str:
    value = html.escape(text)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", value)
    return re.sub(r"\[([^]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', value)


def markdown(source: str) -> str:
    """Render the report's headings, paragraphs, lists, tables and fenced text without a CDN."""
    result, paragraph, table = [], [], []
    fence = False

    def flush() -> None:
        if paragraph:
            result.append("<p>" + inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()
        if table:
            rows = []
            for i, row in enumerate(table):
                if re.fullmatch(r"[\s|:-]+", row):
                    continue
                tag = "th" if i == 0 else "td"
                rows.append(
                    "<tr>"
                    + "".join(
                        f"<{tag}>{inline(cell.strip())}</{tag}>"
                        for cell in row.strip("|").split("|")
                    )
                    + "</tr>"
                )
            result.append("<div class='scroll'><table>" + "".join(rows) + "</table></div>")
            table.clear()

    for line in source.splitlines():
        if line.strip().startswith("```"):
            flush()
            result.append("</pre>" if fence else "<pre>")
            fence = not fence
        elif fence:
            result.append(html.escape(line) + "\n")
        elif line.startswith("|"):
            if paragraph:
                flush()
            table.append(line)
        elif not line.strip():
            flush()
        elif match := re.match(r"^(#{1,6})\s+(.+)", line):
            flush()
            n = len(match[1])
            result.append(f"<h{n}>{inline(match[2])}</h{n}>")
        elif re.match(r"^\s*(?:[-*]|\d+\.)\s+", line):
            flush()
            result.append("<p class='item'>" + inline(line.strip()) + "</p>")
        else:
            if table:
                flush()
            paragraph.append(line)
    flush()
    return "\n".join(result)


def main() -> None:
    notebook = nbformat.read(ROOT / "notebooks/report.ipynb", as_version=4)
    body = []
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            body.append(markdown(cell.source))
        elif cell.cell_type == "code":
            if cell.execution_count is None:
                raise ValueError("execute notebook before exporting")
            for output in cell.outputs:
                if output.output_type == "error":
                    raise ValueError("cannot export failed notebook")
                data = output.get("data", {})
                if "image/png" in data:
                    body.append(
                        '<img alt="Report figure" src="data:image/png;base64,'
                        + data["image/png"].replace("\n", "")
                        + '">'
                    )
                elif "text/html" in data:
                    body.append('<div class="scroll">' + data["text/html"] + "</div>")
                elif "text/markdown" in data:
                    body.append(markdown(data["text/markdown"]))
                elif "text/plain" in data:
                    body.append("<pre>" + html.escape(data["text/plain"]) + "</pre>")
                elif output.output_type == "stream":
                    body.append("<pre>" + html.escape(output.text) + "</pre>")
    style = """body{font:17px/1.6 system-ui,sans-serif;max-width:1120px;
margin:3rem auto;padding:1rem;
color:#172333;background:white}h1,h2,h3{line-height:1.2;color:#183b56}h2{margin-top:3rem}
img{max-width:100%;height:auto}table{border-collapse:collapse;font-size:12px;width:100%}
td,th{padding:5px;border-bottom:1px solid #ddd;text-align:right}th{background:#edf3f8}
.scroll{overflow-x:auto;margin:1rem 0}pre{white-space:pre-wrap;font-size:12px;background:#f5f7f9;
padding:1rem;overflow-wrap:anywhere}code{font-size:.9em}.item{margin-left:1rem}
@media print{body{max-width:none;margin:0;font-size:10pt}h2{break-before:page}
img,table{break-inside:avoid}pre{font-size:7pt}.scroll{overflow:visible}a{color:inherit}}
"""
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    document += '<meta name="viewport" content="width=device-width, initial-scale=1">'
    document += "<title>Adaptive AI Trading Strategy Controller</title><style>" + style
    document += "</style></head><body>" + "\n".join(body) + "</body></html>\n"
    (ROOT / "notebooks/report.html").write_text(document, encoding="utf-8", newline="\n")
    print("Standalone HTML exported with embedded figures and no external assets.")


if __name__ == "__main__":
    main()
