"""Compile report_l4/final_report.tex to PDF in a Modal LaTeX container."""
import os
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modal_app import app, build_pdf, render_pages  # noqa: E402

REP = Path(__file__).resolve().parents[1] / os.environ.get("KALYPSO_REPORT", "report_l4")

if __name__ == "__main__":
    files = {}
    for p in REP.rglob("*"):
        if p.is_file() and p.suffix in (".tex", ".pdf") and p.name != "final_report.pdf":
            files[str(p.relative_to(REP))] = p.read_bytes()
    with modal.enable_output(), app.run():
        pdf = build_pdf.remote(files)
        pages = render_pages.remote(pdf) if "--pages" in sys.argv else []
    (REP / "final_report.pdf").write_bytes(pdf)
    print("wrote", REP / "final_report.pdf", len(pdf), "bytes")
    out = Path(__file__).resolve().parent / os.environ.get("KALYPSO_RESULTS", "results_l4") / "report_pages"
    out.mkdir(parents=True, exist_ok=True)
    for i, png in enumerate(pages, 1):
        (out / f"page{i:02d}.png").write_bytes(png)
    print(len(pages), "pages rendered")
