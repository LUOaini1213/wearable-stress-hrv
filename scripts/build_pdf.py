"""docs/writeup.md -> docs/writeup.pdf (pandoc to standalone HTML, then headless Edge/Chrome
print). Run after `python run_all.py --readme-only`."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10pt; line-height: 1.4;
       max-width: 180mm; margin: auto; color: #111; }
h1.title { font-size: 16pt; } h2 { font-size: 13pt; margin-top: 1.2em; }
h3 { font-size: 11pt; } table { border-collapse: collapse; font-size: 8.5pt; margin: 0.6em 0; }
th, td { border-bottom: 1px solid #ccc; padding: 2px 6px; text-align: left; }
img { max-width: 100%; } figcaption { font-size: 8.5pt; color: #444; }
code { font-size: 8.5pt; } p.author, p.date { margin: 0; color: #444; }
@page { size: A4; margin: 16mm 14mm; }
"""
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "chromium", "google-chrome", "msedge"]


def main() -> None:
    css = DOCS / "_print.css"
    css.write_text(CSS, encoding="utf-8")
    html = DOCS / "_writeup.html"
    subprocess.run(["pandoc", str(DOCS / "writeup.md"), "-s", "--embed-resources",
                    "--resource-path", str(DOCS), "-c", str(css), "-o", str(html),
                    "--metadata", "lang=en"], check=True, cwd=DOCS)
    exe = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if exe is None:
        sys.exit("no Chromium-based browser found")
    out = DOCS / "writeup.pdf"
    # a separate profile, so that a browser that is already open does not swallow the print job
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={out}", html.as_uri()],
                       check=True, timeout=120)
    html.unlink()
    css.unlink()
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
