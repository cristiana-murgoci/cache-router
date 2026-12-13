"""Build talk/final.html from talk/final.template.html with the figures inlined.

    python3 talk/build.py                  # final.template.html -> final.html
    python3 talk/build.py minimal          # minimal.template.html -> minimal.html

Inlining makes the deck one self-contained file: it shows its figures wherever
it is opened or copied. Re-run after redrawing figures; text typed into the
deck lives in the browser, not in the file, so rebuilding does not lose it.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def inline(match: re.Match[str]) -> str:
    png = (HERE / match.group(1)).resolve()
    data = base64.b64encode(png.read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'


def notes() -> list[dict[str, object]]:
    """Speaker notes per slide, from talk/script.md ("**Slide N · Title** (time)")."""
    md = (HERE / "script.md").read_text()
    out: list[dict[str, object]] = []
    for part in re.split(r"\n\*\*Slide ", md)[1:]:
        head, _, body = part.partition("\n")
        m = re.search(r"\(([^)]*)\)\s*$", head)
        paras = []
        for para in body.strip().split("\n\n"):
            text = " ".join(para.split())
            if not text or text.startswith("---"):
                continue
            cue = text.startswith("*(") and text.endswith(")*")
            paras.append({"text": text.strip("*()") if cue else text, "cue": cue})
        out.append({"time": m.group(1) if m else "", "paras": paras})
    return out


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "final"
    html = (HERE / f"{name}.template.html").read_text()
    out, n = re.subn(r'src="(\.\./results/figures/[^"]+\.png)"', inline, html)
    if "/*NOTES*/" in out:
        out = out.replace("/*NOTES*/[]", json.dumps(notes()))
    (HERE / f"{name}.html").write_text(out)
    print(f"talk/{name}.html written with {n} figures inlined ({len(out) // 1024} KB)")


if __name__ == "__main__":
    main()
