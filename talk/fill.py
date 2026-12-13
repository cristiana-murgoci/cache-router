"""Build talk/final_filled.html (slide text written in) and talk/final.pdf.

    python3 talk/fill.py

Takes talk/final.template.html, puts the text below into each slide's boxes,
inlines the figures, and prints the deck to PDF with headless Google Chrome.
Edit the text here and re-run to change the slides.
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

TEXT = {
    "t1": "Starting LLM replicas faster",
    "b1": "I set out to send each request to the replica that already caches its "
          "prompt. The bigger cost turned out to be starting a new replica, so I "
          "measured where that time goes and cut it.",

    "t2": "A new replica takes minutes; a traffic spike takes seconds",
    "b2": "When traffic rises, an autoscaler adds replicas. Until a new replica "
          "answers, requests queue on the replicas already running.\n"
          "• Users wait: time to first token grows while the replica starts.\n"
          "• The operator pays either way: for idle GPUs kept warm as a reserve, "
          "or in slow answers during the spike.\n"
          "• On my testbed, the first start on a new machine took 402 s; a restart "
          "on the same machine took 53 s. Most of the gap is one-time work that "
          "could be done once and reused.",

    "t3": "A real two-GPU testbed with llm-d",
    "b3": "Two vLLM replicas behind llm-d's router and Envoy, without Kubernetes, "
          "under a load with shared prefixes.\n"
          "• Every request served, split about evenly.\n"
          "• 29% of prompt tokens came from cache. The ceiling is about 38%: the "
          "model caches in 576-token blocks, so 2 blocks of each 1,500-token "
          "shared prefix can be reused.\n"
          "• This shows the testbed works end to end, not yet that cache-aware "
          "routing beats load-only routing.",

    "t4": "Routing helped a little; more replicas helped a lot",
    "b4": "• Cache hits stay within 69–74% for every policy.\n"
          "• My policy at α = 1 has the best hit rate and the worst tail.\n"
          "• Going from 8 to 16 replicas halves p99; changing policy moves it about 10%.\n"
          "So I turned to how fast a new replica starts.",

    "t5": "Where the first 402 seconds go",
    "b5": "• Downloading the model: 153 s.\n"
          "• Compiling GPU code: 177 s. Triton and FlashInfer compile kernels on "
          "the first start and keep them on disk.\n"
          "• Everything else: 73 s.\n"
          "The surprise: compiling costs more than the download, yet its result "
          "is only 74 MB, and every new machine rebuilds it from scratch.",

    "t6": "The papers' targets are already small in vLLM 0.34",
    "b6": "I expected the costs Medusa and HydraServe attack to dominate. In a warm start they don't:\n"
          "• vLLM already ships Medusa's saved startup plan. It saved under 1 s, "
          "because the profile run still compiles the model.\n"
          "• CUDA graph capture, Medusa's other target, is 7 s.\n"
          "• The GPU sits idle for the first 25 s: Python imports and config.\n"
          "HydraServe targets fetching and loading the model, which I have not attacked yet.",

    "t7": "Copying 74 MB of caches: 255 s down to 61 s",
    "b7": "I copied the Triton and FlashInfer caches from one machine to a second, identical one.\n"
          "• A plain copy only reached 142 s: Triton reused its cache, but "
          "FlashInfer rebuilt its module (83 s).\n"
          "• Its build tool, ninja, rebuilds when a source file is newer than the "
          "build. The second machine installed the package 38 minutes after the "
          "first one built it.\n"
          "• With those files dated earlier: 61 s, within 8 s of a warm restart.",

    "t8": "Limits and next steps",
    "b8": "Limits\n"
          "• One run per condition for the cache copy; the warm start was repeated four times.\n"
          "• Both machines had the same GPU, image and package versions; other GPUs and versions are untested.\n"
          "• The second machine already had the model on disk, so 61 s leaves out the 153 s download.\n"
          "• The date fix is done by hand, and correctness was checked by one request per start.\n"
          "Next\n"
          "• Make copying the caches and fixing the dates a step every new replica runs.\n"
          "• Attack the 153 s model download.\n"
          "• Build the autoscaler on llm-d, and run a baseline router on the GPUs.\n"
          "AI tools wrote the code and drafted these slides under my direction.",
}


def fill(match: re.Match[str]) -> str:
    open_tag, key, close_tag = match.group(1), match.group(2), match.group(3)
    return open_tag + html.escape(TEXT[key]) + close_tag


def inline(match: re.Match[str]) -> str:
    data = base64.b64encode((HERE / match.group(1)).resolve().read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'


def main() -> None:
    page = (HERE / "final.template.html").read_text()
    page, n = re.subn(r'(<(?:h2|div)[^>]*data-k="(\w+)"[^>]*>)(</(?:h2|div)>)', fill, page)
    assert n == len(TEXT), f"filled {n} boxes, expected {len(TEXT)}"
    page = re.sub(r'src="(\.\./results/figures/[^"]+\.png)"', inline, page)
    # The saved-text script would replace this text with what a browser stored.
    page = re.sub(r"(?s)\s*const KEY = .*?\}\);\n  \}\);", "", page)
    out = HERE / "final_filled.html"
    out.write_text(page)
    pdf = HERE / "final.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out.as_uri()], check=True,
                   capture_output=True)
    print(f"wrote {out.name} and {pdf.name}")


if __name__ == "__main__":
    main()
