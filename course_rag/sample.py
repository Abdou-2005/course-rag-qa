"""Download the openly licensed demo source: OpenStax Calculus Volume 1 (CC BY-NC-SA 4.0)."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

# The 2018 build. It keeps formulas as text; the current build draws them as shapes,
# which leaves blanks where a text extractor should find the formulas.
SAMPLE_URL = "https://assets.openstax.org/oscms-prodcms/media/documents/CalculusVolume1-OP.pdf"
SAMPLE_NAME = "calculus-volume-1.pdf"
SAMPLE_PAGES = (131, 348)  # chapters 2 (Limits) and 3 (Derivatives)


def download_sample(folder: Path) -> Path:
    """Save the textbook in `folder`, unless it is already there."""
    target = folder / SAMPLE_NAME
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")  # so an interrupted download is never used
        with urllib.request.urlopen(SAMPLE_URL, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(target)
    return target
