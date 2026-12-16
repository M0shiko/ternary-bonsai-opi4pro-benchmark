#!/usr/bin/env python3
"""Insert/refresh figures + captions in paper/paper.md between <!-- FIG name --> ... <!-- /FIG --> markers.
Captions come from research/figures/CAPTIONS.md, so the draft never drifts from the figures. Run after figures.py."""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
caps = dict(re.findall(r"\*\*(fig\w+)\.\*\* (.+)", (ROOT / "research/figures/CAPTIONS.md").read_text()))
draft = ROOT / "paper/paper.md"; t = draft.read_text()

def block(m):
    name = m.group(1); n = re.match(r"fig(C?\d+)", name).group(1); lab = "Overview" if n == "0" else f"Figure {n}"
    if name in caps and (ROOT / f"research/figures/{name}.png").exists():
        body = f"![{lab}](../research/figures/{name}.png)\n\n*{lab}. {caps[name]}*"
    else:
        body = f"> ⏳ **PENDING: Figure {n}** ({name}). The data for this figure is still being measured on the board; the figure is generated automatically when it lands."
    return f"<!-- FIG {name} -->\n{body}\n<!-- /FIG -->"

t = re.sub(r"<!-- FIG (\w+) -->.*?<!-- /FIG -->", block, t, flags=re.S)
draft.write_text(t); print("embedded:", ", ".join(re.findall(r"<!-- FIG (\w+) -->", t)))
