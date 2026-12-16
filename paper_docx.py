#!/usr/bin/env python3
"""
paper_docx.py — Word draft of the paper for review, from docs/paper/results.md.

  1. Markdown for pandoc: HTML comments removed, <sup>/<sub> to ^…^/~…~, figures at full width, the working notes from
     "## Remaining before this section is final" on dropped.
  2. pandoc → docx (figures resolved relative to the markdown file).
  3. Review format: A4, 1-inch margins, double-spaced body text, continuous line numbers, and compact Elsevier-like
     tables (8 pt, single spacing, rules above, below the header and below the table, column widths by content); a table
     too wide for a portrait page goes, with its caption and footnotes, on a landscape page.

    python paper_docx.py      # → reports/paper/PAGE-Net_draft.docx
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

VERSION = "paper_docx v0.1"
CUT = "## Remaining before this section is final"

W, H, M = 11906, 16838, 1440       # A4 and 1-inch margins, twips
CELL_MAR = 57                      # left/right cell margin (1 mm)
CHAR = 88                          # approx. width of a character at 8 pt, twips
TEXT_CAP = 40                      # preferred width of a text cell, characters
LN = '<w:lnNumType w:countBy="1" w:restart="continuous" />'
TABLE_TEXT = ('<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText"><w:name w:val="Table Text" />'
              '<w:basedOn w:val="Normal" /><w:qFormat /><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" '
              'w:lineRule="auto" /></w:pPr><w:rPr><w:sz w:val="16" /><w:szCs w:val="16" /></w:rPr></w:style>')


def to_pandoc_md(md: str) -> str:
    md = md.split(CUT)[0]
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    md = re.sub(r"<sup>(.*?)</sup>", r"^\1^", md)
    md = re.sub(r"<sub>(.*?)</sub>", r"~\1~", md)
    return re.sub(r"^(!\[[^\]]*\]\([^)]*\))\s*$", r"\1{width=100%}", md, flags=re.M)


def sect(landscape: bool) -> str:
    w, h = (H, W) if landscape else (W, H)
    orient = ' w:orient="landscape"' if landscape else ""
    return (f'<w:pgSz w:w="{w}" w:h="{h}"{orient} /><w:pgMar w:top="{M}" w:right="{M}" w:bottom="{M}" w:left="{M}" '
            f'w:header="720" w:footer="720" w:gutter="0" />{LN}')


def cell_text(tc: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", tc))


def widths(tbl: str):
    """Per column: (minimum width that keeps numbers on one line, preferred width), in characters."""
    rows = [re.findall(r"<w:tc>.*?</w:tc>", r, flags=re.S) for r in re.findall(r"<w:tr>.*?</w:tr>", tbl, flags=re.S)]
    n = max(len(r) for r in rows)
    lo, pref = [3.0] * n, [3.0] * n
    for i, r in enumerate(rows):
        for j, tc in enumerate(r):
            t = cell_text(tc)
            longest = max((len(x) for x in t.split()), default=0)
            numeric = i > 0 and len(t) <= 14 and not re.search(r"[A-Za-y]{2,}", t)   # a number ± sd: one line
            lo[j] = max(lo[j], (len(t) if numeric else longest) + 1)
            pref[j] = max(pref[j], lo[j], 0 if i == 0 else min(len(t), TEXT_CAP))
    return lo, pref


def fix_table(tbl: str, text_w: int) -> str:
    lo, pref = widths(tbl)
    n = len(lo)
    extra = max(text_w - 2 * CELL_MAR * n - sum(lo) * CHAR, 0)
    gain = [p - x for p, x in zip(pref, lo)]
    cols = [int(x * CHAR + (extra * g / sum(gain) if sum(gain) else extra / n)) + 2 * CELL_MAR for x, g in zip(lo, gain)]
    scale = text_w / sum(cols) if sum(cols) > text_w else 1.0
    cols = [int(c * scale) for c in cols]
    tbl = re.sub(r"<w:tblGrid>.*?</w:tblGrid>",
                 "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{c}" />' for c in cols) + "</w:tblGrid>", tbl, flags=re.S)
    tbl = tbl.replace('<w:tblW w:type="pct" w:w="5000" />', f'<w:tblW w:type="dxa" w:w="{sum(cols)}" />')
    out, j = [], 0
    for part in re.split(r"(<w:tr>|<w:tc><w:tcPr />)", tbl):
        if part == "<w:tr>":
            j = 0
            out.append(part)
        elif part == "<w:tc><w:tcPr />":
            out.append(f'<w:tc><w:tcPr><w:tcW w:w="{cols[min(j, n - 1)]}" w:type="dxa" /></w:tcPr>')
            j += 1
        else:
            out.append(part)
    return "".join(out).replace('<w:pStyle w:val="Compact" />', '<w:pStyle w:val="TableText" />')


def is_wide(tbl: str) -> bool:
    lo, _ = widths(tbl)
    return (sum(lo) - len(lo)) * CHAR + 2 * CELL_MAR * len(lo) > W - 2 * M     # without the 1-character padding


def document(t: str) -> str:
    out, pos = [], 0
    for m in re.finditer(r"<w:tbl>.*?</w:tbl>", t, flags=re.S):
        tbl = m.group(0)
        if not is_wide(tbl):
            out.append(t[pos:m.start()] + fix_table(tbl, W - 2 * M))
            pos = m.end()
            continue
        cap = t.rfind("<w:p>", pos, m.start())                     # caption paragraph "Table N ..."
        assert "Table " in t[cap:m.start()], t[cap:m.start()][:200]
        end = m.end()
        nxt = re.match(r"\s*<w:p>.*?</w:p>", t[end:], flags=re.S)  # footnotes start with a superscript letter
        if nxt and re.match(r'\s*<w:p><w:pPr>.*?</w:pPr><w:r><w:rPr><w:vertAlign w:val="superscript" />', nxt.group(0)):
            end += nxt.end()
        out.append(t[pos:cap] + f"<w:p><w:pPr><w:sectPr>{sect(False)}</w:sectPr></w:pPr></w:p>"
                   + t[cap:m.start()] + fix_table(tbl, H - 2 * M) + t[m.end():end]
                   + f"<w:p><w:pPr><w:sectPr>{sect(True)}</w:sectPr></w:pPr></w:p>")
        pos = end
    out.append(t[pos:])
    t = "".join(out)
    o = "</w:sectPr>\n  </w:body>"
    assert t.count(o) == 1
    return t.replace(o, sect(False) + o)


def styles(t: str) -> str:
    o = '<w:spacing w:before="180" w:after="180" />'                # BodyText → double spacing
    assert t.count(o) == 1
    t = t.replace(o, '<w:spacing w:before="0" w:after="240" w:line="480" w:lineRule="auto" />')
    o = '<w:tblInd w:w="0" w:type="dxa" />'
    assert t.count(o) == 1
    t = t.replace(o, o + '<w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="000000" />'
                         '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000" /></w:tblBorders>')
    t = t.replace('<w:left w:w="108" w:type="dxa" />', f'<w:left w:w="{CELL_MAR}" w:type="dxa" />')
    t = t.replace('<w:right w:w="108" w:type="dxa" />', f'<w:right w:w="{CELL_MAR}" w:type="dxa" />')
    return t.replace("</w:styles>", TABLE_TEXT + "</w:styles>")


def format_docx(path: str) -> None:
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for it in zi.infolist():
            b = zi.read(it.filename)
            if it.filename == "word/styles.xml":
                b = styles(b.decode("utf-8")).encode("utf-8")
            elif it.filename == "word/document.xml":
                b = document(b.decode("utf-8")).encode("utf-8")
            zo.writestr(it, b)
    shutil.move(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", default="docs/paper/results.md")
    ap.add_argument("--out", default="reports/paper/PAGE-Net_draft.docx")
    ap.add_argument("--pandoc", default=shutil.which("pandoc")
                    or os.path.join(os.environ.get("LOCALAPPDATA", ""), "Pandoc", "pandoc.exe"))
    a = ap.parse_args()
    md = Path(a.md)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "draft.md"
        src.write_text(to_pandoc_md(md.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run([a.pandoc, str(src), "-o", a.out, f"--resource-path={md.parent}"], check=True)
    format_docx(a.out)
    print(f"{VERSION}: {a.out}")


if __name__ == "__main__":
    main()
