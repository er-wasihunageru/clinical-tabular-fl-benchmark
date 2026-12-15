"""Compile and/or audit blind or camera-ready IJCNN 2027 PDF from paper_ijcnn2027/paper.tex.

Usage:
    python build_paper.py --blind                         # Local compile + audit (auto-detects TeX Live/MiKTeX)
    python build_paper.py --camera-ready                  # Local compile + audit
    python build_paper.py --blind --tex-only              # Generate Overleaf-ready blind .tex + source leak audit
    python build_paper.py --blind --audit-pdf path.pdf    # Audit a PDF compiled on Overleaf
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent / "paper_ijcnn2027"
SRC_TEX = PAPER_DIR / "paper.tex"

FORBIDDEN_BLIND_STRINGS = [
    "wasihun",
    "ageru",
    "yeabsira",
    "dereje",
    "tarannum",
    "bloch",
    "marwadi",
    "rajkot",
    "gmail",
    "github",
    "zenodo",
    "er-wasihunageru",
    "25192278",
    "3778b6a",
]

REQUIRED_BLIND_STRINGS = [
    "Anonymous Authors",
    "Google Gemini",
]


def _find_tool(name: str) -> str | None:
    hit = shutil.which(name)
    if hit:
        return hit
    candidates: list[Path] = []
    for yr in ("2026", "2025", "2024", "2023"):
        candidates.append(Path(f"C:/texlive/{yr}/bin/windows"))
        candidates.append(Path(f"C:/texlive/{yr}/bin/win32"))
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Programs/MiKTeX/miktex/bin/x64")
    candidates += [
        Path("C:/Program Files/MiKTeX/miktex/bin/x64"),
        Path("C:/Program Files/MiKTeX 2.9/miktex/bin/x64"),
        Path("C:/Strawberry/perl/bin"),
    ]
    for d in candidates:
        for ext in (".exe", ".bat", ".cmd", ""):
            p = d / f"{name}{ext}"
            if p.exists():
                return str(p)
    return None


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"Command failed: {' '.join(cmd)}")
        print(proc.stdout[-2500:])
        print(proc.stderr[-2500:])
        raise RuntimeError(f"Non-zero exit code ({proc.returncode}) for {cmd[0]}")
    return proc


def _prepare_tex_source(blind: bool) -> str:
    tex = SRC_TEX.read_text(encoding="utf-8")
    toggle = "\\blindtrue" if blind else "\\blindfalse"
    tex = re.sub(r"\\blind(?:true|false)", lambda _: toggle, tex, count=1)

    # Strip PDF timestamps and producer/creator metadata at pdfTeX level
    meta_strip = (
        "\\pdfinfoomitdate=1\n"
        "\\pdfsuppressptexinfo=-1\n"
        "\\pdftrailerid{}\n"
    )
    if "\\pdfinfoomitdate" not in tex:
        tex = meta_strip + tex
    if "\\usepackage[hidelinks]{hyperref}" in tex:
        tex = tex.replace(
            "\\usepackage[hidelinks]{hyperref}",
            "\\usepackage[hidelinks,pdfauthor={},pdftitle={},pdfsubject={},pdfkeywords={},pdfcreator={},pdfproducer={}]{hyperref}",
            1,
        )

    # For blind builds, physically remove \else...\fi branches so even the .tex contains zero identifying text
    if blind:
        # Remove the \newif\ifblind toggle declaration FIRST so it never matches \ifblind blocks
        tex = re.sub(r"\\newif\\ifblind\s*\\blind(?:true|false)[^\n]*\n", "", tex)
        tex = re.sub(r"\\ifblind(.*?)\\else.*?\\fi", lambda m: m.group(1), tex, flags=re.S)
        assert "\\ifblind" not in tex and "\\fi" not in tex, "Unmatched \\ifblind/\\fi remained!"
        low = tex.lower()
        leaks = [tok for tok in FORBIDDEN_BLIND_STRINGS if tok in low]
        if leaks:
            raise AssertionError(f"BLIND LEAK DETECTED in generated .tex: {leaks}")
        missing_req = [req for req in REQUIRED_BLIND_STRINGS if req.lower() not in low]
        if missing_req:
            raise AssertionError(f"Missing required text in generated .tex: {missing_req}")
    return tex


def _extract_pdf_text(pdf_path: Path) -> str:
    pdftotext = _find_tool("pdftotext")
    if pdftotext:
        proc = subprocess.run(
            [pdftotext, str(pdf_path), "-"],
            capture_output=True, text=True, check=True,
        )
        return proc.stdout
    for mod in ("pypdf", "PyPDF2"):
        try:
            reader_cls = __import__(mod, fromlist=["PdfReader"]).PdfReader
            reader = reader_cls(str(pdf_path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            continue
    try:
        import fitz  # PyMuPDF
        with fitz.open(str(pdf_path)) as doc:
            return "\n".join(page.get_text("text") for page in doc)
    except ImportError:
        pass
    raise RuntimeError(
        "No PDF text extractor found (install poppler 'pdftotext' or 'pip install pypdf')."
    )


def audit_pdf(pdf_path: Path, blind: bool, strict_pages: bool = False) -> dict:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    info: dict = {"pages": None, "letter_ok": None, "type3_fonts": None, "metadata_nonempty": []}

    pdfinfo = _find_tool("pdfinfo")
    if pdfinfo:
        out = subprocess.run([pdfinfo, str(pdf_path)], capture_output=True, text=True, check=True).stdout
        m_pg = re.search(r"^Pages:\s+(\d+)", out, flags=re.M)
        if m_pg:
            info["pages"] = int(m_pg.group(1))
        m_sz = re.search(r"^Page size:\s+([\d.]+)\s*x\s*([\d.]+)\s*pts", out, flags=re.M)
        if m_sz:
            w, h = float(m_sz.group(1)), float(m_sz.group(2))
            info["letter_ok"] = abs(w - 612.0) < 2.0 and abs(h - 792.0) < 2.0
        for field in ("Title", "Author", "Subject", "Keywords", "Creator", "Producer"):
            m_f = re.search(rf"^{field}:\s*(.+)$", out, flags=re.M)
            if m_f and m_f.group(1).strip():
                info["metadata_nonempty"].append(f"{field}={m_f.group(1).strip()}")
    else:
        for mod in ("pypdf", "PyPDF2"):
            try:
                reader_cls = __import__(mod, fromlist=["PdfReader"]).PdfReader
                reader = reader_cls(str(pdf_path))
                info["pages"] = len(reader.pages)
                box = reader.pages[0].mediabox
                w, h = float(box.width), float(box.height)
                info["letter_ok"] = abs(w - 612.0) < 2.0 and abs(h - 792.0) < 2.0
                meta = reader.metadata or {}
                for k, v in meta.items():
                    if str(v).strip():
                        info["metadata_nonempty"].append(f"{k}={v}")
                break
            except ImportError:
                continue

    pdffonts = _find_tool("pdffonts")
    if pdffonts:
        out = subprocess.run([pdffonts, str(pdf_path)], capture_output=True, text=True, check=True).stdout
        info["type3_fonts"] = [ln for ln in out.splitlines() if "Type 3" in ln]

    text = _extract_pdf_text(pdf_path)
    low = text.lower()
    if blind:
        leaks = [tok for tok in FORBIDDEN_BLIND_STRINGS if tok in low]
        missing_req = [req for req in REQUIRED_BLIND_STRINGS if req.lower() not in low]
        if leaks:
            raise AssertionError(f"BLIND LEAK DETECTED in {pdf_path.name}: {leaks}")
        if missing_req:
            raise AssertionError(f"Missing required text in {pdf_path.name}: {missing_req}")

    if "??" in text or "[?]" in text:
        raise AssertionError(f"Unresolved LaTeX reference/citation ('??' or '[?]') in {pdf_path.name}")

    mode_lbl = "BLIND SUBMISSION" if blind else "CAMERA-READY"
    print(f"\n=== {mode_lbl} AUDIT: {pdf_path.name} ===")
    print(f"Pages             : {info['pages']} (limit: <= 6)")
    print(f"US Letter (612x792): {info['letter_ok']}")
    print(f"Type-3 fonts      : {info['type3_fonts']}")
    print(f"Non-empty metadata: {info['metadata_nonempty']}")
    if blind:
        print("Blind leak check  : PASSED (0 forbidden strings, 'Anonymous Authors' + AI disclosure verified)")

    if info["type3_fonts"]:
        raise AssertionError(f"Type-3 fonts found: {info['type3_fonts']}")
    if strict_pages and info["pages"] is not None and info["pages"] > 6:
        raise AssertionError(f"Page limit exceeded: {info['pages']} pages (must be <= 6)")
    return info


def build(blind: bool, strict_pages: bool = False, tex_only: bool = False) -> Path:
    if not SRC_TEX.exists():
        raise FileNotFoundError(f"Missing {SRC_TEX}")

    tex = _prepare_tex_source(blind=blind)
    stem = "paper_blind_submission" if blind else "paper_camera_ready"
    out_tex = PAPER_DIR / f"{stem}.tex"
    out_pdf = PAPER_DIR / f"{stem}.pdf"
    out_tex.write_text(tex, encoding="utf-8")

    if tex_only:
        print(f"Wrote clean source: {out_tex} (blind={blind}, source leak check passed)")
        return out_tex

    pdflatex = _find_tool("pdflatex")
    bibtex = _find_tool("bibtex")
    if not pdflatex or not bibtex:
        print(f"\nNOTE: pdflatex/bibtex not found locally. Generated {out_tex} instead.")
        print("Upload it alongside numbers.tex, references.bib, and figures/ to Overleaf,")
        print(f"download the PDF as {out_pdf}, and run:")
        flag = "--blind" if blind else "--camera-ready"
        print(f"    python build_paper.py {flag} --audit-pdf {out_pdf}")
        return out_tex

    print(f"Using pdflatex: {pdflatex}")
    try:
        _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", out_tex.name], PAPER_DIR)
        _run([bibtex, stem], PAPER_DIR)
        _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", out_tex.name], PAPER_DIR)
        _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", out_tex.name], PAPER_DIR)
    finally:
        for ext in (".tex", ".aux", ".log", ".bbl", ".blg", ".out"):
            f = PAPER_DIR / f"{stem}{ext}"
            if f.exists():
                f.unlink()

    audit_pdf(out_pdf, blind=blind, strict_pages=strict_pages)
    return out_pdf


def main() -> None:
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--blind", action="store_true", help="Double-blind submission mode")
    grp.add_argument("--camera-ready", action="store_true", help="Non-blind camera-ready mode")
    ap.add_argument("--tex-only", action="store_true", help="Emit clean .tex for Overleaf without compiling")
    ap.add_argument("--audit-pdf", type=Path, help="Audit an existing PDF (e.g., downloaded from Overleaf)")
    ap.add_argument("--strict-pages", action="store_true", help="Fail if compiled PDF exceeds 6 pages")
    args = ap.parse_args()

    if args.audit_pdf:
        audit_pdf(args.audit_pdf, blind=args.blind, strict_pages=args.strict_pages)
    else:
        build(blind=args.blind, strict_pages=args.strict_pages, tex_only=args.tex_only)


if __name__ == "__main__":
    main()
