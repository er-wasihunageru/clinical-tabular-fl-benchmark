"""
package_submission — Generates pinned `requirements.txt`, `README.md` with exact
dataset MD5 checksums, audits `paper_ijcnn2027/paper.pdf` for IEEE PDF eXpress
compliance, and builds `ijcnn2027_reproducibility_bundle.zip`.
"""
from __future__ import annotations

import importlib.metadata
import platform
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
CSV_DIR = RES_DIR / "csv"
PAPER_DIR = ROOT / "paper_ijcnn2027"
FENCE = "`" * 3


def write_requirements() -> Path:
    pkgs = [
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "torch",
        "tabpfn",
        "matplotlib",
        "pytest",
    ]
    lines = [f"# Python {platform.python_version()} ({platform.system()} {platform.machine()})"]
    for pkg in pkgs:
        try:
            ver = importlib.metadata.version(pkg)
            lines.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"# {pkg} (not installed)")
    req_path = ROOT / "requirements.txt"
    req_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return req_path


def write_readme() -> Path:
    ds_df = pd.read_csv(CSV_DIR / "dataset_reproducibility_table.csv")
    ds_lines = [
        "| Dataset | Partition | Final $N$ | Encoded $d$ | Positives (%) | Missing Cells | Raw File | MD5 Checksum |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for _, r in ds_df.iterrows():
        ds_lines.append(
            f"| {r['Label']} (`{r['Dataset']}`) | {r['Partition']} | {int(r['FinalRecords']):,} | "
            f"{int(r['EncodedDim'])} | {int(r['Positives']):,} ({r['PositivePct']:.2f}%) | "
            f"{int(r['MissingCells']):,} | `{r['File']}` | `{r['MD5']}` |"
        )
    ds_table_md = "\n".join(ds_lines)

    readme = (
        "# Leakage-Controlled Evaluation of Federated Learning for Clinical Tabular Prediction\n\n"
        "Reproducible benchmark codebase, disjoint development-seed tuning configurations, "
        "statistical summaries, and vector figures accompanying the paper.\n\n"
        "## Environment & Installation\n\n"
        f"Tested on Python {platform.python_version()} with PyTorch CUDA support (`--device cuda`). "
        "Install exact dependencies via:\n\n"
        f"{FENCE}bash\npip install -r requirements.txt\n{FENCE}\n\n"
        "## Datasets & Checksums\n\n"
        "Place raw dataset files inside `./data/` (or call `fedbench.ensure_data('data', include_large=True)`):\n\n"
        f"{ds_table_md}\n\n"
        "## Reproducing All Experiments & Paper Tables\n\n"
        "1. **Verify leakage-control and statistical invariants (52 tests):**\n"
        f"   {FENCE}bash\n   pytest -q -rs test_fedbench.py\n   {FENCE}\n"
        "2. **Run equal-budget (12-trial) tuning on disjoint development seeds (`1001, 1002, 1003`):**\n"
        f"   {FENCE}bash\n"
        "   python tune_dev.py --device cpu --n-jobs 12 --datasets heart_4site stroke pima breast_cancer kidney\n"
        "   python tune_dev.py --device cuda --datasets diabetes_130 cdc_diabetes\n"
        f"   {FENCE}\n"
        "3. **Execute all evaluation stages (`main_small`, `main_large`, `pitfall`, `focal`, `realism`):**\n"
        f"   {FENCE}bash\n   python run_all_experiments.py --stage all --device cuda\n   {FENCE}\n"
        "4. **Compute statistical summaries, TOST/ROPE equivalence, and TrueType vector figures:**\n"
        f"   {FENCE}bash\n   python analysis.py\n   {FENCE}\n\n"
        "## Repository Contents\n\n"
        "* `fedbench.py`: Core leakage-controlled FL benchmark engine (`FedAvg`, `FedProx`, `FedAdam`, `FedYogi`, "
        "`FedAvg-SGD`, `SCAFFOLD`, `FedNova`, `AdaptiveFedProx`, `FedXGBoost`, parity baselines, `TabPFN-v2`, "
        "calibration metrics, and pitfall ablation switches).\n"
        "* `tune_dev.py`: Equal-budget hyperparameter search on disjoint development seeds.\n"
        "* `run_all_experiments.py`: Resumable runner for main benchmarks, pitfall ablations, focal-loss ablations, "
        "4-site Heart LOSO, and client-scaling sweeps.\n"
        "* `analysis.py`: Nadeau--Bengio corrected paired tests, Holm multiplicity adjustment, TOST, Bayesian ROPE, "
        "and `pdf.fonttype = 42` figure generation.\n"
        "* `test_fedbench.py`: Automated verification suite (52 tests covering test-fold invariance, preprocessing "
        "isolation, algorithm math, and manuscript-vs.-CSV table parity).\n"
        "* `results/csv/` & `results/tables/`: Verified summary CSVs and confidence intervals.\n"
        "* `results/tuning/` & `results/manifests/`: Selected hyperparameters and exact run configurations.\n"
    )
    readme_path = ROOT / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    return readme_path


def audit_pdf() -> dict:
    pdf_path = PAPER_DIR / "paper.pdf"
    assert pdf_path.exists(), f"Missing {pdf_path}"
    raw = pdf_path.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b", raw))
    has_type3 = b"/Type3" in raw
    mbox = re.search(rb"/MediaBox\s*\[\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    page_size = f"{mbox.group(3).decode()}x{mbox.group(4).decode()} pt" if mbox else "unknown"
    size_kb = round(len(raw) / 1024.0, 1)
    assert 1 <= pages <= 6, f"Page count {pages} exceeds 6-page limit"
    assert not has_type3, "Type-3 bitmap font detected in paper.pdf"
    return dict(
        file=str(pdf_path),
        pages=pages,
        page_size=page_size,
        type3_fonts=has_type3,
        size_kb=size_kb,
    )


def build_release_zip() -> Path:
    zip_path = ROOT / "ijcnn2027_reproducibility_bundle.zip"
    include_files = [
        "README.md",
        "requirements.txt",
        "fedbench.py",
        "tune_dev.py",
        "run_all_experiments.py",
        "analysis.py",
        "test_fedbench.py",
        "results/paper_numbers.json",
    ]
    include_dirs = [
        "results/csv",
        "results/tables",
        "results/tuning",
        "results/manifests",
        "results/figures",
    ]
    added = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in include_files:
            fp = ROOT / rel
            if fp.exists():
                zf.write(fp, arcname=rel)
                added += 1
        for drel in include_dirs:
            dpath = ROOT / drel
            if dpath.exists():
                for fp in sorted(dpath.rglob("*")):
                    if fp.is_file():
                        zf.write(fp, arcname=fp.relative_to(ROOT).as_posix())
                        added += 1
    size_mb = round(zip_path.stat().st_size / (1024.0 * 1024.0), 2)
    print(f"Created {zip_path.name}: {added} files ({size_mb} MB).")
    return zip_path


def main() -> None:
    req = write_requirements()
    rdm = write_readme()
    pdf_info = audit_pdf()
    zp = build_release_zip()
    print(f"Wrote {req.name} and {rdm.name}.")
    print(f"PDF Compliance Audit: {pdf_info}")
    print(f"Reproducibility Bundle Ready: {zp}")


if __name__ == "__main__":
    main()
