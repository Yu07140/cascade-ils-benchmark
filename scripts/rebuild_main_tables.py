"""Rebuild the primary numerical tables from archived benchmark records."""
import gzip
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def data_rows(text):
    return [
        " ".join(line.split()).replace("Cohort &", "Test set &")
        for line in text.splitlines()
        if "&" in line and line.rstrip().endswith(r"\\")
    ]


def main():
    work = ROOT / "build" / "table_replay"
    sources = ROOT / "data" / "table_sources"
    shutil.copytree(sources, work, dirs_exist_ok=True)
    for source in sources.rglob("*.jsonl.gz"):
        target = (work / source.relative_to(sources)).with_suffix("")
        with gzip.open(source, "rb") as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    step = work / "v6_benchmark/step4_full_multistart"
    (step / "native").mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "code/native/multistart.inc", step / "multistart.inc")
    shutil.copyfile(ROOT / "code/native/ga_search.inc", step / "native/ga_search.inc")
    output = ROOT / "build" / "main_tables"
    subprocess.run([sys.executable, "-B", str(work / "paper/v6/scripts/build_v6_assets.py"),
                    "--tables-only", "--output-dir", str(output)], check=True)
    for name in ("tab_benchmark_summary.tex", "tab_certified.tex", "tab_heft_main.tex",
                 "tab_multistart.tex", "tab_oracle_ablation.tex"):
        published = "tab_workflow_protocol.tex" if name == "tab_benchmark_summary.tex" else name
        expected = (ROOT / "data/manuscript" / published).read_text(encoding="utf8")
        actual = (output / "tables" / name).read_text(encoding="utf8")
        if data_rows(actual) != data_rows(expected):
            raise ValueError(f"Table body changed: {name}")
        print(f"{published}: data rows match manuscript")


if __name__ == "__main__":
    main()
