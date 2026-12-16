"""Run each study locally, keeping datasets and outputs outside version control."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "experiments" / "studies"
FILTERS = ROOT / "experiments" / "filters"
STAGES = ("regression", "duration", "transfer", "tuning")


def run(program, *arguments):
    subprocess.run([sys.executable, "-u", str(program), *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(*STAGES, "all", "demo", "summary"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--sources", type=Path, default=ROOT / "sources")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    db = out / "selector.db"
    if args.study == "demo":
        run(FILTERS / "run_e6.py", "--device", "cuda", "--profile", "demo",
            "--stage", "development", "--limit", 1, "--db", out / "demo.db")
        return
    if args.study == "summary":
        if not db.is_file():
            parser.error("Run duration or transfer first.")
        run(STUDIES / "selector_runner.py", "analyze", "--db", db)
        return
    for study in STAGES if args.study == "all" else [args.study]:
        if study == "regression":
            run(STUDIES / "expand_pilot.py", "run", "--db", out / "regression.db",
                "--json", out / "regression.json")
        elif study == "tuning":
            run(STUDIES / "tune_models.py", "--results", out,
                "--cache", args.data.resolve(), "--sources", args.sources.resolve())
            run(STUDIES / "summarize_tuning.py", out)
        else:
            action = "pilot-length" if study == "duration" else "transfer"
            run(STUDIES / "selector_runner.py", action, "--db", db,
                "--cache", args.data.resolve(), "--device", "cuda")
            run(STUDIES / "selector_runner.py", "analyze", "--db", db)


if __name__ == "__main__":
    main()
