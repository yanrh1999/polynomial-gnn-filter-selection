"""Independent ER/SBM expansion of pilot-001. Run commands from the project root.

python experiments/studies/expand_pilot.py run --db pilot-expansion.db
python experiments/studies/expand_pilot.py status --db pilot-expansion.db
python experiments/studies/expand_pilot.py summarize --db pilot-expansion.db --json pilot-summary.json

The same run command resumes at the next unrecorded fit. --max-fits bounds the
work in one invocation. Each fit keeps the original 30 s cap, 2 s checkpoint,
sampled 4 GiB limit and 200 updates. The expansion has no overall wall-clock
deadline. The fixed assessment roster, rather than time, determines its size.
"""

import argparse
import io
import json
import platform
import sqlite3
import sys
import zlib
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# pipeline sets the single-thread environment before importing NumPy/SciPy.
from pipeline import build_schedule, fit, identifier
from analyze import summarize
from core import graph_and_operator, signal_and_targets
import numpy as np
import scipy
from scipy.sparse import csr_matrix


def protocol():
    frozen = json.loads((HERE / "pilot_freeze.json").read_text(encoding="utf-8"))
    seeds = list(range(100, 120))
    cfg = dict(frozen["original_config"], partitions={
        "development": {}, "within": {"er": seeds, "sbm": seeds}, "family": {}
    })
    manifest = {
        "study": "reviewer_e1_e2_expansion_v1", "origin": frozen["origin"],
        "config": cfg, "models": frozen["models"],
        "operational_budget": "Original per-fit limits; no aggregate deadline across sessions.",
        "inference": "New graphs only. Paired effects averaged within each graph, then "
                     "equally across graphs within family. Pointwise 95% percentile "
                     "intervals conditional on the development fit, 2000 graph resamples.",
    }
    return manifest, build_schedule(cfg)["assessment"]


def dumps(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


def initialize(db, manifest):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS pilot_manifest (id INTEGER PRIMARY KEY, json TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS pilot_sessions (
            id INTEGER PRIMARY KEY, started TEXT DEFAULT CURRENT_TIMESTAMP, environment TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS pilot_inputs (
            family TEXT, graph INTEGER, payload BLOB, error TEXT, PRIMARY KEY(family, graph));
        CREATE TABLE IF NOT EXISTS pilot_fits (
            run_id TEXT PRIMARY KEY, family TEXT, graph INTEGER, replicate INTEGER, feature TEXT,
            target TEXT, degree INTEGER, basis TEXT, status TEXT NOT NULL, session_id INTEGER,
            log_gap REAL, validation_mse REAL, test_mse_noisy REAL, test_mse_noiseless REAL,
            test_normalized_mse REAL, record_zlib BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS pilot_analysis (name TEXT PRIMARY KEY, json TEXT NOT NULL);
    """)
    with db:
        db.execute("INSERT OR IGNORE INTO pilot_manifest VALUES (1,?)", (dumps(manifest),))
        persisted = db.execute("SELECT json FROM pilot_manifest WHERE id=1").fetchone()[0]
        if json.loads(persisted) != manifest:
            raise ValueError("This database belongs to a different roster or frozen estimator set.")


def graph_inputs(db, cfg, family, graph):
    row = db.execute("SELECT payload,error FROM pilot_inputs WHERE family=? AND graph=?",
                     (family, graph)).fetchone()
    if row is None:
        try:
            _, shift, eig, vectors, _ = graph_and_operator(cfg, family, graph)
            arrays = dict(data=shift.data, indices=shift.indices, indptr=shift.indptr)
            for rep in cfg["replicates"]:
                cells, mask, retained, _, _ = signal_and_targets(cfg, family, graph, rep, eig, vectors)
                arrays[f"mask_{rep}"] = mask
                arrays["retained"] = np.array(retained)
                for (feature, target), values in cells.items():
                    arrays[f"cell_{rep}_{feature}_{target}"] = np.stack(values)
            archive = io.BytesIO()
            np.savez_compressed(archive, **arrays)
            row = (archive.getvalue(), None)
        except (ValueError, np.linalg.LinAlgError) as err:
            row = (None, str(err))
        with db:
            db.execute("INSERT OR IGNORE INTO pilot_inputs VALUES (?,?,?,?)", (family, graph, *row))
        # A second runner may already have generated the same input on another host.
        return graph_inputs(db, cfg, family, graph)
    if row[1] is not None:
        return None, None, row[1]
    with np.load(io.BytesIO(row[0]), allow_pickle=False) as archive:
        data = dict(archive)
    shift = csr_matrix((data.pop("data"), data.pop("indices"), data.pop("indptr")),
                       shape=(cfg["n"], cfg["n"]))
    return shift, data, None


def save_fit(db, cfg, run, inputs, session):
    shift, data, error = inputs
    test_mse = truth_mse = normalized_mse = None
    if error is not None:
        record = {"run": run, "status": "generation_failure", "phase": "shared_input", "error": error}
    else:
        rep, feature, target = run["replicate"], run["feature"], run["target"]
        x, truth, y = data[f"cell_{rep}_{feature}_{target}"]
        mask = data[f"mask_{rep}"]
        record = fit(cfg, run, shift, x, truth, y, mask,
                     {"global": float("inf"), "partition": float("inf")})
        record["retained_low_dimension"] = int(data["retained"])
        last = record.get("last_state") or {}
        if "predictions" in last and "target_energy" in record:
            test = mask[cfg["train_nodes"] + cfg["validation_nodes"]:]
            pred = np.asarray(last["predictions"])[test]
            test_mse = float(np.mean((pred - y[test]) ** 2))
            truth_mse = float(np.mean((pred - truth[test]) ** 2))
            normalized_mse = truth_mse / max(record["target_energy"], 1e-12)
    last = record.get("last_state") or {}
    columns = ("family", "graph", "replicate", "feature", "target", "degree", "basis")
    values = (identifier(run), *(run[c] for c in columns), record["status"], session,
              record.get("log_relative_gap_200"), last.get("validation_mse"),
              test_mse, truth_mse, normalized_mse, zlib.compress(dumps(record).encode()))
    with db:
        db.execute("INSERT OR IGNORE INTO pilot_fits VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values)


def coverage(db, schedule):
    rows = db.execute("SELECT status,count(*) FROM pilot_fits GROUP BY status")
    statuses = dict(rows)
    return {"planned_fits": len(schedule), "recorded_fits": sum(statuses.values()),
            "missing_fits": len(schedule) - sum(statuses.values()), "statuses": statuses}


def run_fits(db, manifest, schedule, maximum):
    cfg = manifest["config"]
    finished = {r[0] for r in db.execute("SELECT run_id FROM pilot_fits")}
    pending = [r for r in schedule if identifier(r) not in finished]
    if not pending:
        return
    env = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
           "scipy": scipy.__version__, "threads_per_blas": 1}
    with db:
        session = db.execute("INSERT INTO pilot_sessions(environment) VALUES (?)",
                             (dumps(env),)).lastrowid
    # Keep only shared synthetic inputs in memory. Candidate designs are evaluated afresh.
    @lru_cache(maxsize=None)
    def inputs(family, graph):
        return graph_inputs(db, cfg, family, graph)

    for index, run in enumerate(pending[:maximum], 1):
        save_fit(db, cfg, run, inputs(run["family"], run["graph"]), session)
        if index % 64 == 0:
            print(f"{len(finished) + index}/{len(schedule)} recorded", flush=True)


def analysis(db, manifest, schedule, counts):
    if counts["missing_fits"]:
        raise ValueError(f"{counts['missing_fits']} scheduled fits are still pending. Resume with run.")
    records = []
    for (payload,) in db.execute("SELECT record_zlib FROM pilot_fits ORDER BY run_id"):
        record = json.loads(zlib.decompress(payload))
        # Keep full trajectories on disk; omit per-update clocks and dense vectors in RAM.
        record.pop("update_times", None)
        for key in ("last_state", "checkpoint"):
            state = record.get(key) or {}
            state.pop("predictions", None)
            state.pop("theta", None)
        records.append(record)
    detail = summarize(manifest["config"], records, manifest["models"], schedule)
    e2 = [{k: v for k, v in row.items() if k not in ("graph_details", "curve_eligibility")}
          for row in detail["e2_contrasts"]]
    summary = {
        **counts, "study": manifest["study"], "inference": manifest["inference"],
        "graph_seeds_by_family": manifest["config"]["partitions"]["within"],
        "eligible_gap_200": detail["eligible_gap_200"],
        "planned_degree_curves": len(schedule) // len(manifest["config"]["degrees"]),
        "complete_degree_curves": sum(c["complete"] for c in detail["degree_curves"]),
        "e1_units": "Earlier minus later MAE in log10 relative training gap at 200 updates.",
        "e1_graph_mae": detail.get("graph_mae", []),
        "e1_graph_intervals": detail.get("paired_graph_intervals", {}),
        "e2_units": "Paired difference in useful degree, left cell minus right cell.",
        "e2_graph_intervals": e2,
        "candidate_settings": detail["candidate_settings"],
    }
    with db:
        db.executemany("INSERT OR REPLACE INTO pilot_analysis VALUES (?,?)",
                       ((key, dumps(value)) for key, value in {**detail, "summary": summary}.items()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status", "summarize"):
        sub = subcommands.add_parser(name)
        sub.add_argument("--db", type=Path, required=True)
        if name == "run":
            sub.add_argument("--max-fits", type=int, help="Stop after this many additional fits.")
        if name != "status":
            sub.add_argument("--json", type=Path, help="Write the completed graph-level summary here.")
    args = parser.parse_args()
    if getattr(args, "max_fits", None) is not None and args.max_fits < 1:
        parser.error("--max-fits must be positive")
    if args.command != "run" and not args.db.is_file():
        parser.error("Database does not exist. Initialize it with run.")
    if getattr(args, "json", None) and args.json.resolve() == args.db.resolve():
        parser.error("--json and --db require different paths")
    manifest, schedule = protocol()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db, timeout=60)
    try:
        if args.command == "run":
            initialize(db, manifest)
            run_fits(db, manifest, schedule, args.max_fits)
        else:
            row = db.execute("SELECT json FROM pilot_manifest WHERE id=1").fetchone()
            if not row or json.loads(row[0]) != manifest:
                parser.error("The database and supplied frozen inputs describe different studies.")
        counts = coverage(db, schedule)
        print(json.dumps(counts), flush=True)
        if args.command == "status" or (args.command == "run" and counts["missing_fits"]):
            return
        if counts["missing_fits"]:
            parser.error("The schedule is incomplete. Resume it with run.")
        saved = db.execute("SELECT json FROM pilot_analysis WHERE name='summary'").fetchone()
        summary = json.loads(saved[0]) if saved else analysis(db, manifest, schedule, counts)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.json.with_suffix(args.json.suffix + ".tmp")
            temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(args.json)
        print(f"Graph-level summary saved in {args.db} (pilot_analysis, name='summary').")
    finally:
        db.close()


if __name__ == "__main__":
    main()
