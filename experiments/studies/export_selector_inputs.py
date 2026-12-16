"""Extract the previously frozen model and development targets without reading test results."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent


def extract(database, output):
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        meta = {r[0]: json.loads(r[1]) for r in db.execute(
            "SELECT key,value FROM meta WHERE key IN ('frozen','frozen_utc','experiment')"
        )}
        by_instance = {}
        for r in db.execute("""
            SELECT i.instance_id, i.seed, i.panel, i.cell, i.config_json, r.mode, r.val_acc, d.values_json
            FROM instances i JOIN runs r USING(instance_id)
            JOIN dev_diagnostics d USING(instance_id)
            WHERE i.stage='development' AND r.mode LIKE 'reference:%'
            ORDER BY i.panel, i.seed, i.cell, r.mode
        """):
            key = r["instance_id"]
            if key not in by_instance:
                by_instance[key] = dict(instance_id=key, seed=r["seed"], stage="development", split=0,
                                        dataset="synthetic", panel=r["panel"], cell=r["cell"],
                                        config=json.loads(r["config_json"]), diagnostics=json.loads(r["values_json"]),
                                        targets={})
            by_instance[key]["targets"][r["mode"].split(":", 1)[1]] = r["val_acc"]
    if not by_instance or any(set(row["targets"]) != set(meta["frozen"]["candidates"])
                              for row in by_instance.values()):
        raise ValueError("Original development roster is incomplete.")
    result = dict(format=1, original="results/e6.db",
                  development=list(by_instance.values()), **meta)
    output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Packed {len(by_instance)} development instances and the existing frozen rules.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parents[1] / "results/e6.db")
    parser.add_argument("--out", type=Path, default=HERE / "selector_inputs.json")
    args = parser.parse_args()
    extract(args.source, args.out)
