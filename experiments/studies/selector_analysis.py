"""Read committed reviewer selector rows and summarize paired comparisons."""

from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean, median

POLICIES = ("fixed", "random", "search", "pilot", "enhanced", "no_local")


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return fmean(values) if values else None


def pairs_by_block(instances, measurements):
    """Average real optimizer repeats within a split or synthetic conditions within a seed."""
    blocks = defaultdict(list)
    for key, value in measurements.items():
        item = instances[key]
        block = item["split"] if item["stage"] == "real" else item["seed"]
        blocks[str(block)].append(value)
    return {key: dict(n=len(group), mean_pp=fmean(group)) for key, group in sorted(blocks.items())}


def comparison(instances, observations, left, right, metric):
    diffs = {}
    for key in instances:
        a = observations[key].get(left, {}).get(metric)
        b = observations[key].get(right, {}).get(metric)
        if a is not None and b is not None:
            diffs[key] = 100*(a-b)
    blocks = pairs_by_block(instances, diffs)
    return dict(pairs=len(diffs), expected=len(instances),
                equal_block_mean_pp=mean(x["mean_pp"] for x in blocks.values()), blocks=blocks,
                by_instance_pp=diffs)


def changed_effect(instances, original, alternative):
    a = original["by_instance_pp"]
    b = alternative["by_instance_pp"]
    shifts = {key: b[key]-a[key] for key in instances if key in a and key in b}
    blocks = pairs_by_block(instances, shifts)
    return dict(pairs=len(shifts), expected=len(instances), blocks=blocks,
                equal_block_mean_pp=mean(x["mean_pp"] for x in blocks.values()), by_instance_pp=shifts)


def coverage(rows, expected):
    times = [r["elapsed_s"] for r in rows]
    return dict(
        expected=expected, recorded=len(rows), scored=sum(r["test_acc"] is not None for r in rows),
        fallbacks=dict(Counter(r["fallback"] or "none" for r in rows)),
        statuses=dict(Counter(r["status"] for r in rows)),
        choices=dict(Counter(r["candidate"] or "none" for r in rows)),
        ready_pilot_counts=dict(Counter(len(r["selection_pilots"]) for r in rows
                                         if r.get("selection_pilots") is not None)),
        scored_auc=sum(r.get("roc_auc") is not None for r in rows),
        median_charged_seconds=median(times) if times else None,
        median_auc_seconds=median(v) if (v := [r["roc_auc_seconds"] for r in rows if r.get("roc_auc_seconds") is not None]) else None,
        budget_overruns=sum(r["budget_s"] is not None and r["elapsed_s"] > r["budget_s"] for r in rows),
    )


def reference_differences(instances, observations):
    complete = {}
    for key in instances:
        refs = [r for mode, r in observations[key].items() if mode.startswith("p10/reference:")]
        if len(refs) == 6 and all(r["status"] == "ok" and r["test_acc"] is not None for r in refs):
            complete[key] = max(r["test_acc"] for r in refs)
    enhanced = {k:100*(acc-observations[k]["p10/enhanced"]["test_acc"])
                for k, acc in complete.items() if observations[k].get("p10/enhanced", {}).get("test_acc") is not None}
    blocks = pairs_by_block(instances, enhanced)
    return dict(complete_reference_sets=len(complete), pairs=len(enhanced),
                equal_block_mean_pp=mean(row["mean_pp"] for row in blocks.values()), blocks=blocks)


def inspect_database(path, write=True):
    path = Path(path)
    if not path.is_file():
        print(f"No database at {path}")
        return
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        scope = defaultdict(dict)
        instances = {}
        for row in db.execute("SELECT * FROM instances ORDER BY instance_id"):
            item = dict(row)
            key = item["instance_id"]
            instances[key] = item
            module = key.split("/", 1)[0]
            group = f'{module}/{item["dataset"]}/{item["panel"]}'
            scope[group][key] = item
        planned = defaultdict(list)
        for key, mode in db.execute("SELECT instance_id,mode FROM reviewer_schedule"):
            planned[key].append(mode)
        observations = defaultdict(dict)
        for row in db.execute("SELECT * FROM runs ORDER BY instance_id,mode"):
            r = dict(row)
            detail = json.loads(r.pop("details_json"))
            if detail:
                r.update({key: v for key, v in detail.items()
                          if key.startswith("roc_auc") or key == "selection_pilots"})
            observations[r["instance_id"]][r["mode"]] = r
        dev_rows = db.execute("SELECT count(*) FROM reviewer_development").fetchone()[0]
        sessions = [dict(id=r[0], started_utc=r[1], env=json.loads(r[2])) for r in db.execute("SELECT * FROM sessions")]
        errors = [dict(r) for r in db.execute("SELECT * FROM errors")]
        ineligible = dict(db.execute("SELECT instance_id,reason FROM reviewer_ineligible"))
        frozen = [r[0] for r in db.execute("SELECT key FROM meta WHERE key LIKE 'frozen_%' ORDER BY key")]

    output = dict(scheduled=sum(map(len, planned.values())), recorded=sum(map(len, observations.values())),
                  development_feature_rows=dev_rows, frozen=frozen, errors=errors,
                  ineligible_instances=ineligible, sessions=sessions, groups={})
    for group, items in scope.items():
        settings = sorted({m for k in items for m in planned[k]})
        report = dict(instances=len(items), ineligible=sum(k in ineligible for k in items), coverage={})
        for mode in settings:
            group_rows = {k: observations[k][mode] for k in items if mode in observations[k]}
            arm = coverage(list(group_rows.values()), sum(mode in planned[k] for k in items))
            arm["equal_block_means_pct"] = {}
            for metric in ("test_acc", "macro_f1", "roc_auc"):
                blocks = pairs_by_block(items, {k: 100*r[metric] for k, r in group_rows.items()
                                                if r.get(metric) is not None})
                arm["equal_block_means_pct"][metric] = mean(row["mean_pp"] for row in blocks.values())
            report["coverage"][mode] = arm
        if group.startswith("transfer/"):
            metrics = ("test_acc", "macro_f1", "roc_auc") if "/Tolokers/" in group else ("test_acc", "macro_f1")
            report["paired"] = {
                m: {k: comparison(items, observations, "p10/enhanced", f"p10/{k}", m) for k in POLICIES if k != "enhanced"}
                for m in metrics
            }
            report["observed_reference_regret"] = reference_differences(items, observations)
        else:
            contrasts = {length: comparison(items, observations, f"p{length}/enhanced", f"p{length}/pilot", "test_acc")
                         for length in (5, 10, 20)}
            report["enhanced_minus_pilot"] = contrasts
            report["enhanced_minus_search"] = {
                length: comparison(items, observations, f"p{length}/enhanced", f"p{length}/search", "test_acc")
                for length in (5, 10, 20)
            }
            report["change_vs_ten"] = {length: changed_effect(items, contrasts[10], contrasts[length]) for length in (5, 20)}
        output["groups"][group] = report
    print(f"{output['recorded']}/{output['scheduled']} decisions | {dev_rows}/1344 development feature rows"
          f" | {len(ineligible)} ineligible instances | {len(errors)} exceptions", flush=True)
    if write:
        out = path.with_name(path.stem + "-summary.json")
        out.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(out, flush=True)
    return output
