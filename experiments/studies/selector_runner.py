"""Resumable reviewer extension for selector transfer and pilot duration."""

import argparse
from contextlib import closing
import inspect
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from selector_data import DATASETS, HERE, IneligibleMask, pilot_roster, prepare, transfer_roster
from storage import open_durable_db
from policy import CANDIDATES, MODES, choose, fit
from run_e6 import SCHEMA, encode, save, session_info, stamp

LENGTHS = (5, 10, 20)
SENSITIVITY = ("pilot", "enhanced", "search")
TRANSFER = (*("reference:" + c for c in CANDIDATES), *MODES)
EXT_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviewer_schedule(
    instance_id TEXT, mode TEXT, position INTEGER, PRIMARY KEY(instance_id,mode));
CREATE TABLE IF NOT EXISTS reviewer_development(
    instance_id TEXT, candidate TEXT, pilot_json TEXT, PRIMARY KEY(instance_id,candidate));
CREATE TABLE IF NOT EXISTS reviewer_ineligible(instance_id TEXT PRIMARY KEY, reason TEXT NOT NULL);
"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r} in the original evaluator.")
    return source.replace(old, new)


def clone(fn, namespace, patches=()):
    lines, lineno = inspect.getsourcelines(fn)
    source = "".join(lines)
    for old, new in patches:
        source = replace_once(source, old, new)
    exec(compile("\n" * (lineno - 1) + source, fn.__code__.co_filename, "exec"), namespace)
    return namespace[fn.__name__]


def test_auc(data, batch, logits, scored):
    """Descriptive post-clock AUC for binary Tolokers."""
    from scipy.stats import rankdata
    started = perf_counter()
    try:
        truth = np.asarray(data["y"])[np.asarray(data["test"], dtype=bool)]
        positive = truth == 1
        n_pos = int(positive.sum())
        n_neg = len(truth) - n_pos
        if not n_pos or not n_neg or not np.isin(truth, (0, 1)).all():
            return dict(roc_auc=None, roc_auc_reason="test mask must contain both binary labels")
        if not scored:
            auc = 0.5
        else:
            if batch.classes.tolist() != [0, 1]:
                return dict(roc_auc=None, roc_auc_reason="unexpected training classes")
            array = logits.detach().cpu().numpy()[data["test"]]
            ranks = rankdata(array[:, 1] - array[:, 0])
            auc = float((ranks[positive].sum() - n_pos*(n_pos+1)/2)/(n_pos*n_neg))
        return dict(roc_auc=auc, roc_auc_seconds=perf_counter()-started)
    except (RuntimeError, MemoryError, ValueError) as exc:
        return dict(roc_auc=None, roc_auc_reason=repr(exc), roc_auc_seconds=perf_counter()-started)


def make_evaluator(training, length):
    namespace = {**vars(training), "PILOT_UPDATES": length, "_review_auc": test_auc}
    clone(training._pilot_record, namespace)
    if length == 5:
        clone(training._checkpoint, namespace, (
            ('if better and clock.room(reserve=True):',
             'if better and (phase != "pilot" or fit.step % 10 == 0) and clock.room(reserve=True):'),
        ))

    return clone(training.evaluate, namespace, (
        ('if fit.step % PILOT_UPDATES == 0 and clock.room():',
         'if (fit.step % 10 == 0 or (phase == "pilot" and fit.step == PILOT_UPDATES)) and clock.room():'),
        ('    pilot_seconds = 0.0\n', '    pilot_seconds = 0.0\n    selection_pilots = ()\n'),
        ('                pilot_seconds = clock.wall() - pilot_start\n',
         '                pilot_seconds = clock.wall() - pilot_start\n                selection_pilots = tuple(pilots)\n'),
        ('    return record\n',
         '    record["selection_pilots"] = selection_pilots\n'
         '    if data.get("track_auc"):\n'
         '        record.update(_review_auc(data, batch, logits if scored is not None else None, scored is not None))\n'
         '    return record\n'),
    ))


def collect_development(candidate, seed, training, torch, batch, clock):
    instance = training._new_fit(candidate, batch, seed, clock)

    def features():
        with torch.no_grad():
            logits = training._forward(instance, batch, clock, "checkpoint")
            loss = torch.nn.functional.cross_entropy(logits[batch.train], batch.train_y).item()
            acc = (logits[batch.val].argmax(dim=1) == batch.val_y).float().mean().item()
        return float(loss), float(acc)

    initial, _ = features()
    if not np.isfinite(initial) or initial <= 0:
        raise FloatingPointError(f"Missing initial loss for development pilot {seed}/{candidate}")
    scores = {}
    for step in range(1, 21):
        training._update(instance, batch, clock)
        if step in (5, 20):
            loss, acc = features()
            if not np.isfinite(loss) or not np.isfinite(acc):
                raise FloatingPointError(f"Nonfinite development pilot {seed}/{candidate}/{step}")
            scores[str(step)] = dict(val_acc=acc, loss_change=(initial-loss)/initial)
    return scores


def freeze_lengths(db, inputs, training, torch, device, cache):
    if db.execute("SELECT count(*) FROM meta WHERE key IN ('frozen_5','frozen_20')").fetchone()[0] == 2:
        return
    development = inputs["development"]
    targets = {item["instance_id"]: item for item in development}
    for index, item in enumerate(development, 1):
        key = item["instance_id"]
        saved = {r[0] for r in db.execute("SELECT candidate FROM reviewer_development WHERE instance_id=?", (key,))}
        if len(saved) == len(CANDIDATES):
            continue
        data, _ = prepare(item, cache)
        clock = training._Clock(device)
        batch = training._Batch(data, device)
        for candidate in CANDIDATES:
            if candidate in saved:
                continue
            if candidate != "identity":
                batch.prepare_operator(data, clock)
            scores = collect_development(candidate, item["seed"], training, torch, batch, clock)
            with db:
                db.execute("INSERT INTO reviewer_development VALUES(?,?,?)", (key, candidate, encode(scores)))
        print(f"Development features {index}/{len(development)}", flush=True)
    records = {5: [], 20: []}
    for key, candidate, scores in db.execute(
        "SELECT instance_id,candidate,pilot_json FROM reviewer_development ORDER BY instance_id,candidate"
    ):
        item = targets[key]
        scores = json.loads(scores)
        for length in records:
            records[length].append(dict(instance_id=key, seed=item["seed"], candidate=candidate,
                                         val_acc=item["targets"][candidate], diagnostics=item["diagnostics"],
                                         pilots={candidate: scores[str(length)]}))
    models = [(f"frozen_{length}", encode(fit(rows))) for length, rows in records.items()]
    with db:
        db.executemany("INSERT INTO meta VALUES(?,?)", models)
        db.execute("INSERT INTO meta VALUES('reviewer_freeze_utc',?)", (encode(stamp()),))


def load_frozen(db, length):
    return json.loads(db.execute("SELECT value FROM meta WHERE key=?", (f"frozen_{length}",)).fetchone()[0])


def plan_schedule(db, module, datasets):
    if module == "transfer":
        roster = list(transfer_roster(datasets))
        settings = [(10, m) for m in TRANSFER]
    else:
        roster = list(pilot_roster())
        settings = [(length, mode) for length in LENGTHS for mode in SENSITIVITY]
    schedule = {}
    with db:
        for item in roster:
            key = item["instance_id"]
            order = list(settings)
            np.random.default_rng([20261210, *map(ord, key)]).shuffle(order)
            schedule[key] = order
            db.execute("INSERT OR IGNORE INTO instances VALUES(?,?,?,?,?,?,?,?,?)",
                       (key, item["stage"], item["panel"], item["cell"], item["seed"], item["dataset"],
                        item["split"], encode(item["config"]), None))
            db.executemany("INSERT OR IGNORE INTO reviewer_schedule VALUES(?,?,?)",
                           [(key, f"p{length}/{mode}", pos) for pos, (length, mode) in enumerate(order, 1)])
    return roster, schedule


def run_decisions(db, args, training, device, session):
    lengths = (10,) if args.action == "transfer" else LENGTHS
    frozen = {length: load_frozen(db, length) for length in lengths}
    evaluators = {length: make_evaluator(training, length) for length in lengths}
    roster, schedule = plan_schedule(db, args.action, args.datasets)
    count = 0
    ineligible = {r[0] for r in db.execute("SELECT instance_id FROM reviewer_ineligible")}
    for index, item in enumerate(roster, 1):
        key = item["instance_id"]
        done = {r[0] for r in db.execute("SELECT mode FROM runs WHERE instance_id=?", (key,))}
        pending = [(n, m) for n, m in schedule[key] if f"p{n}/{m}" not in done]
        if not pending or key in ineligible:
            continue
        try:
            data, stats = prepare(item, args.cache)
        except IneligibleMask as exc:
            with db:
                db.execute("INSERT INTO reviewer_ineligible VALUES(?,?)", (key, str(exc)))
            print(f"Skipped {key} | {exc}", flush=True)
            continue
        saved = db.execute("SELECT stats_json FROM instances WHERE instance_id=?", (key,)).fetchone()[0]
        if saved:
            stats = json.loads(saved)
        else:
            stats["calibration_s"] = training._fresh_calibration(data, device)
            with db:
                db.execute("UPDATE instances SET stats_json=? WHERE instance_id=?", (encode(stats), key))
        data.update(calibration_s=stats["calibration_s"], preprocess_seconds=stats["preprocess_seconds"])
        for length, mode in pending:
            model = frozen[length]
            run_id = f"p{length}/{mode}"
            data["pilot_chooser"] = lambda pilots, diagnostics: choose(model, "pilot", pilots, {}, item["seed"])
            try:
                result = evaluators[length](
                    data, mode, lambda pilots, diagnostics: choose(model, mode, pilots, diagnostics, item["seed"]),
                    item["seed"], device,
                )
                result["pilot_length"] = length
                save(db, key, run_id, session, result)
            except Exception as exc:
                with db:
                    db.execute("INSERT INTO errors(instance_id,mode,utc,reason) VALUES(?,?,?,?)",
                               (key, run_id, stamp(), repr(exc)))
                raise
            count += 1
            if args.limit and count >= args.limit:
                return
        print(f"{args.action} {index}/{len(roster)} instances | {count} new rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("transfer", "pilot-length", "freeze", "status", "analyze"))
    parser.add_argument("--inputs", type=Path, default=HERE / "selector_inputs.json")
    parser.add_argument("--db", type=Path, default=Path("results/selector.db"))
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit requires a positive number of new decisions.")
    if args.action in ("status", "analyze"):
        from selector_analysis import inspect_database
        inspect_database(args.db, write=args.action == "analyze")
        return

    import torch
    import training

    inputs = json.loads(args.inputs.read_text(encoding="utf-8-sig"))
    if tuple(inputs["frozen"]["candidates"]) != CANDIDATES or training.CANDIDATES != CANDIDATES:
        raise RuntimeError("Candidate ordering differs from the archived frozen rules.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA device is unavailable.")
    torch.set_num_threads(1)
    with closing(open_durable_db(args.db)) as db:
        db.executescript(SCHEMA + EXT_SCHEMA)
        saved = db.execute("SELECT value FROM meta WHERE key='frozen_10'").fetchone()
        if saved and json.loads(saved[0]) != inputs["frozen"]:
            raise ValueError("This database uses different original coefficients.")
        definition = encode(dict(inputs=inputs, device=str(device),
                                 device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                 torch_version=torch.__version__, numpy_version=np.__version__))
        with db:
            db.execute("INSERT OR IGNORE INTO meta VALUES('reviewer_definition',?)", (definition,))
            if db.execute("SELECT value FROM meta WHERE key='reviewer_definition'").fetchone()[0] != definition:
                raise ValueError("Resume with the same frozen inputs and runtime stack or choose a separate database.")
            db.execute("INSERT OR IGNORE INTO meta VALUES('frozen_10',?)", (encode(inputs["frozen"]),))
            db.execute("INSERT OR IGNORE INTO meta VALUES('original_freeze_utc',?)", (encode(inputs["frozen_utc"]),))
        session = session_info(db, device, torch)
        parameter = torch.nn.Parameter(torch.zeros(1, device=device))
        optimizer = torch.optim.Adam([parameter])
        parameter.sum().backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if args.action in ("freeze", "pilot-length"):
            freeze_lengths(db, inputs, training, torch, device, args.cache)
        if args.action != "freeze":
            run_decisions(db, args, training, device, session)


if __name__ == "__main__":
    main()
