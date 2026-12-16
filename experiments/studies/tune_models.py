"""Tune each architecture on citation validation masks, then compare paired test fits."""
import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
import random
import sqlite3
import sys
from time import perf_counter

import numpy as np
import optuna
from optuna.trial import TrialState
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "filters"))
from benchmark_models import MODELS, build_model
from data import prepare

DEFAULT = {"lr": 0.01, "updates": 200, "weight_decay": 0.0}
DATASETS = {"Cora": 7, "PubMed": 3}
N_TRIALS = 50


def tensors(name, cache):
    item = dict(dataset=name, split=0, stage="real")
    raw, _ = prepare(item, cache)
    x = torch.as_tensor(raw["x"], device="cuda")
    edges = torch.as_tensor(raw["edge_index"], device="cuda")
    def partition(key):
        nodes = np.flatnonzero(raw[key])
        return (torch.as_tensor(nodes, device="cuda"),
                torch.as_tensor(raw["y"][nodes], device="cuda", dtype=torch.long))
    return (x, edges, partition("train"), partition("val")), lambda: partition("test")


def fit(model_id, name, data, params, seed, sources, test_partition=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x, edges, (train, y_train), (val, y_val) = data
    model = build_model(model_id, x.shape[1], DATASETS[name], hidden=64, degree=8,
                        dropout=0.5, repo=sources).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    best = -1.
    weights = None
    start = perf_counter()
    for step in range(1, params["updates"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x, edges)[train], y_train)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at update {step}")
        loss.backward()
        optimizer.step()
        if step != 1 and step % 10:
            continue
        model.eval()
        with torch.no_grad():
            logits = model(x, edges)[val]
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"nonfinite validation logits at update {step}")
            acc = (logits.argmax(1) == y_val).float().mean().item()
        if acc > best:
            best, epoch = acc, step
            if test_partition is not None:
                weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result = dict(validation=best, selected_update=epoch, seconds=perf_counter()-start)
    if test_partition is not None:
        model.load_state_dict(weights)
        model.eval()
        with torch.no_grad():
            test, truth = test_partition()
            prediction = model(x, edges)[test].argmax(1)
            result["accuracy"] = (prediction == truth).float().mean().item()
    return result


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This study needs a local CUDA-enabled PyTorch installation.")
    args.results.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = {name: tensors(name, args.cache) for name in DATASETS}
    storage = "sqlite:///" + (args.results / "optuna.db").resolve().as_posix()
    with closing(sqlite3.connect(args.results / "tuned-test.db")) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS evaluations(
            model TEXT, dataset TEXT, seed INTEGER, recipe TEXT, params TEXT,
            selected_update INTEGER, validation REAL, accuracy REAL, seconds REAL,
            PRIMARY KEY(model,dataset,seed,recipe))""")
        db.execute("""CREATE VIEW IF NOT EXISTS paired_results AS
            SELECT a.model, a.dataset, a.seed, a.accuracy AS common_accuracy,
                   b.accuracy AS tuned_accuracy, 100*(b.accuracy-a.accuracy) AS delta_pp,
                   b.params AS tuned_params
            FROM evaluations a JOIN evaluations b USING(model,dataset,seed)
            WHERE a.recipe='common' AND b.recipe='tuned'""")
        for index, model in enumerate(MODELS):
            name = "citation-public-v1-" + model
            study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True,
                                        direction="maximize")
            # A single launcher owns these studies. Retry a fit interrupted before completion.
            for abandoned in study.get_trials(states=(TrialState.RUNNING,)):
                study.tell(abandoned.number, state=TrialState.FAIL)
                if {"lr", "updates", "weight_decay"} <= abandoned.params.keys():
                    study.enqueue_trial(abandoned.params)
            if not study.trials:
                study.enqueue_trial(DEFAULT)
            def objective(trial):
                params = dict(lr=trial.suggest_float("lr", 0.001, 0.03, log=True),
                              updates=trial.suggest_categorical("updates", [100, 200, 400]),
                              weight_decay=trial.suggest_categorical("weight_decay", [0., 0.0001, 0.0005, 0.001]))
                scores = {}
                for dataset, (inputs, _) in data.items():
                    scores[dataset] = fit(model, dataset, inputs, params, 4999, args.sources)
                    trial.set_user_attr(dataset, scores[dataset])
                return float(np.mean([s["validation"] for s in scores.values()]))
            while len(study.get_trials(states=(TrialState.COMPLETE,))) < N_TRIALS:
                study = optuna.load_study(study_name=name, storage=storage, sampler=optuna.samplers.TPESampler(
                    seed=20261210 + index * 1000 + len(study.trials)))
                study.optimize(objective, n_trials=1, catch=(FloatingPointError,))
                if sum(t.state == TrialState.FAIL for t in study.trials) > 10:
                    raise RuntimeError(f"Repeated trial failures in {name}; inspect optuna.db")
            for dataset, (inputs, test_partition) in data.items():
                for seed in (4000, 4001, 4002):
                    for recipe, params in (("common", DEFAULT), ("tuned", study.best_params)):
                        key = (model, dataset, seed, recipe)
                        if db.execute("SELECT 1 FROM evaluations WHERE model=? AND dataset=? AND seed=? AND recipe=?", key).fetchone():
                            continue
                        result = fit(model, dataset, inputs, params, seed, args.sources, test_partition)
                        with db:
                            db.execute("INSERT INTO evaluations VALUES(?,?,?,?,?,?,?,?,?)",
                                       (*key, json.dumps(params), result["selected_update"],
                                        result["validation"], result["accuracy"], result["seconds"]))
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--sources", type=Path, default=Path("sources"))
    run(parser.parse_args())
