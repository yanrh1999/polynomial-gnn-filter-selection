"""Frozen E6 policies. Accuracies are fractions, loss_change is relative to step zero."""
import random
import time
from collections import Counter, defaultdict

import numpy as np


CANDIDATES = ("identity", "heat1", "heat3", "cheb2", "cheb4", "cheb8")
MODES = ("fixed", "random", "search", "pilot", "enhanced", "no_local")
PENALTIES = (0.1, 1.0, 10.0)
DIAGNOSTICS = ("log_n", "log_mean_degree", "degree_cv", "excess_homophily",
               "local_dispersion", "edge_coverage", "local_coverage",
               "feature_smoothness", "zero_feature_norm")


def _number(x):
    return float(x) if x is not None and np.isfinite(float(x)) else np.nan


def _raw(candidate, pilots, diagnostics, keys):
    pilot = (pilots or {}).get(candidate) or {}
    return [_number(pilot.get(k)) for k in ("val_acc", "loss_change")] + [
        _number((diagnostics or {}).get(k)) for k in keys
    ]


def _scale(raw):
    med = [float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else 0.
           for col in raw.T]
    x = _impute(raw, med)
    sd = x.std(axis=0)
    return {"median": med, "mean": x.mean(axis=0).tolist(),
            "sd": np.where(sd > 1e-12, sd, 1.).tolist()}


def _impute(x, med):
    missing = ~np.isfinite(x)
    return np.column_stack((np.where(missing, med, x), missing.astype(float)))


def _design(raw, ci, scale):
    x = (_impute(raw, scale["median"]) - scale["mean"]) / scale["sd"]
    indicator = np.eye(len(CANDIDATES))[ci]
    # Shared slopes plus a candidate-specific slope adjustment for every input.
    interactions = (indicator[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    return np.column_stack((indicator, x, interactions))


def _ridge(x, y, penalties):
    xm, ym = x.mean(axis=0), y.mean()
    u, s, vt = np.linalg.svd(x - xm, full_matrices=False)
    z = u.T @ (y - ym)
    for penalty in penalties:
        beta = vt.T @ ((s / (s*s + penalty)) * z)
        yield beta, float(ym - xm @ beta)


def _model(rows, keys):
    ci = np.array([CANDIDATES.index(r["candidate"]) for r in rows])
    raw = np.asarray([_raw(r["candidate"], r["pilots"], r["diagnostics"], keys) for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    y = np.array([r["val_acc"] for r in rows], dtype=float)
    sse = np.zeros(len(PENALTIES))
    oof = np.empty((len(PENALTIES), len(y)))
    fold_sizes = {}
    for seed in sorted(set(seeds)):
        hold = seeds == seed
        fold_sizes[str(seed)] = int(hold.sum())
        scale = _scale(raw[~hold])
        train = _design(raw[~hold], ci[~hold], scale)
        test = _design(raw[hold], ci[hold], scale)
        for j, (beta, intercept) in enumerate(_ridge(train, y[~hold], PENALTIES)):
            oof[j, hold] = test @ beta + intercept
            sse[j] += np.square(oof[j, hold] - y[hold]).sum()
    best = int(np.argmin(sse))
    penalty = PENALTIES[best]
    scale = _scale(raw)
    beta, intercept = next(_ridge(_design(raw, ci, scale), y, [penalty]))
    return {"keys":keys, "scale":scale, "coef":beta.tolist(), "intercept":intercept,
            "penalty":penalty, "oof_mse":dict(zip(map(str,PENALTIES),(sse/len(y)).tolist())),
            "fold_sizes":fold_sizes, "oof_predictions":oof[best].tolist()}


def fit(rows):
    """Fit three regressions on identical development endpoints. Diagnostics must
    be the runner's permissible selector inputs, never instance stats/configs.
    Local agreement dispersion and coverage keys must contain 'local'.
    """
    start = time.perf_counter()
    rows = list(rows)
    seen = set()
    by_instance = defaultdict(dict)
    for r in rows:
        if r.get("stage", "development") != "development" or r.get("panel") == "C":
            raise ValueError("fit accepts development endpoints only")
        c, instance = r["candidate"], r["instance_id"]
        if c not in CANDIDATES or (instance,c) in seen:
            raise ValueError(f"Unknown or duplicate endpoint: {instance}, {c}")
        seen.add((instance,c))
        if np.isfinite(_number(r["val_acc"])):
            if not 0 <= float(r["val_acc"]) <= 1:
                raise ValueError("val_acc must be in [0, 1]")
            by_instance[instance][c] = r
    complete = [group for group in by_instance.values() if len(group)==len(CANDIDATES)]
    if not complete:
        raise ValueError("No complete development instance")
    for group in complete:
        if len({r["seed"] for r in group.values()}) != 1:
            raise ValueError("All candidates on an instance must share one base seed")
    train = [group[c] for group in complete for c in CANDIDATES]
    if len({r["seed"] for r in train}) < 2:
        raise ValueError("Grouped development CV needs at least two distinct seeds")
    keys = list(DIAGNOSTICS)
    nonlocal_keys = [k for k in keys if k not in ("local_dispersion", "local_coverage")]
    scores = {c:float(np.mean([g[c]["val_acc"] for g in complete])) for c in CANDIDATES}
    models = {mode:_model(train, subset) for mode, subset in
              (("pilot", []), ("enhanced", keys), ("no_local", nonlocal_keys))}
    return {"version":1, "candidates":list(CANDIDATES), "fixed":max(CANDIDATES,key=scores.get),
            "development_scores":scores, "models":models, "development_rows":len(train),
            "oof_row_order":[[r["instance_id"],r["candidate"]] for r in train],
            "excluded_instances":len({i for i,c in seen})-len(complete),
            "seed_rows":dict(Counter(str(r["seed"]) for r in train)),
            "policy_training_seconds":time.perf_counter()-start}


def choose(frozen, mode, pilots, diagnostics, seed):
    """Return the selected candidate ID. The runner records time and fallback reason."""
    order = frozen["candidates"]
    if mode == "fixed":
        return frozen["fixed"]
    if mode == "random":
        return random.Random(int(seed)).choice(order)
    if mode not in ("search","pilot","enhanced","no_local"):
        raise ValueError(f"Unknown policy {mode}")
    pilots = pilots or {}
    available = [c for c in order if np.isfinite(_number((pilots.get(c) or {}).get("val_acc")))]
    if not available:
        return "identity"
    if mode == "search":
        return max(available, key=lambda c: float(pilots[c]["val_acc"]))
    model = frozen["models"][mode]
    raw = np.asarray([_raw(c,pilots,diagnostics,model["keys"]) for c in available])
    ci = [CANDIDATES.index(c) for c in available]
    pred = _design(raw,ci,model["scale"]) @ model["coef"] + model["intercept"]
    return available[int(np.argmax(pred))]
