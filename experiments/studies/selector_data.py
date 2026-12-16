"""Fixed reviewer schedules, public masks and reproducible citation splits."""

from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "filters"))
import data as e6

CITATION = ("Cora", "PubMed", "CiteSeer")
HETEROPHILY = ("Roman-empire", "Amazon-ratings", "Tolokers")
DATASETS = CITATION + HETEROPHILY
MASK_ROOT_SEED = 20261210
SEEDS = (4000, 4001, 4002)


class IneligibleMask(ValueError):
    """A prescribed mask lacks the labels or partition needed for a paired fit."""


def transfer_roster(datasets=DATASETS):
    for name in datasets:
        masks = [("public", 0), *(("fresh", k) for k in range(10))] if name in CITATION else [
            ("supplied", k) for k in range(10)
        ]
        for scheme, split in masks:
            for seed in SEEDS:
                yield dict(instance_id=f"transfer/{name}/{scheme}/{split}/{seed}", dataset=name,
                           stage="real", split=split, panel=scheme, cell=name, seed=seed,
                           config=dict(mask_root_seed=MASK_ROOT_SEED if scheme == "fresh" else None))


def pilot_roster():
    for item in e6.manifest("full"):
        if (item["stage"], item["panel"]) == ("assessment", "A"):
            yield dict(item, instance_id="pilot-length/" + item["instance_id"])


def fresh_masks(y, dataset, split, eligible=None):
    """Independent mask draw at the public citation label budgets."""
    rng = np.random.default_rng([MASK_ROOT_SEED, CITATION.index(dataset), split])
    eligible = np.ones(len(y), dtype=bool) if eligible is None else eligible
    train = np.zeros(len(y), dtype=bool)
    for label in np.unique(y[eligible]):
        members = np.flatnonzero((y == label) & eligible)
        if len(members) < 20:
            raise IneligibleMask(f"{dataset} class {label} has fewer than 20 vertices.")
        train[rng.permutation(members)[:20]] = True
    remainder = rng.permutation(np.flatnonzero(eligible & ~train))
    if len(remainder) < 1500:
        raise IneligibleMask(f"{dataset} cannot supply 500 validation and 1000 test nodes.")
    val = np.zeros_like(train)
    test = np.zeros_like(train)
    val[remainder[:500]] = True
    test[remainder[500:1500]] = True
    return train, val, test


@lru_cache(maxsize=1)
def load_graph(name, cache):
    from local_graphs import HeterophilousGraphDataset, Planetoid

    if name in CITATION:
        graph = Planetoid(root=str(cache / name), name=name, split="public")[0]
    else:
        graph = HeterophilousGraphDataset(root=str(cache / name), name=name)[0]
    return graph


def transfer_prepare(item, cache):
    start = perf_counter()
    name, split, scheme = item["dataset"], item["split"], item["panel"]
    graph = load_graph(name, cache)
    x, y, raw_edges = graph.x.numpy(), graph.y.numpy(), graph.edge_index.numpy()
    load_s = perf_counter() - start
    start = perf_counter()
    eligible = np.ones(len(y), dtype=bool)
    if name == "CiteSeer":
        # The Planetoid loader fills gaps between published test indices with
        # zero label vectors before argmax. Retain these vertices as graph input.
        public_test = graph.test_mask.numpy()
        labeled_test = np.flatnonzero(public_test)
        test_span = slice(labeled_test[0], labeled_test[-1] + 1)
        eligible[test_span] = public_test[test_span]
    if scheme == "fresh":
        train, val, test = fresh_masks(y, name, split, eligible)
    else:
        train, val, test = [
            (m if m.ndim == 1 else m[:, split]).numpy().astype(bool)
            for m in (graph.train_mask, graph.val_mask, graph.test_mask)
        ]
    if (not all(mask.any() for mask in (train, val, test))
            or np.any((train.astype(np.int8) + val + test) > 1)
            or np.any((train | val | test) & ~eligible)
            or len(np.unique(y[train])) != len(np.unique(y[eligible]))):
        raise IneligibleMask(f"Empty or overlapping mask, or missing training class, for {item['instance_id']}.")

    n = len(y)
    a, b = raw_edges
    pairs = np.unique(np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b))
    u, v = np.divmod(pairs, n)
    mask = u != v
    u, v = u[mask], v[mask]
    edges = np.stack((np.r_[u, v], np.r_[v, u]))
    degree = np.bincount(edges[0], minlength=n)
    train_x = x[train]
    std = train_x.std(axis=0)
    x = np.ascontiguousarray((x - train_x.mean(axis=0)) / np.where(std > 1e-8, std, 1), dtype="float32")
    elapsed = perf_counter() - start
    data = dict(x=x, y=y, edge_index=edges, train=train, val=val, test=test, stage="real",
                preprocess_seconds=elapsed, track_auc=name == "Tolokers")
    data["diagnose"] = lambda: e6.diagnostics(data, degree, u, v)
    stats = dict(n=n, m=len(u), F=x.shape[1], nnz=edges.shape[1], classes=np.unique(y).tolist(),
                 mean_degree=float(degree.mean()), degree_cv=float(degree.std()/max(degree.mean(), 1e-12)),
                 isolates=int((degree == 0).sum()), train=int(train.sum()), val=int(val.sum()), test=int(test.sum()),
                 load_or_generate_seconds=load_s, preprocess_seconds=elapsed,
                 unused=int((~(train | val | test)).sum()), label_ineligible=int((~eligible).sum()))
    return data, stats


def prepare(item, cache):
    return e6.prepare(item, cache) if item["dataset"] == "synthetic" else transfer_prepare(item, cache)
