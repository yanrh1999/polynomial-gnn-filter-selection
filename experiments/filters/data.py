"""E6 schedule, paired graph generator, public dataset loaders and decision-time diagnostics."""
from itertools import product
from time import perf_counter
import numpy as np
from scipy.sparse import csr_matrix

DATASETS = ("Cora", "PubMed", "Roman-empire", "Amazon-ratings")


def manifest(profile):
    tiny = profile == "demo"
    for stage in ("development", "assessment"):
        seeds = range(100, 103 if tiny else 108) if stage == "development" else range(1000, 1002 if tiny else 1012)
        for seed in seeds:
            for h, local, strength in product((0.2, 0.5, 0.8), (False, True), (0.3, 1.0)):
                base = dict(n=1024, d=12, h=h, local=local, strength=strength, width=16,
                            irregular=False, train_fraction=0.2, geometric=False)
                def entry(panel, params, seed_id=seed):
                    cell = "-".join(f"{k}{v}" for k, v in params.items())
                    return dict(instance_id=f"{stage}/{seed_id}/{cell}", stage=stage, panel=panel,
                                seed=seed_id, cell=cell, dataset="synthetic", split=0, config=params)
                if tiny and (local or strength == 1.0 or h == 0.5):
                    continue
                yield entry("A", base)
                if h == 0.5 and strength == 0.3:
                    for key, values in (("n", (512, 4096)), ("d", (6, 24)), ("width", (4, 64)),
                                        ("irregular", (True,)), ("train_fraction", (0.05,))):
                        for val in values:
                            yield entry("B", dict(base, **{key: val}))
                    if stage == "assessment":
                        yield entry("C", dict(base, geometric=True), seed+1000)
    if not tiny:
        for dataset in DATASETS:
            for split in range(1 if dataset in DATASETS[:2] else 10):
                for seed in (4000, 4001, 4002):
                    yield dict(instance_id=f"real/{dataset}/{split}/{seed}", stage="real", panel="real",
                               seed=seed, cell=dataset, dataset=dataset, split=split, config={})


def generator(seed, stream, block=0):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, block]))


def synthetic(cfg, seed):
    n, h, width = cfg["n"], cfg["h"], cfg["width"]
    ids = np.arange(n)
    y = (ids % 2).astype(np.int64)
    region = ids // 2 % 2
    w = np.where(ids // 4 % 2, 1.5, 0.5) if cfg["irregular"] else np.ones(n)
    pos = generator(seed, 1).random((n, 2))
    delta = min(0.4, h-0.05, 0.95-h) if cfg["local"] else 0.0

    def blocks():
        for start in range(0, n, 64):
            ii = ids[start:start+64, None]
            same = y[ii] == y
            inside = region[ii] == region
            q = h + delta * inside * (2*region[ii]-1)
            weights = w[ii] * w * np.where(inside, 0.8, 0.2) * np.where(same, q, 1-q)
            if cfg["geometric"]:
                diff = np.abs(pos[ii]-pos)
                near = (np.minimum(diff, 1-diff)**2).sum(axis=2) < 0.25**2
                weights *= np.where(near, 2.0, 0.5)
            weights *= ii < ids
            yield start, weights, same

    within = between = 0.0
    for _, weights, same in blocks():
        within += weights[same].sum()
        between += weights[~same].sum()
    expected = n * cfg["d"] / 2
    edges = []
    for start, weights, same in blocks():
        probability = weights * np.where(same, expected*h/within, expected*(1-h)/between)
        if probability.max() > 1:
            raise ValueError("Infeasible Bernoulli probability")
        # Fixed stride pairs the same vertex pairs across different n.
        u = generator(seed, 2, start).random((len(weights), 4096))[:, :n]
        i, j = np.nonzero(u < probability)
        edges.append(np.stack((i+start, j)))
    forward = np.concatenate(edges, axis=1)
    edge = np.concatenate((forward, forward[::-1]), axis=1)
    x = generator(seed, 3).standard_normal((n, 64)).astype("float32")[:, :width].copy()
    direction = generator(seed, 4).standard_normal(4)
    x[:, :4] += cfg["strength"]*(2*y[:, None]-1)*direction/np.linalg.norm(direction)
    priority = generator(seed, 5).random(n)
    train, val = np.zeros(n, bool), np.zeros(n, bool)
    for cls in (0, 1):
        group = ids[y == cls]
        group = group[np.argsort(priority[group])]
        nv, nt = int(len(group)*0.2), int(len(group)*cfg["train_fraction"])
        val[group[:nv]] = True
        train[group[nv:nv+nt]] = True
    perm = generator(seed, 6).permutation(n)
    return x[perm], y[perm], np.argsort(perm)[edge], train[perm], val[perm], (~(train|val))[perm]


def real_data(name, split, cache):
    from local_graphs import Planetoid, HeterophilousGraphDataset
    cls = Planetoid if name in DATASETS[:2] else HeterophilousGraphDataset
    kwargs = dict(split="public") if cls is Planetoid else {}
    graph = cls(root=str(cache/name), name=name, **kwargs)[0]
    masks = []
    for source in (graph.train_mask, graph.val_mask, graph.test_mask):
        masks.append((source if source.ndim == 1 else source[:, split]).numpy().astype(bool))
    return graph.x.numpy(), graph.y.numpy(), graph.edge_index.numpy(), *masks


def prepare(item, cache):
    load_start = perf_counter()
    if item["dataset"] == "synthetic":
        raw = synthetic(item["config"], item["seed"])
    else:
        raw = real_data(item["dataset"], item["split"], cache)
    t = perf_counter()
    x, y, edges, train, val, test = raw
    n = len(y)
    src, dst = edges
    # Canonical simple undirected graph, including datasets stored as directed arcs.
    codes = np.unique(np.minimum(src, dst).astype(np.int64)*n + np.maximum(src, dst))
    u, v = np.divmod(codes, n)
    keep = u != v
    u, v = u[keep], v[keep]
    edge = np.stack((np.r_[u,v], np.r_[v,u]))
    degree = np.bincount(edge[0], minlength=n)
    train_x = x[train]
    std = train_x.std(axis=0)
    x = np.ascontiguousarray((x-train_x.mean(axis=0))/np.where(std>1e-8,std,1),dtype=np.float32)
    prep = perf_counter()-t
    data = dict(x=x,y=y,edge_index=edge,train=train,val=val,test=test,stage=item["stage"],
                preprocess_seconds=prep)
    data["diagnose"] = lambda: diagnostics(data, degree, u, v)
    stats = dict(n=n,m=len(u),F=x.shape[1],nnz=edge.shape[1],mean_degree=float(degree.mean()),
                 load_or_generate_seconds=t-load_start, preprocess_seconds=prep,
                 degree_cv=float(degree.std()/degree.mean()),degree_quantiles=np.quantile(degree,[0,.25,.5,.75,.9,.99,1]).tolist(),
                 isolates=int((degree==0).sum()),train=int(train.sum()),val=int(val.sum()),test=int(test.sum()))
    return data,stats


def diagnostics(data, degree, u, v):
    y, train, x = data["y"], data["train"], data["x"]
    mask = train[u] & train[v]
    a,b = u[mask],v[mask]
    counts = np.bincount(np.r_[a,b], minlength=len(y))
    equal = y[a] == y[b]
    agree = np.bincount(np.r_[a[equal],b[equal]],minlength=len(y))
    valid = train & (counts>=2)
    excess = None
    if len(a)>=20:
        shares = np.bincount(np.r_[y[a],y[b]])/(2*len(a))
        excess = float(equal.mean() - shares@shares)
    inv = 1/np.sqrt(np.maximum(degree,1))
    i,j = data["edge_index"]
    p = csr_matrix(((inv[i]*inv[j]).astype("float32"),(i,j)),shape=(len(y),len(y)))
    norm = float(np.einsum("ij,ij->",x,x,dtype=np.float64))
    smooth = 1-float(np.einsum("ij,ij->",x,p@x,dtype=np.float64))/norm if norm else None
    return dict(log_n=float(np.log(len(y))), log_mean_degree=float(np.log(max(degree.mean(),1e-12))),
                degree_cv=float(degree.std()/max(degree.mean(),1e-12)),excess_homophily=excess,
                local_dispersion=float((agree[valid]/counts[valid]).std()) if valid.sum()>=10 else None,
                edge_coverage=float(len(a)/max(len(u),1)),local_coverage=float(valid.sum()/train.sum()),
                feature_smoothness=smooth,zero_feature_norm=int(norm==0))


def descriptive(data):
    """Retrospective graph summaries, never passed to a policy."""
    i,j = data["edge_index"]
    y,train = data["y"],data["train"]
    deg = np.bincount(i,minlength=len(y))
    same = y[i]==y[j]
    local = np.bincount(i[same],minlength=len(y))/np.maximum(1,deg)
    tt = train[i] & train[j]
    labeled_degree = np.bincount(i[tt], minlength=len(y))
    eligible = train & (labeled_degree >= 2)
    quantiles = [0,.25,.5,.75,1]
    endpoint = np.bincount(y[i[tt]])/max(1,int(tt.sum()))
    bins = {}
    for lo,hi in ((1,4),(5,9),(10,19),(20,np.inf)):
        mask=(deg>=lo)&(deg<=hi)
        bins[str(lo)] = dict(count=int(mask.sum()), quantiles=np.quantile(local[mask],[0,.25,.5,.75,1]).tolist() if mask.any() else [])
    return dict(realized_h=float(same.mean()),local_h_by_degree=bins,train_edges=int(tt.sum()//2),
                local_eligible_train_nodes=int(eligible.sum()),
                eligible_node_degree_quantiles=np.quantile(deg[eligible],quantiles).tolist() if eligible.any() else [],
                train_edge_h=float(same[tt].mean()) if tt.any() else None,
                train_chance_agreement=float(endpoint@endpoint) if tt.any() else None)
