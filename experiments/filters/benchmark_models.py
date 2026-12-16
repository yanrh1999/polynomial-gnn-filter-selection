"""Model adapters for the secondary benchmark.

The runner supplies the features, graph, masks, optimizer and scoring. The
authors' model classes come from the pinned node-classification suites. This
reuses their forward models under the study's inputs and training settings.
"""

from contextlib import contextmanager
from functools import lru_cache
import importlib.util
from itertools import count
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn

if __package__:
    from .advanced_models import ADVANCED_MODELS, advanced_config, build_advanced
    from .hermnet import HermNet, herm_config
    from .model_sources import UPSTREAM
else:
    from advanced_models import ADVANCED_MODELS, advanced_config, build_advanced
    from hermnet import HermNet, herm_config
    from model_sources import UPSTREAM


# Keep stable IDs for the runner and SQLite keys.
_MODELS = {
    "mlp": ("bernnet", "MLP", "Two-layer feature-only MLP from the BernNet suite"),
    "gcn": ("bernnet", "GCN_Net", "Two GCNConv layers from the BernNet suite"),
    "sgc": ("pyg", "SGConv", "Fixed degree-K propagation followed by one linear readout"),
    "chebnet": ("chebnetii", "ChebNet", "Two ChebConv layers, each with K+1 terms"),
    "appnp": ("bernnet", "APPNP_Net", "Two-layer MLP followed by K restart iterations"),
    "gprgnn": ("bernnet", "GPRGNN", "Two-layer MLP and a learned signed PPR-initialized filter"),
    "bernnet": ("bernnet", "BernNet", "Two-layer MLP and nonnegative Bernstein coefficients"),
    "chebnetii": ("chebnetii", "ChebNetII", "Main-suite MLP and nonnegative Chebyshev interpolation samples"),
}
MODELS = (*_MODELS, *ADVANCED_MODELS, "hermnet", "arma")
_PROP_DROPOUT = {"gprgnn", "bernnet", "chebnetii"}
_SEQUENCE = count()


def model_config(name, *, hidden=64, degree=8, dropout=0.5):
    """Return JSON-ready architecture and source provenance for the runner."""
    if name in ADVANCED_MODELS:
        return advanced_config(name, hidden=hidden, degree=degree, dropout=dropout)
    if name == "hermnet":
        return herm_config(hidden=hidden, degree=degree, dropout=dropout)
    if name == "arma":
        return dict(model=name, source_suite="pyg", source={"class":"torch_geometric.nn.ARMAConv",
                    "url":"https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.ARMAConv.html"},
                    architecture="Two ARMAConv blocks with an intermediate ReLU", hidden=hidden,
                    stacks=3, iterations_per_block=2, shared_weights=True, dropout=dropout,
                    skip_dropout=dropout, degree=None, output="logits")
    suite, class_name, architecture = _MODELS[name]
    degree_used = name not in {"mlp", "gcn"}
    return {
        "model": name,
        "architecture": architecture,
        "fidelity": "modern PyG SGC" if suite == "pyg" else "upstream comparison model with shared study training",
        "source_suite": suite,
        "source": (
            {"url": "https://github.com/pyg-team/pytorch_geometric", "class": "torch_geometric.nn.SGConv"}
            if suite == "pyg" else
            {"url": UPSTREAM[suite]["url"], "revision": UPSTREAM[suite]["revision"],
             "file": UPSTREAM[suite]["files"][0], "class": class_name}
        ),
        "hidden": None if name == "sgc" else int(hidden),
        "degree": int(degree) if degree_used else None,
        "degree_scope": "per_layer" if name == "chebnet" else "propagation_steps" if degree_used else None,
        "chebconv_terms_per_layer": int(degree) + 1 if name == "chebnet" else None,
        "dropout": None if name == "sgc" else float(dropout),
        "propagation_dropout": float(dropout) if name in _PROP_DROPOUT else None,
        "restart_alpha": 0.1 if name in {"appnp", "gprgnn"} else None,
        "gpr_init": "PPR" if name == "gprgnn" else None,
        "sgc_cached": False if name == "sgc" else None,
        "output": "logits" if suite == "pyg" else "log_softmax",
    }


@contextmanager
def _aliases(modules):
    # The authors' files import siblings by bare name. These aliases exist
    # only while loading each file, including the generic name "utils".
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load_file(path, aliases=None):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run setup_benchmark.py --repo with the same source root.")
    # PyG's MessagePassing inspector needs the defining module in sys.modules.
    name = f"_e6_benchmark_{path.stem}_{next(_SEQUENCE)}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        with _aliases(aliases or {}):
            spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@lru_cache(maxsize=None)
def _suite_models(root, suite):
    source = UPSTREAM[suite]
    paths = [root / source["directory"] / path for path in source["files"]]
    if suite == "bernnet":
        return _load_file(paths[0], {"Bernpro": _load_file(paths[1])})
    helpers = _load_file(paths[3])
    chebnetii = _load_file(paths[1], {"utils": helpers})
    chebbase = _load_file(paths[2])
    return _load_file(paths[0], {"ChebnetII_pro": chebnetii, "Chebbase_pro": chebbase})


class _ARMAClassifier(nn.Module):
    def __init__(self, inputs, hidden, outputs, dropout):
        super().__init__()
        from torch_geometric.nn import ARMAConv
        settings = dict(num_stacks=3, num_layers=2, shared_weights=True, dropout=dropout)
        self.first = ARMAConv(inputs, hidden, **settings)
        self.last = ARMAConv(hidden, outputs, act=None, **settings)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.first(x, edge_index).relu()
        return self.last(self.dropout(h), edge_index)


class _DataModel(nn.Module):
    def __init__(self, implementation, configuration):
        super().__init__()
        self.implementation = implementation
        self.benchmark_config = configuration

    def forward(self, x, edge_index):
        return self.implementation(SimpleNamespace(x=x, edge_index=edge_index))


def build_model(name, num_features, num_classes, *, repo, hidden=64, degree=8, dropout=0.5):
    """Return a fresh module with forward(x, edge_index) for full-batch CE."""
    if name not in MODELS:
        raise ValueError(f"Unknown benchmark model {name!r}. Available: {', '.join(MODELS)}")
    config = model_config(name, hidden=hidden, degree=degree, dropout=dropout)
    if config.get("degree") is not None and degree < 1:
        raise ValueError("The benchmark propagation degree must be at least one.")
    if name in ADVANCED_MODELS:
        return build_advanced(name, num_features, num_classes, repo=repo, hidden=hidden,
                              degree=degree, dropout=dropout).float()
    if name == "hermnet":
        return HermNet(num_features, num_classes, hidden=hidden, degree=degree, dropout=dropout).float()
    if name == "arma":
        model = _ARMAClassifier(num_features, hidden, num_classes, dropout)
        model.benchmark_config = config
        return model.float()
    if name == "sgc":
        from torch_geometric.nn import SGConv
        model = SGConv(int(num_features), int(num_classes), K=int(degree), cached=False)
        model.benchmark_config = config
        return model.float()

    suite, class_name, _ = _MODELS[name]
    models = _suite_models(Path(repo).expanduser().resolve(), suite)
    dataset = SimpleNamespace(num_features=int(num_features), num_classes=int(num_classes))
    args = SimpleNamespace(hidden=int(hidden), K=int(degree), dropout=float(dropout),
                           dprate=float(dropout), alpha=0.1, Init="PPR")
    implementation = getattr(models, class_name)(dataset, args)
    return _DataModel(implementation, config).float()
