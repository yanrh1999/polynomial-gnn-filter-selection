"""Adapters for the authors' JacobiConv, FavardGNN and OptBasisGNN models."""

from functools import lru_cache, partial
from pathlib import Path
from types import ModuleType

import torch
from torch import nn
from torch.nn import functional as F


EXTRA_UPSTREAM = {
    "jacobiconv": {
        "directory": "JacobiConv",
        "url": "https://github.com/GraphPKU/JacobiConv",
        "branch": "master",
        "revision": "5e9e671fac63e680e0681fa9b4d8074960d2d65e",
        "files": ("impl/PolyConv.py", "impl/models.py", "RealWorld.py"),
    },
    "faroptbasis": {
        "directory": "FarOptBasis",
        "url": "https://github.com/yuziGuo/FarOptBasis",
        "branch": "master",
        "revision": "1e3fdac8ea03b8c98110f740cd79afea9fd4831b",
        "files": (
            "models/FavardNormalNN.py",
            "layers/FavardNormalConv.py",
            "models/NormalBasisNN.py",
            "layers/NormalBasisConv.py",
        ),
    },
}
ADVANCED_MODELS = ("jacobiconv", "favardgnn", "optbasisgnn")
_JACOBI_A = 1.0
_JACOBI_B = 1.0
_JACOBI_BASE_ALPHA = 1.0


def advanced_config(name, *, hidden, degree, dropout):
    """Record the architecture and the settings applied across E6 instances."""
    if name not in ADVANCED_MODELS:
        raise ValueError(f"Unknown advanced benchmark model {name!r}")
    jacobi = name == "jacobiconv"
    suite = "jacobiconv" if jacobi else "faroptbasis"
    source = EXTRA_UPSTREAM[suite]
    config = {
        "source": suite,
        "source_url": source["url"],
        "source_revision": source["revision"],
        "degree": int(degree),
        "degree_scope": "polynomial_order",
        "dropout": float(dropout),
        "propagation_dropout": float(dropout),
        "hidden": None if jacobi else int(hidden),
        "operator": "symmetric degree-normalized adjacency; no self-loops added",
        "training": "E6 features, masks, shared optimizer and validation schedule",
    }
    if jacobi:
        config.update(
            implementation="Upstream PolyConvFrame, JacobiConv and Combination",
            architecture="RealWorld single linear class projection with per-class filters",
            output="logits",
            jacobi_a=_JACOBI_A,
            jacobi_b=_JACOBI_B,
            pcd_base_alpha=_JACOBI_BASE_ALPHA,
            pcd_trainable=True,
            pcd_scale_slots=int(degree) + 1,
            pcd_scales_used=int(degree),
            compatibility="Native PyTorch COO adjacency in place of torch_sparse",
        )
    elif name == "favardgnn":
        config.update(
            implementation="Upstream FavardNormalNN and FavardNormalConv",
            architecture="Linear-ReLU encoder, learned per-channel recurrence, linear readout",
            output="log_softmax",
            sqrt_beta_floor=1e-2,
            compatibility="Provides an import alias for the unused legacy imp module",
        )
    else:
        config.update(
            implementation="Upstream NormalNN and NormalBasisConv",
            architecture="Linear-ReLU encoder, input-adapted per-channel basis, linear readout",
            output="log_softmax",
            column_norm_floor=1e-8,
            column_noise_std=1e-5,
            column_noise_during_eval=True,
        )
    return config


def _native_sparse_tensor(*, row, col, value, sparse_sizes):
    return torch.sparse_coo_tensor(
        torch.stack((row, col)), value, sparse_sizes, device=value.device
    ).coalesce()


@lru_cache(maxsize=None)
def _upstream_classes(root, name):
    # Defer this import because setup_benchmark imports EXTRA_UPSTREAM.
    if __package__:
        from .benchmark_models import _load_file
    else:
        from benchmark_models import _load_file

    suite = "jacobiconv" if name == "jacobiconv" else "faroptbasis"
    checkout = root / EXTRA_UPSTREAM[suite]["directory"]
    if name == "jacobiconv":
        sparse_compat = ModuleType("torch_sparse")
        sparse_compat.SparseTensor = _native_sparse_tensor
        poly = _load_file(checkout / "impl/PolyConv.py", {"torch_sparse": sparse_compat})
        models = _load_file(checkout / "impl/models.py")
        return poly, models

    kernels = ModuleType("layers")
    kernels.__path__ = []
    if name == "favardgnn":
        layer = "FavardNormalConv"
        model = "FavardNormalNN"
        class_name = model
        # Python 3.12 removed imp. This upstream file imports it without using it.
        aliases = {"imp": ModuleType("imp")}
    else:
        layer = "NormalBasisConv"
        model = "NormalBasisNN"
        class_name = "NormalNN"
        aliases = {}
    layer_module = _load_file(checkout / "layers" / f"{layer}.py")
    aliases.update({"layers": kernels, f"layers.{layer}": layer_module})
    model_module = _load_file(checkout / "models" / f"{model}.py", aliases)
    return getattr(model_module, class_name)


class _AdvancedClassifier(nn.Module):
    def __init__(self, implementation, configuration, projection=None, combination=None):
        super().__init__()
        self.implementation = implementation
        self.benchmark_config = configuration
        self.projection = projection
        self.combination = combination
        self._graph_key = None
        self._edge_index = None

    def _bind_graph(self, x, edge_index):
        # All epochs of an E6 instance use one immutable edge tensor.
        key = (x.shape[0], x.dtype)
        if self._edge_index is edge_index and self._graph_key == key:
            return
        from torch_geometric.nn.conv.gcn_conv import gcn_norm

        with torch.inference_mode(False), torch.no_grad():
            indices, weights = gcn_norm(
                edge_index, num_nodes=x.shape[0], add_self_loops=False, dtype=x.dtype,
            )
            if self.projection is None:
                self.implementation.edge_index = indices
                self.implementation.norm_A = weights
            else:
                # Supply the original frame's cached adjacency on x's device.
                # Its legacy constructor moves CUDA tensors to the default GPU.
                self.implementation.adj = _native_sparse_tensor(
                    row=indices[0], col=indices[1], value=weights,
                    sparse_sizes=(x.shape[0], x.shape[0]),
                )
        self._edge_index = edge_index
        self._graph_key = key

    def forward(self, x, edge_index):
        self._bind_graph(x, edge_index)
        if self.projection is None:
            return self.implementation(x)

        basis = self.implementation(self.projection(x), edge_index, None)
        return self.combination(basis)


def build_advanced(name, num_features, num_classes, *, repo, hidden, degree, dropout):
    """Build a model whose trainable parameters exist before the optimizer."""
    config = advanced_config(name, hidden=hidden, degree=degree, dropout=dropout)
    cls = _upstream_classes(Path(repo).expanduser().resolve(), name)
    if name == "jacobiconv":
        poly, models = cls
        basis = partial(poly.JacobiConv, a=_JACOBI_A, b=_JACOBI_B)
        convolution = poly.PolyConvFrame(basis, depth=degree, alpha=_JACOBI_BASE_ALPHA)
        projection = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(num_features, num_classes), nn.Dropout(dropout)
        )
        combination = models.Combination(num_classes, degree + 1)
        return _AdvancedClassifier(convolution, config, projection, combination)

    # The authors' constructors store the operator and initialize all parameters
    # independently of it. Bind the normalized operator on the first forward.
    implementation = cls(
        None, None, num_features, hidden, num_classes, degree, F.relu, dropout, dropout
    )
    return _AdvancedClassifier(implementation, config)

