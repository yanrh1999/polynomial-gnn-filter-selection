"""Fixed-coordinate HermNet for node classification, from Wu (arXiv:2609.28979v1)."""

import math

import torch
from torch import nn
from torch_geometric.utils import degree as node_degree
from torch_geometric.utils import remove_self_loops, to_undirected


def herm_config(hidden, degree, dropout):
    """Describe the equation-based implementation and the benchmark settings."""
    return {
        "model": "hermnet",
        "source_suite": "paper_reimplementation",
        "source": {
            "author": "Shuang Wu",
            "url": "https://arxiv.org/html/2609.28979v1",
            "locations": "Sections 3.1–3.2, Eqs. (1), (2), (5), (6), Algorithm 1; "
                         "Section 5.1 classification initialization; Appendix C.3 citation setup",
        },
        "fidelity": "Fixed-coordinate Simple HermNet with Appendix C.3 dropout sites "
                    "and shared benchmark training",
        "architecture": "Two-layer nodewise ReLU MLP followed by a classwise Hermite filter",
        "hidden": int(hidden),
        "degree": int(degree),
        "degree_scope": "maximum_polynomial_order",
        "operator": "S = L - I = -D^(-1/2) A D^(-1/2)",
        "graph": "binary undirected, deduplicated, raw self-loops removed",
        "coordinates": {"mu": 1.0, "s": 1.0},
        "basis": "normalized probabilists' Hermite",
        "coefficients": "unrestricted per order and class, initialized to the identity filter",
        "reference_calibration": False,
        "response_normalization": False,
        "derivative_penalty": 0.0,
        "dropout": float(dropout),
        "dropout_sites": ["input", "hidden", "pre_filter_logits"],
        "output": "logits",
    }


def _shifted_laplacian(edge_index, n, dtype):
    # Section 3 uses D^(-1/2) = 0 at isolates. Their entire row in S is zero.
    edges, _ = remove_self_loops(edge_index)
    edges = to_undirected(edges, num_nodes=n)
    row, col = edges
    inv_sqrt = node_degree(row, num_nodes=n, dtype=dtype).clamp_min(1).rsqrt()
    weights = -inv_sqrt[row] * inv_sqrt[col]
    # to_undirected coalesces and lexicographically sorts the binary edges.
    return torch.sparse_coo_tensor(edges, weights, (n, n), is_coalesced=True)


class HermNet(nn.Module):
    def __init__(self, num_features, num_classes, hidden, degree, dropout):
        super().__init__()
        if degree < 0:
            raise ValueError("HermNet requires a nonnegative polynomial degree.")
        self.first = nn.Linear(num_features, hidden)
        self.last = nn.Linear(hidden, num_classes)
        self.dropout = nn.Dropout(dropout)
        self.degree = degree
        coefficients = torch.zeros(degree + 1, num_classes)
        coefficients[0].fill_(1.0)
        self.theta = nn.Parameter(coefficients)
        self.benchmark_config = herm_config(hidden, degree, dropout)

    def forward(self, x, edge_index):
        hidden = self.first(self.dropout(x)).relu()
        previous = self.dropout(self.last(self.dropout(hidden)))
        logits = previous * self.theta[0]
        if self.degree == 0:
            return logits
        shift = _shifted_laplacian(edge_index, x.size(0), previous.dtype)
        current = torch.sparse.mm(shift, previous)
        logits = logits + current * self.theta[1]
        for k in range(1, self.degree):
            following = (torch.sparse.mm(shift, current) / math.sqrt(k + 1)
                         - math.sqrt(k / (k + 1)) * previous)
            logits = logits + following * self.theta[k + 1]
            previous, current = current, following
        return logits
