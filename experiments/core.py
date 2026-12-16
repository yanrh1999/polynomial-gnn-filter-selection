"""Data and linear-algebra primitives for the adopted synthetic pilot."""
import math
import numpy as np
from scipy import sparse


def stream(cfg, family, graph, replicate, number):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [cfg['master_seed'], cfg['families'][family], graph, replicate, number])))


def graph_and_operator(cfg, family, graph):
    n = cfg['n']
    rng = stream(cfg, family, graph, 0, 0)
    i, j = np.triu_indices(n, 1)  # lexicographic pairs
    if family == 'geometric':
        coords = rng.random((n, 2))
        delta = np.abs(coords[i] - coords[j])
        delta = np.minimum(delta, 1 - delta)
        keep = np.sum(delta * delta, axis=1) <= 12 / (255 * np.pi)
    else:
        coords = None
        if family == 'er':
            probability = 12 / 255
        else:
            probability = np.where((i < 128) == (j < 128), 20 / 255, 4 / 255)
        keep = rng.random(len(i)) < probability
    i, j = i[keep], j[keep]
    A = sparse.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    d = np.asarray(A.sum(axis=1)).ravel()
    inv = np.zeros_like(d)
    inv[d > 0] = 1 / np.sqrt(d[d > 0])
    S = -sparse.diags(inv) @ A @ sparse.diags(inv)
    L = sparse.eye(n, format='csr') + S
    eigenvalues, U = np.linalg.eigh(L.toarray())
    return A, S.tocsr(), eigenvalues, U, coords


def signal_and_targets(cfg, family, graph, replicate, eigenvalues, U):
    n = cfg['n']
    z = stream(cfg, family, graph, replicate, 1).standard_normal(n)
    noise = stream(cfg, family, graph, replicate, 2).normal(0, cfg['noise_sd'], n)
    permutation = stream(cfg, family, graph, replicate, 3).permutation(n)
    support = eigenvalues <= eigenvalues[min(63, n-1)] + cfg['tie_atol']
    spectral_z = U.T @ z
    xs = {}
    for feature, mask in [('broadband', np.ones(n, dtype=bool)), ('low_band', support)]:
        x = U @ (mask * spectral_z)
        norm = np.linalg.norm(x)
        if norm == 0 or not np.isfinite(norm):
            raise ValueError('zero_or_nonfinite_signal')
        xs[feature] = x * np.sqrt(n) / norm
    responses = {'low': 1 - eigenvalues / 2,
                 'high': np.polynomial.chebyshev.chebval(eigenvalues - 1, [0]*8 + [1])}
    cells = {}
    for feature, x in xs.items():
        for target, response in responses.items():
            truth = U @ (response * (U.T @ x))
            cells[(feature, target)] = (x, truth, truth + noise)
    return cells, permutation, int(support.sum()), z, noise


def basis_matrix(S, x, degree, basis):
    if basis == 'monomial':
        columns = [x]
        for _ in range(degree):
            columns.append(S @ columns[-1])
    elif basis == 'chebyshev':
        columns = [x, S @ x]
        for _ in range(1, degree):
            columns.append(2 * (S @ columns[-1]) - columns[-2])
    elif basis == 'jacobi':
        columns = [x, 2 * (S @ x)]
        for k in range(1, degree):
            columns.append(((2*k+3)*(k+2)*(S @ columns[-1]) -
                            (k+1)*(k+2)*columns[-2]) / ((k+1)*(k+3)))
    elif basis == 'bernstein':
        def t(v):
            return (v + S @ v) / 2
        def one_minus_t(v):
            return (v - S @ v) / 2
        columns = []
        for k in range(degree + 1):
            v = x.copy()
            for _ in range(degree-k):
                v = one_minus_t(v)
            for _ in range(k):
                v = t(v)
            columns.append(math.comb(degree, k) * v)
    else:
        raise ValueError('unknown basis: ' + basis)
    return np.column_stack(columns)


def svd_reference(B, y, rtol):
    u, singular, vt = np.linalg.svd(B, full_matrices=False)
    keep = singular > rtol * singular[0] if singular.size and singular[0] > 0 else np.zeros_like(singular, dtype=bool)
    coef = vt[keep].T @ ((u[:, keep].T @ y) / singular[keep]) if keep.any() else np.zeros(B.shape[1])
    residual = B @ coef - y
    return coef, float(residual @ residual / len(y)), int(keep.sum()), singular


def design_summary(B, rtol):
    singular = np.linalg.svd(B, compute_uv=False)
    keep = singular > rtol * singular[0] if singular.size and singular[0] > 0 else np.zeros_like(singular, dtype=bool)
    rank = int(keep.sum())
    positive_condition = float((singular[0] / singular[rank-1])**2) if rank else None
    norm = np.linalg.norm(B, axis=0)
    mask = norm != 0
    normalized = B[:, mask] / norm[mask]
    ns = np.linalg.svd(normalized, compute_uv=False) if mask.any() else np.array([])
    nk = ns > rtol * ns[0] if ns.size and ns[0] > 0 else np.zeros_like(ns, dtype=bool)
    nr = int(nk.sum())
    npositive = float((ns[0] / ns[nr-1])**2) if nr else None
    return {'gram': (B.T @ B).tolist(), 'normalized_gram': (normalized.T @ normalized).tolist(),
            'zero_columns': int((~mask).sum()), 'rank': rank, 'nullity': B.shape[1]-rank,
            'positive_condition': positive_condition, 'full_condition': positive_condition if rank == B.shape[1] else 'inf',
            'normalized_rank': nr, 'normalized_positive_condition': npositive,
            'normalized_full_condition': npositive if nr == mask.sum() and mask.any() else 'inf',
            'singular_values': singular.tolist()}
