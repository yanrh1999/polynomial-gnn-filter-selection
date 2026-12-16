"""Pipeline CLI; importing this module does not create inputs or execute fits."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import scipy
from core import stream, graph_and_operator, signal_and_targets, basis_matrix, svd_reference, design_summary


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def load_json(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return json.load(f)


def memory():
    try:
        import psutil
        p = psutil.Process()
        children = p.children(recursive=True)
        return sum(q.memory_info().rss for q in [p] + children if q.is_running()), 'sampled process-tree RSS (psutil)'
    except Exception:
        return None, 'unavailable'


def build_schedule(cfg):
    result = {}
    for part, families in cfg['partitions'].items():
        blocks = [(f, g, r) for f, seeds in families.items() for g in seeds for r in cfg['replicates']]
        blocks.sort(key=lambda b: (cfg['families'][b[0]], b[1], b[2]))
        runs = [(feature, target, degree, basis) for feature in cfg['features'] for target in cfg['targets']
                for degree in cfg['degrees'] for basis in cfg['bases']]
        orders = {b: stream(cfg, *b, 4).permutation(len(runs)).tolist() for b in blocks}
        result[part] = [[{'partition': part, 'family': b[0], 'graph': b[1], 'replicate': b[2],
                          'feature': runs[orders[b][pos]][0], 'target': runs[orders[b][pos]][1],
                          'degree': runs[orders[b][pos]][2], 'basis': runs[orders[b][pos]][3],
                          'position': pos} for b in blocks] for pos in range(len(runs))]
    # Alternate the internally sorted within-family and geometric blocks at each position.
    assessment = []
    for within, family in zip(result['within'], result['family']):
        row = []
        for i in range(max(len(within), len(family))):
            if i < len(within): row.append(within[i])
            if i < len(family): row.append(family[i])
        assessment.extend(row)
    return {'development': [r for row in result['development'] for r in row], 'assessment': assessment}


def identifier(run):
    return '{partition}_{family}_{graph}_{replicate}_{feature}_{target}_{degree}_{basis}'.format(**run)


def fit(cfg, run, S, x, truth, y, mask, deadlines):
    start = time.monotonic()
    phases, trajectory, times = {}, [], []
    result = {'run': run, 'status': 'in_progress', 'phases_seconds': phases, 'trajectory': trajectory,
              'update_times': times, 'checkpoint': None, 'attainment': None, 'reference_flags': []}
    completed = None
    mem_peak = None
    ntrain, nval = cfg['train_nodes'], cfg['validation_nodes']
    train, val = mask[:ntrain], mask[ntrain:ntrain+nval]

    def sample(stage):
        nonlocal mem_peak
        before = time.monotonic()
        try:
            value, method = memory()
            if value is not None: mem_peak = max(mem_peak or 0, value)
            result['memory_method'] = method
            result['memory_peak_sampled_bytes'] = mem_peak
            now = time.monotonic()
            if value is not None and value > cfg['memory_limit_gib'] * 1024**3:
                raise StopIteration('memory_limit')
            if now >= deadlines['global']: raise StopIteration('total_deadline')
            if now >= deadlines['partition']: raise StopIteration('partition_deadline')
            if now-start >= cfg['fit_cap_seconds']: raise StopIteration('fit_deadline')
        finally:
            phases['memory_and_deadline_sampling'] = phases.get('memory_and_deadline_sampling', 0.0) + time.monotonic()-before

    def phase(name, fn):
        sample(name)
        before = time.monotonic()
        try: return fn()
        finally: phases[name] = phases.get(name, 0.0) + time.monotonic()-before

    def state(step, theta, B, ref):
        nonlocal completed
        before = time.monotonic()
        pred = B @ theta
        err = pred[train] - y[train]
        valerr = pred[val] - y[val]
        loss = float(err @ err/(2*len(train)))
        vmse = float(np.mean(valerr*valerr))
        gradient = B[train].T @ err / len(train)
        if not np.isfinite(loss) or not np.isfinite(vmse) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError('nonfinite fit state')
        elapsed = time.monotonic()-start
        gap = loss - ref
        row = {'step': step, 'elapsed_seconds': elapsed, 'loss': loss, 'validation_mse': vmse,
               'gradient_norm': float(np.linalg.norm(gradient)), 'gap': gap}
        times.append({'step': step, 'elapsed_seconds': elapsed})
        if step in cfg['checkpoints_steps']: trajectory.append(row)
        current = dict(row, theta=theta.tolist(), predictions=pred.tolist())
        if elapsed <= cfg['checkpoint_seconds']: result['checkpoint'] = current
        if result.get('initial_gap') is None: result['initial_gap'] = gap
        if result['initial_gap'] > 1e-12 and gap/result['initial_gap'] <= 1e-4 and result['attainment'] is None:
            result['attainment'] = {'step': step, 'elapsed_seconds': elapsed}
        completed = current
        phases['fit_and_evaluation'] = phases.get('fit_and_evaluation', 0.0) + time.monotonic()-before
        return gradient

    try:
        B = phase('basis', lambda: basis_matrix(S, x, run['degree'], run['basis']))
        if not np.all(np.isfinite(B)): raise FloatingPointError('nonfinite basis')
        result['diagnostics'] = phase('diagnostics', lambda: {'train': design_summary(B[train], cfg['rank_rtol']),
                                                               'full': design_summary(B, cfg['rank_rtol'])})
        def references():
            _, mse, rank, singular = svd_reference(B[train], y[train], cfg['rank_rtol'])
            _, oracle, orank, _ = svd_reference(B, truth, cfg['rank_rtol'])
            return {'train_loss': mse/2, 'train_mse': mse, 'rank': rank, 'singular_values': singular.tolist(),
                    'oracle_full_mse': oracle, 'oracle_rank': orank}
        result['reference'] = phase('references', references)
        result['target_energy'] = float(np.mean(truth**2))
        result['training_target_second_moment'] = float(np.mean(y[train]**2))
        result['target_denominator_clamped'] = result['target_energy'] < 1e-12
        result['oracle_normalized_mse'] = result['reference']['oracle_full_mse']/max(result['target_energy'], 1e-12)
        sample('curvature')
        before = time.monotonic()
        curvature = float(np.linalg.norm(B[train], ord=2)**2/len(train))
        phases['curvature'] = time.monotonic()-before
        result['curvature'] = curvature
        if curvature == 0:
            result['status'] = 'degenerate_design'
            result['last_state'] = {'step': 0, 'theta': [0.0]*B.shape[1], 'predictions': [0.0]*B.shape[0]}
            return result
        if not np.isfinite(curvature): raise FloatingPointError('nonfinite curvature')
        eta = cfg['curvature_factor']/curvature
        result['step_size'] = eta
        result['eta_curvature'] = eta*curvature
        theta = np.zeros(B.shape[1])
        sample('initial_state')
        grad = state(0, theta, B, result['reference']['train_loss'])
        for step in range(1, cfg['max_updates']+1):
            sample('update')
            before = time.monotonic()
            theta = theta - eta*grad
            phases['fit_and_evaluation'] = phases.get('fit_and_evaluation', 0.0) + time.monotonic()-before
            grad = state(step, theta, B, result['reference']['train_loss'])
        sample('finish')
        result['status'] = 'completed_200'
    except StopIteration as exc:
        result['status'] = str(exc)
    except MemoryError:
        result['status'] = 'allocation_failure'
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
        result['status'] = 'numerical_failure'
        result['error'] = str(exc)
    finally:
        result['candidate_elapsed_seconds'] = time.monotonic()-start
        result['operational_overshoot_seconds'] = max(0.0, result['candidate_elapsed_seconds']-cfg['fit_cap_seconds'])
        if completed is not None:
            result['last_state'] = completed
            threshold = -1e-10*max(1.0, abs(result['reference']['train_loss']))
            gap = completed['gap']
            if gap < threshold:
                result['status'] = 'reference_inconsistency'
                result['reference_flags'].append('negative_gap_beyond_tolerance')
            elif gap < 0:
                result['reference_flags'].append('small_negative_gap_clipped_for_ratio')
            if result.get('initial_gap', 0) <= 1e-12:
                result['reference_flags'].append('already_solved_or_unresolved_initial_gap')
            elif result['status'] == 'completed_200':
                ratio = max(0.0, gap)/result['initial_gap']
                result['relative_gap_200'] = ratio
                result['log_relative_gap_200'] = float(np.log10(max(ratio, 1e-12)))
        if result['checkpoint'] is None: result['checkpoint_status'] = 'unavailable_setup_budget_exhausted'
        else: result['checkpoint_status'] = 'available'
    return result


