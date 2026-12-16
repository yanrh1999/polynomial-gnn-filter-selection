"""Exploratory analysis of saved raw records; no input generation or model fitting on assessment."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from pipeline import load_json, write_json
from paired import summarize_pairs, e2_coverage
import numpy as np


def features(record):
    d = record['diagnostics']
    train, full = d['train'], d['full']
    def logarithm(x):
        return float(np.log(x)) if x is not None and x > 0 and np.isfinite(x) else None
    traj = {r['step']: r for r in record.get('trajectory', [])}
    g0 = record.get('initial_gap')
    progress = None if 20 not in traj or g0 is None or g0 <= 1e-12 else (g0 - traj[20]['gap'])/g0
    run = record['run']
    return {'degree': float(run['degree']), 'rank': float(train['rank']),
            'log_curvature': logarithm(record.get('curvature')), 'log_step_size': logarithm(record.get('step_size')),
            'unmasked': logarithm(full['positive_condition']), 'masked': logarithm(train['positive_condition']),
            'masked_normalized': logarithm(train['normalized_positive_condition']),
            'deficient': float(train['nullity'] > 0), 'full_deficient': float(full['nullity'] > 0),
            'progress20': progress, 'basis': run['basis']}


def encode(records, columns, bases, params=None):
    X = [features(r) for r in records]
    if params is None:
        params = {}
        for col in columns:
            v = np.array([x[col] if x[col] is not None else np.nan for x in X], dtype=float)
            good = np.isfinite(v)
            mean = float(v[good].mean()) if good.any() else 0.0
            sd = float(v[good].std()) if good.any() else 1.0
            params[col] = [mean, sd if sd > 0 else 1.0]
    rows = []
    for x in X:
        row = [1.0] + [float(x['basis'] == b) for b in bases[1:]]
        for col in columns:
            val = x[col]
            missing = val is None or not np.isfinite(val)
            mean, sd = params[col]
            row.extend([0.0 if missing else (val-mean)/sd, float(missing)])
        rows.append(row)
    return np.asarray(rows, dtype=float), params


def fit_ridge(records, columns, bases, penalty):
    X, params = encode(records, columns, bases)
    y = np.array([r['log_relative_gap_200'] for r in records])
    R = np.eye(X.shape[1])*penalty
    R[0, 0] = 0
    coef = np.linalg.solve(X.T@X+R, X.T@y)
    return {'columns': columns, 'bases': bases, 'standardization': params, 'coefficients': coef.tolist(),
            'penalty': penalty}


def predict(model, records):
    X, _ = encode(records, model['columns'], model['bases'], model['standardization'])
    return X @ np.asarray(model['coefficients'])


def graph_bootstrap(values, cfg, part, family, contrast_id):
    # values: one paired difference per graph; contrast IDs are fixed below.
    if not values: return None
    pc = {'development': 0, 'within': 1, 'family': 2}[part]
    seed = np.random.SeedSequence([cfg['master_seed'], 99, pc, cfg['families'][family], contrast_id])
    rng = np.random.Generator(np.random.PCG64(seed))
    ordered = sorted(values, key=lambda item: int(item[0]))
    roster = [int(graph) for graph, _ in ordered]
    v = np.asarray([value for _, value in ordered], dtype=float)
    if len(v) == 1:
        return {'mean':float(v[0]), 'low':None, 'high':None, 'graphs':1, 'roster':roster, 'contrast_id':contrast_id}
    means = v[rng.integers(0, len(v), size=(cfg['bootstrap_replicates'], len(v)))].mean(axis=1)
    return {'mean': float(v.mean()), 'low': float(np.quantile(means, .025)),
            'high': float(np.quantile(means, .975)), 'graphs': len(v), 'roster':roster, 'contrast_id': contrast_id}


def collect(out, stage):
    directory = out/'raw'/stage
    if not directory.exists(): return []
    return [load_json(p) for p in sorted(directory.glob('*.json'))]


def summarize(cfg, records, models=None, schedule=None):
    status = defaultdict(int)
    by_setting = defaultdict(lambda: {'attempted': 0, 'failed': 0, 'censored': 0, 'completed_200': 0, 'checkpoint_available': 0})
    per_graph = defaultdict(list)
    for r in records:
        status[r['status']] += 1
        key = f"{r['run']['basis']}:K{r['run']['degree']}"
        row = by_setting[key]
        row['attempted'] += 1
        row['completed_200'] += r['status'] == 'completed_200'
        row['failed'] += r['status'] != 'completed_200'
        row['censored'] += r['status'] in ('fit_deadline', 'total_deadline', 'partition_deadline')
        row['checkpoint_available'] += r.get('checkpoint_status') == 'available'
        per_graph[(r['run']['partition'], r['run']['family'], r['run']['graph'])].append(r)
    for v in by_setting.values():
        v['suspend_interpretation_over_10_percent_failed'] = v['failed']/v['attempted'] > .1
    eligible = [r for r in records if r.get('status') == 'completed_200' and 'log_relative_gap_200' in r]
    out = {'statuses': dict(status), 'candidate_settings': dict(by_setting), 'records': len(records),
           'eligible_gap_200': len(eligible), 'excluded_gap_200': len(records)-len(eligible)}
    if models and eligible:
        y = np.array([r['log_relative_gap_200'] for r in eligible])
        preds = {name: predict(model, eligible) for name, model in models.items()}
        out['mae_same_eligible_rows'] = {name: float(np.mean(np.abs(y-p))) for name, p in preds.items()}
        grouped = defaultdict(list)
        for i, r in enumerate(eligible):
            k = (r['run']['partition'], r['run']['family'], r['run']['graph'])
            grouped[k].append(i)
        out['graph_mae'] = []
        for (part, fam, graph), idx in grouped.items():
            out['graph_mae'].append({'partition': part, 'family': fam, 'graph': graph,
                'count': len(idx), 'mae': {name: float(np.mean(np.abs(y[idx]-p[idx]))) for name,p in preds.items()}})
        out['paired_graph_intervals'] = {}
        contrasts = [('baseline','unmasked'), ('unmasked','masked'), ('baseline','direct20'), ('direct20','direct20_masked')]
        for contrast_id, (a,b) in enumerate(contrasts):
            for part, fam in sorted({(r['partition'], r['family']) for r in out['graph_mae']}):
                v = [(r['graph'], r['mae'][a]-r['mae'][b]) for r in out['graph_mae'] if r['partition']==part and r['family']==fam]
                out['paired_graph_intervals'][f'{part}:{fam}:{a}_minus_{b}'] = graph_bootstrap(v,cfg,part,fam,contrast_id)
    # Degree decisions are formed only from completed 200-update validation outcomes.
    cells = defaultdict(dict)
    for r in records:
        run = r['run']
        key = (run['partition'],run['family'],run['graph'],run['replicate'],run['feature'],run['target'],run['basis'])
        _ = cells[key]
        if r.get('status') == 'completed_200': cells[key][run['degree']] = r
    curves = []
    for key, degrees in cells.items():
        complete = all(k in degrees for k in cfg['degrees'])
        curve = {'partition':key[0], 'family':key[1], 'graph':key[2], 'replicate':key[3], 'feature':key[4],
                 'target':key[5], 'basis':key[6], 'complete':complete,
                 'validation_mse':{str(k):v['last_state']['validation_mse'] for k,v in degrees.items()}, 'useful_degree':None}
        if complete:
            best = min(degrees[k]['last_state']['validation_mse'] for k in cfg['degrees'])
            threshold = .01*degrees[cfg['degrees'][0]]['training_target_second_moment']
            curve['useful_degree'] = min(k for k in cfg['degrees'] if degrees[k]['last_state']['validation_mse'] <= best+threshold)
        curves.append(curve)
    out['degree_curves'] = curves
    out['checkpoint_rows'] = [{'run':r['run'], 'status':r['status'],
        'checkpoint':{k:v for k,v in r['checkpoint'].items() if k not in ('theta','predictions')}}
        for r in records if r.get('checkpoint') is not None]
    if schedule is not None:
        out['checkpoint_pairs'] = summarize_pairs(cfg, schedule, records)
        out['e2_contrasts'] = e2_coverage(cfg, schedule, records, graph_bootstrap)
    return out


def add_assessment_test_metrics(out, records):
    rows = []
    for r in records:
        last = r.get('last_state')
        if not last or 'predictions' not in last: continue
        run = r['run']
        path = out/'inputs'/'assessment'/f"{run['family']}_{run['graph']}_{run['replicate']}.npz"
        with np.load(path) as data:
            key = f"{run['feature']}_{run['target']}"
            test = data['mask'][192:]
            prediction = np.asarray(last['predictions'])[test]
            noisy = data[key+'_y'][test]
            truth = data[key+'_truth'][test]
        rows.append({'run': run, 'status': r['status'], 'steps': last['step'],
                     'test_mse_noisy': float(np.mean((prediction-noisy)**2)),
                     'test_mse_noiseless': float(np.mean((prediction-truth)**2)),
                     'noiseless_normalized_mse':float(np.mean((prediction-truth)**2)/max(r['target_energy'],1e-12))})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['development','assessment'])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    cfg, state = load_json(out/'config.json'), load_json(out/'state.json')
    if not state[args.stage+'_finished']: raise SystemExit('Stage must be closed before analysis.')
    if args.stage == 'assessment' and not state['frozen']: raise SystemExit('Assessment is sealed.')
    analysis_started = time.monotonic()
    deadline = state['started_monotonic'] + cfg['total_cap_seconds']
    if analysis_started >= deadline:
        write_json(out/'analysis'/f'{args.stage}.json', {'status':'total_deadline', 'partial':True, 'eligible_gap_200':None})
        print('Total deadline reached before analysis; wrote partial status.')
        return
    specs = {'baseline':['degree','rank','log_curvature','log_step_size'],
             'unmasked':['degree','rank','log_curvature','log_step_size','unmasked'],
             'masked':['degree','rank','log_curvature','log_step_size','unmasked','masked','masked_normalized','deficient','full_deficient'],
             'direct20':['degree','rank','log_curvature','log_step_size','progress20'],
             'direct20_masked':['degree','rank','log_curvature','log_step_size','progress20','masked','masked_normalized','deficient','full_deficient']}
    records = collect(out, args.stage)
    if args.stage == 'development':
        eligible = [r for r in records if r.get('status')=='completed_200' and 'log_relative_gap_200' in r]
        models = {}
        if eligible:
            for name, cols in specs.items():
                if time.monotonic() >= deadline:
                    break
                models[name] = fit_ridge(eligible, cols, cfg['bases'], cfg['ridge_penalty'])
        if time.monotonic() >= deadline or len(models) != len(specs):
            write_json(out/'analysis'/'development.json', {'status':'total_deadline_or_no_eligible_development', 'partial':True,
                'eligible_gap_200':len(eligible), 'models_trained_on_development_only':models,
                'elapsed_seconds':time.monotonic()-analysis_started})
            print('Analysis incomplete; wrote partial status.')
            return
    else:
        frozen = load_json(out/'analysis'/'development.json')
        models = frozen['models_trained_on_development_only']
    schedule = load_json(out/'schedule.json')[args.stage]
    result = summarize(cfg, records, models, schedule)
    result['models_trained_on_development_only'] = models
    result['status'] = 'completed' if time.monotonic() < deadline else 'total_deadline'
    if args.stage == 'assessment' and time.monotonic() < deadline: result['test_metrics'] = add_assessment_test_metrics(out, records)
    result['elapsed_seconds'] = time.monotonic()-analysis_started
    result['deadline_overshoot_seconds'] = max(0.0, time.monotonic()-deadline)
    write_json(out/'analysis'/f'{args.stage}.json', result)
    print(f'Wrote {args.stage} analysis; eligible 200-step records: {result["eligible_gap_200"]}.')

if __name__ == '__main__': main()
