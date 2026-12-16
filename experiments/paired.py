"""Schedule-based E1 checkpoint and E2 useful-degree coverage and paired estimands."""
from collections import defaultdict
from itertools import combinations
import math


def key(r):
    return tuple(r[k] for k in ('partition','family','graph','replicate','feature','target','degree','basis'))


def fraction(a, b):
    return a / b if b else None


def reason(record):
    if record is None: return 'unattempted'
    checkpoint = record.get('checkpoint')
    if checkpoint is None:
        status = record.get('status', 'unknown')
        if status in ('generation_failure', 'numerical_failure', 'allocation_failure', 'reference_inconsistency', 'degenerate_design'):
            return 'early_error:' + status
        return 'no_timely_state:' + status
    value = checkpoint.get('validation_mse')
    if value is None or not math.isfinite(value): return 'unusable_value:' + record.get('status', 'unknown')
    if checkpoint.get('elapsed_seconds', float('inf')) > 2.0: return 'late_state'
    return 'eligible'


def arm_stats(records):
    counts = defaultdict(int)
    for r in records: counts[reason(r)] += 1
    planned = len(records)
    attempted = sum(r is not None for r in records)
    available = sum(r is not None and r.get('checkpoint') is not None and r['checkpoint'].get('elapsed_seconds', float('inf')) <= 2 for r in records)
    eligible = counts['eligible']
    return {'planned': planned, 'attempted': attempted, 'checkpoint_available': available, 'finite_mse_eligible': eligible,
            'available_per_planned': fraction(available, planned), 'available_per_attempted': fraction(available, attempted),
            'unavailable_reasons': {k:v for k,v in counts.items() if k != 'eligible'}}


def summarize_pairs(cfg, schedule, records):
    indexed = {key(r['run']): r for r in records}
    groups = defaultdict(dict)
    for s in schedule:
        group = (s['partition'],s['family'],s['feature'],s['target'],s['degree'])
        groups[group][(s['graph'], s['replicate'], s['basis'])] = indexed.get(key(s))
    output = []
    for (part, family, feature, target, degree), all_arms in groups.items():
        graph_reps = sorted({(g,rep) for g,rep,_ in all_arms})
        graphs = sorted({g for g,_ in graph_reps})
        for left, right in combinations(cfg['bases'], 2):
            lefts = [all_arms.get((g,rep,left)) for g,rep in graph_reps]
            rights = [all_arms.get((g,rep,right)) for g,rep in graph_reps]
            pair_counts = dict(both_attempted=0, both_eligible=0, left_only_eligible=0, right_only_eligible=0, neither_eligible=0)
            per_graph = []
            for g in graphs:
                differences = []
                reps = sorted(rep for graph,rep in graph_reps if graph == g)
                for rep in reps:
                    a,b = all_arms.get((g,rep,left)),all_arms.get((g,rep,right))
                    pair_counts['both_attempted'] += int(a is not None and b is not None)
                    ae,be = reason(a) == 'eligible', reason(b) == 'eligible'
                    label = 'both_eligible' if ae and be else 'left_only_eligible' if ae else 'right_only_eligible' if be else 'neither_eligible'
                    pair_counts[label] += 1
                    if ae and be:
                        differences.append({'replicate':rep, 'difference':a['checkpoint']['validation_mse']-b['checkpoint']['validation_mse'],
                                            'left_step':a['checkpoint']['step'], 'right_step':b['checkpoint']['step'],
                                            'left_elapsed':a['checkpoint']['elapsed_seconds'], 'right_elapsed':b['checkpoint']['elapsed_seconds'],
                                            'left_training_loss':a['checkpoint']['loss'], 'right_training_loss':b['checkpoint']['loss'],
                                            'left_status':a['status'], 'right_status':b['status']})
                per_graph.append({'graph':g, 'planned_replicates':len(reps), 'paired_replicates':len(differences),
                                  'replicate_differences':differences,
                                  'mean_difference':sum(d['difference'] for d in differences)/len(differences) if differences else None})
            contributing = [g['mean_difference'] for g in per_graph if g['mean_difference'] is not None]
            output.append({'partition':part,'family':family,'feature':feature,'target':target,'degree':degree,
                'left_basis':left,'right_basis':right, 'left_arm':arm_stats(lefts), 'right_arm':arm_stats(rights),
                'planned_pairs':len(graph_reps), **pair_counts,
                'paired_per_planned':fraction(pair_counts['both_eligible'],len(graph_reps)),
                'paired_per_both_attempted':fraction(pair_counts['both_eligible'],pair_counts['both_attempted']),
                'planned_graphs':len(graphs),'contributing_graphs':len(contributing),
                'contributing_per_planned_graphs':fraction(len(contributing),len(graphs)),
                'graph_details':per_graph,'mean_difference':sum(contributing)/len(contributing) if contributing else None})
    return output


def e2_coverage(cfg, schedule, records, bootstrap):
    indexed = {key(r['run']): r for r in records}
    cells = defaultdict(dict)
    for s in schedule:
        cell = (s['partition'], s['family'],s['graph'],s['replicate'],s['basis'],s['feature'],s['target'])
        cells[cell][s['degree']] = indexed.get(key(s))
    def curve(cell):
        reasons = {}
        eligible = {}
        for degree in cfg['degrees']:
            r = cells[cell].get(degree)
            if r is None: reasons[str(degree)] = 'unattempted'; continue
            if r.get('status') != 'completed_200': reasons[str(degree)] = r.get('status','unknown'); continue
            state = r.get('last_state') or {}
            value = state.get('validation_mse')
            if state.get('step') != 200 or value is None or not math.isfinite(value):
                reasons[str(degree)] = 'unusable_200_endpoint'; continue
            eligible[degree] = r
        if reasons: return None, reasons
        threshold = .01*eligible[cfg['degrees'][0]]['training_target_second_moment']
        best = min(r['last_state']['validation_mse'] for r in eligible.values())
        return min(d for d in cfg['degrees'] if eligible[d]['last_state']['validation_mse'] <= best+threshold), {}
    groups = sorted({(c[0],c[1],c[4]) for c in cells})
    specs = [(10,'low_band','low','broadband','low'),(11,'low_band','high','broadband','high'),
             (12,'broadband','high','broadband','low'),(13,'low_band','high','low_band','low')]
    outputs=[]
    for part,family,basis in groups:
        graph_reps=sorted({(c[2],c[3]) for c in cells if c[0]==part and c[1]==family and c[4]==basis})
        for cid,lf,lt,rf,rt in specs:
            counts=dict(both_eligible=0,left_only_eligible=0,right_only_eligible=0,neither_eligible=0)
            per_graph=[]; left_complete=0; right_complete=0; both_fully_attempted=0; detail=[]
            for graph in sorted({g for g,_ in graph_reps}):
                differences=[]; reps=sorted(rep for g,rep in graph_reps if g==graph)
                for rep in reps:
                    lkey=(part,family,graph,rep,basis,lf,lt); rkey=(part,family,graph,rep,basis,rf,rt)
                    lv,lr=curve(lkey); rv,rr=curve(rkey)
                    both_fully_attempted += int(all(cells[lkey].get(d) is not None and cells[rkey].get(d) is not None for d in cfg['degrees']))
                    le,re=lv is not None,rv is not None
                    left_complete+=le; right_complete+=re
                    label='both_eligible' if le and re else 'left_only_eligible' if le else 'right_only_eligible' if re else 'neither_eligible'
                    counts[label]+=1
                    detail.append({'graph':graph,'replicate':rep,'left_degree':lv,'right_degree':rv,'left_missing':lr,'right_missing':rr})
                    if le and re: differences.append((rep,lv-rv))
                per_graph.append({'graph':graph,'planned_replicates':len(reps),'paired_replicates':len(differences),
                                  'replicate_differences':[{'replicate':rep,'difference':d} for rep,d in differences],
                                  'mean_difference':sum(d for _,d in differences)/len(differences) if differences else None})
            values=[(g['graph'],g['mean_difference']) for g in per_graph if g['mean_difference'] is not None]
            outputs.append({'partition':part,'family':family,'basis':basis,'contrast_id':cid,
                'left_cell':[lf,lt],'right_cell':[rf,rt],'planned_pairs':len(graph_reps),
                'left_complete_curves':left_complete,'right_complete_curves':right_complete,
                'left_complete_per_planned':fraction(left_complete,len(graph_reps)),
                'right_complete_per_planned':fraction(right_complete,len(graph_reps)),
                'both_curves_fully_attempted':both_fully_attempted,**counts,
                'paired_per_planned':fraction(counts['both_eligible'],len(graph_reps)),
                'paired_per_both_fully_attempted':fraction(counts['both_eligible'],both_fully_attempted),
                'planned_graphs':len(per_graph),'contributing_graphs':len(values),
                'contributing_per_planned_graphs':fraction(len(values),len(per_graph)),
                'graph_details':per_graph,'curve_eligibility':detail,'estimate':bootstrap(values,cfg,part,family,cid)})
    return outputs
