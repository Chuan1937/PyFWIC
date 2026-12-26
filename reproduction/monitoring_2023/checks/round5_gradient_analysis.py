#!/usr/bin/env python3
"""Summarize initial/stage-end layer gradients, updates and bound contacts."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', type=Path, default=MON / 'results_round5' / 'tables')
    ap.add_argument('--out', type=Path, default=MON / 'results_round5')
    args = ap.parse_args()
    rows = list(csv.DictReader((args.tables / 'gradient_layers.csv').open(newline='', encoding='utf-8')))
    cal_labels = sorted({r['label'] for r in rows if r['label'].startswith('p5_cal_')}) if rows else []
    if not cal_labels:
        # fall back to any calibration section labels from final_overall
        fo = args.tables / 'final_overall.csv'
        if fo.exists():
            cal_labels = sorted({r['label'] for r in csv.DictReader(fo.open(newline='', encoding='utf-8'))
                                 if r.get('section') == 'calibration'})
    by_label = defaultdict(list)
    for r in rows:
        if r['label'] in cal_labels:
            by_label[r['label']].append(r)
    summary = []
    initial_rows = []
    for label in cal_labels:
        rr = by_label.get(label, [])
        # initial band1 start: per param/layer
        b1_init = [r for r in rr if int(r['band']) == 1 and r['point'] == 'band_start']
        b1_end = [r for r in rr if int(r['band']) == 1 and r['point'] == 'band_end']
        last_end = [r for r in rr if int(r['band']) == max((int(x['band']) for x in rr), default=0)
                    and r['point'] == 'band_end']
        for r in b1_init:
            initial_rows.append(r)
        for param in ('phi', 'cc', 'sw'):
            for layer in ('top', 'middle', 'deep'):
                start = [r for r in b1_init if r['param'] == param and r['layer'] == layer]
                end1 = [r for r in b1_end if r['param'] == param and r['layer'] == layer]
                endl = [r for r in last_end if r['param'] == param and r['layer'] == layer]
                summary.append({
                    'label': label, 'param': param, 'layer': layer,
                    'band1_start_grad_total_l2': fnum(start[0]['grad_total_l2']) if start else None,
                    'band1_start_grad_data_l2': fnum(start[0]['grad_data_l2']) if start else None,
                    'band1_start_descent_cos_total': fnum(start[0]['descent_cos_total']) if start else None,
                    'band1_start_descent_cos_data': fnum(start[0]['descent_cos_data']) if start else None,
                    'band1_end_grad_total_l2': fnum(end1[0]['grad_total_l2']) if end1 else None,
                    'band1_end_descent_cos_total': fnum(end1[0]['descent_cos_total']) if end1 else None,
                    'band1_end_update_l2': fnum(end1[0]['update_l2']) if end1 else None,
                    'band1_end_update_cos_error': fnum(end1[0]['update_cos_error']) if end1 else None,
                    'last_band_end_grad_total_l2': fnum(endl[0]['grad_total_l2']) if endl else None,
                    'last_band_end_descent_cos_total': fnum(endl[0]['descent_cos_total']) if endl else None,
                    'last_band_end_update_l2': fnum(endl[0]['update_l2']) if endl else None,
                    'last_band_end_bound_touch': fnum(endl[0]['bound_touch_fraction']) if endl else None,
                    'last_band_end_near_bound': fnum(endl[0]['near_bound_fraction']) if endl else None,
                })
    out = args.out
    tables = args.tables
    if summary:
        # merge with run config xi/beta for readability
        run_cfg = {}
        for lab in cal_labels:
            rj = REPO / 'runs' / 'round5' / lab / 'run.json'
            if rj.exists():
                import json as _j
                cfg = _j.loads(rj.read_text(encoding='utf-8'))['config']
                run_cfg[lab] = cfg
        for row in summary:
            cfg = run_cfg.get(row['label'], {})
            row['xi'] = cfg.get('xi'); row['beta'] = cfg.get('beta')
            row['tikhonov_x'] = cfg.get('tikhonov_x')
        keys = list(summary[0].keys())
        with (tables / 'calibration_gradient_summary.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
            w.writeheader(); w.writerows(summary)
    # aggregate initial sign persistence across all runs
    init_vals = defaultdict(list)
    for r in initial_rows:
        init_vals[(r['param'], r['layer'])].append(fnum(r['descent_cos_total']))
    agg = {}
    for (p, l), vals in init_vals.items():
        arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
        if arr.size:
            agg[f'{p}_{l}'] = {
                'n': int(arr.size), 'mean': float(arr.mean()), 'std': float(arr.std()),
                'min': float(arr.min()), 'max': float(arr.max()),
                'all_negative': bool(np.all(arr < 0)), 'all_positive': bool(np.all(arr > 0)),
            }
    (out / 'calibration_gradient_aggregate.json').write_text(
        json.dumps(agg, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote gradient summary rows', len(summary), 'agg keys', len(agg))


if __name__ == '__main__':
    main()
