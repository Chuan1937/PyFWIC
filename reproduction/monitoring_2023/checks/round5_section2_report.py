#!/usr/bin/env python3
"""Assemble Section 2 (archive/original FWI comparison) summary tables."""
import argparse, csv, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]


def load(path, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=MON / 'results_round5')
    ap.add_argument('--tables', type=Path, default=MON / 'results_round5' / 'tables')
    args = ap.parse_args()
    out = args.results
    bc = load(out / 'branch_checks.json', {})
    ac = load(out / 'archive_checks.json', {})
    nat = load(out / 'archive_native' / 'native_report.json', {})
    v1 = load(out / 'archive_failures' / 'v1_summary.json', {})
    rows = []
    fp = args.tables / 'final_overall.csv'
    by_label = {}
    if fp.exists():
        with fp.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                by_label[r['label']] = r
    labels = ['p5_V0_archive', 'p5_V1_original', 'p5_V2_current', 'p5_branch_075']
    for label in labels:
        r = by_label.get(label)
        if r is None:
            rows.append({'label': label, 'status': 'not_completed_or_failed_before_final_model'})
        else:
            rows.append({k: r.get(k) for k in (
                'label', 'section', 'sw_top_rmse', 'sw_middle_rmse', 'sw_deep_rmse',
                'sw_top_mean', 'sw_middle_mean', 'sw_deep_mean',
                'nrmse_phi', 'nrmse_cc', 'nrmse_sw', 'nrmse_vp', 'nrmse_vs', 'nrmse_rho',
                'ref30_last_cutoff_unified_final', 'ref30_last_cutoff_unified_start',
                'total_evaluations_nfev', 'total_iterations', 'n_status_maxiter',
                'n_status_converged', 'n_status_abnormal', 'n_nonfinite_logged_evals',
                'bounds_json', 'elapsed_s')})
    if rows:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with (out / 'section2_model_comparison.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
            w.writeheader(); w.writerows(rows)
    summary = {
        'archive_checks': ac,
        'branch_checks': bc.get('branch_checks', {}),
        'v0_archive': {
            'status': 'failed',
            'literal_example_errors': nat.get('literal_archive_example', {}),
            'compat_test_error': nat.get('native_inversion', {}).get('traceback', ''),
            'compat_segfault': 'exit 139 (SIGSEGV) in archive forward on Intel CPU OpenCL after np.int32 t shim',
        },
        'v1_original_fwi': {
            'status': 'failed_band1_nonfinite',
            'summary_band1': v1.get('bands', [{}])[0].get('stages', [{}])[0]
            if v1.get('bands') else None,
            'failure_artifact': 'archive_failures/v1_failure_band_01.log',
        },
        'v2_current': {'status': 'exact_alias_of_p5_baseline_A'},
        'comparison_rows': rows,
    }
    (out / 'section2_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', out / 'section2_summary.json', 'rows', len(rows))


if __name__ == '__main__':
    main()
