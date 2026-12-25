#!/usr/bin/env python3
"""Export compact per-run configs/CSV summaries and a config table (no big data)."""
import argparse, csv, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, default=MON/'results_round5'/'manifest.json')
    ap.add_argument('--out', type=Path, default=MON/'results_round5')
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    out = args.out
    per = out / 'per_run'
    per.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_alias = set()
    for e in manifest:
        label = e['label']
        run_dir = Path(e['run'])
        if not run_dir.is_absolute():
            run_dir = REPO / run_dir
        dst = per / label
        dst.mkdir(parents=True, exist_ok=True)
        # alias V2 to same run: note file only once
        if label not in seen_alias:
            for name in ('run.json', 'summary.json', 'history.csv', 'gradient_layers.csv'):
                src = run_dir / name
                if src.exists():
                    shutil.copy2(src, dst / name)
            seen_alias.add(label)
        rj = run_dir / 'run.json'
        cfg = json.loads(rj.read_text(encoding='utf-8')) if rj.exists() else {}
        c = cfg.get('config', {})
        rows.append({
            'label': label, 'section': e.get('section'),
            'run_path': e['run'], 'commit': cfg.get('commit'),
            'git_dirty_at_run': cfg.get('git_dirty_at_run'),
            'device_name': cfg.get('device', {}).get('name'),
            'device_platform': cfg.get('device', {}).get('platform'),
            'xi': c.get('xi'), 'beta': c.get('beta'),
            'tikhonov_x': c.get('tikhonov_x'),
            'rho_gas_kg_m3': c.get('rho_gas_kg_m3', 100.0),
            'vp_mu_coeff': c.get('vp_mu_coeff', c.get('vp_mu_coeff_forward', 4.0/3.0)),
            'duration_s': c.get('duration_s'), 'fdom_Hz': c.get('fdom_Hz'),
            'frequencies_Hz': c.get('frequencies_Hz'),
            'iterations_per_band': c.get('iterations_per_band'),
            'fn': c.get('fn'), 'algo_mode': c.get('mode'),
        })
    if rows:
        keys = list(rows[0].keys())
        with (out / 'tables' / 'run_configs.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
            w.writeheader(); w.writerows(rows)
    print('exported', len(rows), 'configs')


if __name__ == '__main__':
    main()
