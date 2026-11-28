"""Reproduce every result, figure and table of the article.

Usage (from this folder):
    python reproduce.py                  all stages except data generation (data are shipped)
    python reproduce.py --generate-data  also regenerate the synthetic data (several hours)
    python reproduce.py --stages A B     run only some stages
    python reproduce.py --jobs 4         number of processes run in parallel (default 4)

Stages
    data    synthetic profiles: reference (121 pings, 2 bands) and four further truth points
    verify  verification tests of the forward model (Table 2; Supplementary Sect. S1-S2)
    A       Monte Carlo inversion of the reference data (Fig. 6, Table 3)
    B       robustness, six-unknown Monte Carlo, viscosity prior (Figs. 7-8)
    C       parameter range, identifiability, error-bound tables (Fig. 9, Table 4)
    plots   all figures

Logs are written to ../figures/rerun_logs/.  Typical run times on one core of a desktop
computer: data 2-4 h per data set, A 1 h, B 2 h, C 3 h, verify 30 min, plots 2 min.
"""
import argparse
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
LOGS = HERE.parent / 'figures' / 'rerun_logs'

STAGES = {
    'data': [['run_profiles_mult.py'],
             ['gen_truth.py', 'phi1e-4', '1e-4', '1e-3'], ['gen_truth.py', 'phi1e-2', '1e-2', '1e-3'],
             ['gen_truth.py', 'a0.5mm', '1e-3', '0.5e-3'], ['gen_truth.py', 'a2mm', '1e-3', '2e-3']],
    'verify': [['checks.py'], ['checks_edges.py'], ['checks_multiples.py'], ['checks_invmodel.py'],
               ['checks_beam.py'], ['check_FB_asym.py']],
    'A': [['run_inversion.py', '50']],
    'B': [['robustness.py'], ['robustness.py', 'lk', 'sig'], ['mc_extended.py', '25'], ['eta_prior.py', '30']],
    'C': [['inv_truth.py', 'ref', '30'], ['inv_truth.py', 'phi1e-4', '30'], ['inv_truth.py', 'phi1e-2', '30'],
          ['inv_truth.py', 'a0.5mm', '30'], ['inv_truth.py', 'a2mm', '30'],
          ['review_checks.py', 'fim'], ['review_checks.py', 'decomp'], ['review_checks.py', 'phi2'],
          ['review_checks.py', 'search'], ['review_checks.py', 'radius'], ['crb_table.py']],
    'plots': [['run_cases.py'], ['plot_geometry.py'], ['plot_medium.py'], ['plot_workflow.py'],
              ['plot_multiples.py'], ['plot_edges.py'], ['plot_inversion.py'], ['plot_robustness.py'],
              ['plot_eta.py'], ['plot_truth.py'], ['plot_misfit_d.py']],
}
ORDER = ['data', 'verify', 'A', 'B', 'C', 'plots']

def run_group(jobs, nproc, threads):
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads))
    pending, running, failed = list(jobs), [], []
    while pending or running:
        while pending and len(running) < nproc:
            job = pending.pop(0)
            name = '_'.join(job).replace('.py', '').replace('.', '_')
            out = open(LOGS / f'{name}.txt', 'w'); err = open(LOGS / f'{name}.err', 'w')
            p = subprocess.Popen([sys.executable] + job, cwd=HERE, stdout=out, stderr=err, env=env)
            running.append((p, job, out, err)); print('  started ', ' '.join(job), flush=True)
        time.sleep(2)
        for item in list(running):
            p, job, out, err = item
            if p.poll() is not None:
                out.close(); err.close(); running.remove(item)
                print(f'  finished {" ".join(job)} (exit {p.returncode})', flush=True)
                if p.returncode: failed.append(' '.join(job))
    return failed

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stages', nargs='+', choices=ORDER)
    ap.add_argument('--generate-data', action='store_true')
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    stages = a.stages or [s for s in ORDER if s != 'data' or a.generate_data]
    LOGS.mkdir(parents=True, exist_ok=True)
    failed = []
    for s in stages:
        t0 = time.time(); print(f'stage {s}', flush=True)
        nproc = 1 if s == 'A' else a.jobs
        failed += run_group(STAGES[s], nproc, threads=4 if s == 'A' else 1)
        print(f'stage {s} done in {(time.time() - t0) / 60:.1f} min', flush=True)
    print('FAILED: ' + ', '.join(failed) if failed else 'all jobs finished without error')
    return 1 if failed else 0

if __name__ == '__main__':
    sys.exit(main())
