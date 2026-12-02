# MRFO carbon/energy-aware scheduling - revised experiment (PONE-D-26-46405).
# Same code as the simplified notebook cells, as one script so it can run inside Docker.
# Results are saved after every (objective, datacenters, tasks) block; if the run stops,
# starting it again skips the blocks that are already saved.
import json
import os
import sys
import time
import multiprocessing as mp
os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per worker (avoids deadlocks/oversubscription)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from mealpy import FloatVar
from mealpy.swarm_based.MRFO import OriginalMRFO
from mealpy.swarm_based.GWO import OriginalGWO
from mealpy.swarm_based.WOA import OriginalWOA
from mealpy.swarm_based.PSO import OriginalPSO
from mealpy.evolutionary_based.GA import BaseGA      # BaseGA: OriginalGA does not stop at the max_fe limit

# ---- configuration -----------------------------------------------------------------------------
QUICK = os.environ.get('QUICK') == '1'          # QUICK=1: tiny test run
DATA_DIR = '/app/data'                          # data is copied into the Docker image (faster than the Windows folder)
OUT_DIR = '/work/results_quick' if QUICK else '/work/results'
PLOT_DIR = os.path.join(OUT_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

TASK_SCALES = [100, 500, 1000, 2000, 5000]
DC_SCENARIOS = [5, 10]
OBJECTIVES = ['carbon', 'energy']               # carbon = new objective, energy = old objective (for comparison)
SEEDS = list(range(1, 31))                      # 30 runs
MAX_FE = 10000                                  # same number of fitness evaluations for every algorithm
POP_SIZE = 50
if QUICK:
    TASK_SCALES, SEEDS, MAX_FE = [100], [1, 2], 1000

W_MAIN = 0.5
W_MAKESPAN = 0.5

# PUE per datacenter
PUE_5DC = [1.10, 1.30, 1.50, 1.67, 1.80]
PUE_10DC = [1.10, 1.18, 1.26, 1.33, 1.41, 1.49, 1.57, 1.64, 1.72, 1.80]
# carbon intensity per datacenter, g CO2/kWh (Australian NGA Factors 2025, scope 2)
CI_REGION = {'NSW': 640, 'VIC': 780, 'QLD': 670, 'SA': 220, 'WA': 500, 'TAS': 200}
REGIONS_5DC = ['NSW', 'VIC', 'QLD', 'SA', 'TAS']
REGIONS_10DC = ['NSW', 'VIC', 'QLD', 'SA', 'WA', 'TAS', 'NSW', 'VIC', 'QLD', 'SA']

ALGORITHMS = {'MRFO': OriginalMRFO, 'GWO': OriginalGWO, 'WOA': OriginalWOA, 'PSO': OriginalPSO, 'GA': BaseGA}


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(os.path.join(OUT_DIR, 'progress_log.txt'), 'a') as f:
        f.write(line + '\n')


# ---- model ---------------------------------------------------------------------------------------
def decode_assignment(solution, n_vms):
    idx = np.floor(solution).astype(int)
    return np.clip(idx, 0, n_vms - 1)


def simulate_schedule(assignment, wl):
    work = np.bincount(assignment, weights=wl['task_lengths'], minlength=wl['n_vms'])
    busy_time = work / (wl['vm_mips'] * wl['vm_pes'])
    active_mask = busy_time > 0                                   # unused VM = switched off
    makespan = busy_time.max()
    idle_time = np.where(active_mask, makespan - busy_time, 0.0)
    vm_energy_wh = wl['vm_pue'] * (wl['vm_power_max'] * busy_time + wl['vm_power_idle'] * idle_time) / 3600.0
    energy_wh = vm_energy_wh.sum()
    carbon_g = np.sum(vm_energy_wh / 1000.0 * wl['vm_ci'])        # carbon per datacenter
    return energy_wh, makespan, carbon_g


def make_objective(wl, norm_refs, objective):
    def obj_func(solution):
        assignment = decode_assignment(solution, wl['n_vms'])
        energy_wh, makespan, carbon_g = simulate_schedule(assignment, wl)
        if objective == 'carbon':
            main = carbon_g / norm_refs['carbon_max']
        else:
            main = energy_wh / norm_refs['energy_max']
        return float(W_MAIN * main + W_MAKESPAN * makespan / norm_refs['makespan_max'])
    return obj_func


def compute_normalization_refs(wl, n_samples=200, seed=0):
    rng = np.random.default_rng(seed)
    energies, makespans, carbons = [], [], []
    for _ in range(n_samples):
        sol = rng.uniform(0, wl['n_vms'], size=wl['n_tasks'])
        e, m, c = simulate_schedule(decode_assignment(sol, wl['n_vms']), wl)
        energies.append(e); makespans.append(m); carbons.append(c)
    return {'energy_max': max(energies), 'makespan_max': max(makespans), 'carbon_max': max(carbons)}


def load_multidc_workload(num_dc, num_tasks, objective):
    with open(os.path.join(DATA_DIR, f'workload_dc{num_dc}_{num_tasks}.json')) as f:
        data = json.load(f)
    tasks = data['tasks']
    vms = sorted(data['vms'], key=lambda v: v['id'])
    pue_list = PUE_5DC if num_dc == 5 else PUE_10DC
    regions = REGIONS_5DC if num_dc == 5 else REGIONS_10DC
    for v in vms:
        dc = v['datacenter_id']
        v['pue'] = pue_list[dc]
        v['ci'] = CI_REGION[regions[dc]]
    # ranked VM order: greenest / most efficient VMs first
    if objective == 'carbon':
        vms = sorted(vms, key=lambda v: v['pue'] * v['ci'] * v['power_max_w'] / (v['mips'] * v['pes']))
    else:
        vms = sorted(vms, key=lambda v: v['pue'] * v['power_max_w'] / (v['mips'] * v['pes']))
    return {
        'task_lengths': np.array([t['length_mi'] for t in tasks], dtype=float),
        'vm_mips': np.array([v['mips'] for v in vms], dtype=float),
        'vm_pes': np.array([v['pes'] for v in vms], dtype=float),
        'vm_power_idle': np.array([v['power_idle_w'] for v in vms], dtype=float),
        'vm_power_max': np.array([v['power_max_w'] for v in vms], dtype=float),
        'vm_pue': np.array([v['pue'] for v in vms], dtype=float),
        'vm_ci': np.array([v['ci'] for v in vms], dtype=float),
        'n_vms': len(vms), 'n_tasks': len(tasks),
    }


def run_one(args):
    """One algorithm, one seed, one instance."""
    num_dc, num_tasks, seed, objective, algo_name = args
    wl = load_multidc_workload(num_dc, num_tasks, objective)
    norm_refs = compute_normalization_refs(wl)
    obj_func = make_objective(wl, norm_refs, objective)
    problem = {"obj_func": obj_func,
               "bounds": FloatVar(lb=[0.0] * wl['n_tasks'], ub=[wl['n_vms'] - 1e-6] * wl['n_tasks']),
               "minmax": "min", "log_to": None}
    model = ALGORITHMS[algo_name](epoch=100000, pop_size=POP_SIZE)   # stopped by MAX_FE
    start = time.time()
    g_best = model.solve(problem, termination={"max_fe": MAX_FE}, seed=seed)
    runtime_s = time.time() - start
    assignment = decode_assignment(g_best.solution, wl['n_vms'])
    energy_wh, makespan_s, carbon_g = simulate_schedule(assignment, wl)
    row = {'algorithm': algo_name, 'objective': objective, 'num_datacenters': num_dc, 'num_tasks': num_tasks,
           'seed': seed, 'energy_wh': energy_wh, 'makespan_s': makespan_s, 'carbon_g': carbon_g,
           'fitness': g_best.target.fitness, 'runtime_s': runtime_s,
           'vms_used': len(np.unique(assignment)), 'n_vms_total': wl['n_vms']}
    curve = {'algorithm': algo_name, 'objective': objective, 'num_datacenters': num_dc, 'num_tasks': num_tasks,
             'seed': seed, 'best_fit': list(model.history.list_global_best_fit),
             'diversity': list(model.history.list_diversity)}
    return row, curve


# ---- run --------------------------------------------------------------------------------------------
def run_all():
    n_workers = max(1, (os.cpu_count() or 2) - 1)
    log(f'Start. QUICK={QUICK} workers={n_workers} seeds={len(SEEDS)} MAX_FE={MAX_FE}')
    for objective in OBJECTIVES:
        for num_dc in DC_SCENARIOS:
            for num_tasks in TASK_SCALES:
                block = f'{objective}_dc{num_dc}_{num_tasks}'
                path = os.path.join(OUT_DIR, 'blocks', block + '.csv')
                if os.path.exists(path):
                    log(f'{block}: already done, skipped')
                    continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                jobs = [(num_dc, num_tasks, s, objective, a) for s in SEEDS for a in ALGORITHMS]
                t0 = time.time()
                with mp.get_context("spawn").Pool(n_workers) as pool:
                    out = pool.map(run_one, jobs, chunksize=1)
                pd.to_pickle([c for _, c in out], os.path.join(OUT_DIR, 'blocks', block + '_curves.pkl'))
                pd.DataFrame([r for r, _ in out]).to_csv(path, index=False)   # written last = block complete
                log(f'{block}: {len(jobs)} runs done in {time.time() - t0:.0f} s')


def q1(x): return x.quantile(0.25)
def q3(x): return x.quantile(0.75)


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for k, i in enumerate(order):
        running_max = max(running_max, (m - k) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def analyse():
    blocks = os.path.join(OUT_DIR, 'blocks')
    raw = pd.concat([pd.read_csv(os.path.join(blocks, f)) for f in sorted(os.listdir(blocks)) if f.endswith('.csv')],
                    ignore_index=True)
    curves = []
    for f in sorted(os.listdir(blocks)):
        if f.endswith('_curves.pkl'):
            curves += pd.read_pickle(os.path.join(blocks, f))
    for objective in OBJECTIVES:
        df = raw[raw.objective == objective]
        df.to_csv(os.path.join(OUT_DIR, f'raw_results_{objective}.csv'), index=False)

        # summary: mean, std, median, Q1, Q3
        agg = {}
        for m in ['energy_wh', 'makespan_s', 'carbon_g', 'fitness', 'runtime_s', 'vms_used']:
            agg.update({f'{m}_mean': (m, 'mean'), f'{m}_std': (m, 'std'), f'{m}_median': (m, 'median'),
                        f'{m}_q1': (m, q1), f'{m}_q3': (m, q3)})
        summary = df.groupby(['num_datacenters', 'num_tasks', 'algorithm']).agg(**agg).reset_index()
        summary.to_csv(os.path.join(OUT_DIR, f'summary_{objective}.csv'), index=False)

        # Wilcoxon MRFO vs each baseline, Holm-corrected per metric
        rows = []
        metrics = ['energy_wh', 'makespan_s', 'carbon_g', 'fitness']
        for num_dc in DC_SCENARIOS:
            for num_tasks in TASK_SCALES:
                sub = df[(df.num_datacenters == num_dc) & (df.num_tasks == num_tasks)]
                mrfo = sub[sub.algorithm == 'MRFO'].sort_values('seed')
                for baseline in ['GWO', 'WOA', 'PSO', 'GA']:
                    base = sub[sub.algorithm == baseline].sort_values('seed')
                    for metric in metrics:
                        try:
                            stat, p = wilcoxon(mrfo[metric].values, base[metric].values)
                        except ValueError:
                            stat, p = np.nan, 1.0
                        rows.append({'num_datacenters': num_dc, 'num_tasks': num_tasks, 'metric': metric,
                                     'comparison': f'MRFO_vs_{baseline}', 'mrfo_median': mrfo[metric].median(),
                                     'baseline_median': base[metric].median(), 'statistic': stat, 'p_value': p})
        wdf = pd.DataFrame(rows)
        wdf['p_holm'] = np.nan
        for metric in metrics:
            idx = wdf.metric == metric
            wdf.loc[idx, 'p_holm'] = holm(wdf.loc[idx, 'p_value'].fillna(1.0).values)
        wdf['significant_0.05'] = wdf.p_holm < 0.05
        wdf['mrfo_better'] = wdf.mrfo_median < wdf.baseline_median
        wdf.to_csv(os.path.join(OUT_DIR, f'wilcoxon_{objective}.csv'), index=False)

        # same 3 bar charts as the original notebook (5 vs 10 DCs)
        algorithms = list(ALGORITHMS)
        for metric_col, ylabel, title in [('energy_wh', 'Energy (Wh)', 'Energy Consumption'),
                                          ('makespan_s', 'Makespan (s)', 'Makespan'),
                                          ('carbon_g', 'Carbon Emissions (gCO2)', 'Carbon Emissions')]:
            fig, axes = plt.subplots(1, len(TASK_SCALES), figsize=(4 * len(TASK_SCALES), 5), squeeze=False)
            for ax, num_tasks in zip(axes[0], TASK_SCALES):
                x = np.arange(len(algorithms))
                for i, num_dc in enumerate(DC_SCENARIOS):
                    means, stds = [], []
                    for algo in algorithms:
                        r = summary[(summary.num_datacenters == num_dc) & (summary.num_tasks == num_tasks) &
                                    (summary.algorithm == algo)]
                        means.append(r[f'{metric_col}_mean'].values[0]); stds.append(r[f'{metric_col}_std'].values[0])
                    ax.bar(x + (i - 0.5) * 0.35, means, 0.35, yerr=stds, capsize=3,
                           label=f'{num_dc} DCs' if num_tasks == TASK_SCALES[0] else None, alpha=0.55 + 0.45 * i)
                ax.set_xticks(x); ax.set_xticklabels(algorithms, rotation=45)
                ax.set_title(f'{num_tasks} tasks'); ax.grid(axis='y', alpha=0.3)
            axes[0][0].set_ylabel(ylabel)
            fig.suptitle(f'{title}: 5 vs 10 Datacenters ({objective} objective)')
            fig.legend(loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.06))
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_DIR, f'{metric_col.split("_")[0]}_dc_comparison_{objective}.png'),
                        dpi=300, bbox_inches='tight')
            plt.close()

        # convergence and diversity (Reviewer 1, point 8), 10 DCs, middle task scale
        num_dc, num_tasks = 10, TASK_SCALES[len(TASK_SCALES) // 2]
        for key, ylabel in [('best_fit', 'Best fitness'), ('diversity', 'Population diversity')]:
            plt.figure(figsize=(7, 4))
            for algo in algorithms:
                runs = [c[key] for c in curves if c['algorithm'] == algo and c['objective'] == objective and
                        c['num_datacenters'] == num_dc and c['num_tasks'] == num_tasks]
                if not runs:
                    continue
                n = min(len(r) for r in runs)
                plt.plot(np.arange(1, n + 1) * MAX_FE / n, np.median([r[:n] for r in runs], axis=0), label=algo)
            plt.xlabel('Fitness evaluations'); plt.ylabel(ylabel); plt.grid(alpha=0.3); plt.legend()
            plt.title(f'{ylabel}: {num_dc} DCs, {num_tasks} tasks ({objective} objective)')
            plt.savefig(os.path.join(PLOT_DIR, f'{"convergence" if key == "best_fit" else "diversity"}_{objective}.png'),
                        dpi=300, bbox_inches='tight')
            plt.close()

    # carbon saved by the carbon objective compared with the energy objective (median over seeds)
    if set(OBJECTIVES) == {'carbon', 'energy'}:
        a = raw[raw.objective == 'carbon'].set_index(['num_datacenters', 'num_tasks', 'algorithm', 'seed']).carbon_g
        b = raw[raw.objective == 'energy'].set_index(['num_datacenters', 'num_tasks', 'algorithm', 'seed']).carbon_g
        saving = (100 * (b - a) / b).groupby(level=['num_datacenters', 'num_tasks', 'algorithm']).median()
        saving.rename('carbon_saving_pct').reset_index().to_csv(
            os.path.join(OUT_DIR, 'carbon_saving_carbon_vs_energy_objective.csv'), index=False)
    log('Analysis done. Files in ' + OUT_DIR)


if __name__ == '__main__':
    try:
        run_all()
        analyse()
        log('ALL DONE')
    except Exception as e:
        log(f'ERROR: {e!r}')
        raise
