# Sensitivity and robustness runs (Reviewer 1 point 3, Reviewer 2 point 9).
# Uses the same model and fitness as run_experiment.py; only one setting is changed at a time:
#   (a) carbon-intensity spread: uniform, low, (real = main run), high
#   (b) objective weight w: 0.25, (0.5 = main run), 0.75
#   (c) population size: 20, (50 = main run), 100
#   (d) VM order: random (shuffled) instead of carbon-ranked
# Instances: 5 and 10 datacenters with 1000 tasks, 10 runs (seeds 1-10). The baseline values come from the main run.
import os
import sys
import time
import json
import multiprocessing as mp
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

sys.path.insert(0, "/app")
import run_experiment as rx
from mealpy import FloatVar

QUICK = os.environ.get("QUICK") == "1"
OUT_DIR = "/work/results_sensitivity_quick" if QUICK else "/work/results_sensitivity"
os.makedirs(os.path.join(OUT_DIR, "blocks"), exist_ok=True)
INSTANCES = [(5, 1000), (10, 1000)] if not QUICK else [(5, 100)]
SEEDS = list(range(1, 11)) if not QUICK else [1, 2]
MAX_FE = 10000 if not QUICK else 1000
ALGOS = list(rx.ALGORITHMS)

# carbon-intensity spread around the mean of the regional values (real NGA values = factor 1.0)
CI_SCALE = {"uniform": 0.0, "low_spread": 0.5, "real": 1.0, "high_spread": 1.5}
UNIFORM_CI = 475.0


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(OUT_DIR, "progress_log.txt"), "a") as f:
        f.write(line + "\n")


def dc_ci(num_dc, scenario):
    regions = rx.REGIONS_5DC if num_dc == 5 else rx.REGIONS_10DC
    base = np.array([rx.CI_REGION[r] for r in regions], dtype=float)
    if scenario == "uniform":
        return np.full(num_dc, UNIFORM_CI)
    k = CI_SCALE[scenario]
    return np.maximum(base.mean() + k * (base - base.mean()), 20.0)


def load(num_dc, num_tasks, objective, scenario, vm_order, seed):
    with open(os.path.join(rx.DATA_DIR, f"workload_dc{num_dc}_{num_tasks}.json")) as f:
        data = json.load(f)
    tasks = data["tasks"]
    vms = sorted(data["vms"], key=lambda v: v["id"])
    pue_list = rx.PUE_5DC if num_dc == 5 else rx.PUE_10DC
    ci = dc_ci(num_dc, scenario)
    for v in vms:
        v["pue"] = pue_list[v["datacenter_id"]]
        v["ci"] = ci[v["datacenter_id"]]
    if vm_order == "ranked":
        if objective == "carbon":
            vms = sorted(vms, key=lambda v: v["pue"] * v["ci"] * v["power_max_w"] / (v["mips"] * v["pes"]))
        else:
            vms = sorted(vms, key=lambda v: v["pue"] * v["power_max_w"] / (v["mips"] * v["pes"]))
    else:  # random order, different for every seed, same for every algorithm with that seed
        order = np.random.default_rng(100000 + seed).permutation(len(vms))
        vms = [vms[k] for k in order]
    return {
        "task_lengths": np.array([t["length_mi"] for t in tasks], dtype=float),
        "vm_mips": np.array([v["mips"] for v in vms], dtype=float),
        "vm_pes": np.array([v["pes"] for v in vms], dtype=float),
        "vm_power_idle": np.array([v["power_idle_w"] for v in vms], dtype=float),
        "vm_power_max": np.array([v["power_max_w"] for v in vms], dtype=float),
        "vm_pue": np.array([v["pue"] for v in vms], dtype=float),
        "vm_ci": np.array([v["ci"] for v in vms], dtype=float),
        "n_vms": len(vms), "n_tasks": len(tasks),
    }


def run_one(job):
    wl = load(job["num_dc"], job["num_tasks"], job["objective"], job["scenario"], job["vm_order"], job["seed"])
    refs = rx.compute_normalization_refs(wl)
    w = job["w"]

    def obj_func(solution):
        assignment = rx.decode_assignment(solution, wl["n_vms"])
        e, m, c = rx.simulate_schedule(assignment, wl)
        main = c / refs["carbon_max"] if job["objective"] == "carbon" else e / refs["energy_max"]
        return float(w * main + (1 - w) * m / refs["makespan_max"])

    problem = {"obj_func": obj_func,
               "bounds": FloatVar(lb=[0.0] * wl["n_tasks"], ub=[wl["n_vms"] - 1e-6] * wl["n_tasks"]),
               "minmax": "min", "log_to": None}
    model = rx.ALGORITHMS[job["algorithm"]](epoch=100000, pop_size=job["pop_size"])
    t0 = time.time()
    g = model.solve(problem, termination={"max_fe": MAX_FE}, seed=job["seed"])
    runtime = time.time() - t0
    assignment = rx.decode_assignment(g.solution, wl["n_vms"])
    e, m, c = rx.simulate_schedule(assignment, wl)
    return dict(job, energy_wh=e, makespan_s=m, carbon_g=c, fitness=g.target.fitness, runtime_s=runtime,
                vms_used=len(np.unique(assignment)))


def jobs_for(test):
    base = dict(scenario="real", vm_order="ranked", w=0.5, pop_size=50)
    variants = {
        "ci_spread": [dict(base, scenario=s, objective=o) for s in ("uniform", "low_spread", "high_spread")
                      for o in ("carbon", "energy")],
        "weight": [dict(base, w=w, objective="carbon") for w in (0.25, 0.75)],
        "population": [dict(base, pop_size=p, objective="carbon") for p in (20, 100)],
        "vm_order": [dict(base, vm_order="shuffled", objective=o) for o in ("carbon", "energy")],
    }[test]
    return [dict(v, test=test, num_dc=dc, num_tasks=n, algorithm=a, seed=s)
            for v in variants for (dc, n) in INSTANCES for a in ALGOS for s in SEEDS]


def run_all():
    n_workers = max(1, (os.cpu_count() or 2) - 1)
    log(f"Start sensitivity. QUICK={QUICK} workers={n_workers}")
    for test in ("ci_spread", "weight", "population", "vm_order"):
        path = os.path.join(OUT_DIR, "blocks", test + ".csv")
        if os.path.exists(path):
            log(f"{test}: already done, skipped")
            continue
        jobs = jobs_for(test)
        t0 = time.time()
        with mp.get_context("spawn").Pool(n_workers) as pool:
            rows = pool.map(run_one, jobs, chunksize=1)
        pd.DataFrame(rows).to_csv(path, index=False)
        log(f"{test}: {len(jobs)} runs done in {time.time() - t0:.0f} s")


def baseline():
    """Main-run results for the same instances and seeds (real CI, ranked order, w=0.5, pop 50)."""
    rows = []
    main_dir = "/work/results_quick" if QUICK else "/work/results"
    for o in ("carbon", "energy"):
        f = os.path.join(main_dir, f"raw_results_{o}.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            d = d[d.seed.isin(SEEDS) & d.apply(lambda r: (r.num_datacenters, r.num_tasks) in INSTANCES, axis=1)]
            d = d.rename(columns={"num_datacenters": "num_dc"})
            d = d.assign(scenario="real", vm_order="ranked", w=0.5, pop_size=50)
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def analyse():
    blocks = os.path.join(OUT_DIR, "blocks")
    sens = pd.concat([pd.read_csv(os.path.join(blocks, f)) for f in sorted(os.listdir(blocks)) if f.endswith(".csv")],
                     ignore_index=True)
    base = baseline()
    allr = pd.concat([sens, base], ignore_index=True)
    allr.to_csv(os.path.join(OUT_DIR, "sensitivity_all_runs.csv"), index=False)

    def rank_table(df, col):
        t = df.groupby(["num_dc", col, "algorithm"]).agg(fitness_median=("fitness", "median"),
                                                          carbon_median=("carbon_g", "median"),
                                                          makespan_median=("makespan_s", "median")).reset_index()
        t["rank"] = t.groupby(["num_dc", col]).fitness_median.rank()
        return t

    # (a) carbon-intensity spread: ranking (carbon objective) and carbon saved by the carbon objective
    ci = allr[(allr.vm_order == "ranked") & (allr.w == 0.5) & (allr.pop_size == 50)]
    t = rank_table(ci[ci.objective == "carbon"], "scenario")
    a = ci[ci.objective == "carbon"].set_index(["num_dc", "scenario", "algorithm", "seed"]).carbon_g
    b = ci[ci.objective == "energy"].set_index(["num_dc", "scenario", "algorithm", "seed"]).carbon_g
    sav = (100 * (b - a) / b).groupby(level=["num_dc", "scenario", "algorithm"]).median().rename("carbon_saving_pct")
    t = t.merge(sav.reset_index(), on=["num_dc", "scenario", "algorithm"], how="left")
    t.to_csv(os.path.join(OUT_DIR, "sensitivity_carbon_intensity.csv"), index=False)

    # (b) weight and (c) population size: ranking
    w = allr[(allr.objective == "carbon") & (allr.vm_order == "ranked") & (allr.scenario == "real") & (allr.pop_size == 50)]
    rank_table(w, "w").to_csv(os.path.join(OUT_DIR, "sensitivity_weight.csv"), index=False)
    p = allr[(allr.objective == "carbon") & (allr.vm_order == "ranked") & (allr.scenario == "real") & (allr.w == 0.5)]
    rank_table(p, "pop_size").to_csv(os.path.join(OUT_DIR, "sensitivity_population.csv"), index=False)

    # (d) VM order: ranking per order, effect of the order on each algorithm, MRFO vs GA under random order
    v = allr[(allr.scenario == "real") & (allr.w == 0.5) & (allr.pop_size == 50)]
    rows = []
    for obj in ("carbon", "energy"):
        for dc in sorted(v.num_dc.unique()):
            for alg in ALGOS:
                r = v[(v.objective == obj) & (v.num_dc == dc) & (v.algorithm == alg)]
                x, y = r[r.vm_order == "ranked"].fitness, r[r.vm_order == "shuffled"].fitness
                if len(x) and len(y):
                    rows.append(dict(objective=obj, num_dc=dc, algorithm=alg, ranked_median=x.median(),
                                     shuffled_median=y.median(), p_mannwhitney=mannwhitneyu(x, y).pvalue))
    vo = pd.DataFrame(rows)
    vo["rank_ranked"] = vo.groupby(["objective", "num_dc"]).ranked_median.rank()
    vo["rank_shuffled"] = vo.groupby(["objective", "num_dc"]).shuffled_median.rank()
    vo.to_csv(os.path.join(OUT_DIR, "robustness_vm_order.csv"), index=False)
    tests = []
    s = v[v.vm_order == "shuffled"]
    for obj in ("carbon", "energy"):
        for dc in sorted(s.num_dc.unique()):
            sub = s[(s.objective == obj) & (s.num_dc == dc)]
            m = sub[sub.algorithm == "MRFO"].sort_values("seed").fitness.values
            for alg in [a for a in ALGOS if a != "MRFO"]:
                o = sub[sub.algorithm == alg].sort_values("seed").fitness.values
                try:
                    pval = wilcoxon(m, o).pvalue
                except ValueError:
                    pval = 1.0
                tests.append(dict(objective=obj, num_dc=dc, comparison=f"MRFO_vs_{alg}", mrfo_median=np.median(m),
                                  other_median=np.median(o), p_value=pval))
    pd.DataFrame(tests).to_csv(os.path.join(OUT_DIR, "vm_order_random_wilcoxon.csv"), index=False)
    log("Analysis done. Files in " + OUT_DIR)


if __name__ == "__main__":
    try:
        run_all()
        analyse()
        log("ALL DONE")
    except Exception as e:
        log(f"ERROR: {e!r}")
        raise
