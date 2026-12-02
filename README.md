# Carbon- and Energy-Aware Task Scheduling with MRFO

Code, workloads and results for the manuscript:

> P. Gupta, A. Prajapati, M. Goyal, A. Butkovic. *Manta Ray Foraging Optimization for Carbon- and Energy-Aware Task Scheduling in Cloud IaaS* (under review).

Independent tasks are scheduled on heterogeneous VMs in 5 or 10 datacenters. Every datacenter has its own Power Usage Effectiveness (PUE) and its own grid carbon intensity (Australian National Greenhouse Accounts Factors 2025). Manta Ray Foraging Optimization (MRFO) is compared with GWO, WOA, PSO and GA (mealpy 3.0.3) at an equal budget of 10,000 fitness evaluations and 30 independent runs.

## Repository contents

| Path | Content |
|---|---|
| `run_experiment.py` | Main experiment: model, fitness functions, all runs, statistics and plots |
| `sensitivity.py` | Sensitivity and robustness runs (carbon-intensity spread, objective weight, population size, VM order) |
| `MRFO_carbon_energy_scheduling.ipynb` | The same code as `run_experiment.py` as a Jupyter notebook, step by step |
| `Dockerfile` | Reproducible environment (Python 3.11, mealpy 3.0.3) |
| `data/` | The 10 workload files (CloudSim 3.0.3 generator, seed 42): 5 and 10 datacenters, 100–5000 tasks |
| `results/` | Results of the main experiment (3,000 runs) |
| `results_sensitivity/` | Results of the sensitivity analysis (1,200 runs) |

### Results files

`results/`
- `raw_results_carbon.csv`, `raw_results_energy.csv`: every single run (algorithm, datacenters, tasks, seed, energy, makespan, carbon, fitness, run time, VMs used)
- `summary_carbon.csv`, `summary_energy.csv`: mean, standard deviation, median, Q1 and Q3 of every metric
- `wilcoxon_carbon.csv`, `wilcoxon_energy.csv`: Wilcoxon signed-rank tests of MRFO against each algorithm, with Holm correction
- `carbon_saving_carbon_vs_energy_objective.csv`: carbon of the carbon objective relative to the energy objective
- `blocks/`: raw results per block, and convergence and diversity curves (`*_curves.pkl`, Python pickle)
- `plots/`: bar charts, convergence and diversity figures
- `key_results_table.png`: summary of the main results

`results_sensitivity/`
- `sensitivity_carbon_intensity.csv`, `sensitivity_weight.csv`, `sensitivity_population.csv`: ranking and median results for each setting
- `robustness_vm_order.csv`, `vm_order_random_wilcoxon.csv`: carbon-ranked versus random VM order
- `sensitivity_all_runs.csv`: every run of the sensitivity analysis

## Model in short

- Busy time of VM *j*: sum of task lengths / (MIPS × PEs); makespan = maximum busy time.
- A VM with no task is switched off. A used VM draws maximum power while busy and idle power until the makespan, multiplied by the PUE of its datacenter.
- Carbon = Σ energy of each VM × carbon intensity of its datacenter.
- Carbon objective: 0.5 · carbon / carbon_max + 0.5 · makespan / makespan_max (energy objective for comparison: energy instead of carbon).
- Encoding: floor-and-clip; the VMs are ordered by PUE × carbon intensity × P_max / (MIPS × PEs) (carbon-ranked encoding).

## How to reproduce

### With Docker (recommended)

```bash
docker build -t mrfo-revision .
docker run --rm -v "$(pwd):/work" mrfo-revision                                  # main experiment -> results/
docker run --rm -v "$(pwd):/work" mrfo-revision python -u /app/sensitivity.py    # sensitivity -> results_sensitivity/
```

On Windows PowerShell use `-v "${PWD}:/work"`. Add `-e QUICK=1` for a short test run (writes to `results_quick/`).
Finished blocks are skipped, so an interrupted run continues where it stopped. To start from scratch, remove the `blocks/` folder first.

### With Python or Jupyter

```bash
pip install mealpy==3.0.3 numpy pandas scipy matplotlib jupyter
jupyter notebook MRFO_carbon_energy_scheduling.ipynb
```

The notebook reads `data/` and writes to `results/`. If `results/blocks/` exists, finished blocks are not re-run and only the tables and figures are rebuilt.

## Licence

Code: MIT licence (see `LICENSE`). Data and results: Creative Commons Attribution 4.0 (CC BY 4.0).
