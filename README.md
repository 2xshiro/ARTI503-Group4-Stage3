# ARTI 503 Project Stage 3: parallel implementation and analysis (Group 4)

Parallel Training and Hyperparameter Search for Saudi Real-Estate Price Prediction.
Imam Abdulrahman Bin Faisal University, College of Computer Science and Information Technology.
Course: ARTI 503 Parallel Computer Architecture and Programming. Instructor: Dr Yasir Alguwaifli.

## What is in this folder

| File | What it is | Written in |
|---|---|---|
| `bench_sequential.py` | The sequential pipeline: load, clean, IQR filter, GASTAT join, features, linear regression, decision-tree search, K-Means. This is the baseline of every speed-up. | Stage 1, unchanged |
| `common.py` | Thread pinning (one thread per process), the 10 tree configurations, machine description. | Assignment 2, unchanged |
| `race_kmeans.py` | Data-parallel K-Means update step in race, lock, atomic-style and reduction versions. | Assignment 2, unchanged |
| `race_tree_search.py` | Decision-tree search in race, lock, atomic-style and reduction versions (pool with pickled data). | Assignment 2, unchanged |
| `parallel_pipeline.py` | **The Stage 3 parallel pipeline**: the three model stages as 73 tasks on one pool of worker processes, with shared memory, a dynamic queue and reduction in the parent. | Stage 3 |
| `run_stage3.py` | **The Stage 3 experiments**: input sizes x worker counts x repeats, with a correctness check on every parallel run. | Stage 3 |
| `make_figures.py` | Tables and figures of the paper from the results CSV. | Stage 3 |
| `data/` | Seven quarterly files of the Ministry of Justice real-estate transactions (Q1 of 2020 to 2026), from the Saudi Open Data Portal. | Stage 1 |
| `results/` | Raw results of the runs used in the paper: `Faris_Alherf__*` from the Apple M5 Pro (ARM64) and `Mansor_Ibrahim_Alhumaid__*` from the AMD Ryzen 7 3700X (x86-64). `*_s3_startup.csv` is the start-up comparison, repeated on its own with `run_stage3.py --startup-only`. | Stage 3 |
| `results_first_run/` | An earlier run with back-to-back repeats, kept only to show why the repeats are now interleaved. Not used for the results. | Stage 3 |
| `figures/` | Tables (CSV) and figures made by `make_figures.py` for the Apple M5 Pro (ARM64), and `fig_machines.png`, the comparison of the two machines. | Stage 3 |
| `figures_ryzen/` | The same tables and figures for the AMD Ryzen 7 3700X (x86-64, Windows 11). | Stage 3 |

## Run it

One click: `RUN_STAGE3.bat` (Windows) or `RUN_STAGE3_for_macos.command` (macOS, Linux).

By hand:

```
pip install -r requirements.txt
python run_stage3.py --member "Your Name"            # full run, about 20 to 60 minutes
python run_stage3.py --member "Your Name" --quick    # short check, about 2 minutes
python parallel_pipeline.py -p 8                     # one sequential and one parallel run
python make_figures.py --runs results/Your_Name__s3_runs.csv --out figures
```

The figures and tables of the paper:

```
python make_figures.py --runs results/Faris_Alherf__s3_runs.csv results/Mansor_Ibrahim_Alhumaid__s3_runs.csv --startup results/Faris_Alherf__s3_startup.csv --out figures
python make_figures.py --runs results/Mansor_Ibrahim_Alhumaid__s3_runs.csv --out figures_ryzen
```

Python 3.9 or newer. The run stops by itself after 90 minutes at most. Keep laptops plugged in
and do not use the computer while it runs.

The run writes three files to `results/`:

- `<Name>__s3_runs.csv`: one row per run (time of every stage, start-up, correctness).
- `<Name>__s3_system.json`: processor, cores, memory, operating system, library versions.
- `S3_report_<Name>.txt`: summary table and `RESULT: PASS` if every parallel run gave the sequential answer.

## What the experiments are

| Id | Experiment | Sizes | Workers |
|---|---|---|---|
| E1 | Whole pipeline, sequential against parallel | 1, 2, 4 and 7 files | 1, 2, 4, 8, 16 |
| E1b | Full size with one design choice changed: workers started after data preparation; tasks in configuration order | 7 files | 8 and the largest count |
| E2 | Data-parallel K-Means update step (Assignment 2 reduction kernel) | 1, 2, 4 and 7 files | 1, 2, 4, 8, 16 |
| E3 | Worker start-up of the Assignment 2 pool (data pickled to every worker) | 7 files | 2, 4, 8, 16 |

Five repeats each, in interleaved rounds (one round runs every configuration once); the paper
reports the median. A short fixed single-thread probe is timed before every pipeline run and stored
with it, so runs made while the machine was slow can be recognised. Worker counts above the number of logical CPUs
are skipped.

## How the parallel version works

- **Task division.** 5 linear-regression folds, 50 tree fits (10 configurations x 5 folds) and
  18 K-Means fits (k = 2..10, 2 initialisations) are independent, so each is one task.
- **Data partitioning.** The data is not split. The four model matrices are written once into
  `multiprocessing.shared_memory` blocks and every worker reads them in place (read-only).
- **Synchronisation.** None is needed during the computation. Workers return their result
  through the pool's result queue and only the parent combines them (reduction). No worker
  writes a shared variable, so the race conditions of Assignment 2 cannot occur.
- **Scheduling.** A shared queue hands out one task at a time, longest tasks first.
- **Start-up.** One pool for the whole run, started while the parent prepares the data.

The data preparation stays sequential and is the same Stage 1 code.
