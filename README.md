# Parallel model training for Saudi real-estate prices

This is the code for our ARTI 503 (Parallel Computer Architecture and Programming) project at
Imam Abdulrahman Bin Faisal University. We're Group 4, and our instructor is Dr Yasir Alguwaifli.

We started with a machine-learning pipeline that predicts real-estate prices from the Ministry of
Justice transaction records. It worked, but it was slow: the hyperparameter search and the model
training took most of the run, all on a single core. In this stage we rebuilt it to spread that
work across all the cores of a normal computer, then measured how much faster it got and what
held it back.

The short version: on an Apple M5 Pro the whole pipeline runs about **5x faster** with 16 workers,
and about **2.7x faster** on an AMD Ryzen 7 3700X with 8. Every one of the 480 parallel runs gave
exactly the same answer as the original sequential code. The full story is in our Stage 3 paper.

## How we made it parallel

The trick is that most of the work is lots of small, independent jobs:

- 5 linear-regression folds
- 50 decision-tree fits (10 settings, 5 folds each)
- 18 K-Means fits (k from 2 to 10, two starting points each)

So each of those 73 fits becomes its own task, and a pool of worker processes picks them up.

- **One copy of the data.** Instead of sending the data to every worker, we put it in shared
  memory once and let all the workers read it in place.
- **Nothing shared to fight over.** Workers only send their results back, and the main process
  adds them up at the end. Since no worker ever writes to shared data, the race conditions we ran
  into in Assignment 2 simply can't happen here.
- **Longest jobs first.** Tasks are handed out one at a time, starting with the slowest ones, so
  no worker is left with a big job at the very end.
- **Start early.** The workers start up while the main process is still loading and cleaning the
  data, so their start-up time is mostly hidden.

Loading and cleaning the data is still sequential, and it's the same Stage 1 code as before.
That part ends up being the main limit on the speed-up.

## What's in here

| File or folder | What it is | From |
|---|---|---|
| `bench_sequential.py` | The original sequential pipeline (load, clean, IQR filter, GASTAT join, features, linear regression, decision-tree search, K-Means). Every speed-up is measured against this. | Stage 1, unchanged |
| `common.py` | Shared helpers: one thread per process, the 10 tree settings, and a description of the machine. | Assignment 2, unchanged |
| `race_kmeans.py` | The parallel K-Means step from Assignment 2, in race, lock, atomic-style and reduction versions. | Assignment 2, unchanged |
| `race_tree_search.py` | The parallel tree search from Assignment 2, in the same four versions. | Assignment 2, unchanged |
| `parallel_pipeline.py` | **The new parallel pipeline** described above. | Stage 3 |
| `run_stage3.py` | **Runs all the experiments**: different input sizes and worker counts, repeated, with a correctness check after every parallel run. | Stage 3 |
| `make_figures.py` | Turns the results into the tables and figures in the paper. | Stage 3 |
| `data/` | Seven quarters of Ministry of Justice transactions (Q1 2020 to Q1 2026), from the Saudi Open Data Portal. | Stage 1 |
| `results/` | The raw results behind the paper: `Faris_Alherf__*` from the Apple M5 Pro (ARM64), and `Mansor_Ibrahim_Alhumaid__*` from the AMD Ryzen 7 3700X (x86-64). `*_s3_startup.csv` is the start-up test, which you can rerun with `run_stage3.py --startup-only`. | Stage 3 |
| `results_first_run/` | Our first full run. The timings were thrown off by slow spells on the Mac, so we didn't use it, but we kept it to show why we changed how the repeats are run. | Stage 3 |
| `figures/` | Tables and figures for the Apple M5 Pro, plus `fig_machines.png` comparing the two machines. | Stage 3 |
| `figures_ryzen/` | The same tables and figures for the AMD Ryzen 7 3700X (Windows 11). | Stage 3 |

## Running it yourself

The easiest way is to double-click `RUN_STAGE3.bat` on Windows, or `RUN_STAGE3_for_macos.command`
on macOS or Linux.

Or from a terminal:

```
pip install -r requirements.txt
python run_stage3.py --member "Your Name"            # full run, about 20 to 60 minutes
python run_stage3.py --member "Your Name" --quick    # quick check, about 2 minutes
python parallel_pipeline.py -p 8                     # one sequential run and one parallel run
python make_figures.py --runs results/Your_Name__s3_runs.csv --out figures
```

You'll need Python 3.9 or newer. The full run stops on its own after 90 minutes at most. For fair
timings, keep laptops plugged in and leave the computer alone while it runs.

When it finishes, you'll find three files in `results/`:

- `<Name>__s3_runs.csv`: one row per run, with the time of every stage, the start-up time, and whether the answer was correct.
- `<Name>__s3_system.json`: your processor, cores, memory, operating system and library versions.
- `S3_report_<Name>.txt`: a summary table, ending in `RESULT: PASS` if every parallel run matched the sequential one.

To rebuild the exact figures and tables in our paper:

```
python make_figures.py --runs results/Faris_Alherf__s3_runs.csv results/Mansor_Ibrahim_Alhumaid__s3_runs.csv --startup results/Faris_Alherf__s3_startup.csv --out figures
python make_figures.py --runs results/Mansor_Ibrahim_Alhumaid__s3_runs.csv --out figures_ryzen
```

## The experiments

| Id | What we tested | Input sizes | Workers |
|---|---|---|---|
| E1 | The whole pipeline, sequential against parallel | 1, 2, 4 and 7 files | 1, 2, 4, 8, 16 |
| E1b | The full input with one design choice switched off: workers started after loading the data, or tasks in their original order | 7 files | 8 and the largest count |
| E2 | The parallel K-Means step on its own (the reduction version from Assignment 2) | 1, 2, 4 and 7 files | 1, 2, 4, 8, 16 |
| E3 | How long the Assignment 2 pool takes to start when the data is copied to every worker | 7 files | 2, 4, 8, 16 |

Each setup runs five times and the paper reports the median. The repeats are interleaved, so one
round runs every setup once before the next round starts. That way a slow moment on the computer
doesn't hit just one setup. We also time a short single-thread test before every pipeline run, so
runs made while the machine was slow are easy to spot. Worker counts above the number of logical
CPUs are skipped.
