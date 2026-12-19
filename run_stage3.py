"""
ARTI 503 Project Stage 3: experiments.

  E1  End-to-end pipeline, sequential (Stage 1 code) against parallel_pipeline.py,
      for several input sizes and several numbers of worker processes.
  E1b The same at the full input size with one design choice changed at a time:
      workers started after the data preparation ('cold'), and tasks queued in
      configuration order ('grid') instead of longest first.
  E2  The data-parallel K-Means kernel of Assignment 2 (reduction version) for the
      same input sizes and worker counts.
  E3  Worker start-up: Assignment 2 pool (matrices pickled to every worker) against
      the Stage 3 pool (shared memory), each started on its own.

Every parallel result is checked against the sequential result of the same data.
Every configuration is run five times, in interleaved rounds; the paper reports medians.

Usage
  python run_stage3.py --member "Your Name"            full run, about 20 to 60 minutes
  python run_stage3.py --member "Your Name" --quick    short check, about 2 minutes
"""
import common  # pins the BLAS / OpenMP pools to one thread first

import argparse
import csv
import glob
import json
import os
import re
import statistics as st
import sys
import time
from datetime import datetime

import numpy as np

import bench_sequential as bs
import parallel_pipeline as pp
import race_kmeans as rk
import race_tree_search as rt

HERE = os.path.dirname(os.path.abspath(__file__))
PREP = ("load", "clean", "iqr", "gastat", "features")
DEADLINE_S = 90 * 60          # the run stops cleanly after this long, whatever is left


_PROBE = {}


def machine_probe():
    """A fixed single-thread job (two small tree fits, about 0.2 s). Its time is stored with every
    run, so runs made while the machine was slow can be recognised afterwards."""
    from sklearn.tree import DecisionTreeRegressor
    if not _PROBE:
        rng = np.random.default_rng(0)
        _PROBE["X"] = rng.random((60000, 8), dtype=np.float32)
        _PROBE["y"] = _PROBE["X"] @ rng.random(8) + rng.random(60000)
    best = float("inf")
    for _ in range(2):
        t0 = time.perf_counter()
        DecisionTreeRegressor(random_state=1, max_depth=12).fit(_PROBE["X"], _PROBE["y"])
        best = min(best, time.perf_counter() - t0)
    return best


def core_tiers():
    """macOS only: names and sizes of the core tiers, for example '6 Super + 12 Performance'."""
    import subprocess
    out = []
    try:
        n = int(subprocess.run(["sysctl", "-n", "hw.nperflevels"], capture_output=True, text=True, timeout=10).stdout)
        for i in range(n):
            q = lambda key: subprocess.run(["sysctl", "-n", f"hw.perflevel{i}.{key}"], capture_output=True, text=True, timeout=10).stdout.strip()
            out.append(f"{q('physicalcpu')} {q('name')}")
    except Exception:
        return None
    return " + ".join(out) or None


def features(paths):
    raw = bs.stage_load(paths)
    clean, _ = bs.stage_clean(raw)
    df, _ = bs.stage_iqr(clean)
    df, _ = bs.stage_gastat(df, None)
    X, y, _, Z = bs.stage_features(df)
    return X, y, Z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--procs", default=None, help="comma list, default 1,2,4,8,16 up to the logical CPUs")
    ap.add_argument("--startup-only", action="store_true", help="run only E3 and write <name>__s3_startup.csv")
    a = ap.parse_args()

    t_begin = time.time()
    over = lambda: time.time() - t_begin > DEADLINE_S
    ncpu = os.cpu_count() or 1
    procs = [int(x) for x in a.procs.split(",")] if a.procs else [p for p in (1, 2, 4, 8, 16) if p <= ncpu]
    R = a.repeats or (1 if a.quick else 5)
    all_paths = sorted(glob.glob(os.path.join(common.find_data_dir(a.data_dir), "*.csv")))
    sizes = [1, len(all_paths)] if a.quick else bs.resolve_sizes("quarters", len(all_paths))
    cfgs = common.tree_configs()
    folds, km_inits = 5, 2
    tag = re.sub(r"[^A-Za-z0-9]+", "_", a.member).strip("_")
    os.makedirs(a.out, exist_ok=True)
    info = common.system_info()
    if sys.platform == "darwin" and core_tiers():
        info["core_tiers"] = core_tiers()
    info.update(member=a.member, date=datetime.now().isoformat(timespec="seconds"), procs=procs, repeats=R,
                sizes=sizes, quick=a.quick)
    json.dump(info, open(os.path.join(a.out, f"{tag}__s3_system.json"), "w"), indent=1)
    print(f"Stage 3 experiments for {a.member} on {info.get('cpu_model')} ({ncpu} logical CPUs)")
    print(f"input sizes (files): {sizes}; worker counts: {procs}; rounds: {R}\n")

    rows, problems = [], []

    def save():
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(a.out, f"{tag}__s3_{'startup' if a.startup_only else 'runs'}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    def add(**r):
        r.update(member=a.member, cpu=info.get("cpu_model"), clock=round(time.time() - t_begin, 1))
        rows.append(r)
        if r.get("correct") is False:   # rows without a result to check carry no "correct" field
            problems.append(f"{r['exp']} files={r['files']} p={r['procs']} {r.get('variant', '')}: {r.get('note')}")
        save()

    # The repeats are interleaved: one round runs every configuration once, then the next round
    # starts. A slow spell of the machine (another program, a slower core) then touches at most
    # one repeat of each configuration, and the median over the rounds stays clean.

    # ------------------------------------------------------------- E1: end-to-end pipeline
    seq_ref = {}
    for n in ([] if a.startup_only else sizes):
        paths = all_paths[:n]
        for rep in range(R):
            if over():
                break
            fit_log, km_log = [], []
            probe = machine_probe()
            t, meta = bs.run_once(paths, None, cfgs, folds, km_inits, fit_log, km_log)
            seq_ref[n] = (meta, fit_log, km_log)
            add(exp="pipeline", variant="sequential", files=n, rows=meta["rows_model"], procs=0, rep=rep, probe=probe,
                total=t["total"], prep=sum(t[k] for k in PREP), linreg=t["linreg"], dtree=t["dtree"],
                kmeans=t["kmeans"], models=t["linreg"] + t["dtree"] + t["kmeans"], correct=True, note="")
            print(f"E1 files={n} round {rep + 1}: sequential {t['total']:6.2f}s |", end="", flush=True)
            for P in procs:
                probe = machine_probe()
                with pp.ParallelPipeline(P) as pipe:
                    t, res = pipe.run(paths, cfgs, folds, km_inits, start="overlap", order="lpt")
                ok, note = pp.check(res, *seq_ref[n])
                add(exp="pipeline", variant="parallel", files=n, rows=res["rows_model"], procs=P, rep=rep, probe=probe,
                    correct=ok, note=note, workers_used=res["workers_used"],
                    fit_min=res["dtree_fit_s"][0], fit_max=res["dtree_fit_s"][-1], **t)
                print(f" p={P}: {t['total']:.2f}s{'' if ok else ' WRONG'}", end="", flush=True)
            print()

    # ------------------------------------------------------------- E1b: one choice changed at a time
    n = sizes[-1]
    paths = all_paths[:n]
    for rep in range(0 if a.startup_only else R):
        for P in sorted({procs[-1], min(8, procs[-1])}):
            for variant, kw in (("cold start", dict(start="cold", order="lpt")), ("grid order", dict(start="overlap", order="grid"))):
                if over():
                    break
                probe = machine_probe()
                with pp.ParallelPipeline(P) as pipe:
                    t, res = pipe.run(paths, cfgs, folds, km_inits, **kw)
                ok, note = pp.check(res, *seq_ref[n])
                add(exp="pipeline", variant=variant, files=n, rows=res["rows_model"], procs=P, rep=rep, probe=probe,
                    correct=ok, note=note, workers_used=res["workers_used"], **t)
                print(f"E1b round {rep + 1} p={P:<2d} {variant:10s} total {t['total']:6.2f}s  tree search {t['dtree']:5.2f}s"
                      f"  start-up wait {t['startup_wait']:.2f}s  {'ok' if ok else 'WRONG: ' + note}")

    # ------------------------------------------------------------- E2: data-parallel K-Means kernel
    full = None
    for n in (sizes[-1:] if a.startup_only else sizes):
        X, y, Z = features(all_paths[:n])
        Z = Z.astype(np.float64)
        if n == sizes[-1]:
            full = (X, y)
        ref = None
        for rep in range(0 if a.startup_only else R):
            if over():
                break
            r = rk.run_sequential(Z)
            ref = ref or r
            add(exp="kmeans_kernel", variant="sequential", files=n, rows=len(Z), procs=0, rep=rep,
                total=r["seconds"], correct=True, note="")
            print(f"E2 files={n} rows={len(Z):,} round {rep + 1}: sequential {r['seconds']:.2f}s |", end="", flush=True)
            for P in procs:
                r = rk.run_parallel(Z, "reduction", P)
                ok, note, _, _ = rk.check(r, ref)
                add(exp="kmeans_kernel", variant="reduction", files=n, rows=len(Z), procs=P, rep=rep,
                    total=r["seconds"], startup_total=r["startup_s"], correct=ok, note=note)
                print(f" p={P}: {r['seconds']:.2f}s{'' if ok else ' WRONG'}", end="", flush=True)
            print()

    # ------------------------------------------------------------- E3: start-up, Assignment 2 pool
    X, y = full
    ref = None
    for rep in range(R):
        if over():
            break
        r = rt.run_sequential(X, y, cfgs)
        ref = ref or r
        add(exp="startup", variant="sequential search", files=n, rows=len(X), procs=0, rep=rep, total=r["seconds"], correct=True, note="")
        print(f"E3 round {rep + 1}: sequential search {r['seconds']:.2f}s |", end="", flush=True)
        for P in [p for p in procs if p > 1]:
            r = rt.run_parallel(X, y, cfgs, "reduction", P)
            ok, note = rt.check(r, ref)
            add(exp="startup", variant="A2 pool (pickled data)", files=n, rows=len(X), procs=P, rep=rep,
                total=r["seconds"] + r["startup_s"], dtree=r["seconds"], startup_total=r["startup_s"], correct=ok, note=note)
            print(f" p={P}: start-up {r['startup_s']:.2f}s + search {r['seconds']:.2f}s{'' if ok else ' WRONG'}", end="", flush=True)
            # the Stage 3 pool on its own: time until all P workers are ready (data is shared, not sent)
            pipe = pp.ParallelPipeline(P)
            pipe.start_pool()
            ready = pipe.wait_ready()
            pipe.close()
            add(exp="startup", variant="S3 pool (shared memory)", files=n, rows=len(X), procs=P, rep=rep, startup_total=ready, note="")
            print(f" [Stage 3 pool {ready:.2f}s]", end="", flush=True)
        print()
    if a.startup_only:
        return 0

    # ------------------------------------------------------------- report
    med = lambda xs: st.median(xs) if xs else float("nan")
    sel = lambda **k: [r for r in rows if all(r.get(a_) == b_ for a_, b_ in k.items())]
    lines = [f"ARTI 503 Stage 3 report: {a.member}", f"date: {info['date']}",
             f"machine: {info.get('cpu_model')} | {info.get('physical_cores')} cores, {ncpu} logical | {info.get('core_tiers') or info.get('core_types', '')} | "
             f"{info.get('ram_gb')} GB | {info.get('os')} | Python {info.get('python')}, scikit-learn {info.get('sklearn')}", ""]
    lines.append("End-to-end pipeline (median seconds; speed-up and efficiency against the sequential run)")
    lines.append("files  rows     procs  total    speed-up  efficiency  dtree   kmeans  correct")
    for n in sizes:
        seq = med([r["total"] for r in sel(exp="pipeline", variant="sequential", files=n)])
        nrows = sel(exp="pipeline", variant="sequential", files=n)[0]["rows"]
        lines.append(f"{n:<6d} {nrows:<8d} seq    {seq:7.2f}  {1:8.2f}")
        for P in procs:
            rr = sel(exp="pipeline", variant="parallel", files=n, procs=P)
            if rr:
                tt = med([r["total"] for r in rr])
                lines.append(f"{n:<6d} {nrows:<8d} {P:<6d} {tt:7.2f}  {seq / tt:8.2f}  {seq / tt / P:10.2f}  "
                             f"{med([r['dtree'] for r in rr]):6.2f}  {med([r['kmeans'] for r in rr]):6.2f}  "
                             f"{sum(r['correct'] for r in rr)}/{len(rr)}")
    pr = [r["probe"] for r in rows if r.get("probe")]
    if pr:
        lines += ["", f"machine probe (fixed single-thread job before each pipeline run): best {min(pr):.3f}s, median {med(pr):.3f}s, "
                      f"{sum(x > 1.15 * min(pr) for x in pr)} of {len(pr)} more than 15% slower than the best"]
    par = [r for r in rows if r["procs"] > 0 and r.get("correct") is not None]
    lines += ["", f"parallel runs checked against the sequential result: {sum(r['correct'] for r in par)} of {len(par)} correct",
              f"elapsed: {(time.time() - t_begin) / 60:.1f} min" + ("  (stopped at the time limit)" if over() else ""),
              "RESULT: " + ("PASS" if not problems and not over() else "CHECK")] + problems
    report = os.path.join(a.out, f"S3_report_{tag}.txt")
    open(report, "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {report}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
