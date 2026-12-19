"""
ARTI 503 Assignment 2, Kernel A: parallel decision-tree hyperparameter search.

This is the Stage 1 hotspot (67% of the sequential run): 10 configurations x
5 folds = 50 independent tree fits. Stage 1 planned to run them in a process
pool and reduce the fold scores to choose the best configuration. Here the
workers keep the search state in SHARED memory, which creates race conditions.

Shared variables (see Task 1 of the report):
  R1  score_sum[c], folds_done[c]   per-configuration accumulators  (read-modify-write)
  R2  best_score, best_cfg          global "best so far"            (check-then-act)
  R3  fits_done                     global progress counter          (read-modify-write)

Versions:
  sequential   Stage 1 explicit loops, one process (the baseline)
  race         shared mp.Value / mp.Array updated with plain '+=' and if/assign (UNSAFE)
  lock         one multiprocessing.Lock around the whole update      (critical section)
  atomic       one lock PER variable, each '+=' made indivisible     (atomic-style)
  reduction    no shared state: workers return (c, fold, r2) through the pool's
               process-safe result queue and the parent reduces      (reduction / safe structure)
  reduction_static  same as reduction but tasks pre-split into P equal blocks (static schedule)
"""
import os

import common  # sets thread env vars first

import argparse
import math
import multiprocessing as mp
import time

import numpy as np
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

VERSIONS = ["race", "lock", "atomic", "reduction", "reduction_static"]

# ---------------------------------------------------------------- worker state
_G = {}


def _init_worker(X, y, cfgs, mode, shared):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    kf = KFold(n_splits=common.FOLDS, shuffle=True, random_state=common.SEED)
    _G.update(X=X, y=y, cfgs=cfgs, splits=list(kf.split(X)), mode=mode, **shared)


def _fit(ci, fi):
    X, y = _G["X"], _G["y"]
    tr, te = _G["splits"][fi]
    m = DecisionTreeRegressor(random_state=common.SEED, **_G["cfgs"][ci]).fit(X[tr], y[tr])
    return common.r2(y[te], m.predict(X[te]))


def task(args):
    ci, fi = args
    score = _fit(ci, fi)
    mode = _G["mode"]
    F = common.FOLDS

    if mode == "race":
        # ------------------------------------------------------------ UNSAFE
        # mp.Value / mp.Array lock each single get and set, but NOT the whole
        # read-modify-write: another worker can run between the read and the write.
        _G["score_sum"][ci] += score            # R1 race: read, add, write
        _G["folds_done"][ci] += 1               # R1 race: lost increment -> config never completes
        _G["fits_done"].value += 1              # R3 race: lost increment
        if _G["folds_done"][ci] == F:           # R1 race: two workers can both see 5 (or none)
            mean = _G["score_sum"][ci] / F
            if mean > _G["best_score"].value:   # R2 race: check ...
                _G["best_score"].value = mean   # ... then act (another worker may have written in between)
                _G["best_cfg"].value = ci       # R2 race: score and cfg can come from different workers

    elif mode == "lock":
        # ---------------------------------------------- critical section (one lock)
        with _G["lock"]:
            ss, fd = _G["score_sum"], _G["folds_done"]
            ss[ci] += score
            fd[ci] += 1
            _G["fits_done"].value += 1
            if fd[ci] == F:
                mean = ss[ci] / F
                if mean > _G["best_score"].value:
                    _G["best_score"].value = mean
                    _G["best_cfg"].value = ci

    elif mode == "atomic":
        # ------------------------------------- atomic-style: one lock per variable
        ss, fd = _G["score_sum"], _G["folds_done"]
        with ss.get_lock():
            ss[ci] += score
        with fd.get_lock():
            fd[ci] += 1
            complete = fd[ci] == F            # fetch-and-add: exactly one worker sees 5
        with _G["fits_done"].get_lock():
            _G["fits_done"].value += 1
        if complete:
            with ss.get_lock():
                mean = ss[ci] / F
            # each variable is updated indivisibly, but the PAIR (best_score, best_cfg)
            # is two separate atomic steps -> the invariant needs a wider critical section
            with _G["best_score"].get_lock():
                better = mean > _G["best_score"].value
                if better:
                    _G["best_score"].value = mean
            if better:
                with _G["best_cfg"].get_lock():
                    _G["best_cfg"].value = ci

    else:
        # ----------------------------------------- reduction: return, do not share
        return ci, fi, score
    return None


# ---------------------------------------------------------------- versions
def run_sequential(X, y, cfgs):
    """Stage 1 loop, unchanged logic."""
    kf = KFold(n_splits=common.FOLDS, shuffle=True, random_state=common.SEED)
    splits = list(kf.split(X))
    t0 = time.perf_counter()
    best = (-np.inf, None)
    sums = np.zeros(len(cfgs))
    for ci, cfg in enumerate(cfgs):
        fold_scores = []
        for tr, te in splits:
            m = DecisionTreeRegressor(random_state=common.SEED, **cfg).fit(X[tr], y[tr])
            fold_scores.append(common.r2(y[te], m.predict(X[te])))
        sums[ci] = np.sum(fold_scores)
        mean = float(np.mean(fold_scores))
        if mean > best[0]:
            best = (mean, ci)
    return dict(seconds=time.perf_counter() - t0, startup_s=0.0, best_score=best[0], best_cfg=best[1],
                score_sum=sums, folds_done=np.full(len(cfgs), common.FOLDS), fits_done=len(cfgs) * common.FOLDS)


def run_parallel(X, y, cfgs, mode, procs):
    nC = len(cfgs)
    F = common.FOLDS
    tasks = [(ci, fi) for ci in range(nC) for fi in range(F)]
    if mode == "race" or mode == "atomic":
        # default (synchronised) multiprocessing objects; 'race' uses them naively
        shared = dict(score_sum=mp.Array("d", nC), folds_done=mp.Array("i", nC),
                      fits_done=mp.Value("i", 0), best_score=mp.Value("d", -np.inf),
                      best_cfg=mp.Value("i", -1))
    elif mode == "lock":
        shared = dict(score_sum=mp.RawArray("d", nC), folds_done=mp.RawArray("i", nC),
                      fits_done=mp.RawValue("i", 0), best_score=mp.RawValue("d", -np.inf),
                      best_cfg=mp.RawValue("i", -1), lock=mp.Lock())
    else:
        shared = {}

    t_start = time.perf_counter()
    with mp.Pool(procs, initializer=_init_worker, initargs=(X, y, cfgs, mode, shared)) as pool:
        pool.map(_noop, range(procs), chunksize=1)  # make sure every worker is up
        t0 = time.perf_counter()
        if mode == "reduction_static":
            chunk = math.ceil(len(tasks) / procs)    # static: P equal blocks, in config order
            results = pool.map(task, tasks, chunksize=chunk)
        else:
            results = list(pool.imap_unordered(task, tasks, chunksize=1))  # dynamic queue
        seconds = time.perf_counter() - t0
    startup = t0 - t_start

    if mode.startswith("reduction"):
        sums = np.zeros(nC)
        done = np.zeros(nC, dtype=int)
        for ci, fi, s in results:          # the reduction (parent only, no sharing)
            sums[ci] += s
            done[ci] += 1
        means = sums / F
        best_cfg = int(np.argmax(means))
        return dict(seconds=seconds, startup_s=startup, best_score=float(means[best_cfg]),
                    best_cfg=best_cfg, score_sum=sums, folds_done=done, fits_done=int(done.sum()))

    g = lambda o: o.value
    arr = lambda a: np.array(a[:])
    return dict(seconds=seconds, startup_s=startup, best_score=g(shared["best_score"]),
                best_cfg=g(shared["best_cfg"]), score_sum=arr(shared["score_sum"]),
                folds_done=arr(shared["folds_done"]), fits_done=g(shared["fits_done"]))


def _noop(_):
    time.sleep(0.05)
    return os.getpid()


def check(res, ref):
    """Compare a run with the sequential reference. Returns (correct, note)."""
    problems = []
    if res["fits_done"] != ref["fits_done"]:
        problems.append(f"fits_done={res['fits_done']} (expected {ref['fits_done']})")
    if not np.array_equal(res["folds_done"], ref["folds_done"]):
        problems.append(f"folds_done={list(res['folds_done'])}")
    if not np.allclose(res["score_sum"], ref["score_sum"], rtol=0, atol=1e-9):
        bad = int(np.sum(~np.isclose(res["score_sum"], ref["score_sum"], rtol=0, atol=1e-9)))
        problems.append(f"{bad} wrong score sums")
    if res["best_cfg"] != ref["best_cfg"] or abs(res["best_score"] - ref["best_score"]) > 1e-9:
        problems.append(f"best=({res['best_cfg']}, {res['best_score']:.6f}) "
                        f"expected ({ref['best_cfg']}, {ref['best_score']:.6f})")
    return (not problems), "; ".join(problems)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="race", choices=["sequential"] + VERSIONS)
    ap.add_argument("-p", "--procs", type=int, default=4)
    a = ap.parse_args()
    X, y, _ = common.load_features()
    cfgs = common.tree_configs()
    ref = run_sequential(X, y, cfgs) if a.mode != "sequential" else None
    res = run_sequential(X, y, cfgs) if a.mode == "sequential" else run_parallel(X, y, cfgs, a.mode, a.procs)
    print(a.mode, a.procs, f"{res['seconds']:.2f}s", "best", res["best_cfg"], round(res["best_score"], 6))
    if ref:
        print("seq", f"{ref['seconds']:.2f}s", "correct?", check(res, ref))
