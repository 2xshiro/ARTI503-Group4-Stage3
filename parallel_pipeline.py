"""
ARTI 503 Project Stage 3: the Stage 1 pipeline with its model stages run in parallel.

What is parallel
  The data preparation (load, clean, IQR, GASTAT, features) is the Stage 1 code,
  unchanged and sequential. The three model stages are independent fits, so each one
  becomes a list of tasks on a pool of worker processes:

    linreg   5 tasks   one per cross-validation fold
    dtree    50 tasks  one per (configuration, fold)            <- 67% of the Stage 1 run
    kmeans   18 tasks  one per (k, initialisation)              <- 17% of the Stage 1 run

How it follows the Assignment 2 findings
  * Reduction, no shared state. A worker returns its result; only the parent combines
    them (mean of the fold scores, argmax over configurations). There is nothing to lock.
  * Dynamic schedule. Tasks go to a shared queue one at a time (chunksize=1), because
    the fits differ in cost by about 6x. Optionally the longest tasks are queued first.
  * Shared memory instead of copies. The model matrices are placed once in
    multiprocessing.shared_memory blocks; workers attach by name and read them in place.
    Assignment 2 pickled the matrices to every worker, which made start-up the bottleneck.
  * Persistent pool. The pool is created once. With start='overlap' the workers start
    while the parent is still preparing the data, so start-up costs no wall time.

Use
  from parallel_pipeline import ParallelPipeline
  with ParallelPipeline(procs=8) as pp:
      timings, results = pp.run(paths, cfgs, folds=5, km_inits=2)
"""
import common  # pins the BLAS / OpenMP pools to one thread before numpy is imported

import multiprocessing as mp
import os
import time
import uuid
from multiprocessing import shared_memory

import numpy as np

SEED = 42
KM_K_VALUES = list(range(2, 11))        # same values as Stage 1 (bench_sequential.KM_K_VALUES)

# ------------------------------------------------------------------ worker side
_W = {"token": None, "shm": [], "arr": {}, "splits": None}


def _init_worker():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)                 # one worker = one core
    # import the estimators now, so the first task does not pay for it
    from sklearn.cluster import KMeans  # noqa: F401
    from sklearn.linear_model import LinearRegression  # noqa: F401
    from sklearn.tree import DecisionTreeRegressor  # noqa: F401


def _noop(_):
    time.sleep(0.02)
    return os.getpid()


def _data(spec):
    """Attach the shared matrices of this run (once per worker and run) and return them."""
    if _W["token"] != spec["token"]:
        for s in _W["shm"]:
            s.close()
        _W["shm"], _W["arr"] = [], {}
        for name, (shm_name, shape, dtype) in spec["arrays"].items():
            s = shared_memory.SharedMemory(name=shm_name)
            _W["shm"].append(s)
            a = np.ndarray(shape, dtype=dtype, buffer=s.buf)
            a.flags.writeable = False    # workers only read the shared data
            _W["arr"][name] = a
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=spec["folds"], shuffle=True, random_state=SEED)
        _W["splits"] = list(kf.split(_W["arr"]["X"]))
        _W["token"] = spec["token"]
    return _W["arr"], _W["splits"]


def _r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


def _task(args):
    """One independent fit. Returns its result to the parent; touches no shared state."""
    spec, kind, a, b, extra = args
    arr, splits = _data(spec)
    t0 = time.perf_counter()
    if kind == "linreg":
        from sklearn.linear_model import LinearRegression
        tr, te = splits[a]
        m = LinearRegression(n_jobs=1).fit(arr["X_lin"][tr], arr["y"][tr])
        out = float(_r2(arr["y"][te], m.predict(arr["X_lin"][te])))
    elif kind == "dtree":
        from sklearn.tree import DecisionTreeRegressor
        tr, te = splits[b]
        m = DecisionTreeRegressor(random_state=SEED, **extra).fit(arr["X"][tr], arr["y"][tr])
        out = float(_r2(arr["y"][te], m.predict(arr["X"][te])))
    else:  # kmeans
        from sklearn.cluster import KMeans
        m = KMeans(n_clusters=a, n_init=1, random_state=SEED + b, algorithm="lloyd").fit(arr["Z"])
        out = (float(m.inertia_), int(m.n_iter_))
    return kind, a, b, out, time.perf_counter() - t0, os.getpid()


# ------------------------------------------------------------------ parent side
def _tree_cost(cfg):
    """Rough cost of a tree fit, used only to queue long tasks first."""
    depth = 30 if cfg["max_depth"] is None else cfg["max_depth"]
    feats = {None: 1.0, "sqrt": 0.35}.get(cfg["max_features"], cfg["max_features"])
    return depth * feats / (1 + 0.02 * cfg["min_samples_leaf"])


class ParallelPipeline:
    def __init__(self, procs, start_method="spawn"):
        self.procs = procs
        self.ctx = mp.get_context(start_method)   # spawn: the same behaviour on Windows, macOS and Linux
        self.pool = None
        self.pool_started = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def start_pool(self):
        """Create the workers. Returns at once; the workers come up in the background."""
        if self.pool is None:
            self.pool_started = time.perf_counter()
            self.pool = self.ctx.Pool(self.procs, initializer=_init_worker)
            self._ready = self.pool.map_async(_noop, range(self.procs), chunksize=1)

    def wait_ready(self):
        self._ready.get()
        return time.perf_counter() - self.pool_started

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def run(self, paths, cfgs, folds=5, km_inits=2, start="overlap", order="lpt"):
        """One full run. start: 'overlap' (workers start during data preparation),
        'cold' (workers start after it) or 'warm' (pool already running, start-up not counted).
        order: 'lpt' (longest tasks first) or 'grid' (configuration order, as in Assignment 2)."""
        import bench_sequential as bs    # Stage 1 code, reused unchanged
        t, res = {}, {}
        t_run = time.perf_counter()
        if start in ("overlap", "warm"):
            self.start_pool()
        if start == "warm":
            self.wait_ready()
            t_run = time.perf_counter()

        # ---- data preparation: Stage 1 code, sequential
        t0 = time.perf_counter()
        raw = bs.stage_load(paths)
        clean, _ = bs.stage_clean(raw)
        del raw
        df, _ = bs.stage_iqr(clean)
        del clean
        df, _ = bs.stage_gastat(df, None)
        res["rows_model"] = len(df)
        X, y, X_lin, Z = bs.stage_features(df)
        del df
        t["prep"] = time.perf_counter() - t0

        # ---- put the matrices in shared memory (one copy, read by every worker)
        t0 = time.perf_counter()
        blocks, arrays = [], {}
        try:
            for name, a in (("X", X), ("y", y), ("X_lin", X_lin), ("Z", Z)):
                a = np.ascontiguousarray(a)
                s = shared_memory.SharedMemory(create=True, size=max(1, a.nbytes))
                np.ndarray(a.shape, dtype=a.dtype, buffer=s.buf)[:] = a
                blocks.append(s)
                arrays[name] = (s.name, a.shape, a.dtype.str)
            spec = dict(token=uuid.uuid4().hex, arrays=arrays, folds=folds)
            t["share"] = time.perf_counter() - t0

            # ---- workers: wait until all are up (zero wait if they started early enough)
            t0 = time.perf_counter()
            if start == "cold":
                self.start_pool()
            t["startup_total"] = self.wait_ready()
            t["startup_wait"] = time.perf_counter() - t0

            def stage(tasks):
                t0 = time.perf_counter()
                out = list(self.pool.imap_unordered(_task, tasks, chunksize=1))   # dynamic queue
                return out, time.perf_counter() - t0

            # ---- linear regression: one task per fold
            out, t["linreg"] = stage([(spec, "linreg", fi, 0, None) for fi in range(folds)])
            scores = [0.0] * folds
            for _, fi, _, r, _, _ in out:
                scores[fi] = r
            res["linreg_r2"] = float(np.mean(scores))                 # reduction in the parent
            work = {"linreg": sum(o[4] for o in out)}

            # ---- decision-tree search: one task per (configuration, fold)
            tasks = [(spec, "dtree", ci, fi, cfg) for ci, cfg in enumerate(cfgs) for fi in range(folds)]
            if order == "lpt":
                tasks.sort(key=lambda a: -_tree_cost(a[4]))
            out, t["dtree"] = stage(tasks)
            fold_r2 = np.zeros((len(cfgs), folds))
            for _, ci, fi, r, _, _ in out:
                fold_r2[ci, fi] = r
            means = [float(np.mean(fold_r2[ci])) for ci in range(len(cfgs))]   # reduction in the parent
            best = int(np.argmax(means))
            res.update(dtree_fold_r2=fold_r2, dtree_best_r2=means[best], dtree_best_cfg=cfgs[best],
                       dtree_fit_s=sorted(o[4] for o in out))
            work["dtree"] = sum(o[4] for o in out)
            res["workers_used"] = len({o[5] for o in out})

            # ---- K-Means: one task per (k, initialisation)
            tasks = [(spec, "kmeans", k, s, None) for k in KM_K_VALUES for s in range(km_inits)]
            if order == "lpt":
                tasks.sort(key=lambda a: -a[2])
            out, t["kmeans"] = stage(tasks)
            res["kmeans"] = {(k, s): r for _, k, s, r, _, _ in out}
            work["kmeans"] = sum(o[4] for o in out)
        finally:
            for s in blocks:
                s.close()
                s.unlink()
        t["models"] = t["linreg"] + t["dtree"] + t["kmeans"]
        t["total"] = time.perf_counter() - t_run
        t.update({f"work_{k}": v for k, v in work.items()})   # CPU-seconds spent inside the fits
        return t, res


def check(res, seq_meta, fit_log, km_log):
    """Compare a parallel run with the sequential Stage 1 run of the same data. Returns (correct, note)."""
    problems = []
    if abs(res["linreg_r2"] - seq_meta["linreg_r2"]) > 1e-12:
        problems.append("linear regression R2 differs")
    ref = np.zeros_like(res["dtree_fold_r2"])
    for r in fit_log:
        ref[r["config_id"], r["fold"]] = r["r2"]
    bad = int(np.sum(np.abs(ref - res["dtree_fold_r2"]) > 1e-12))
    if bad:
        problems.append(f"{bad} of {ref.size} tree fold scores differ")
    if res["dtree_best_cfg"] != seq_meta["dtree_best_cfg"] or abs(res["dtree_best_r2"] - seq_meta["dtree_best_r2"]) > 1e-12:
        problems.append("best tree configuration differs")
    bad = 0
    for r in km_log:
        inertia, iters = res["kmeans"][(r["k"], r["init"])]
        if iters != r["iterations"] or abs(inertia - r["inertia"]) > 1e-9 * abs(r["inertia"]):
            bad += 1
    if bad or len(km_log) != len(res["kmeans"]):
        problems.append(f"{bad} of {len(km_log)} K-Means fits differ")
    return (not problems), "; ".join(problems)


if __name__ == "__main__":
    import argparse
    import glob
    import bench_sequential as bs
    ap = argparse.ArgumentParser(description="Run the parallel pipeline once and check it against the sequential run.")
    ap.add_argument("-p", "--procs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--files", type=int, default=7)
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(common.find_data_dir(), "*.csv")))[:a.files]
    cfgs = common.tree_configs()
    fit_log, km_log = [], []
    ts, meta = bs.run_once(paths, None, cfgs, 5, 2, fit_log, km_log)
    print(f"sequential  total {ts['total']:.2f}s  (dtree {ts['dtree']:.2f}s, kmeans {ts['kmeans']:.2f}s, rows {meta['rows_model']:,})")
    with ParallelPipeline(a.procs) as pp:
        tp, res = pp.run(paths, cfgs, 5, 2)
    print(f"parallel p={a.procs}  total {tp['total']:.2f}s  (prep {tp['prep']:.2f}s, dtree {tp['dtree']:.2f}s, "
          f"kmeans {tp['kmeans']:.2f}s, start-up wait {tp['startup_wait']:.2f}s)  speed-up {ts['total'] / tp['total']:.2f}x")
    print("correct:", check(res, meta, fit_log, km_log))
