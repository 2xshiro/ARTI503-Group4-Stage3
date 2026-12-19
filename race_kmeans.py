"""
ARTI 503 Assignment 2, Kernel B: data-parallel K-Means (Lloyd) update step.

Stage 1 plan: "inside each K-Means iteration, assigning points to the nearest
centroid is a loop over rows that can be split across threads, followed by a
reduction of the new centroid sums". Here P worker processes each own a block
of the 414,803 rows of the standardised matrix Z and walk it in small chunks.
After every chunk they add their partial results into SHARED accumulators:

  R4  sums[k, d]   per-cluster coordinate sums   (read-modify-write on a shared array)
  R5  counts[k]    per-cluster point counts      (read-modify-write on a shared array)
  R6  inertia      total within-cluster SSE      (read-modify-write on a shared scalar)

A barrier ends every iteration (the "all-reduce" point), then the parent
computes the new centroids from sums / counts.

Versions:
  sequential  same chunk loop, one process, no shared memory (the baseline)
  race        workers add into the shared arrays with no synchronisation (UNSAFE)
  lock        one global multiprocessing.Lock around each chunk update (critical)
  atomic      one lock PER cluster (+1 for inertia): only the touched location is
              locked, the analogue of '#pragma omp atomic' on each element
  reduction   each worker accumulates privately and writes ONE partial result to its
              own slot; the parent adds the P partials (reduction(+:sums,counts,inertia))
"""
import common  # sets thread env vars first

import argparse
import multiprocessing as mp
import time

import numpy as np

K = 8           # clusters (the most expensive k in Stage 1, Table 8)
ITERS = 30      # fixed number of Lloyd iterations so every version does the same work
CHUNK = 256     # rows per shared update (fine-grained synchronisation)
VERSIONS = ["race", "lock", "atomic", "reduction"]
D = 3


def initial_centroids(Z):
    rng = np.random.default_rng(common.SEED)
    return Z[rng.choice(len(Z), K, replace=False)].astype(np.float64).copy()


def chunk_stats(zc, C):
    """Assign a chunk to its nearest centroids; return its partial sums, counts and SSE."""
    d2 = ((zc[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    lab = d2.argmin(axis=1)
    sse = d2[np.arange(len(zc)), lab].sum()
    cnt = np.bincount(lab, minlength=K).astype(np.float64)
    s = np.empty((K, D))
    for j in range(D):
        s[:, j] = np.bincount(lab, weights=zc[:, j], minlength=K)
    return s, cnt, sse


def update_centroids(C, sums, counts):
    newC = C.copy()
    nz = counts > 0
    newC[nz] = sums[nz] / counts[nz, None]
    return newC


# ---------------------------------------------------------------- sequential
def run_sequential(Z, chunk=CHUNK):
    n = len(Z)
    C = initial_centroids(Z)
    t0 = time.perf_counter()
    inertias = []
    for _ in range(ITERS):
        sums = np.zeros((K, D))
        counts = np.zeros(K)
        inertia = 0.0
        for s in range(0, n, chunk):
            ps, pc, pi = chunk_stats(Z[s:s + chunk], C)
            sums += ps
            counts += pc
            inertia += pi
        inertias.append(inertia)
        C = update_centroids(C, sums, counts)
    return dict(seconds=time.perf_counter() - t0, startup_s=0.0, centroids=C,
                inertia=inertias[-1], lost_points=0, lost_iters=0)


# ---------------------------------------------------------------- parallel
def worker(w, P, n, mode, chunk, Zraw, Craw, Sraw, Nraw, Iraw, PARTraw,
           glock, klocks, ilock, start_bar, end_bar, stop):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    Z = np.frombuffer(Zraw, dtype=np.float64).reshape(n, D)
    Cs = np.frombuffer(Craw, dtype=np.float64).reshape(K, D)
    S = np.frombuffer(Sraw, dtype=np.float64).reshape(K, D)     # shared sums    (R4)
    N = np.frombuffer(Nraw, dtype=np.float64)                    # shared counts  (R5)
    I = np.frombuffer(Iraw, dtype=np.float64)                    # shared inertia (R6), 1 element
    PART = np.frombuffer(PARTraw, dtype=np.float64).reshape(P, K * D + K + 1)
    b0, b1 = w * n // P, (w + 1) * n // P
    while True:
        start_bar.wait()
        if stop.value:
            break
        C = Cs.copy()
        if mode == "reduction":
            ls, lc, li = np.zeros((K, D)), np.zeros(K), 0.0
        for s in range(b0, b1, chunk):
            ps, pc, pi = chunk_stats(Z[s:min(s + chunk, b1)], C)
            if mode == "race":
                S += ps                   # R4 race: numpy load-add-store, not atomic
                N += pc                   # R5 race
                I[0] += pi                # R6 race
            elif mode == "lock":
                with glock:               # critical section: whole update
                    S += ps
                    N += pc
                    I[0] += pi
            elif mode == "atomic":
                for k in np.flatnonzero(pc):  # lock only the cluster that changes
                    with klocks[k]:
                        S[k] += ps[k]
                        N[k] += pc[k]
                with ilock:
                    I[0] += pi
            else:                         # reduction: private accumulation
                ls += ps
                lc += pc
                li += pi
        if mode == "reduction":
            PART[w, :K * D] = ls.ravel()  # each worker writes only its own slot
            PART[w, K * D:K * D + K] = lc
            PART[w, -1] = li
        end_bar.wait()


def run_parallel(Z, mode, procs, chunk=CHUNK):
    n = len(Z)
    P = procs
    Zraw = mp.RawArray("d", n * D)
    np.frombuffer(Zraw, dtype=np.float64)[:] = Z.astype(np.float64).ravel()
    Craw, Sraw, Nraw, Iraw = (mp.RawArray("d", K * D), mp.RawArray("d", K * D),
                              mp.RawArray("d", K), mp.RawArray("d", 1))
    PARTraw = mp.RawArray("d", P * (K * D + K + 1))
    Cs = np.frombuffer(Craw, dtype=np.float64).reshape(K, D)
    S = np.frombuffer(Sraw, dtype=np.float64).reshape(K, D)
    N = np.frombuffer(Nraw, dtype=np.float64)
    I = np.frombuffer(Iraw, dtype=np.float64)
    PART = np.frombuffer(PARTraw, dtype=np.float64).reshape(P, K * D + K + 1)
    Cs[:] = initial_centroids(Z)

    glock, ilock = mp.Lock(), mp.Lock()
    klocks = [mp.Lock() for _ in range(K)]
    start_bar, end_bar = mp.Barrier(P + 1), mp.Barrier(P + 1)
    stop = mp.RawValue("i", 0)

    t_start = time.perf_counter()
    ps = [mp.Process(target=worker, args=(w, P, n, mode, chunk, Zraw, Craw, Sraw, Nraw, Iraw,
                                          PARTraw, glock, klocks, ilock, start_bar, end_bar, stop))
          for w in range(P)]
    for p in ps:
        p.start()
    # one untimed warm-up iteration so every worker is running before timing starts
    start_bar.wait()
    end_bar.wait()
    S[:] = 0
    N[:] = 0
    I[:] = 0
    startup = time.perf_counter() - t_start

    lost_points, lost_iters = 0, 0
    t0 = time.perf_counter()
    for _ in range(ITERS):
        S[:] = 0
        N[:] = 0
        I[:] = 0
        start_bar.wait()      # release workers
        end_bar.wait()        # barrier: all partial results are in
        if mode == "reduction":
            sums = PART[:, :K * D].sum(axis=0).reshape(K, D)
            counts = PART[:, K * D:K * D + K].sum(axis=0)
            inertia = PART[:, -1].sum()
        else:
            sums, counts, inertia = S.copy(), N.copy(), float(I[0])
        lost = n - int(round(counts.sum()))
        lost_points += lost
        lost_iters += lost != 0
        Cs[:] = update_centroids(Cs.copy(), sums, counts)
    seconds = time.perf_counter() - t0

    stop.value = 1
    start_bar.wait()
    for p in ps:
        p.join()
    return dict(seconds=seconds, startup_s=startup, centroids=Cs.copy(), inertia=inertia,
                lost_points=lost_points, lost_iters=lost_iters)


def check(res, ref):
    problems = []
    if res["lost_points"]:
        problems.append(f"{res['lost_points']:,} point-updates lost in {res['lost_iters']}/{ITERS} iterations")
    cerr = float(np.max(np.abs(res["centroids"] - ref["centroids"])))
    ierr = abs(res["inertia"] - ref["inertia"]) / ref["inertia"]
    if cerr > 1e-6:
        problems.append(f"centroid error {cerr:.2e}")
    if ierr > 1e-9:
        problems.append(f"inertia rel. error {ierr:.2e}")
    return (not problems), "; ".join(problems), cerr, ierr


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="race", choices=["sequential"] + VERSIONS)
    ap.add_argument("-p", "--procs", type=int, default=4)
    a = ap.parse_args()
    _, _, Z = common.load_features()
    Z = Z.astype(np.float64)
    ref = run_sequential(Z)
    print("sequential", f"{ref['seconds']:.2f}s inertia {ref['inertia']:.4f}")
    if a.mode != "sequential":
        res = run_parallel(Z, a.mode, a.procs)
        print(a.mode, a.procs, f"{res['seconds']:.2f}s (startup {res['startup_s']:.2f}s)",
              f"inertia {res['inertia']:.4f}", check(res, ref))
