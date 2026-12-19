"""
ARTI 503 Project Stage 1: sequential benchmark of the Saudi real-estate pipeline.

Every stage runs on ONE core. BLAS/OpenMP threads are pinned to 1 before numpy
or scikit-learn are imported, and every estimator uses n_jobs=1.

Stages (timed separately with time.perf_counter):
  load        read the quarterly MoJ CSV files (two column layouts supported)
  clean       pandas port of the cleaning rules from the Data Mining course
              notebook realEstate_dw.ipynb (cells 18 to 20)
  iqr         IQR outlier removal on price per m2, per property class
  gastat      price-index adjustment with GASTAT index values (needs --gastat)
  features    encode categoricals, build model matrices
  linreg      Linear Regression baseline, 5-fold CV
  dtree       Decision Tree hyperparameter search, k-fold CV (explicit loops)
  kmeans      K-Means over several k and several initialisations

Usage:
  python bench_sequential.py --data-dir data --member "Your Name" --preset member
  python bench_sequential.py --data-dir data --member "Your Name" --preset scaling
"""

from threadpoolctl import threadpool_info, threadpool_limits
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
import sklearn
import pandas as pd
import numpy as np
from datetime import datetime
import time
import sys
import subprocess
import re
import platform
import json
import itertools
import glob
import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"


SEED = 42

DT_GRID = {
    "max_depth": [4, 6, 8, 10, 12, 14, 16, 18, 20, None],
    "min_samples_leaf": [1, 5, 10, 25, 50],
    "max_features": [None, 0.8, 0.6, "sqrt"],
}
KM_K_VALUES = list(range(2, 11))      # k = 2..10
KM_FULL_INITS = 10                    # planned initialisations per k

PRESETS = {
    # one run on all files, repeated for the all-members comparison table
    "member":  dict(sizes="all", repeats=3, warmup=0, dt_per_depth=1, folds=5, km_inits=2),
    # several input sizes: for the problem-size scaling figure
    "scaling": dict(sizes="quarters", repeats=3, warmup=0, dt_per_depth=1, folds=5, km_inits=2),
    # a fast check that everything runs (not for the report)
    "smoke":   dict(sizes="1", repeats=1, warmup=0, dt_per_depth=1, folds=3, km_inits=1),
}

STD_COLS = ["region", "city", "city_district", "deal_id", "date_greg", "date_hijri",
            "property_class", "num_properties", "price", "area"]
Q23_COLS = ["deal_id", "region", "city", "district", "plan", "plot", "date_greg",
            "property_class", "property_type", "num_properties", "price", "area",
            "price_per_m2"]
UNSPECIFIED = "غير محدد"


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                              shell=isinstance(cmd, str)).stdout.strip()
    except Exception:
        return ""


def system_info():
    info = {
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "logical_cpus": os.cpu_count(),
        "cpu_model": platform.processor() or "",
        "physical_cores": None,
        "max_clock_mhz": None,
        "ram_gb": None,
    }
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        f = psutil.cpu_freq()
        if f and f.max:
            info["max_clock_mhz"] = round(f.max)
    except Exception:
        pass

    system = platform.system()
    if system == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Processor | Select-Object -First 1 "
                    "Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json"])
        try:
            d = json.loads(out)
            info["cpu_model"] = d.get("Name", "").strip() or info["cpu_model"]
            info["physical_cores"] = d.get(
                "NumberOfCores") or info["physical_cores"]
            info["max_clock_mhz"] = d.get(
                "MaxClockSpeed") or info["max_clock_mhz"]
        except Exception:
            pass
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                m = re.search(r"model name\s*:\s*(.+)", fh.read())
                if m:
                    info["cpu_model"] = m.group(1).strip()
        except Exception:
            pass
    elif system == "Darwin":
        info["cpu_model"] = _run(
            ["sysctl", "-n", "machdep.cpu.brand_string"]) or info["cpu_model"]
        cores = _run(["sysctl", "-n", "hw.physicalcpu"])
        info["physical_cores"] = int(
            cores) if cores.isdigit() else info["physical_cores"]
        perf, eff = _run(["sysctl", "-n", "hw.perflevel0.physicalcpu"]
                         ), _run(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
        if perf.isdigit() and eff.isdigit():
            info["core_types"] = f"{perf} performance + {eff} efficiency"
    return info


def stage_load(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype=str, encoding="utf-8-sig",
                         keep_default_na=False, na_values=[""])
        if df.shape[1] == len(STD_COLS):
            df.columns = STD_COLS
        elif df.shape[1] == len(Q23_COLS):
            df.columns = Q23_COLS
            df = df.rename(columns={"district": "city_district"})
            df["date_hijri"] = pd.NA
            df = df[STD_COLS]
        else:
            raise ValueError(f"{os.path.basename(p)}: {df.shape[1]} columns, expected "
                             f"{len(STD_COLS)} or {len(Q23_COLS)}. Add its layout to stage_load().")
        df["source_file"] = os.path.basename(p)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _to_num(s):
    return pd.to_numeric(s.str.replace(r"[,\s]", "", regex=True), errors="coerce")


def _norm_name(s):
    x = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return x.str.replace(r"ه$", "ة", regex=True)


def stage_clean(raw):
    """same rules as realEstate_dw.ipynb but rewritten in pandas"""
    df = raw.copy()
    dg = df["date_greg"].fillna("")
    iso = dg.str.match(r"^\d{4}/")
    df["deal_date"] = pd.NaT
    df.loc[iso, "deal_date"] = pd.to_datetime(
        dg[iso], format="%Y/%m/%d", errors="coerce")
    df.loc[~iso, "deal_date"] = pd.to_datetime(
        dg[~iso], format="%m/%d/%Y", errors="coerce")
    df["deal_date"] = pd.to_datetime(df["deal_date"])

    df["price"] = _to_num(df["price"]).round(2)
    df["area"] = _to_num(df["area"]).round(2)
    df["num_properties"] = np.floor(pd.to_numeric(
        df["num_properties"], errors="coerce")).astype("Int64")
    df["deal_id"] = pd.to_numeric(df["deal_id"].str.replace(
        r"\D", "", regex=True), errors="coerce").astype("Int64")

    df["region"] = _norm_name(df["region"]).str.replace(
        r"^المنطقة ", "منطقة ", regex=True)
    df["city"] = _norm_name(df["city"])
    district = df["city_district"].str.extract(
        r"/(.*)$", expand=False).fillna("").str.strip()
    district = district.str.replace(r"^حي\s+", "", regex=True)
    df["district"] = district.mask(district == "", UNSPECIFIED)
    df["property_class"] = df["property_class"].str.strip().fillna(UNSPECIFIED)
    df["price_per_m2"] = (df["price"] / df["area"]).round(2)

    total = len(df)
    dq = {
        "total_rows": total,
        "bad_date": int(df["deal_date"].isna().sum()),
        "bad_price": int(df["price"].isna().sum()),
        "bad_area": int(df["area"].isna().sum()),
    }
    df = df.drop_duplicates()
    dq["exact_duplicates"] = total - len(df)
    df = df[df["deal_date"].notna() & (df["price"] > 0) & (df["area"] > 0)]
    dq["valid_rows"] = len(df)
    dq["rejected"] = total - len(df)
    return df.reset_index(drop=True), dq


def stage_iqr(df):
    g = df.groupby("property_class")["price_per_m2"]
    q1 = g.transform("quantile", 0.25)
    q3 = g.transform("quantile", 0.75)
    iqr = q3 - q1
    keep = df["price_per_m2"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return df[keep].reset_index(drop=True), int((~keep).sum())


def load_gastat(path):
    idx = pd.read_csv(path)
    idx.columns = [c.strip().lower() for c in idx.columns]
    need = {"year", "quarter", "index"}
    if not need.issubset(idx.columns):
        raise ValueError(f"{path} must have columns year, quarter, index")
    idx = idx.dropna(subset=["index"])
    if idx.empty:
        print(
            f"NOTE: {path} has no index values filled in, the price-index stage is skipped.")
        return None
    return idx[["year", "quarter", "index"]].astype({"year": int, "quarter": int, "index": float})


def stage_gastat(df, gastat):
    df = df.copy()
    df["year"] = df["deal_date"].dt.year
    df["quarter"] = df["deal_date"].dt.quarter
    if gastat is None:
        df["ppm2_adj"] = df["price_per_m2"].astype(float)
        return df, "skipped (no --gastat file)"
    base = gastat.sort_values(["year", "quarter"])["index"].iloc[-1]
    df = df.merge(gastat, on=["year", "quarter"], how="left")
    missing = int(df["index"].isna().sum())
    df["ppm2_adj"] = df["price_per_m2"].astype(float) * (base / df["index"])
    df = df[df["ppm2_adj"].notna()].drop(
        columns="index").reset_index(drop=True)
    return df, f"adjusted to latest quarter, {missing} rows without an index value dropped"


def stage_features(df):
    X = pd.DataFrame({
        "region": pd.factorize(df["region"])[0],
        "city": pd.factorize(df["city"])[0],
        "district": pd.factorize(df["region"] + "|" + df["city"] + "|" + df["district"])[0],
        "property_class": pd.factorize(df["property_class"])[0],
        "log_area": np.log1p(df["area"].astype(float)),
        "num_properties": df["num_properties"].fillna(1).astype(float),
        "year": df["year"].astype(float),
        "quarter": df["quarter"].astype(float),
    })
    y = np.log1p(df["ppm2_adj"].to_numpy(dtype=float))
    # linear baseline: numeric features + one-hot of the low-cardinality categoricals
    X_lin = pd.concat([X[["log_area", "num_properties", "year", "quarter"]],
                       pd.get_dummies(df[["region", "property_class"]], drop_first=True, dtype=float)],
                      axis=1).to_numpy(dtype=float)
    km = np.column_stack([y, X["log_area"].to_numpy(),
                         X["year"].to_numpy() + X["quarter"].to_numpy() / 4])
    sd = km.std(axis=0)
    km = (km - km.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    return X.to_numpy(dtype=np.float32), y, X_lin, km


def _r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


def stage_linreg(X_lin, y, folds):
    kf = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    scores = []
    for tr, te in kf.split(X_lin):
        m = LinearRegression(n_jobs=1).fit(X_lin[tr], y[tr])
        scores.append(_r2(y[te], m.predict(X_lin[te])))
    return float(np.mean(scores))


def dt_configs(per_depth, full_grid):
    all_cfgs = [dict(zip(DT_GRID, v))
                for v in itertools.product(*DT_GRID.values())]
    if full_grid:
        return all_cfgs, all_cfgs
    rng = np.random.default_rng(SEED)
    chosen = []
    for d in DT_GRID["max_depth"]:
        group = [c for c in all_cfgs if c["max_depth"] == d]
        pick = rng.choice(len(group), size=min(
            per_depth, len(group)), replace=False)
        chosen += [group[i] for i in sorted(pick)]
    return chosen, all_cfgs


def stage_dtree(X, y, cfgs, folds, fit_log):
    """Grid search written as explicit loops: every (config, fold) fit is independent."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    splits = list(kf.split(X))
    best = (-np.inf, None)
    for ci, cfg in enumerate(cfgs):
        fold_scores = []
        for fi, (tr, te) in enumerate(splits):
            t0 = time.perf_counter()
            m = DecisionTreeRegressor(
                random_state=SEED, **cfg).fit(X[tr], y[tr])
            fit_s = time.perf_counter() - t0
            score = _r2(y[te], m.predict(X[te]))
            fold_scores.append(score)
            fit_log.append(dict(config_id=ci, fold=fi, fit_s=fit_s, r2=score,
                                tree_depth=m.get_depth(), leaves=m.get_n_leaves(),
                                **{k: str(v) for k, v in cfg.items()}))
        mean = float(np.mean(fold_scores))      # the "reduce" step
        if mean > best[0]:
            best = (mean, cfg)
    return best


def stage_kmeans(Z, inits, km_log):
    for k in KM_K_VALUES:
        for s in range(inits):
            t0 = time.perf_counter()
            m = KMeans(n_clusters=k, n_init=1, random_state=SEED +
                       s, algorithm="lloyd").fit(Z)
            km_log.append(dict(k=k, init=s, fit_s=time.perf_counter() - t0,
                               iterations=int(m.n_iter_), inertia=float(m.inertia_)))


def resolve_sizes(spec, n_files):
    if spec == "all":
        return [n_files]
    if spec == "quarters":
        return sorted({max(1, round(n_files * f)) for f in (0.125, 0.25, 0.5, 1.0)})
    return sorted({min(n_files, int(x)) for x in spec.split(",")})


def run_once(paths, gastat, cfgs, folds, km_inits, fit_log, km_log):
    t = {}
    meta = {}

    t0 = time.perf_counter()
    raw = stage_load(paths)
    t["load"] = time.perf_counter() - t0
    meta["rows_raw"] = len(raw)
    t0 = time.perf_counter()
    clean, dq = stage_clean(raw)
    t["clean"] = time.perf_counter() - t0
    del raw
    meta.update(dq)
    t0 = time.perf_counter()
    df, n_out = stage_iqr(clean)
    t["iqr"] = time.perf_counter() - t0
    del clean
    meta["iqr_removed"] = n_out
    t0 = time.perf_counter()
    df, note = stage_gastat(df, gastat)
    t["gastat"] = time.perf_counter() - t0
    meta["gastat"] = note
    meta["rows_model"] = len(df)
    t0 = time.perf_counter()
    X, y, X_lin, Z = stage_features(df)
    t["features"] = time.perf_counter() - t0
    del df
    t0 = time.perf_counter()
    meta["linreg_r2"] = stage_linreg(X_lin, y, folds)
    t["linreg"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    best_r2, best_cfg = stage_dtree(X, y, cfgs, folds, fit_log)
    t["dtree"] = time.perf_counter() - t0
    meta["dtree_best_r2"] = best_r2
    meta["dtree_best_cfg"] = best_cfg
    t0 = time.perf_counter()
    stage_kmeans(Z, km_inits, km_log)
    t["kmeans"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    return t, meta


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True,
                    help="folder with the quarterly deals_*.csv files")
    ap.add_argument("--member", required=True,
                    help="your name, used in the results table")
    ap.add_argument("--preset", choices=PRESETS, default="member")
    ap.add_argument(
        "--gastat", help="CSV with columns year,quarter,index (GASTAT real-estate price index)")
    ap.add_argument(
        "--sizes", help="override: 'all', 'quarters', or file counts like 1,2,4,7")
    ap.add_argument("--repeats", type=int,
                    help="override number of timed repeats")
    ap.add_argument("--full-grid", action="store_true",
                    help="run all 200 tree configs (slow)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    p = dict(PRESETS[args.preset])
    if args.sizes:
        p["sizes"] = args.sizes
    if args.repeats:
        p["repeats"] = args.repeats

    paths = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    if not paths:
        sys.exit(f"No CSV files found in {args.data_dir}")
    sizes = resolve_sizes(p["sizes"], len(paths))
    gastat = load_gastat(args.gastat) if args.gastat else None
    cfgs, all_cfgs = dt_configs(p["dt_per_depth"], args.full_grid)

    os.makedirs(args.out, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", args.member).strip("_") or "member"
    stem = os.path.join(args.out, f"{slug}__{args.preset}")

    sysinfo = system_info()
    print(f"CPU: {sysinfo['cpu_model']} | {sysinfo['physical_cores']} cores / "
          f"{sysinfo['logical_cpus']} threads | {sysinfo['ram_gb']} GB RAM")
    print(f"Files: {len(paths)} | sizes (files): {sizes} | repeats: {p['repeats']} | "
          f"tree configs: {len(cfgs)} x {p['folds']} folds | K-Means: k={KM_K_VALUES[0]}..{KM_K_VALUES[-1]} x {p['km_inits']} inits")
    if gastat is None and not args.gastat:
        print("NOTE: no --gastat file, the price-index stage is skipped (prices left unadjusted).")

    rows, fits, kms, metas = [], [], [], []
    with threadpool_limits(limits=1):
        pools = [{k: d.get(k) for k in ("internal_api", "num_threads")}
                 for d in threadpool_info()]
        for n in sizes:
            sub = paths[:n]
            for r in range(p["warmup"] + p["repeats"]):
                warm = r < p["warmup"]
                fit_log, km_log = [], []
                stamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{stamp}] size={n} file(s) run {r + 1}/{p['warmup'] + p['repeats']}"
                      f"{' (warm-up)' if warm else ''} ...", flush=True)
                t, meta = run_once(sub, gastat, cfgs,
                                   p["folds"], p["km_inits"], fit_log, km_log)
                print(
                    "    " + "  ".join(f"{k}={v:.2f}s" for k, v in t.items()), flush=True)
                base = dict(member=args.member, preset=args.preset, size_files=n,
                            rows_raw=meta["rows_raw"], rows_model=meta["rows_model"],
                            repeat=r - p["warmup"], warmup=warm)
                for stage, sec in t.items():
                    rows.append(dict(base, stage=stage, seconds=sec))
                for f in fit_log:
                    fits.append(dict(base, **f))
                for k in km_log:
                    kms.append(dict(base, **k))
                metas.append(dict(
                    base, **{k: (str(v) if isinstance(v, dict) else v) for k, v in meta.items()}))

    timings = pd.DataFrame(rows)
    fits_df = pd.DataFrame(fits)
    km_df = pd.DataFrame(kms)
    timings.to_csv(stem + "__timings.csv", index=False)
    fits_df.to_csv(stem + "__dtree_fits.csv", index=False)
    km_df.to_csv(stem + "__kmeans_runs.csv", index=False)
    pd.DataFrame(metas).to_csv(stem + "__runs.csv", index=False)

    # Extrapolate the reduced search to the planned full workload (largest size, timed runs).
    ext = {}
    big = fits_df[(fits_df["size_files"] == max(sizes)) & (~fits_df["warmup"])]
    if not args.full_grid and len(big):
        per_depth = big.groupby(["repeat", "max_depth"])[
            "fit_s"].mean().groupby("max_depth").mean()
        n_per_depth = len(all_cfgs) // len(DT_GRID["max_depth"])
        ext["dtree_full_grid_s"] = float(per_depth.sum() * n_per_depth * 5)
        ext["dtree_full_grid_fits"] = len(all_cfgs) * 5
    kbig = km_df[(km_df["size_files"] == max(sizes)) & (~km_df["warmup"])]
    if len(kbig):
        per_k = kbig.groupby("k")["fit_s"].mean()
        ext["kmeans_full_plan_s"] = float(per_k.sum() * KM_FULL_INITS)
        ext["kmeans_full_plan_runs"] = len(KM_K_VALUES) * KM_FULL_INITS

    sysinfo.update(member=args.member, preset=args.preset, timestamp=datetime.now().isoformat(timespec="seconds"),
                   data_files=[os.path.basename(x) for x in paths], sizes=sizes, settings=p,
                   tree_configs_run=len(cfgs), threadpools=pools, extrapolation=ext,
                   data_quality=metas[-1])
    with open(stem + "__system.json", "w", encoding="utf-8") as fh:
        json.dump(sysinfo, fh, ensure_ascii=False, indent=2, default=str)

    # Console summary
    timed = timings[~timings["warmup"]]
    summ = timed.groupby(["size_files", "stage"], sort=False)[
        "seconds"].agg(["mean", "std"]).reset_index()
    print("\nMean time per stage (seconds):")
    order = list(dict.fromkeys(timed["stage"]))
    print(summ.pivot(index="stage", columns="size_files",
          values="mean").reindex(order).round(2).to_string())
    last = metas[-1]
    print(f"\nData check (largest size): raw={last['total_rows']:,} valid={last['valid_rows']:,} "
          f"rejected={last['rejected']:,} duplicates={last['exact_duplicates']:,} "
          f"IQR removed={last['iqr_removed']:,} modelled={last['rows_model']:,}")
    if ext:
        if "dtree_full_grid_s" in ext:
            print(f"Extrapolated full tree search ({ext['dtree_full_grid_fits']} fits): "
                  f"{ext['dtree_full_grid_s'] / 60:.1f} min")
        print(f"Extrapolated full K-Means plan ({ext['kmeans_full_plan_runs']} runs): "
              f"{ext['kmeans_full_plan_s'] / 60:.1f} min")
    print(
        f"\nSaved {stem}__*.csv and __system.json. Send the whole '{args.out}' folder to the group.")


if __name__ == "__main__":
    main()
