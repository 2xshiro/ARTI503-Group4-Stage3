"""
ARTI 503 Assignment 2: shared helpers.

Builds the model matrices with the SAME Stage 1 pipeline (bench_sequential.py,
unchanged) and caches them, so every Assignment 2 experiment works on exactly
the data that was benchmarked sequentially in Stage 1 (414,803 modelled rows).

Library thread pools are pinned to one thread before numpy / scikit-learn are
imported, so "P workers" really means P cores doing work.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import platform
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data")
CACHE = os.path.join(HERE, "cache", "features.npz")
SEED = 42
FOLDS = 5


def find_data_dir(data_dir=None):
    for d in (data_dir, DEFAULT_DATA,
              os.path.join(HERE, "..", "stage1_ref", "ARTI503_Stage1", "ARTI503_Stage1_Code", "data")):
        if d and os.path.isdir(d):
            return os.path.abspath(d)
    raise SystemExit("Data folder not found. Pass --data-dir with the 7 deals_*.csv files.")


def load_features(data_dir=None, rebuild=False):
    """Return X (tree features), y (log price/m2), Z (standardised K-Means matrix)."""
    if os.path.exists(CACHE) and not rebuild:
        d = np.load(CACHE)
        return d["X"], d["y"], d["Z"]
    import glob
    import bench_sequential as bs  # Stage 1 code, reused as-is
    paths = sorted(glob.glob(os.path.join(find_data_dir(data_dir), "*.csv")))
    raw = bs.stage_load(paths)
    clean, _ = bs.stage_clean(raw)
    df, _ = bs.stage_iqr(clean)
    df, _ = bs.stage_gastat(df, None)
    X, y, _, Z = bs.stage_features(df)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, X=X, y=y, Z=Z)
    print(f"cached model matrices: X{X.shape} y{y.shape} Z{Z.shape} -> cache/features.npz")
    return X, y, Z


def tree_configs():
    """The 10 sampled tree configurations of the Stage 1 'member' preset (one per max_depth)."""
    import bench_sequential as bs
    cfgs, _ = bs.dt_configs(per_depth=1, full_grid=False)
    return cfgs


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def system_info():
    info = {"python": platform.python_version(), "numpy": np.__version__,
            "os": f"{platform.system()} {platform.release()}", "logical_cpus": os.cpu_count(),
            "cpu_model": platform.processor()}
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except Exception:
        pass
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""

    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    system = platform.system()
    if system == "Windows":
        try:
            d = json.loads(run(["powershell", "-NoProfile", "-Command",
                                "Get-CimInstance Win32_Processor | Select-Object -First 1 "
                                "Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json"]))
            info.update(cpu_model=d["Name"].strip(), physical_cores=d["NumberOfCores"],
                        max_clock_mhz=d["MaxClockSpeed"])
        except Exception:
            pass
        if "ram_gb" not in info:
            mem = run(["powershell", "-NoProfile", "-Command",
                       "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
            if mem.isdigit():
                info["ram_gb"] = round(int(mem) / 2**30, 1)
        build = platform.version().split(".")[-1]
        if build.isdigit() and int(build) >= 22000:
            info["os"] = "Windows 11"
    elif system == "Darwin":
        info["cpu_model"] = run(["sysctl", "-n", "machdep.cpu.brand_string"]) or info["cpu_model"]
        cores = run(["sysctl", "-n", "hw.physicalcpu"])
        if cores.isdigit():
            info["physical_cores"] = int(cores)
        mem = run(["sysctl", "-n", "hw.memsize"])
        if mem.isdigit():
            info["ram_gb"] = round(int(mem) / 2**30, 1)
        perf, eff = run(["sysctl", "-n", "hw.perflevel0.physicalcpu"]), run(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
        if perf.isdigit() and eff.isdigit():
            info["core_types"] = f"{perf} performance + {eff} efficiency"
        info["os"] = f"macOS {platform.mac_ver()[0]}"
    elif system == "Linux":
        try:
            import re
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                m = re.search(r"model name\s*:\s*(.+)", fh.read())
            if m:
                info["cpu_model"] = m.group(1).strip()
        except Exception:
            pass
    return info
