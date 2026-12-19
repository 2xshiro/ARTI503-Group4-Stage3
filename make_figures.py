"""
ARTI 503 Project Stage 3: tables and figures from the experiment results.

  python make_figures.py --runs results/<Name>__s3_runs.csv --out ../figures

Reads the per-run CSV written by run_stage3.py, takes the median over the repeats,
and writes the tables (CSV) and figures (PNG) used in the Stage 3 paper.
"""
import argparse
import csv
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# colours of the group's Stage 1 and Assignment 2 figures: preparation blue, regression orange, tree search green, K-Means amber
NAVY, BLUE, ORANGE, GREEN, AMBER, RED = "#17457f", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
GREY, INK, SOFT = "#9aa1ab", "#1f2937", "#5b6472"
SIZE_RAMP = ["#a8cbf2", "#6ea6e6", "#2a78d6", "#17457f"]      # one hue, light to dark: input size is a magnitude
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9aa1ab", "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.grid": True, "grid.color": "#e6e8ec", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12.5, "axes.titlepad": 9})


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    rows = []
    for r in csv.DictReader(open(path, newline="")):
        text = ("variant", "exp", "member", "cpu", "note", "correct")
        d = {k: (v if k in text else num(v)) for k, v in r.items()}     # empty cells become None
        d["procs"], d["files"] = int(d["procs"]), int(d["files"])
        d["correct"] = r["correct"] == "True"
        rows.append(d)
    return rows


def design_figure(path):
    """Diagram of the Stage 3 parallel pipeline (no data)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=NAVY, color=INK, size=9, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight, linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=SOFT, style="-|>", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=1.2, linestyle=ls, shrinkA=0, shrinkB=0))

    ax.text(1, 48, "Parent process", fontsize=10.5, weight="bold", color=NAVY, va="center")
    box(1, 34, 27, 10, "Data preparation\nload, clean, IQR, features\n(sequential, Stage 1 code)", "#eef2f7")
    box(1, 19, 27, 10, "Shared memory\nX, y, X_lin, Z\none copy, read-only", "#dcebfb", ec=BLUE)
    box(1, 3, 27, 11, "Task queue, longest first\n5 regression folds\n50 tree fits, 18 K-Means fits", "#eef2f7")
    arrow(14.5, 33.6, 14.5, 29.6)
    ax.text(39, 48, "Pool of P worker processes", fontsize=10.5, weight="bold", color=NAVY, va="center")
    ys = [35, 24.5, 14, 3.5]
    names = ["Worker 1", "Worker 2", "...", "Worker P"]
    for y, nm in zip(ys, names):
        if nm == "...":
            ax.text(51, y + 3.5, "...", ha="center", va="center", fontsize=14, color=SOFT)
            continue
        box(39, y, 24, 8, f"{nm}\none fit per task", "#ffffff", ec=BLUE)
        arrow(28.6, 8.5, 38.5, y + 2.6, color=SOFT)                    # tasks out
        arrow(28.6, 24, 38.5, y + 5.6, color=BLUE, ls=(0, (3, 2)))     # shared data read
        arrow(63.5, y + 4, 73.4, 24, color=ORANGE)                     # results back
    ax.text(74, 48, "Parent process", fontsize=10.5, weight="bold", color=NAVY, va="center")
    box(74, 14, 25, 20, "Reduction\nmean of the fold scores\nbest configuration\ninertia per k\n(no shared writes,\nno lock)", "#fdeee4", ec=ORANGE)
    ax.plot([], [], color=SOFT, lw=1.4, label="task (configuration, fold)")
    ax.plot([], [], color=BLUE, lw=1.4, linestyle=(0, (3, 2)), label="read of the shared matrices")
    ax.plot([], [], color=ORANGE, lw=1.4, label="result returned through the pool queue")
    fig.legend(loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, nargs="+", help="results CSV files; the first one is the machine the figures are drawn for")
    ap.add_argument("--startup", default=None, help="optional <name>__s3_startup.csv; replaces the start-up rows of the first runs file")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = load(a.runs[0])
    if a.startup:
        rows = [r for r in rows if r["exp"] != "startup"] + load(a.startup)
    sel = lambda **k: [r for r in rows if all(r.get(x) == y for x, y in k.items())]
    med = lambda rr, key: st.median([r[key] for r in rr if r.get(key) is not None]) if rr else None
    rng = lambda rr, key: (min(r[key] for r in rr), max(r[key] for r in rr))
    sizes = sorted({r["files"] for r in sel(exp="pipeline")})
    procs = sorted({r["procs"] for r in sel(exp="pipeline", variant="parallel")})
    nrows = {n: int(sel(exp="pipeline", variant="sequential", files=n)[0]["rows"]) for n in sizes}
    full = sizes[-1]
    summary = {}

    def write(name, header, body):
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(body)

    # ---------------------------------------------------------------- Table: end-to-end pipeline
    body = []
    for n in sizes:
        s = sel(exp="pipeline", variant="sequential", files=n)
        T1 = med(s, "total")
        lo, hi = rng(s, "total")
        body.append([n, nrows[n], "sequential", f"{T1:.2f}", f"{lo:.2f}", f"{hi:.2f}", "1.00", "", "", f"{med(s, 'prep'):.2f}", "",
                     f"{med(s, 'linreg'):.2f}", f"{med(s, 'dtree'):.2f}", f"{med(s, 'kmeans'):.2f}", "", f"{len(s)}/{len(s)}", "", ""])
        for P in procs:
            rr = sel(exp="pipeline", variant="parallel", files=n, procs=P)
            if not rr:
                continue
            Tp = med(rr, "total")
            lo, hi = rng(rr, "total")
            S = T1 / Tp
            kf = (1 / S - 1 / P) / (1 - 1 / P) if P > 1 else ""
            body.append([n, nrows[n], P, f"{Tp:.2f}", f"{lo:.2f}", f"{hi:.2f}", f"{S:.2f}", f"{S / P:.2f}", f"{kf:.3f}" if P > 1 else "",
                         f"{med(rr, 'prep'):.2f}", f"{med(rr, 'startup_wait') + med(rr, 'share'):.2f}", f"{med(rr, 'linreg'):.2f}",
                         f"{med(rr, 'dtree'):.2f}", f"{med(rr, 'kmeans'):.2f}",
                         f"{med(s, 'models') / med(rr, 'models'):.2f}", f"{sum(r['correct'] for r in rr)}/{len(rr)}",
                         f"{st.median([r['total'] - r['prep'] - r['models'] for r in rr]):.2f}", f"{med(rr, 'startup_wait'):.2f}"])
            summary[f"pipeline_f{n}_p{P}"] = dict(total=Tp, speedup=S, efficiency=S / P)
    write("table_pipeline.csv", ["files", "rows", "workers", "total_s_median", "total_s_min", "total_s_max", "speedup", "efficiency",
                                 "karp_flatt", "prep_s", "startup_wait_plus_share_s", "linreg_s", "dtree_s", "kmeans_s",
                                 "model_stages_speedup", "correct", "overhead_s", "startup_wait_s"], body)

    # ---------------------------------------------------------------- Table: stage speed-ups at the full size
    s = sel(exp="pipeline", variant="sequential", files=full)
    body = []
    for P in procs:
        rr = sel(exp="pipeline", variant="parallel", files=full, procs=P)
        if not rr:
            continue
        row = [P]
        for stg in ("linreg", "dtree", "kmeans", "models"):
            row += [f"{med(rr, stg):.2f}", f"{med(s, stg) / med(rr, stg):.2f}"]
        for stg in ("dtree", "kmeans"):
            row.append(f"{med(rr, 'work_' + stg) / med(s, stg):.2f}")     # inflation: CPU-seconds inside the fits / sequential stage time
        for stg in ("dtree", "kmeans"):
            row.append(f"{st.median([r['work_' + stg] / (P * r[stg]) for r in rr]):.2f}")   # busy share: fit seconds / (workers x wall time)
        row.append(f"{med(rr, 'fit_max') / med(rr, 'fit_min'):.1f}")
        Sm = med(s, "models") / med(rr, "models")
        row.append(f"{(1 / Sm - 1 / P) / (1 - 1 / P):.3f}" if P > 1 else "")
        body.append(row)
    write("table_stages.csv", ["workers", "linreg_s", "linreg_speedup", "dtree_s", "dtree_speedup", "kmeans_s", "kmeans_speedup",
                               "models_s", "models_speedup", "dtree_work_inflation", "kmeans_work_inflation", "dtree_busy", "kmeans_busy",
                               "tree_fit_max_over_min", "models_karp_flatt"], body)

    # ---------------------------------------------------------------- Table: design choices and start-up
    body = []
    for P in sorted({r["procs"] for r in sel(exp="pipeline", variant="cold start")}):
        base = sel(exp="pipeline", variant="parallel", files=full, procs=P)
        for label, rr in (("Stage 3 design: overlapped start and longest first", base),
                          ("workers started after data preparation", sel(exp="pipeline", variant="cold start", procs=P)),
                          ("tasks in configuration order", sel(exp="pipeline", variant="grid order", procs=P))):
            if rr:
                lo, hi = rng(rr, "total")
                body.append([P, label, f"{med(rr, 'total'):.2f}", f"{lo:.2f}", f"{hi:.2f}", f"{med(rr, 'prep'):.2f}", f"{med(rr, 'dtree'):.2f}",
                             f"{med(rr, 'kmeans'):.2f}", f"{med(rr, 'startup_wait'):.2f}", f"{sum(r['correct'] for r in rr)}/{len(rr)}"])
    write("table_design.csv", ["workers", "variant", "total_s_median", "total_s_min", "total_s_max", "prep_s", "dtree_s", "kmeans_s", "startup_wait_s", "correct"], body)
    body = []
    seq_search = med(sel(exp="startup", variant="sequential search"), "total")
    for P in sorted({r["procs"] for r in sel(exp="startup", variant="A2 pool (pickled data)")}):
        a2 = sel(exp="startup", variant="A2 pool (pickled data)", procs=P)
        s3 = sel(exp="pipeline", variant="parallel", files=full, procs=P)
        pool = sel(exp="startup", variant="S3 pool (shared memory)", procs=P)       # the pool started alone, nothing else running
        body.append([P, f"{med(a2, 'startup_total'):.2f}", f"{med(a2, 'dtree'):.2f}", f"{med(a2, 'total'):.2f}", f"{seq_search / med(a2, 'total'):.2f}",
                     f"{med(pool, 'startup_total'):.2f}" if pool else "", f"{med(s3, 'startup_wait'):.2f}", f"{med(s3, 'share'):.3f}", f"{med(s3, 'dtree'):.2f}",
                     f"{seq_search / (med(s3, 'dtree') + med(s3, 'startup_wait')):.2f}"])
    write("table_startup.csv", ["workers", "a2_startup_s", "a2_search_s", "a2_startup_plus_search_s", "a2_speedup_with_startup",
                                "s3_pool_startup_s", "s3_startup_wait_s", "s3_share_s", "s3_search_s", "s3_speedup_with_startup"], body)
    summary["sequential_search_s"] = seq_search

    # ---------------------------------------------------------------- Table: K-Means kernel
    body = []
    for n in sizes:
        s = sel(exp="kmeans_kernel", variant="sequential", files=n)
        if not s:
            continue
        T1 = med(s, "total")
        body.append([n, int(s[0]["rows"]), "sequential", f"{T1:.3f}", "1.00", "", f"{len(s)}/{len(s)}"])
        for P in procs:
            rr = sel(exp="kmeans_kernel", variant="reduction", files=n, procs=P)
            if rr:
                Tp = med(rr, "total")
                body.append([n, int(s[0]["rows"]), P, f"{Tp:.3f}", f"{T1 / Tp:.2f}", f"{T1 / Tp / P:.2f}", f"{sum(r['correct'] for r in rr)}/{len(rr)}"])
    write("table_kmeans_kernel.csv", ["files", "rows", "workers", "seconds_median", "speedup", "efficiency", "correct"], body)

    # ---------------------------------------------------------------- Table: one line per machine
    def headline(rr_all):
        q = lambda **k: [r for r in rr_all if all(r.get(x) == y for x, y in k.items())]
        nfull = max(r["files"] for r in q(exp="pipeline"))
        sq = q(exp="pipeline", variant="sequential", files=nfull)
        out = [rr_all[0]["member"], rr_all[0]["cpu"], f"{med(sq, 'total'):.2f}"]
        for P in (4, 8, 16):
            pr = q(exp="pipeline", variant="parallel", files=nfull, procs=P)
            out += [f"{med(pr, 'total'):.2f}", f"{med(sq, 'total') / med(pr, 'total'):.2f}", f"{med(sq, 'models') / med(pr, 'models'):.2f}"] if pr else ["", "", ""]
        pa = [r for r in rr_all if r["procs"] > 0 and r["variant"] != "S3 pool (shared memory)"]
        return out + [f"{sum(r['correct'] for r in pa)}/{len(pa)}"]
    write("table_machines.csv", ["member", "cpu", "sequential_s", "p4_s", "p4_speedup", "p4_models_speedup", "p8_s", "p8_speedup", "p8_models_speedup",
                                 "p16_s", "p16_speedup", "p16_models_speedup", "correct"], [headline(rows)] + [headline(load(f)) for f in a.runs[1:]])

    probes = [r["probe"] for r in rows if r.get("probe") is not None]
    if probes:
        summary["probe"] = dict(best=min(probes), median=st.median(probes), n=len(probes), slow=sum(x > 1.15 * min(probes) for x in probes))
    summary["repeats"] = max(int(r["rep"]) for r in rows) + 1
    summary["serial_fraction_full"] = med(sel(exp="pipeline", variant="sequential", files=full), "prep") / med(sel(exp="pipeline", variant="sequential", files=full), "total")
    par = [r for r in rows if r["procs"] > 0 and r["variant"] != "S3 pool (shared memory)"]
    summary.update(parallel_runs=len(par), parallel_correct=sum(r["correct"] for r in par), cpu=rows[0]["cpu"], member=rows[0]["member"],
                   sizes=sizes, rows={str(k): v for k, v in nrows.items()}, procs=procs)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    # ================================================================ figures
    def finish(fig, name):
        fig.savefig(os.path.join(a.out, name))
        plt.close(fig)

    # ---- Figure A: where the time goes, sequential against parallel (full input)
    s = sel(exp="pipeline", variant="sequential", files=full)
    labels, parts, totals = ["Sequential"], [[med(s, "prep"), 0.0, med(s, "linreg"), med(s, "dtree"), med(s, "kmeans")]], [med(s, "total")]
    for P in procs:
        rr = sel(exp="pipeline", variant="parallel", files=full, procs=P)
        if rr:
            labels.append(f"{P} worker" + ("s" if P > 1 else ""))
            other = st.median([r["total"] - r["prep"] - r["models"] for r in rr])     # creating the pool, sharing the data, any wait
            parts.append([med(rr, "prep"), max(other, 0.0), med(rr, "linreg"), med(rr, "dtree"), med(rr, "kmeans")])
            totals.append(med(rr, "total"))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    names = ["Data preparation (sequential)", "Creating the pool, sharing the data", "Linear regression", "Decision-tree search", "K-Means"]
    cols = [BLUE, SOFT, ORANGE, GREEN, AMBER]
    left = [0.0] * len(labels)
    for j, (nm, c) in enumerate(zip(names, cols)):
        vals = [p[j] for p in parts]
        ax.barh(labels, vals, left=left, color=c, label=nm, height=0.62, edgecolor="white", linewidth=1.2)
        left = [l + v for l, v in zip(left, vals)]
    for y, (end, tot) in enumerate(zip(left, totals)):
        ax.text(end + max(left) * 0.012, y, f"{tot:.1f} s", va="center", color=INK, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Wall time (s)")
    ax.set_xlim(0, max(left) * 1.1)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Where the time goes ({nrows[full]:,} modelled rows)")
    ax.legend(ncol=2, loc="lower right", fontsize=9)
    finish(fig, "fig_time_breakdown.png")

    # ---- Figure B: speed-up at the full input, end to end and model stages, with the Amdahl bound
    s = sel(exp="pipeline", variant="sequential", files=full)
    T1, serial = med(s, "total"), med(s, "prep") / med(s, "total")
    xs = [P for P in procs if sel(exp="pipeline", variant="parallel", files=full, procs=P)]
    e2e = [T1 / med(sel(exp="pipeline", variant="parallel", files=full, procs=P), "total") for P in xs]
    mod = [med(s, "models") / med(sel(exp="pipeline", variant="parallel", files=full, procs=P), "models") for P in xs]
    amd = [1 / (serial + (1 - serial) / P) for P in xs]
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.plot(xs, xs, color=GREY, linestyle=(0, (4, 3)), linewidth=1.2, label="Ideal (linear)")
    ax.plot(xs, amd, color=SOFT, linestyle=(0, (1, 2)), linewidth=1.4, label=f"Amdahl bound, serial part {serial * 100:.0f}%")
    ax.plot(xs, mod, color=GREEN, marker="o", markersize=6, linewidth=2, label="Model stages only")
    ax.plot(xs, e2e, color=BLUE, marker="s", markersize=6, linewidth=2, label="Whole pipeline, end to end")
    for x, v in list(zip(xs, mod))[1:]:
        ax.annotate(f"{v:.1f}×", (x, v), textcoords="offset points", xytext=(0, 7), ha="center", color="#10804f", fontsize=9)
    for x, v in list(zip(xs, e2e))[1:]:
        ax.annotate(f"{v:.1f}×", (x, v), textcoords="offset points", xytext=(0, -14), ha="center", color=NAVY, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ticks = [1, 2, 4, 8, 16]
    ax.set_yticks(ticks, [f"{t}×" for t in ticks])
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Speed-up against the sequential run")
    ax.set_title("Speed-up at the full input size")
    ax.legend(fontsize=9, loc="upper left")
    finish(fig, "fig_speedup.png")

    # ---- Figure C: scalability with input size (speed-up and efficiency, one line per size)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for n, c in zip(sizes, SIZE_RAMP[-len(sizes):]):
        T1 = med(sel(exp="pipeline", variant="sequential", files=n), "total")
        xs = [P for P in procs if sel(exp="pipeline", variant="parallel", files=n, procs=P)]
        S = [T1 / med(sel(exp="pipeline", variant="parallel", files=n, procs=P), "total") for P in xs]
        lab = f"{n} file{'s' if n > 1 else ''} ({nrows[n]:,} rows)"
        axes[0].plot(xs, S, color=c, marker="o", markersize=5, linewidth=2, label=lab)
        axes[1].plot(xs, [v / p * 100 for v, p in zip(S, xs)], color=c, marker="o", markersize=5, linewidth=2, label=lab)
        axes[0].annotate(f"{S[-1]:.1f}×", (xs[-1], S[-1]), textcoords="offset points", xytext=(7, -3), color=NAVY, fontsize=9,
                         bbox=dict(fc="white", ec="none", pad=0.6))
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(procs, [str(p) for p in procs])
        ax.set_xlabel("Worker processes")
    axes[0].set_xlim(right=procs[-1] * 1.35)
    axes[0].set_title("End-to-end speed-up by input size")
    axes[1].set_title("Efficiency")
    axes[0].set_ylabel("Speed-up against the sequential run")
    axes[1].set_ylabel("Efficiency (%)")
    axes[1].set_ylim(0, 105)
    axes[0].legend(fontsize=8.5, loc="upper left", title="Input size", title_fontsize=8.5)
    fig.tight_layout()
    finish(fig, "fig_scalability.png")

    # ---- Figure D: worker start-up, Assignment 2 pool against the Stage 3 pool
    st_rows = list(csv.DictReader(open(os.path.join(a.out, "table_startup.csv"))))
    if st_rows:
        xs = [int(r["workers"]) for r in st_rows]
        w = 0.26
        fig, ax = plt.subplots(figsize=(6.2, 3.5))
        series = [("Assignment 2 pool: data pickled to every worker", "a2_startup_s", ORANGE),
                  ("Stage 3 pool: data in shared memory", "s3_pool_startup_s", BLUE),
                  ("Stage 3 pool started during data preparation: wait left", "s3_startup_wait_s", GREEN)]
        series = [x for x in series if all(r[x[1]] != "" for r in st_rows)]
        for j, (lab, key, c) in enumerate(series):
            vals = [float(r[key]) for r in st_rows]
            pos = [i + (j - 1) * (w + 0.02) for i in range(len(xs))]
            ax.bar(pos, vals, width=w, color=c, label=lab)
            for p_, v in zip(pos, vals):
                ax.text(p_, v + 0.08, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_xlabel("Worker processes")
        ax.set_ylabel("Seconds")
        ax.grid(axis="x", visible=False)
        ax.set_title("Starting the worker processes")
        ax.legend(fontsize=9, loc="upper left")
        finish(fig, "fig_startup.png")

    # ---- Figure E: data-parallel K-Means kernel, speed-up per input size
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    top = 1
    for n, c in zip(sizes, SIZE_RAMP[-len(sizes):]):
        s = sel(exp="kmeans_kernel", variant="sequential", files=n)
        if not s:
            continue
        T1 = med(s, "total")
        xs = [P for P in procs if sel(exp="kmeans_kernel", variant="reduction", files=n, procs=P)]
        S = [T1 / med(sel(exp="kmeans_kernel", variant="reduction", files=n, procs=P), "total") for P in xs]
        ax.plot(xs, S, color=c, marker="o", markersize=5, linewidth=2, label=f"{int(s[0]['rows']):,} rows")
        ax.annotate(f"{S[-1]:.1f}×", (xs[-1], S[-1]), textcoords="offset points", xytext=(7, -3), color=NAVY, fontsize=9,
                    bbox=dict(fc="white", ec="none", pad=0.6))
        top = max(top, max(S))
    ax.plot(procs, procs, color=GREY, linestyle=(0, (4, 3)), linewidth=1.2, label="Ideal (linear)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(procs, [str(p) for p in procs])
    ax.set_xlim(right=procs[-1] * 1.35)
    ax.set_ylim(0, max(top * 1.15, procs[-1] * 0.6))
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Speed-up of the K-Means update step")
    ax.set_title("Data-parallel K-Means update step")
    ax.legend(fontsize=9, loc="upper left")
    finish(fig, "fig_kmeans_kernel.png")
    design_figure(os.path.join(a.out, "fig_design.png"))

    # ---- Figure F (only with more than one runs file): speed-up at the full input on every machine
    if len(a.runs) > 1:
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        top = 1
        for i, (path, c) in enumerate(zip(a.runs, [NAVY, ORANGE, GREEN, AMBER, RED, BLUE])):
            rr_all = load(path)
            q = lambda **k: [r for r in rr_all if all(r.get(x) == y for x, y in k.items())]
            nfull = max(r["files"] for r in q(exp="pipeline"))
            sq = q(exp="pipeline", variant="sequential", files=nfull)
            xs = sorted({r["procs"] for r in q(exp="pipeline", variant="parallel", files=nfull)})
            tot = [med(sq, "total") / med(q(exp="pipeline", variant="parallel", files=nfull, procs=P), "total") for P in xs]
            mod = [med(sq, "models") / med(q(exp="pipeline", variant="parallel", files=nfull, procs=P), "models") for P in xs]
            cpu = rr_all[0]["cpu"].replace(" 8-Core Processor", "")
            ax.plot(xs, tot, color=c, marker="o", markersize=5, linewidth=2, label=f"{cpu}: whole pipeline")
            ax.plot(xs, mod, color=c, marker="s", markersize=4, linewidth=1.4, linestyle=(0, (4, 2)), label=f"{cpu}: model stages only")
            for ys in (tot, mod):
                ax.annotate(f"{ys[-1]:.1f}×", (xs[-1], ys[-1]), textcoords="offset points", xytext=(7, 4 if i % 2 == 0 else -12), color=c, fontsize=9,
                            bbox=dict(fc="white", ec="none", pad=0.6))
            top = max(top, max(mod))
        ax.plot(procs, procs, color=GREY, linestyle=(0, (1, 2)), linewidth=1.2, label="Ideal (linear)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(procs, [str(p) for p in procs])
        ax.set_xlim(right=procs[-1] * 1.4)
        ax.set_ylim(0, max(top * 1.2, 6))
        ax.set_xlabel("Worker processes")
        ax.set_ylabel("Speed-up over the sequential run")
        ax.set_title("Speed-up at the full input size on each CPU architecture")
        ax.legend(fontsize=8.5, loc="upper left")
        finish(fig, "fig_machines.png")
    print("wrote tables and figures to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
