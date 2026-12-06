from __future__ import annotations
import argparse
import csv
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.r3_initialization import (  # noqa: E402
    N_STATES,
    SYMBOL_CODES,
    get_initializations,
    init_dirichlet_random,
)
from src.r4_baum_welch import (  # noqa: E402
    TEST_CSV,
    TRAIN_CSV,
    backward_scaled,
    baum_welch,
    compute_gamma_xi,
    forward_scaled,
    load_sequences,
    total_log_likelihood,
)

OUT_DIR = ROOT / "outputs" / "r7"
RUN_DIR = OUT_DIR / "runs"
REF_NAME = "informed_asymmetric" 

DEFAULT_TOL = 1e-6        
DEFAULT_MAX_ITER = 1000   
DEFAULT_N_RANDOM = 20
RANDOM_SEED_BASE = 1000    
SAME_MAXIMUM_TOL = 0.01   
DUPLICATE_STATE_TV = 0.10  
KKT_TOL = 1e-3            
KKT_ZERO = 1e-6
TINY = 1e-200             
REFINE_CHUNK, REFINE_MAX = 100, 1000
STATUS_COLORS = {"best maximum": "tab:green", "other maximum": "tab:orange",
                 "not stationary": "tab:purple", "not converged (cap)": "tab:red"}
NAMED_SHORT = {"informed_asymmetric": "informed", "dirichlet_random_seed42": "random42",
               "weak_sticky_random_seed123": "weak_sticky123"}


def expected_counts(train, P, E, pi):
    """E-step summed over all sequences: expected counts for pi, P and E."""
    n_pi, n_P, n_E = np.zeros(len(pi)), np.zeros(P.shape), np.zeros(E.shape)
    for obs in train:
        a, c = forward_scaled(obs, P, E, pi)
        b = backward_scaled(obs, P, E, c)
        g, x = compute_gamma_xi(obs, P, E, a, b, c)
        n_pi += g[0]
        n_P += x.sum(axis=0)
        np.add.at(n_E.T, obs, g)
    return n_pi, n_P, n_E


def kkt_residual(train, P, E, pi):

    Pq, Eq, pq = (np.maximum(X, TINY) for X in (P, E, pi))
    n_pi, n_P, n_E = expected_counts(train, Pq, Eq, pq)
    worst, where = 0.0, "-"
    for name, V, cnt, Vq in (("P", P, n_P, Pq), ("E", E, n_E, Eq), ("pi", pi[None], n_pi[None], pq[None])):
        G = cnt / Vq
        for i in range(V.shape[0]):
            v, g = V[i], G[i]
            pos = v > KKT_ZERO
            lam = max(g[pos].max(), 1.0)
            spread = np.abs(g[pos] - lam).max() / lam
            excess = max(0.0, (g[~pos] - lam).max(initial=0.0)) / lam
            if max(spread, excess) > worst:
                worst, where = max(spread, excess), f"{name}[{i}]"
    return float(worst), where


def refine(train, P, E, pi):
    """Continue EM without the log-likelihood rule until the KKT residual is below KKT_TOL."""
    updates = 0
    while updates < REFINE_MAX and kkt_residual(train, P, E, pi)[0] > KKT_TOL:
        res = baum_welch(train, P, E, pi, tol=-np.inf, max_iter=REFINE_CHUNK)
        P, E, pi = res.P, res.E, res.pi
        updates += REFINE_CHUNK
    return P, E, pi, updates


def stationarity(train, test, P, E, pi, converged):
    """Fields that describe the final point of a run (refined if R4 stopped at a non-stationary point)."""
    kkt0, _ = kkt_residual(train, P, E, pi)
    extra = 0
    if converged and kkt0 > KKT_TOL:
        P, E, pi, extra = refine(train, P, E, pi)
    kkt, where = kkt_residual(train, P, E, pi)
    return {"P": P.tolist(), "E": E.tolist(), "pi": pi.tolist(), "refine_updates": extra,
            "kkt_before_refine": kkt0, "kkt": kkt, "kkt_where": where, "stationary": bool(kkt <= KKT_TOL),
            "final_train_ll": total_log_likelihood(train, P, E, pi),
            "test_ll": total_log_likelihood(test, P, E, pi)}

def run_specs(n_random):
    """(name, kind, (P0, E0, pi0)) for every run: 3 named R3 starts + n_random Dirichlet starts."""
    specs = [(n, "named", p) for n, p in get_initializations().items()]
    for k in range(n_random):
        seed = RANDOM_SEED_BASE + k
        specs.append((f"random_seed{seed}", "multistart", init_dirichlet_random(seed=seed)))
    return specs

def _run_path(name):
    return RUN_DIR / f"{name}.json"

def run_one(name, kind, init, train, test, tol, max_iter):
    P0, E0, pi0 = init
    t0 = time.time()
    res = baum_welch(train, P0, E0, pi0, tol=tol, max_iter=max_iter)
    ll = np.array(res.log_likelihoods)
    rec = {"name": name, "kind": kind, "tol": tol, "max_iter": max_iter, "n_iter": res.n_iter,
           "converged": bool(res.converged), "initial_train_ll": float(ll[0]),
           "P0": P0.tolist(), "E0": E0.tolist(), "pi0": pi0.tolist(), "log_likelihoods": ll.tolist()}
    rec.update(stationarity(train, test, res.P, res.E, res.pi, res.converged))
    rec["seconds"] = time.time() - t0
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    _run_path(name).write_text(json.dumps(rec), encoding="utf-8")
    return rec

def load_or_run(specs, train, test, tol, max_iter, budget):
    """Cached records, plus new runs while the time budget lasts. Returns (records, n_pending)."""
    start = time.time()
    records, pending = [], 0
    for name, kind, init in specs:
        path = _run_path(name)
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec["tol"] == tol and rec["max_iter"] == max_iter:
                if "stationary" not in rec:  # cached by an older version: add the stationarity fields
                    rec.update(stationarity(train, test, np.array(rec["P"]), np.array(rec["E"]),
                                            np.array(rec["pi"]), rec["converged"]))
                    path.write_text(json.dumps(rec), encoding="utf-8")
                records.append(rec)
                continue
        if time.time() - start > budget:
            pending += 1
            continue
        print(f"  running {name:<28s}", end="", flush=True)
        rec = run_one(name, kind, init, train, test, tol, max_iter)
        print(f" iters={rec['n_iter']:5d} converged={rec['converged']!s:5} refine={rec['refine_updates']:4d} "
              f"stationary={rec['stationary']!s:5} logL={rec['final_train_ll']:.4f} ({rec['seconds']:.0f}s)")
        records.append(rec)
    return records, pending

def best_permutation(E_ref, E):
    """Permutation perm minimising sum_i |E[perm[i]] - E_ref[i]| (24 candidates for N = 4)."""
    best, best_cost = None, np.inf
    for perm in itertools.permutations(range(E.shape[0])):
        cost = np.abs(E[list(perm)] - E_ref).sum()
        if cost < best_cost:
            best, best_cost = perm, cost
    return best

def align(rec, perm):
    """P, E, pi of a run relabelled so that state i of the result is state perm[i] of the run."""
    p = list(perm)
    P, E, pi = np.array(rec["P"]), np.array(rec["E"]), np.array(rec["pi"])
    return P[np.ix_(p, p)], E[p], pi[p]

def stationary_distribution(P):
    """Left eigenvector of P for eigenvalue 1, normalised (solves pi = pi P, sum = 1)."""
    w, v = np.linalg.eig(P.T)
    s = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    return s / s.sum()

def tv_distance(a, b):
    return 0.5 * float(np.abs(a - b).sum())

def describe(P, E):
    """Dominant symbol per state, duplicated states, expected dwell (windows), stationary distribution."""
    dom = [SYMBOL_CODES[int(np.argmax(E[i]))] for i in range(E.shape[0])]
    dup = [f"{i}-{j}" for i in range(E.shape[0]) for j in range(i + 1, E.shape[0])
           if tv_distance(E[i], E[j]) < DUPLICATE_STATE_TV]
    return {"dominant": dom, "duplicates": dup, "dwell": 1.0 / np.maximum(1.0 - np.diag(P), 1e-12),
            "stationary": stationary_distribution(P)}

def status_of(rec, ref_ll):
    if not rec["converged"]:
        return "not converged (cap)"
    if not rec["stationary"]:
        return "not stationary"
    return "best maximum" if abs(rec["final_train_ll"] - ref_ll) < SAME_MAXIMUM_TOL else "other maximum"

def group_maxima(records):
    """Cluster records by final training log L (descending); runs within SAME_MAXIMUM_TOL share a group."""
    groups = []
    for r in sorted(records, key=lambda r: -r["final_train_ll"]):
        if groups and abs(groups[-1][0]["final_train_ll"] - r["final_train_ll"]) < SAME_MAXIMUM_TOL:
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups

def write_tables(records, ref, perms, groups):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gid = {r["name"]: g for g, grp in enumerate(groups, 1) for r in grp}
    Pr, Er, pir = np.array(ref["P"]), np.array(ref["E"]), np.array(ref["pi"])
    rows = []
    for r in sorted(records, key=lambda r: -r["final_train_ll"]):
        Pa, Ea, pia = align(r, perms[r["name"]])
        d = describe(Pa, Ea)
        rows.append({
            "run": r["name"], "kind": r["kind"], "status": r["status"], "maximum_id": gid.get(r["name"], "-"),
            "n_iter": r["n_iter"], "converged": r["converged"], "refine_updates": r["refine_updates"],
            "kkt_before_refine": f"{r['kkt_before_refine']:.3e}", "kkt": f"{r['kkt']:.3e}",
            "initial_train_ll": f"{r['initial_train_ll']:.4f}", "final_train_ll": f"{r['final_train_ll']:.4f}",
            "gap_to_best": f"{r['final_train_ll'] - ref['final_train_ll']:.4f}", "test_ll": f"{r['test_ll']:.4f}",
            "dominant_symbols": " ".join(d["dominant"]), "duplicate_pairs": ";".join(d["duplicates"]) or "-",
            "max_abs_dP_vs_ref": f"{np.abs(Pa - Pr).max():.2e}", "max_abs_dE_vs_ref": f"{np.abs(Ea - Er).max():.2e}",
            "max_abs_dpi_vs_ref": f"{np.abs(pia - pir).max():.2e}",
        })
    with (OUT_DIR / "r7_runs_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (OUT_DIR / "r7_maxima_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["maximum_id", "final_train_ll", "gap_to_best", "n_runs", "runs"])
        for g, grp in enumerate(groups, 1):
            w.writerow([g, f"{grp[0]['final_train_ll']:.6f}", f"{grp[0]['final_train_ll'] - ref['final_train_ll']:.6f}",
                        len(grp), " ".join(r["name"] for r in grp)])
    return rows

def fig_named_curves(records, ref):
    """Left: log L against iteration. Right: gap to the best maximum (symlog), from the R4 histories."""
    named = [r for r in records if r["kind"] == "named"]
    colors = {"informed_asymmetric": "tab:green", "dirichlet_random_seed42": "tab:red",
              "weak_sticky_random_seed123": "tab:blue"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for r in named:
        ll = np.array(r["log_likelihoods"])
        lab = f"{NAMED_SHORT[r['name']]} (final {ll[-1]:.2f}, {r['n_iter']} it.)"
        ax1.plot(np.arange(len(ll)), ll, color=colors[r["name"]], linewidth=1.8, label=lab)
        ax2.plot(np.arange(len(ll)), ll - ref["final_train_ll"], color=colors[r["name"]], linewidth=1.8, label=lab)
    ax1.set_title("Training log-likelihood vs iteration")
    ax1.set_ylabel("log L(lambda_k)")
    ax2.set_title("Gap to the best maximum (0 = best), symlog axes")
    ax2.set_ylabel(f"log L(lambda_k) - ({ref['final_train_ll']:.2f})")
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.axhline(0.0, color="black", linestyle=":", linewidth=1)
    for ax in (ax1, ax2):
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, max(r["n_iter"] for r in named))
        ax.set_xlabel("Iteration k (linear up to 10, log after)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "r7_named_loglik_curves.png", dpi=150)
    plt.close(fig)

def fig_multistart(records, ref):
    """Left: gap of every run to the best maximum. Right: KKT residual of every run (log scale)."""
    rs = sorted(records, key=lambda r: -r["final_train_ll"])
    x = np.arange(len(rs))
    labels = [NAMED_SHORT.get(r["name"], r["name"].replace("random_seed", "r")) for r in rs]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for xi, r in zip(x, rs):
        c = STATUS_COLORS[r["status"]]
        gap = r["final_train_ll"] - ref["final_train_ll"]
        ax1.vlines(xi, 0, gap, color=c, linewidth=1.5)
        ax1.plot(xi, gap, "o", color=c, markersize=7)
        ax2.plot(xi, max(r["kkt"], 1e-16), "o", color=c, markersize=7)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_yscale("symlog", linthresh=1.0)
    ax1.set_ylim(top=3.0)
    ax1.set_ylabel(f"final log L - best ({ref['final_train_ll']:.2f})  [symlog]")
    ax1.set_title("Gap to the best maximum")
    ax1.legend(handles=[Line2D([], [], marker="o", color=c, linestyle="", label=s)
                        for s, c in STATUS_COLORS.items()], loc="lower left", fontsize=8)
    ax2.axhline(KKT_TOL, color="black", linestyle="--", linewidth=1, label=f"KKT_TOL = {KKT_TOL:g}")
    ax2.set_yscale("log")
    ax2.set_ylabel("KKT residual (relative)")
    ax2.set_title("Stationarity check")
    ax2.legend(fontsize=8, loc="upper left")
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "r7_multistart_final_loglik.png", dpi=150)
    plt.close(fig)

def _heat(ax, M, title, ylabels, xlabels, vmax=1.0):
    ax.imshow(M, cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_title(title, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] < 0.55 else "black")

def fig_named_params(records, ref, perms):
    named = [r for r in records if r["kind"] == "named"]
    states = [f"S{i}" for i in range(N_STATES)]
    fig, axes = plt.subplots(2, len(named), figsize=(4.6 * len(named), 7))
    for c, r in enumerate(named):
        Pa, Ea, _ = align(r, perms[r["name"]])
        tag = f"{NAMED_SHORT[r['name']]} (logL {r['final_train_ll']:.2f})"
        _heat(axes[0, c], Ea, f"E - {tag}", states, SYMBOL_CODES)
        _heat(axes[1, c], Pa, f"P - {tag}", states, states)
    fig.suptitle(f"Learned parameters, states aligned to {REF_NAME} (R2 order)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "r7_named_parameters_aligned.png", dpi=150)
    plt.close(fig)

def report(records, groups, ref, perms):
    counts = Counter(r["status"] for r in records)
    print("=" * 100)
    print(f"R7: {len(records)} runs | " + ", ".join(f"{k}: {v}" for k, v in counts.most_common()))
    print("=" * 100)
    print(f"{'max':>4} {'train logL':>12} {'gap':>10} {'runs':>5}  members")
    for g, grp in enumerate(groups, 1):
        print(f"{g:>4} {grp[0]['final_train_ll']:>12.4f} {grp[0]['final_train_ll'] - ref['final_train_ll']:>10.3f} "
              f"{len(grp):>5}  {' '.join(r['name'] for r in grp)}")
    Pa, Ea, _ = align(ref, perms[REF_NAME])
    d = describe(Pa, Ea)
    print(f"\nReference {REF_NAME} (R2 order): dominant={d['dominant']} "
          f"dwell(windows)={np.round(d['dwell'], 2)} stationary={np.round(d['stationary'], 4)}")
    print("\nRuns that are not maxima:")
    for r in records:
        if r["status"] in ("not stationary", "not converged (cap)"):
            print(f"  {r['name']:<27s} {r['status']:<22s} logL={r['final_train_ll']:10.4f} "
                  f"KKT={r['kkt']:.2e} at {r['kkt_where']}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=DEFAULT_N_RANDOM)
    ap.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--budget", type=float, default=1e9, help="seconds before pausing (resumable)")
    args = ap.parse_args()

    train, test = load_sequences(TRAIN_CSV), load_sequences(TEST_CSV)
    print(f"Loaded {len(train)} train / {len(test)} test sequences. tol={args.tol:g}, "
          f"max_iter={args.max_iter}, random starts={args.n_random}")
    records, pending = load_or_run(run_specs(args.n_random), train, test, args.tol, args.max_iter, args.budget)
    if pending:
        print(f"\n{pending} run(s) still pending - re-run the script to continue (finished runs are cached).")
        return

    ref = next(r for r in records if r["name"] == REF_NAME)
    for r in records:
        r["status"] = status_of(r, ref["final_train_ll"])
    groups = group_maxima([r for r in records if r["status"] in ("best maximum", "other maximum")])
    perms = {r["name"]: best_permutation(np.array(ref["E"]), np.array(r["E"])) for r in records}
    write_tables(records, ref, perms, groups)
    fig_named_curves(records, ref)
    fig_multistart(records, ref)
    fig_named_params(records, ref, perms)
    report(records, groups, ref, perms)
    print(f"\nSaved tables and figures to {OUT_DIR.relative_to(ROOT)}/")

if __name__ == "__main__":
    main()
