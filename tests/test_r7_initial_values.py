from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.r3_initialization import get_initializations, validate_hmm_params  # noqa: E402
from src.r4_baum_welch import baum_welch, load_sequences, sequence_log_likelihood, total_log_likelihood  # noqa: E402
from src.r7_initial_values import (  # noqa: E402
    KKT_TOL,
    align,
    best_permutation,
    group_maxima,
    kkt_residual,
    refine,
    stationary_distribution,
)

RNG = np.random.default_rng(7)
BEST_LL = -1784.5710

def _random_model(n=4, m=6):
    return RNG.dirichlet(np.ones(n), size=n), RNG.dirichlet(np.ones(m), size=n), RNG.dirichlet(np.ones(n))


def _rec(P, E, pi, name="x"):
    return {"name": name, "P": P.tolist(), "E": E.tolist(), "pi": pi.tolist()}


def test_best_permutation_recovers_relabelling():
    for _ in range(20):
        P, E, pi = _random_model()
        perm = tuple(int(i) for i in RNG.permutation(4))
        E_run = E[list(perm)]
        found = best_permutation(E, E_run)
        assert np.allclose(E_run[list(found)], E)

def test_relabelling_does_not_change_likelihood():
    obs = RNG.integers(0, 6, size=200)
    for _ in range(10):
        P, E, pi = _random_model()
        perm = list(RNG.permutation(4))
        ll1 = sequence_log_likelihood(obs, P, E, pi)
        ll2 = sequence_log_likelihood(obs, P[np.ix_(perm, perm)], E[perm], pi[perm])
        assert np.isclose(ll1, ll2, atol=1e-9)

def test_align_returns_valid_parameters_and_matches_reference():
    P, E, pi = _random_model()
    perm = tuple(int(i) for i in RNG.permutation(4))
    P_r, E_r, pi_r = P[np.ix_(perm, perm)], E[list(perm)], pi[list(perm)]
    found = best_permutation(E, E_r)
    P_a, E_a, pi_a = align(_rec(P_r, E_r, pi_r), found)
    validate_hmm_params(P_a, E_a, pi_a)
    assert np.allclose(P_a, P) and np.allclose(E_a, E) and np.allclose(pi_a, pi)

def test_stationary_distribution_solves_pi_equals_pi_P():
    for _ in range(10):
        P, _, _ = _random_model()
        s = stationary_distribution(P)
        assert np.isclose(s.sum(), 1.0) and np.all(s >= -1e-12)
        assert np.allclose(s @ P, s, atol=1e-10)

def test_group_maxima_clusters_by_final_loglik():
    mk = lambda n, ll: {"name": n, "final_train_ll": ll}  # noqa: E731
    groups = group_maxima([mk("a", -10.0), mk("b", -50.0), mk("c", -10.0004), mk("d", -50.001), mk("e", -99.0)])
    assert [len(g) for g in groups] == [2, 2, 1]
    assert groups[0][0]["final_train_ll"] > groups[1][0]["final_train_ll"] > groups[2][0]["final_train_ll"]

def test_informed_start_reaches_best_maximum_and_is_stationary():
    train = load_sequences()
    P0, E0, pi0 = get_initializations()["informed_asymmetric"]
    res = baum_welch(train, P0, E0, pi0)
    assert res.converged and abs(res.final_log_likelihood - BEST_LL) < 1e-3
    kkt, _ = kkt_residual(train, res.P, res.E, res.pi)
    assert kkt <= KKT_TOL, kkt

def test_kkt_detects_non_stationary_point():
    train = load_sequences()
    P0, E0, pi0 = get_initializations()["informed_asymmetric"]
    res = baum_welch(train, P0, E0, pi0)
    E = res.E.copy()
    E[0, 0] -= 0.02  # move probability mass away from the optimum
    E[0, 5] += 0.02
    kkt, _ = kkt_residual(train, res.P, E, res.pi)
    assert kkt > KKT_TOL, kkt

def test_refine_repairs_a_run_stopped_too_early():
    train = load_sequences()
    P0, E0, pi0 = get_initializations()["informed_asymmetric"]
    early = baum_welch(train, P0, E0, pi0, max_iter=3)  # stopped far from the maximum
    assert not early.converged
    P, E, pi, extra = refine(train, early.P, early.E, early.pi)
    assert kkt_residual(train, P, E, pi)[0] <= KKT_TOL
    assert abs(total_log_likelihood(train, P, E, pi) - BEST_LL) < 1e-3

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"All {len(tests)} R7 tests passed.")
