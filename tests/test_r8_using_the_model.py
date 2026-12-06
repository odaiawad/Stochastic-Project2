"""Focused verification of the R8 Viterbi decoder."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.r8_using_the_model import viterbi_decode  # noqa: E402


def _path_log_probability(path, obs, P, E, pi):
    with np.errstate(divide="ignore"):
        score = np.log(pi[path[0]]) + np.log(E[path[0], obs[0]])
        for t in range(1, len(obs)):
            score += np.log(P[path[t - 1], path[t]]) + np.log(E[path[t], obs[t]])
    return float(score)


def test_viterbi_matches_exhaustive_search():
    P = np.array([[0.7, 0.3], [0.2, 0.8]])
    E = np.array([[0.9, 0.1], [0.25, 0.75]])
    pi = np.array([0.6, 0.4])
    obs = np.array([0, 1, 1, 0])

    path, score = viterbi_decode(obs, P, E, pi)
    candidates = [
        (_path_log_probability(candidate, obs, P, E, pi), candidate)
        for candidate in itertools.product(range(2), repeat=len(obs))
    ]
    expected_score, expected_path = max(candidates, key=lambda item: item[0])

    assert np.array_equal(path, expected_path)
    assert np.isclose(score, expected_score)


def test_viterbi_supports_single_observation_and_rejects_impossible_sequence():
    P = np.array([[1.0, 0.0], [0.0, 1.0]])
    E = np.array([[1.0, 0.0], [0.0, 1.0]])
    pi = np.array([0.5, 0.5])

    path, score = viterbi_decode(np.array([1]), P, E, pi)
    assert np.array_equal(path, np.array([1]))
    assert np.isclose(score, np.log(0.5))

    with np.testing.assert_raises(FloatingPointError):
        viterbi_decode(np.array([0, 1]), P, E, pi)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"All {len(tests)} R8 tests passed.")
