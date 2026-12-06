"""R8: Decode a held-out observation sequence with the learned HMM."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.r3_initialization import STATE_NAMES, validate_hmm_params  # noqa: E402
from src.r4_baum_welch import TEST_CSV, _check_obs, load_result, sequence_log_likelihood  # noqa: E402

MODEL_NAME = "informed_asymmetric"


def viterbi_decode(
    obs: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    pi: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return the most likely hidden-state path and its joint log probability."""
    validate_hmm_params(P, E, pi, n_states=P.shape[0], m_symbols=E.shape[1])
    obs = _check_obs(obs, E.shape[1])

    with np.errstate(divide="ignore"):
        log_P = np.log(P)
        log_E = np.log(E)
        log_pi = np.log(pi)

    scores = np.empty((len(obs), len(pi)), dtype=np.float64)
    backpointers = np.empty((len(obs), len(pi)), dtype=np.int64)
    scores[0] = log_pi + log_E[:, obs[0]]
    backpointers[0] = -1

    for t in range(1, len(obs)):
        transition_scores = scores[t - 1, :, None] + log_P
        backpointers[t] = np.argmax(transition_scores, axis=0)
        scores[t] = np.max(transition_scores, axis=0) + log_E[:, obs[t]]

    final_state = int(np.argmax(scores[-1]))
    best_log_probability = float(scores[-1, final_state])
    if not np.isfinite(best_log_probability):
        raise FloatingPointError("Observation sequence has zero probability under every hidden-state path.")

    path = np.empty(len(obs), dtype=np.int64)
    path[-1] = final_state
    for t in range(len(obs) - 1, 0, -1):
        path[t - 1] = backpointers[t, path[t]]
    return path, best_log_probability


def _load_test_sequences(path: Path = TEST_CSV) -> list[tuple[str, np.ndarray]]:
    sequences = []
    with Path(path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            obs = np.array([int(x) for x in row["symbol_ids"].split()], dtype=np.int64)
            if obs.size != int(row["seq_length"]):
                raise ValueError(f"Length mismatch for subject {row['subject_id']}")
            sequences.append((row["subject_id"], obs))
    if not sequences:
        raise ValueError(f"No test sequences found in {path}")
    return sequences


def _path_segments(path: np.ndarray) -> list[tuple[int, int, int]]:
    """Compress a state path into inclusive, one-based (start, end, state) segments."""
    starts = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1]
    ends = np.r_[starts[1:], len(path)]
    return [(int(start + 1), int(end), int(path[start])) for start, end in zip(starts, ends)]


def main() -> None:
    P, E, pi = load_result(MODEL_NAME)
    subject_id, obs = _load_test_sequences()[0]
    path, path_log_probability = viterbi_decode(obs, P, E, pi)
    log_likelihood = sequence_log_likelihood(obs, P, E, pi)

    print(f"Learned model: {MODEL_NAME}")
    print(f"Test subject {subject_id}: {len(obs)} observations")
    print(f"Sequence log-likelihood: {log_likelihood:.6f}")
    print(f"Viterbi path joint log-probability: {path_log_probability:.6f}")
    print("Viterbi state segments (one-based observation indices):")
    for start, end, state in _path_segments(path):
        print(f"  {start:>3}-{end:<3} {STATE_NAMES[state]}")


if __name__ == "__main__":
    main()