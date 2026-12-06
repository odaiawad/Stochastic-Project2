# R8 — Viterbi Decoding and Sequence Likelihood

The script [src/r8_using_the_model.py](../src/r8_using_the_model.py) loads the
learned `informed_asymmetric` parameters saved by R4 and applies them to the
first held-out test sequence. It computes both the sequence log-likelihood
using R4's scaled forward algorithm and the most likely hidden-state path with
the log-space Viterbi algorithm.

Run from the repository root:

```bash
python src/r8_using_the_model.py
python -m pytest tests/test_r8_using_the_model.py -q
```

The script prints the subject ID, the sequence likelihood, the joint
log-probability of the Viterbi path, and the decoded state segments with
one-based observation indices. The Viterbi path is the single globally most
probable state sequence; it is not the same as independently choosing the
most probable state at each time step. Ground-truth activity labels are not
used by the decoder.

The decoder works in log space, so long sequences do not underflow. Zero
probability transitions and emissions are handled as negative infinity; if
every possible state path has zero probability, decoding raises
`FloatingPointError`.

The focused test compares the decoder's path and score with an exhaustive
search on a short HMM, and checks a one-observation sequence and an impossible
sequence.
