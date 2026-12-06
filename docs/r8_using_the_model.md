# R8 — Viterbi Decoding and Sequence Likelihood

The script [src/r8_using_the_model.py](../src/r8_using_the_model.py) loads the
learned `informed_asymmetric` parameters saved by R4 and applies them to the
first held-out test sequence. It computes both the sequence log-likelihood
using R4's scaled forward algorithm and the most likely hidden-state path with
the log-space Viterbi algorithm.

Run from the repository root:

```bash
python src/r8_using_the_model.py
python tests/test_r8_using_the_model.py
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

## Results on Held-Out Test Subject 2

Using the learned `informed_asymmetric` model on the first held-out test
sequence (`subject_id = 2`, `302` observations):

- **Sequence log-likelihood** $\log P(O \mid \lambda)$: **`-47.993567`**
- **Viterbi path joint log-probability** $\log P(O, S^* \mid \lambda)$: **`-48.187253`**

Decoded Viterbi state segments (one-based observation indices):

| Windows | Length | Decoded State |
| :---: | :---: | :--- |
| `1–55` | `55` | `S0_Upright_Stillness` |
| `56–79` | `24` | `S1_Horizontal_Rest` |
| `80–114` | `35` | `S2_Moderate_Upright` |
| `115–133` | `19` | `S3_Vigorous_Upright` |
| `134–158` | `25` | `S2_Moderate_Upright` |
| `159–203` | `45` | `S0_Upright_Stillness` |
| `204–227` | `24` | `S1_Horizontal_Rest` |
| `228–256` | `29` | `S2_Moderate_Upright` |
| `257–279` | `23` | `S3_Vigorous_Upright` |
| `280–302` | `23` | `S2_Moderate_Upright` |

The decoded path recovers two clean, persistent activity cycles
(`S0 -> S1 -> S2 -> S3 -> S2`, repeated twice), and the single most likely
Viterbi path accounts for $\exp(-48.187253 - (-47.993567)) \approx 82.4\%$ of
the total forward probability mass across all hidden-state paths.
