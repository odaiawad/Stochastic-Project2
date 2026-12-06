# R7 — Different Initial Values: Comparison and Local Maxima

Project requirement: *run the algorithm from at least two different initializations, compare the results, and explain any differences (Baum–Welch may reach a local maximum).*

This report uses the Baum–Welch implementation of [R4](r4_baum_welch.md) and the starting points of [R3](r3_initialization.md). The code is [src/r7_initial_values.py](../src/r7_initial_values.py). The ground-truth activity labels are **not** used anywhere in R7; they are reserved for R6 and R8.

```bash
python src/r7_initial_values.py          # 23 runs, cached in outputs/r7/runs/ (resumable with --budget)
python tests/test_r7_initial_values.py   # 8 checks
```

---

## 1. Experiment

| Group | Runs | Starting point |
| :--- | :---: | :--- |
| Named R3 initializations | 3 | `informed_asymmetric`, `dirichlet_random_seed42`, `weak_sticky_random_seed123` |
| Random multi-start | 20 | every row of $P$, $E$, $\pi$ drawn from Dirichlet(1), seeds 1000–1019 |

- **Data and model:** the 21 unlabeled training sequences (7,352 windows), $N = 4$ hidden states, $M = 6$ symbols (R2). The 9 test sequences are used only to report a held-out log-likelihood.
- **Stopping rule:** the R4 rule, stop when $\log L(\lambda_k) - \log L(\lambda_{k-1}) < 10^{-6}$, with a cap of **1,000** updates (R4 used 500).
- **Stationarity check:** a run counts as a maximum only if it is stationary on the simplex (relative KKT residual below $10^{-3}$). See Section 5.2.
- **State labels:** every run is aligned to `informed_asymmetric`, the R2 order that R6 uses. Relabelling does not change the likelihood, so this only fixes the names.

## 2. Summary

| Outcome | Runs | Notes |
| :--- | :---: | :--- |
| Best maximum, $\log L = -1{,}784.57$ | **12 of 23** | informed, weak-sticky, and 10 random starts |
| Other stationary maxima | 5 | $\log L$ from $-3{,}030$ to $-4{,}186$ |
| Not converged (cap) | 6 | still moving after 1,000 updates; not classified |
| Not stationary | 0 | after the refinement in Section 5.2 |

## 3. Named initializations

| Initialization | Updates | Converged | Initial $\log L$ | Final $\log L$ | Test $\log L$ | Outcome |
| :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| `informed_asymmetric` | 18 | Yes | −4,976.07 | **−1,784.57** | −668.00 | best maximum |
| `weak_sticky_random_seed123` | 211 | Yes | −12,699.00 | **−1,784.57** | −668.00 | best maximum |
| `dirichlet_random_seed42` | 1,000 | No (cap) | −13,103.50 | −3,592.92 | −1,224.02 | not converged |

![Named runs](../outputs/r7/r7_named_loglik_curves.png)

*Left: training log-likelihood against iteration. Right: gap to the best maximum, symlog axes.*

- `informed_asymmetric` and `weak_sticky_random_seed123` reach the same maximum. After alignment their parameters differ by less than $10^{-6}$ (max $|\Delta P| = 5.0\cdot10^{-7}$, max $|\Delta E| = 6.6\cdot10^{-7}$). Their labels are permuted (S0↔S1, S2↔S3). The weak-sticky run stays near −3,950 for about 130 updates before it climbs to the maximum, so that plateau is real but temporary.
- `dirichlet_random_seed42` ends 1,808 log-units below the best. Its aligned emissions show the failure: S1 (horizontal rest) spreads over O2 (0.45) and O3 (0.53), and S2 and S3 both emit O1 (0.97). Its residual is still $1.1\cdot10^{-2}$ at the cap, and its log L gained only 0.003 over the last 100 updates, so it approaches a stationary point very slowly. The value −3,592.95 in R5 is the same run stopped at 500 updates.

## 4. All 23 runs

Dominant symbols are listed for states S0–S3 in R2 order.

| Maximum | Final $\log L$ | Gap to best | Runs | Residual | Dominant symbols |
| :---: | ---: | ---: | :--- | :--- | :--- |
| 1 (best) | −1,784.57 | 0 | 12 | $4.9\cdot10^{-5}$ to $1.4\cdot10^{-4}$; $10^{-16}$ for 1003 and 1013 after refinement | O0 O3 O1 O2 |
| 2 | −3,030.47 | −1,245.9 | `random_seed1014` | $3.2\cdot10^{-4}$ | O0 O3 O1 O4 |
| 3 | −3,101.73 | −1,317.2 | `random_seed1017` | $7.3\cdot10^{-2}$ before, $4\cdot10^{-10}$ after refinement | O0 O3 O1 O1 |
| 4 | −3,958.19 | −2,173.6 | `random_seed1006` | $9.3\cdot10^{-4}$ | O0 O1 O1 O2 |
| 5 | −3,960.35 | −2,175.8 | `random_seed1010` | $2.6\cdot10^{-4}$ | O0 O0 O1 O2 |
| 6 | −4,185.77 | −2,401.2 | `random_seed1000` | $1.5\cdot10^{-4}$ | O0 O1 O1 O2 |

Runs that did not converge (1,000 updates; not classified):

| Run | Final $\log L$ | Gap | Residual | Dominant symbols |
| :--- | ---: | ---: | ---: | :--- |
| `dirichlet_random_seed42` | −3,592.92 | −1,808.4 | $1.1\cdot10^{-2}$ | O0 O3 O1 O1 |
| `random_seed1015` | −3,111.18 | −1,326.6 | $6.0\cdot10^{-4}$ | O0 O3 O1 O1 |
| `random_seed1008` | −3,595.06 | −1,810.5 | $2.8\cdot10^{-4}$ | O0 O3 O1 O0 |
| `random_seed1019` | −3,962.03 | −2,177.5 | $1.7\cdot10^{-2}$ | O0 O0 O1 O2 |
| `random_seed1016` | −4,214.29 | −2,429.7 | $1.6\cdot10^{-2}$ | O0 O1 O1 O2 |
| `random_seed1004` | −4,216.51 | −2,431.9 | $4.9\cdot10^{-4}$ | O0 O0 O1 O2 |

![Multi-start](../outputs/r7/r7_multistart_final_loglik.png)

*Left: gap of every run to the best maximum (symlog). Right: KKT residual of every run (log scale), with the threshold $10^{-3}$.*

## 5. Why the runs differ

### 5.1 Relabelling (harmless)

The 12 best-maximum runs agree after alignment: the largest differences in $P$ and $E$ are below $10^{-5}$, and $\pi = [1, 0, 0, 0]$ in all of them. The random starts need different permutations, so their raw state labels differ although the solutions are the same. The reason for $\pi = [1,0,0,0]$ is the data: all 21 training sequences begin with symbol `O0`, so all the initial mass goes to the state that emits `O0`. (The eval labels agree: all 21 subjects start with `STANDING`. This was checked only to confirm R6.)

### 5.2 The stopping rule can stop EM before a maximum

Runs 1013 and 1003 stop by the stopping rule at −1,789.04 and −1,798.50, but their residuals (0.98 and 91.8) show that they are not stationary, so they are not local maxima. Continuing EM from them reaches the best maximum, so the stopping rule alone cannot certify a maximum. A local maximum must be stationary on the simplex. For each probability row, the derivative $\partial \log L / \partial\theta = (\text{expected count})/\theta$ must be equal for all positive entries and not larger for the zero entries. `kkt_residual` checks this with exact derivatives, and the residual is the largest relative violation.

| Run | Stopped at $\log L$ | Residual at the stop | After refinement |
| :--- | ---: | ---: | :--- |
| `random_seed1013` | −1,789.04 | 0.98 | $3\cdot10^{-16}$, $\log L$ = −1,784.57 |
| `random_seed1003` | −1,798.50 | 91.8 | $5\cdot10^{-16}$, $\log L$ = −1,784.57 |
| `random_seed1017` | −3,101.73 | 0.073 | $4\cdot10^{-10}$, $\log L$ unchanged |

- In 1013 and 1003 the stop happened while a tiny emission of the moderate-movement state S2 was still growing: about $6\cdot10^{-11}$ for `O2` in 1013 and about $2\cdot10^{-40}$ for `O0` in 1003. Their derivatives were about twice and about 90 times the derivative of the rest of their row.
- The mechanism: at each update, EM multiplies a tiny probability by the ratio of its derivative to the row's derivative. Its contribution to $\log L$ is still the probability times its derivative, which is almost zero, so $\Delta\log L < 10^{-6}$ fires while the parameters are still far from stationary.
- R7 therefore continues every converged run whose residual is above $10^{-3}$ (`refine`, chunks of 100 updates). Both 1013 and 1003 reach $-1{,}784.571$ after one chunk, and their residuals fall to about $10^{-16}$.
- Run 1017 is different. Its residual vanished after 100 updates while its $\log L$ did not change at all ($-3{,}101.7305$ before and after), so the parameters that moved carry almost no likelihood. It is a genuine maximum.
- Exact zeros are a different matter. An entry that is exactly 0 stays 0 under EM, because its expected counts are 0. The runs above had tiny positive entries and moved; they were not stuck at exact zeros.

### 5.3 What the other maxima look like

Every run that did not reach the best maximum lacks a state dominated by `O2` or by `O3` (see the tables in Section 4). The best runs have one state for each of the four R2 regimes. The non-best runs show the usual failure modes:

- `random_seed1014` (−3,030): S3 is a horizontal-motion state, O3 0.38, O4 0.42, O5 0.21, which spends a state on the rare symbols `O4` and `O5`. S2 mixes `O1` (0.63) and `O2` (0.37). There is no vigorous state.
- `random_seed1017` (−3,102): S2 emits only `O1`, and S3 mixes `O1` (0.63) and `O2` (0.37). There is no vigorous state.
- `random_seed1006`, `random_seed1010`, `random_seed1000`: two states share the dominant symbol (`O1` or `O0`), and no state represents horizontal rest (`O3`).

### 5.4 Runs that did not converge

Six runs reached the cap while still moving. Their $\log L$ gain over the last 100 updates was between 0.0015 and 0.04, and their residuals are between $2.8\cdot10^{-4}$ and $1.7\cdot10^{-2}$. Three of them (1004, 1008, 1015) have small residuals and may be close to a maximum, but we do not classify them without more updates. For seed42 see Section 3.

### 5.5 Initial values do not predict success

- Random starts that reach the best maximum (10): mean initial $\log L$ = −13,870 (range −15,493 to −12,000).
- Random starts that do not (10): mean −13,905 (range −16,827 to −11,785).

The ranges overlap completely, so the starting likelihood does not say whether a random start will succeed. The successful random starts needed 22–70 updates (R4), and 1003 and 1013 needed 100 more for refinement. The informed start needed 18.

### 5.6 Held-out likelihood is not used for selection

All 12 best-maximum runs have a test $\log L$ between −667.99 and −668.00. The other stationary maxima and the capped runs are much lower, between −1,121 and −1,644. The test set has only 9 subjects, so it is not used for selection; the selection rule is the highest stationary training $\log L$.

## 6. Conclusions

1. Baum–Welch depends on its starting point. The 23 starts gave 6 stationary maxima and 6 runs that had not converged. The best maximum, $-1{,}784.57$, was reached by 12 starts (52%): the informed start (18 updates), the weak-sticky start, and 10 random starts.
2. A random start does not reveal in advance whether it will succeed (Section 5.5).
3. Every run that failed lacks a state for one of the four R2 regimes (Section 5.3).
4. Recommended practice: start from the informed R3 initialization, which is fastest and whose states match the R2 meanings. Accept a maximum only if its stationarity residual is below $10^{-3}$. The absolute rule $10^{-6}$ on $\log L$ alone can stop too early.
5. We cannot prove that $-1{,}784.57$ is the global maximum. It is the highest stationary point found from 23 starts.

## 7. Handoff

- **R5:** the sentence "setting $\varepsilon = 10^{-6}$ avoids premature termination" holds for `weak_sticky_random_seed123` (residual $4.9\cdot10^{-5}$), but the same rule stopped 1013 and 1003 early. The claim should be limited to the runs it was tested on, or refer to Section 5.2 here. The R5 value $-3{,}592.95$ for seed42 is the same run with a cap of 500; R7 uses a cap of 1,000 ($-3{,}592.92$).
- **R6:** uses `informed_asymmetric`, whose states (S0 upright still, S1 horizontal rest, S2 moderate, S3 vigorous) match Section 4 and R2.
- **R8:** load the reference parameters with `load_result("informed_asymmetric")` from [R4](r4_baum_welch.md).

| File | Content |
| :--- | :--- |
| `outputs/r7/runs/<run>.json` | initial and final $P$, $E$, $\pi$; R4 log-likelihood history; refinement and residual fields |
| `outputs/r7/r7_runs_summary.csv` | one row per run: status, updates, residuals, gap, aligned differences, dominant symbols |
| `outputs/r7/r7_maxima_summary.csv` | one row per stationary maximum |
| `outputs/r7/*.png` | the figures (two are shown in Sections 3–4; the third, the aligned parameters, is in the folder) |
| `outputs/r7/r7_console_log.txt` | console output of the analysis |

The JSON run files in `outputs/r7/runs/` and `r7_console_log.txt` are generated locally when the script runs; they are not committed to the repository.

## 8. Verification

- Relabelling invariance and alignment: tests 1–4.
- Stationarity test: the best maximum passes (residual about $10^{-4}$) and a perturbed point fails (tests 6–7).
- Refinement: a run stopped after 3 updates reaches the best maximum and passes the test (test 8).
- Reproducibility: re-running the informed and weak-sticky starts with the R4 code in this repository gives identical update counts, log-likelihoods and parameters (maximum difference 0).
- Every number in this report was checked against the run files, except the values at the stop of 1013 and 1003 (Section 5.2), which were measured before refinement and are not stored in the run files.
