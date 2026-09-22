# Status — where the work actually stands

**Written 2026-09-21, after a two-month pause.** Companion to `04_PLAN.md`: the plan says what to do,
this file says what is done. Update it whenever a phase item lands or an experiment runs.

The short version: **Phase 1 is merged and verified. No experiment has been run on real data.**

---

## Phase 1 — code fixes: DONE except 1.5

| item | state | evidence |
|---|---|---|
| **1.1** `set_posterior_sigma`, called in `build_net` after the prior setters | **merged** | `model_fcns.py:93, 275`; test `posterior sigma initialised from weight scale (C1)` |
| **1.2** KL is full-network `reduction="mean"`, dead `KLDivLoss` branch dropped | **merged** | `:402`; tests `KL is full-network mean (C3/C4)`, `mode-0 loss is pure NLL (C5)` |
| **1.3** ⭐ per-sample BN in `mc_predict` **and** `validate` | **merged** | `:431, 879`; tests `mc_predict per-sample BN + state restore`, `validate per-sample BN + state restore` |
| **1.4** `select_hyper`: one search seed, seeded splits, held-out scoring fold | **merged** | `seeded_split`, `fold_split`; tests for both. Mode 0 now searches 3 live dimensions |
| **1.5** `to_bnn_last_k_blocks(net, k)` | **merged 2026-09-21** | `:223`, with `_residual_blocks` and `bayes_param_count`. Exposed as `build_net(last_k_blocks=k)`. Test `depth-ordered ladder: last-k blocks nested + monotone` |

### Verification, 2026-09-21

`test_model_fcns.py` on CPU with synthetic data: **21/21 pass**.

The two regression tests were checked against mutations to confirm they are not vacuous:

- removing the `set_posterior_sigma` call reproduces the original bug exactly. The test fails with
  `got -2.3025851`, which is `log(0.1)`: the placeholder posterior sigma that invalidated the whole
  prior sweep. **One assertion would have caught C1.**
- restoring `last_layer_only=True` makes the KL 205.3 where the full-network mean is 0.555. Test fails.

Also fixed since the register was written, and now stale in `05_FINDINGS_REGISTER.md`:

- **C10** BN `prior_mu` is 1.0, not 1.25. Test `BN prior_mu defaults to 1.0 (C10)` passes. Mark RESOLVED.
- **C19** README doc drift is gone: it says 100 epochs and describes the search correctly as Monte Carlo
  cross-validation, not k-fold. Mark RESOLVED.

**Caveat that matters:** all of this is verified on synthetic 64x64 data on CPU. Nothing has touched a
real X-ray.

### Phase 1.5 — the depth ladder, measured

`to_bnn_last_k_blocks(net, k)` makes the last k residual blocks Bayesian, plus the head, and leaves
everything earlier deterministic. `k=0` reproduces mode 1 exactly, so the ladder is nested: each rung is
a strict superset of the one below. BatchNorm affine stays deterministic by default (mode-3 semantics),
so depth is the only thing that varies. Note this does **not** make BN safe: any `k >= 1` puts a
stochastic conv upstream of BN, so `_has_bayes_backbone` fires and inference still needs the per-sample
path.

Probabilistic parameters as a share of ResNet-50's 25,557,032 weights:

| layer-type ladder | share | | depth ladder | share |
|---|---|---|---|---|
| mode 0 | 0.00% | | k=0 (head) | 0.02% |
| mode 1 | 0.02% | | k=1 | 17.45% |
| mode 2 | 91.77% | | k=2 | 34.89% |
| mode 3 | 91.79% | | k=3 | 58.48% |
| mode 4 | 92.00% | | k=4 | 62.84% |
| | | | k=8 | 80.28% |
| | | | k=16 | 91.75% |

**This is M9 as a measurement rather than an assertion.** The submitted paper's "five-level ladder" is
0 / 0.02 / 91.77 / 91.79 / 92.00: two rungs, then three stacked on top of each other within 0.23
percentage points. The depth ladder interpolates the gap the modes jump over.

**Honest limitation:** the depth ladder is coarse at the bottom. `k=1` is already 17.45%, because
layer4's blocks are the widest in the network, so between the head (0.02%) and one block (17.45%) there
is still nothing. If a reviewer wants resolution below 17%, that needs sub-block granularity (last k
*layers* rather than last k *blocks*), which this function does not do.

---

## Phase 2 — experiments: NOTHING RUN

Every notebook has its outputs stripped, and the last commit that changed code is 2026-07-11.

| # | experiment | state |
|---|---|---|
| **Step 0** | mode-3 sanity run on real data | **not run. This is the gate.** |
| **E1** | calibration budget, `calib_batches` x `T` | not run |
| **E2** | BO on endpoints (modes 0 and 4), then match or per-mode | not run |
| **E3** | final grid, 5 modes x 2 CLAHE | not run |
| **E4** | ⭐ central figure: stored vs per-sample BN per mode | not run |
| **E5** | multi-seed, 3 seeds x modes 0/1/4 | not run |
| **E6** | posterior-sigma sweep | not run |
| **E7** | calibration / UQ / clinical on the full test set | not run |
| **E8** | depth-ordered variants, k in {1,2} | unblocked (1.5 merged), not run |
| ~~E9~~ | GroupNorm control | skipped by decision |

The notebook scaffolding for Step 0 through E2 exists in `code_bo_matched.ipynb`. It has never been
executed.

**Gate:** Step 0 is one mode-3 model on real data. Val accuracy at ~0.50 with `pred_pos` pinned at 0.00
or 1.00 means the inference fix is not reaching that path: stop, do not run BO. Well above 0.50 means
corrected inference works end to end and E1 can start.

---

## Owed before the final grid, not after

These are all evaluation-side. Running E3 or E7 without them means running them twice.

| id | what | state |
|---|---|---|
| **St5** | ⭐ temperature-scaling baseline | **absent.** No `temperature` anywhere in `model_fcns.py`. If a temperature-scaled mode 0 matches mode 1's ECE, the clinical argument collapses, and a reviewer will ask |
| **St6** | inference cost: latency, FLOPs, memory | **absent.** Only training `seconds` is recorded. This is the one axis where mode 1 wins outright |
| **St3** | equal-mass ECE binning | **absent.** `m_ece` is 15 equal-width bins on 624 samples at ~95% accuracy, so nearly all mass lands in one bin |
| **C16** | operating-point selection under asymmetric clinical loss | **partial.** `threshold` is a parameter but defaults to 0.5 and nothing selects it. The manuscript's promise to report operating characteristics is currently false |
| **C14** | mode-0 deferral on max-probability confidence | **absent.** No deferral curve exists. `mc_predict` forces T=1 for a deterministic model, so BALD is 0 by construction and any epistemic comparison against mode 0 is rigged |

---

## Phase 4 — the editor

**Not contacted. By decision: results first, then email.** This reverses the ordering in `04_PLAN.md`,
which put the email before E2.

---

## Next action

Run Step 0. Nothing downstream of it means anything until it passes.
