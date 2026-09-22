# Complete Findings Register — Manuscript 1876601

**Canonical list. Everything found in the audit of 2026-07-11.** `03_CRITICAL_code_fix.md` covers the
headline mechanism; `04_PLAN.md` covers what to do. This file is the exhaustive record, so nothing is
lost or re-discovered.

**Legend — Status:** `MEASURED` (experiment, this session) · `VERIFIED` (read in source / proved
algebraically) · `FLAGGED` (identified, not yet acted on) · `RETRACTED` (claimed, then disproved).

---

## A. Code defects

| ID | Finding | Status | Evidence | Reviewer pt |
|---|---|---|---|---|
| **C1** | **`weight_log_sigma` is never assigned anywhere in the repo.** `torchbnn.reset_parameters` does `weight_log_sigma.fill_(prior_log_sigma)`; `build_net:53` constructs with a placeholder `prior_sigma=0.1`; `set_empirical_prior_sigma` writes only `m.prior_sigma`/`m.prior_log_sigma`. So **posterior σ = 0.1, always.** | MEASURED | 4 modes × 3 prior arms → **8 distinct priors, 1 distinct posterior** | R1-8, R2-3 |
| **C2** | ⇒ **The prior-σ sweep is a no-op.** `empirical`/`fan_in`/`0.1` are identical in the forward pass. Invalidates the pending results run on its own. | MEASURED | follows from C1 | R2-3 |
| **C3** | `loss_fcn_train` computes the KL with **`last_layer_only=True`** — it covers **one layer**, not the network. The objective is not an ELBO. λ is not comparable across modes (which layer is "last" depends on module iteration order). | VERIFIED | `model_fcns.py:315-331` | R1-7, R2-3 |
| **C4** | `kl_to_pretrained`'s `last_layer_only` branch returns an **unnormalised SUM** over ~4096 params, not `kl_sum/n`. The KL is **~4000× oversized**. | VERIFIED | training loss 11,350; hand-derived head KL = 11,852 (5% match) | R1-7 |
| **C5** | **`kl_portion` is inert for mode 0.** `nn.KLDivLoss(log_softmax(p), one_hot) ≡ nn.NLLLoss(p, y)` exactly, so `(1−λ)·NLL + λ·KL ≡ NLL`. | VERIFIED | algebra + numeric check to 1e-12 | R1-7 |
| **C6** | ⭐ **`validate()` and `mc_predict()` call `model.eval()`** → BatchNorm running statistics → **the broken path.** BO scores on `validate()`; checkpoint selection uses `validate()`. **For modes 2/3/4 both have been operating at the chance floor.** This is why BO returned `lr=0.0917` + Adagrad for mode 4 — it was wandering a flat landscape, not selecting a hyperparameter. | VERIFIED + MEASURED | `model_fcns.py:359, 674` | R2-1, R2-3 |
| **C7** | ⭐ **BatchNorm's running statistics are invalid under a weight posterior.** They are a function of the weights; the weights are resampled every forward pass. Training hides it (BN renormalises per batch); inference collapses to a confident single-class predictor. | MEASURED, 3 seeds | 0.500 (stored) / 0.863 (batch) / 0.800 (per-sample); `pred_pos` = 0.00 or 1.00 | R2-3 |
| **C8** | **`bn_prior_sigma = 1.0` puts posterior σ = 1.0 on BatchNorm γ, which initialises at ~1.0.** γ flips sign on a few percent of draws. Mode 4 only. | MEASURED | Part A table: mode 4 `bn` column = 1.00000 | — |
| **C9** | `set_empirical_prior_sigma` **explicitly skips BatchNorm**, so BN priors are never corrected either. | VERIFIED | `model_fcns.py:202-220` | — |
| **C10** | `to_bnn` sets BatchNorm `prior_mu = 1.25`. BN γ initialises at 1.0. **Nothing explains 1.25.** | FLAGGED | `model_fcns.py:103` | — |
| **C11** | `select_hyper` is **repeated random 90/10 subsampling (Monte Carlo CV), not k-fold**, and `random_split` is **unseeded** — every BO candidate is scored on different data, so the GP surrogate partly fits split noise. **Do not write "k-fold" or "out-of-fold" in a paper with public code.** | VERIFIED | `model_fcns.py:946-967` | R2-1 |
| **C12** | `search_seed = random_state + bayesian` — **each mode gets a different search seed**, so hyperparameter-search luck is confounded with the paper's independent variable. | VERIFIED | `model_fcns.py:995` | R2-4 |
| **C13** | The BO score is F1 at the **best-val-loss epoch on the same split used for early stopping** → optimistically biased, and the bias differs by mode (more epochs to select from = more bias). | VERIFIED | `model_fcns.py:557-561` | R2-1 |
| **C14** | `mc_predict` forces `T=1` for mode 0, so **BALD ≡ 0 by construction.** Any epistemic-uncertainty comparison against mode 0 is rigged; the deferral curve must use max-probability confidence for mode 0. | VERIFIED | `model_fcns.py:675` | R2-2, R2-5 |
| **C15** | **Checkpoint criterion ≠ evaluation criterion.** `validate()` averages per-pass NLL; the test computes the NLL *of* the MC-averaged predictive. By Jensen the former is the larger. **We select checkpoints on a criterion we never report.** | VERIFIED | `model_fcns.py:397-401` vs `m_nll(labels, mean_probs)` | — |
| **C16** | `summarize_predictions` hardcodes `threshold=0.5`, while the manuscript promises operating-point selection under an asymmetric clinical loss. **The claim to "report operating characteristics rather than a single 0.5-threshold number" is currently false.** | VERIFIED | `model_fcns.py:776` | R2-5 |
| **C17** | **"Identical training budget" is false.** `epochs=100` with a plateau stop *and* a divergence stop → modes train for different lengths, and the divergence guard preferentially terminates **the model we are trying to rehabilitate**. BO also evaluates candidates at 20 epochs while final training runs to 100 — worst for the slow-converging Bayesian modes. | VERIFIED | `:1126`, `:918` | R2-3 |
| **C18** | **`kl_portion` has no measurable effect on posterior σ once C1 is fixed** (σ = 0.02729 at every value in [1e-4, 0.1]). Because prior σ ≈ posterior σ after the fix, the KL gradient on σ is ~0. *(Its effect on μ-anchoring, and hence on accuracy, is still unmeasured — see O4.)* | MEASURED | kl sweep | R2-3 |
| **C19** | **Doc/code drift.** README says 50 epochs (code: 100) and 3-fold (code: 4). The early-stopping comment claims the KL makes fully-Bayesian val loss "orders larger," but `validate()` computes NLL only — no KL. | VERIFIED | README, `:422-424` | R1-12 |

---

## B. Manuscript errors — self-inflicted; **neither reviewer caught these**

| ID | Finding | Status | Reviewer pt |
|---|---|---|---|
| **M1** | **The reported conv weight sd (0.001591) is wrong.** The pooled std of ResNet-50's pretrained conv weights is **≈ 0.031** — about 20× larger. Re-derive before citing any figure. | MEASURED | R1-8 |
| **M2** | **The manuscript states a falsehood:** *"The priors … were initialized with prior mu=0 and prior sigma=0.1. **This initialization is consistent with the observed weight distributions of the corresponding pretrained layers.**"* It is not (σ=0.1 vs an actual 0.031). R1-8 asked for justification and **the justification given is factually incorrect.** Must be withdrawn regardless of everything else. | VERIFIED | R1-8 |
| **M3** | **Conclusion (c) contradicts the paper's own Table 2.** It claims CLAHE "can benefit **both** Bayesian and non-Bayesian models," but Table 2 shows CLAHE *degraded* the partial-Bayesian model (0.9473 → 0.9314) — and the Discussion says so explicitly. **A re-reviewer will catch this.** | VERIFIED | — |
| **M4** | Conclusion says **"interoperability"** — should be **interpretability**. A substantive error, not a typo. | VERIFIED | R2-m2 |
| **M5** | Keywords read **"medical M image classification"**. | VERIFIED | R2-m2 |
| **M6** | **Funding contradiction** ("no external funding" *and* "financial support was received"). **Not present in the preprint PDF** (which has only Acknowledgments) — it lives in the **Frontiers-formatted submission**, and must be fixed there. | FLAGGED | R1-11 |
| **M7** | Fig 1(b) "Imaged processed by CLAHE" → "Image processed by". Fig 3 caption "integreted" → "integrated". | VERIFIED | R1-11, R2-m2 |
| **M8** | "publically" → publicly; "full-bayesian" → fully Bayesian; "out-performs" → outperforms; Abstract "classification improve performance" → "…to improve performance". | VERIFIED | R2-m2 |
| **M9** | **The "five-level ladder" is really two rungs.** Mode 1 ≈ 4k probabilistic params; modes 2/3/4 all ≈ 23M, differing by **<1%**. There is a 4,000× gap between rung 1 and rung 2 and then three rungs stacked on top of each other. **It cannot answer "how much Bayesian coverage is needed."** R2 asked for *depth-ordered* intermediates precisely because they interpolate. | MEASURED | R2-3 |
| **M10** | The manuscript claims *"the degree of Bayesian parameterization was varied while all other model components were held constant."* **Per-mode BO violates this** (different hyperparameters *and* different search seeds per mode). Either match the hyperparameters or drop the claim. | VERIFIED | R1-3, R2-3 |

---

## C. Statistical & methodological issues

| ID | Finding | Status | Reviewer pt |
|---|---|---|---|
| **St1** | ⭐ **The "bootstrap substitutes for seeds" argument is unsound, and must not be used.** The paired bootstrap's estimand is Δ(θ̂₀, θ̂₁) — the gap between *two specific checkpoints* over the patient population. But **every claim in the paper is about a *mode*** (a training procedure), whose estimand is E_seed[Δ], with Var = Var_test + Var_train. The bootstrap estimates Var_test **only**, and the two components are orthogonal — no amount of resampling the test set reveals training variance. Nominal 95% intervals would have ~83% coverage if seed SD is comparable to test SE (~0.9pp here; published CXR ResNet seed SDs are 0.5–1.5pp). **And the conclusion is now a *negative result about mode 4*, which cannot rest on one training run.** Multi-seed is no longer deferrable. | FLAGGED | R2-4 |
| **St2** | **No multiplicity control**, under a stated decision rule ("claim it if the interval excludes zero") that demands one. ~10 configs × ~11 metrics + CLAHE contrasts + prior sweep ⇒ 100+ intervals ⇒ ~5 spurious "findings" at α=0.05. Pre-register one primary endpoint; label the rest exploratory. | FLAGGED | R1-5, R2-4 |
| **St3** | **ECE with 15 equal-width bins on 624 samples at ~95% accuracy is close to meaningless** — nearly all mass lands in the top 1–2 bins, and `m_ece` skips empty bins, so the estimate is dominated by one bin, badly biased and high-variance. And we then **bootstrap it and compare it across ten models.** Use adaptive/equal-mass binning; report bin counts. | FLAGGED | R2-2 |
| **St4** | **MC sampling error is not propagated.** The bootstrap conditions on the realised `mean_probs` from T=50 passes. Negligible for accuracy; **not** for ECE, NLL, or BALD (a difference of two entropy estimates, biased at finite T). | FLAGGED | R2-2 |
| **St5** | ⭐ **No cheap-UQ baseline — the biggest hole in the paper, and neither reviewer caught it.** The entire clinical argument is calibration + epistemic uncertainty for triage. The standard near-free competitors are **temperature scaling** (Guo 2017 — which we now cite!), **MC dropout**, and **deep ensembles**. If a temperature-scaled deterministic ResNet-50 matches mode 1's ECE — entirely possible on a binary task at ~95% accuracy — **partial Bayesianization buys nothing on calibration and the clinical argument collapses.** Temperature scaling costs one scalar fit and ~zero compute. **Add it as a baseline column.** | FLAGGED | — |
| **St6** | **"Cost" is in the research question but never measured.** The Abstract asks about computational cost; the code records training `seconds` and nothing else — no inference latency, FLOPs, or memory. Inference cost is the *entire* practical argument for partial over full Bayesianization (50 passes × 23M sampled weights vs 50 × 4k), and **it is the one axis where mode 1 wins unambiguously regardless of how accuracy shakes out.** | FLAGGED | — |
| **St7** | **Dataset scope.** Kermany is **pediatric (ages 1–5), single-centre (Guangzhou)**, and its official 624-image test split is small with documented label-quality issues. Neither reviewer raised it. One sentence in Limitations — it is the concrete reason the claim must stay narrow. | FLAGGED | R1-3, R2-6 |
| **St8** | **The frequentist baseline is plausibly under-tuned — biasing *toward* our own original headline.** `kl_portion` was a dead search dimension **for mode 0 only** (C5), so at a fixed 20-iteration budget the baseline's search over its 3 live dimensions was less efficient than the Bayesian modes' search over 4. Compounding it: `val_iter = 1 if not bayesian else 4`, so the scoring criterion is estimated differently for the baseline than for its competitors. **Re-run mode 0's search over 3 dimensions and report the result honestly.** | FLAGGED | R2-4 |

---

## D. Hypotheses proposed and RETRACTED — recorded so they are not resurrected

Four of five proposed mechanisms were wrong. Each died on contact with an experiment.

| ID | Claim | Why it died |
|---|---|---|
| **R1** | "The KL drags 23M pretrained weights toward zero" | `last_layer_only=True` — the KL **never touched them** (C3) |
| **R2** | "Weight noise destroys transfer learning (SNR 1:60)" | corr(sampled, pretrained) = **0.30**, not ~0. And **mode 1 is the *most* corrupted per weight (corr 0.126) yet trains fine.** Per-weight SNR is not the discriminator. *(The 1:60 figure came from the manuscript's own erroneous 0.0016 — see M1.)* |
| **R3** | "The data is 0.005% of the loss, so the model cannot learn" | **Adam is scale-invariant per parameter.** The conv layers receive only the NLL gradient (the KL is last-layer-only), which Adam rescales to a full step regardless of loss magnitude. **Loss magnitude ≠ gradient influence.** |
| **R4** | "Bayesian BatchNorm (σ=1.0 on γ) is the cause" | **Mode 3 has *deterministic* BN and fails identically.** It is the *running statistics*, not Bayesian γ. |
| **R5** | "BatchNorm is the **whole** mechanism" | **GroupNorm control failed** (`gn_mode3` = 0.500). It is **~71%**, not 100% — a real ~0.12 penalty for a Bayesian backbone remains after inference is corrected. *(But the control is confounded: BN→GN costs 0.225 on mode 0 alone.)* |

**Methodological lesson, recorded deliberately:** every one of these was stated confidently before being
measured. The surviving finding (C7) is trustworthy *because* it was tested rather than argued.

---

## E. Bugs in the diagnostic harness itself — cautions for anyone re-running it

These were introduced *during* the audit and produced false readings before being caught. They are
listed because each one is an easy trap to fall back into.

| ID | Bug | Effect |
|---|---|---|
| **H1** | **AMP (`GradScaler`) with a loss of ~11,000** → gradient overflow → **optimizer steps silently skipped** → the model never trained. Every `val_acc = 0.5` in that run was an artifact of the harness, not the model. | Fabricated a failure |
| **H2** | Val indices were **sorted** (ImageFolder orders by class) + `batch_size=50` ⇒ **batch 1 all-normal, batch 2 all-pneumonia.** The BN=batch diagnostic normalised on single-class statistics. | Made the key diagnostic meaningless |
| **H3** | **Weighted sampler dropped** ⇒ trained on ~74% pneumonia, validated on 50/50. | Degenerate one-class predictions read as "chance" |
| **H4** | **Hardcoded verdict strings that never read the data** — printed *"corr ≈ 0, transfer learning destroyed"* while the computed value on screen was 0.57 (later 0.30). | Laundered a false conclusion, twice |
| **H5** | `set_posterior_sigma` used **`std(γ)` for BatchNorm** — the channel-to-channel spread (~0.5), not uncertainty about each γ (valued ~1.0). | Put σ=0.5 noise on a parameter of magnitude 1.0 |
| **H6** | The verdict cell compared arms on **BN=running** — the floor, pinned at 0.500 for every arm — and printed **"NO EFFECT"** when the true effect was **+0.30**. | Hid the main result |
| **H7** | Arbitrary threshold (`> ceiling − 0.06`) printed **"Partial recovery"** at 0.800 vs a cutoff of 0.803. | Mislabelled a confirmation |

---

## F. Open questions

| ID | Question | Cost |
|---|---|---|
| **O1** | Does per-sample BN close the last 0.06 (0.800 → 0.863) with more calibration data? Sweep `calib_batches ∈ {1,2,4,8}`, `T ∈ {8,16,50}`. Also fixes the *cost* of the fix — *"BN recalibration needs only ~256 images per weight sample"* is what makes it adoptable. | ~30 min |
| **O2** | A **valid** GroupNorm control — requires GN trained to parity with BN on mode 0 first (full data, longer schedule). **Skipped by decision; stated as a limitation.** | high |
| **O3** | Does the collapse scale **monotonically with Bayesian *conv* coverage** (modes 1 → 2 → 3 → 4)? That curve, with mode 1 flat and immune, is the figure that carries the paper — and it is exactly the "convergence diagnostic" R2 asked for in major #3. | moderate |
| **O4** | Does `kl_portion` affect **clean** (BN-corrected) accuracy at all, now that μ-anchoring is the only thing it controls? (C18 shows it does nothing to σ.) | moderate |
| **O5** | Depth-ordered coverage variants, `to_bnn_last_k_blocks(k)`, k ∈ {1,2} — the only thing that makes "five-level ladder" honest (M9) and that actually answers R2-3. | 2–4 runs |
| **O6** | Does temperature-scaled mode 0 match mode 1's ECE? (St5.) **If yes, the clinical argument collapses** — and a reviewer *will* ask. | ~free |

---

## Coverage check — every reviewer point still maps somewhere

| Reviewer point | Where it now lives |
|---|---|
| R1-1 novelty vs Prabhudesai | `02_Revised_Sections.md` §Related Work — **unaffected by the audit, stands as drafted** |
| R1-2 CLAHE asymmetry | M3 + paired bootstrap; likely not significant — withdraw the mechanism |
| R1-3 one dataset/architecture | Deferred + rescoped; St7 sharpens the limitation |
| R1-4/5/6/10 statistics | Bootstrap machinery stands; **St1 kills the seed-substitution argument** — run seeds |
| R1-7 KL comparability | C3, C4, C5 — answer rewritten from source |
| R1-8 prior justification | C1, M1, M2 — **concede; the manuscript's justification is factually false** |
| R1-9 augmentations | Already fixed (RandomPerspective removed); justification table drafted |
| R1-11 typos / funding | M4–M7 |
| R1-12 code sharing | **Repo is PRIVATE** (unauthenticated fetch returns 404; the notebooks need a `GH_TOKEN` to pull `model_fcns.py`). The commitment is not yet met, and several revision docs argue from "the code is public". Make it public before resubmission, but **revoke the Kaggle API key committed in `code_select_resnet.ipynb` first** -- it is in git history, so going public exposes it permanently. C19 doc drift already fixed |
| R2-1 32-image val set | Val set rebuilt (100, balanced); **but C6 means it was scored on a broken metric anyway**; C11/C13 |
| R2-2 UQ insufficient | Full-test-set machinery stands; St3, St4, C14 to fix |
| R2-3 full BNN disadvantaged | ⭐ **C6, C7 — answered mechanistically. This is the paper.** M9 (ladder) + O5 (depth-ordered) still owed |
| R2-4 seeds / CIs | **St1 — un-defer the seeds.** C12, St8 |
| R2-5 clinical metrics | Implemented; C16 (thresholds) and C14 (BALD) to fix |
| R2-6 claim too broad | Rescoped; St7 |
| R2-7 last-layer Laplace | Cited in Related Work — **stands** |
| R2-m1 shorten intro | Drafted |
| R2-m2 typos | M4–M8 |
