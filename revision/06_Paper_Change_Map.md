# Paper Change Map — where to change what, in the manuscript

**Manuscript 1876601 · "Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing
Accuracy and Uncertainty"** · keyed to the preprint PDF (`BayesianFrontier.pdf`) margin line numbers.
Written 2026-07-11. Cross-references: findings register (`05_FINDINGS_REGISTER.md`), plan
(`04_PLAN.md`), drafted replacement text (`02_Revised_Sections.md` — **note its banner is one
generation stale**: it frames the fix as prior misspecification; the sections marked ✂ below need the
BatchNorm framing instead).

**Legend:** ✂ rewrite · ± edit in place · ✚ add new · ✖ delete · ⏳ blocked on re-run (E1–E7)

---

## Title page

| where | change |
|---|---|
| **Title** | ✂ Current title promises the withdrawn result ("Partial Bayesian … Balancing Accuracy and Uncertainty" reads as an endorsement of the partial model). Retitle around the finding, e.g. *"BatchNorm Invalidates Naive Inference in Bayesian Convolutional Networks: a Diagnosis, Decomposition, and Fix on Chest X-Ray Classification"* (final wording after E3/E4). |
| **Keywords (line 16)** | ± Add "Batch Normalization", "variational inference". If the Frontiers-formatted version reads "medical M image classification", fix it (M5 — not present in this preprint). |

## Abstract (lines 3–15)

| lines | change |
|---|---|
| 11–12: "The partial-Bayesian model demonstrated better classification performance relative to both the non-Bayesian and fully Bayesian models." | ✖ **Withdrawn headline.** Replace with the decomposition finding: most of the apparent penalty for Bayesianizing the backbone is an inference artifact (BatchNorm running statistics are a function of the weights; no stored value is correct under a weight posterior); we quantify the artifact (~71%) vs the real penalty (~29%) and give a corrected inference procedure. ⏳ final numbers from E3/E4. |
| 12–14: "These results suggest that selectively incorporating Bayesian layers can improve predictive performance…" | ✂ Rescope: last-layer Bayesianization is *immune by construction* to the artifact, which is why it *appears* to dominate; the true margin is small. Headline-agnostic on the ordering until E3. |

## 1 Introduction (lines 17–130)

| where | change |
|---|---|
| §1.1 (lines ~50–91, Bayes' theorem, Eq 1–2) | ✖ Cut to a short cited paragraph (R2-m1). Space goes to Related Work + the inference question. |
| §1.2–1.3 | ± Keep the shortened gap statement but re-point it: the gap is not "no comparison across integration levels" (that framing over-promises, see M9) — it is that comparisons of Bayesian coverage are confounded by inference procedure in BatchNorm architectures. |
| End of Introduction | ✚ Contribution list rewritten: (1) diagnosis + mechanism, (2) measured decomposition artifact/real, (3) corrected inference procedure (per-sample BN statistics) with cost, (4) corrected comparison across coverage levels. |
| after Introduction | ✚ **Related Work** subsection as drafted in `02_Revised_Sections.md` (Prabhudesai et al.; last-layer Laplace: Kristiadi 2020, Daxberger 2021; Yu & Wang 2025) — this part of 02 stands as written (R1-1, R2-7). Add: Kristiadi et al. now cuts *our* way — last-layer is provably sufficient for calibration, and we explain why it also *appears* to dominate empirically. |

## 2 Material and Methods

| where | change |
|---|---|
| §2.1 Dataset (lines 133–142) | ± Add one sentence: Kermany is pediatric (1–5 yrs), single-centre, 624-image test split with documented label-quality issues (St7). Grounds the narrow claim scope. |
| §2.2 CLAHE (lines 143–152) | ± Keep. |
| §2.3 Model Structures (lines 153–172) | ✂ Replace the three-model description with the five coverage modes **and be honest about the ladder** (M9): by parameter count it is two rungs (mode 1 ≈ 4k; modes 2/3/4 ≈ 23M ± <1%), so it **cannot answer "how much Bayesian coverage is needed"** — say so. **Depth-ordered variants will NOT be added** (author decision); the axis is defended on the grounds that the decisive contrast for the BatchNorm finding is stochastic-vs-deterministic *backbone*, which layer-type coverage captures exactly. Also strike the claim that "all other model components were held constant" — per-mode BO with per-mode search seeds made it false (M10). |
| §2.3, **lines 163–166**: "The priors … were initialized with prior mu=0 and prior sigma=0.1. This initialization is consistent with the observed weight distributions of the corresponding pretrained layers." | ✖ **Factually false — must go regardless of everything else** (M2). Pooled pretrained conv-weight sd ≈ 0.031, not 0.1; and the 0.0016 figure elsewhere quoted is also wrong (M1). Replace with the new §on prior *and posterior* specification: pretrained-anchored prior mean, per-layer empirical prior σ, and **explicit posterior initialization** (`set_posterior_sigma`, now in the released code) — including the disclosure that in the submitted version the posterior scale was silently tied to the construction placeholder (C1), making the planned prior sweep a no-op (C2). |
| §2.3.1 Loss (lines 173–187, Eq 3–6) | ✂ Rewrite as a single objective: Eq 5's KLDivLoss with a one-hot target is algebraically NLL, so the deterministic model trains on plain NLL and λ is inert for it (C5); the Bayesian KL is now full-network, mean-reduced (was: one layer, unnormalized sum — C3/C4; the objective as submitted was not an ELBO). State both corrections plainly. |
| §2.3.2 Bayesian Hyperparameter Optimization (lines 188–198) | ✂ Numbers in the text (90/10 splits, 10 epochs, 3 splits, 25 iterations) do not match the released code (20 epochs, 4 splits, 20 iterations) — reconcile to whatever E2 actually runs. Call it **repeated random-subsampling (Monte Carlo) validation**, never "k-fold" (C11). Describe the E2 protocol: one search seed for all modes (C12), seeded splits (C11), scoring on a held-out fold not used for early stopping (C13); kl_portion dropped for mode 0 (inert, C5/St8) and re-ranged log-uniform for modes 1–4. |
| §2.3/2.4 boundary | ✚ **NEW SUBSECTION — the paper's core: "Inference under a stochastic backbone."** BatchNorm running statistics are a function of the weights; under a weight posterior the stored statistics describe no realizable network; training hides this (per-batch normalization) and standard `model.eval()` inference collapses to a confident single-class predictor. No stored statistic can repair it (recalibration estimates the mixture's statistics; each MC draw needs its own). Corrected procedure: freeze draw → recalibrate BN (~calib_batches) → predict → repeat → average. Cost: one calibration pass per MC sample. ⏳ calibration-budget numbers from E1. |
| §2.4 Integrated Gradients (lines 199–205) | ± Keep. |
| §2 (evaluation description, lines 166–170) | ✂ "During validation and testing, Bayesian models generated multiple stochastic forward passes … averaging across these samples" — must now describe per-sample-BN MC inference (validate/mc_predict as released), and disclose that checkpoint selection and BO in the submitted version scored modes 2/3/4 on the broken path (C6). |

## 3 Results

| where | change |
|---|---|
| §3.1 (lines 207–217, Table 2) | ✂ **Entire section rebuilt from E3** (⏳). Line 207 "trained for 50 epochs" also contradicts the code's 100 (C19). The submitted Table 2 numbers for modes with stochastic backbones (e.g. full-Bayesian max acc 0.7101/F1 0.7842) are BatchNorm-floor artifacts and cannot be reprinted as measurements. |
| §3.1 | ✚ **The central figure (E4):** per Bayesian mode, accuracy under (a) stored BN statistics vs (b) per-sample statistics, against mode-0 reference — the visual decomposition of artifact vs real penalty. |
| §3.1 | ✚ Multi-seed results (E5, 3 seeds × modes 0/1/4) with mean ± sd; bootstrap 95% CIs on all metrics; paired bootstrap for between-model differences (R1-4/5/6/10, R2-4). Pre-register one primary endpoint; label the rest exploratory (St2). |
| §3.2 IG (lines 219–233) | ± Keep, re-run figures on corrected models (⏳). The claim that the full-Bayesian model's attributions are diffuse (line 663 area) must be re-checked — it was computed on a collapsed model. |
| **Table 1** (BO results) | ✂ Replace with E2 results. The submitted values (e.g. mode-4 lr=0.0917/Adagrad; mode-0 kl_portion=0.45) are artifacts of a flat search landscape (C6) and an inert dimension (C5). The "** the F1 … fluctuates at around [0.6, 0.7]" footnote describes the BN floor. |
| **Table 3** (two-image, 1000-pass UQ) | ✖ Delete (R2-2). Replaced by full-test-set calibration/UQ: ECE (equal-mass bins, not 15 equal-width — St3), Brier, NLL, reliability diagrams, entropy/BALD stratified by correctness (E7). BALD for mode 0 is 0 by construction (C14) — use max-prob confidence for its deferral curve. ✚ Add temperature-scaled mode 0 as a cheap-UQ baseline column (St5) ⏳. |

## 4 Discussion

| where | change |
|---|---|
| §4.1 (lines 234–254) | ✂ Lead with the confound, not the ranking. Lines 248–254 ("full-Bayesian … suffers from optimization challenges … 23M parameters introduce substantial uncertainty") — ✖ this explanation is wrong and is replaced by the measured mechanism. "Produced consistent predictions across Monte Carlo samples" (line 244) was the *symptom* of the collapse (confident single-class prediction), not evidence of learning. |
| §4.2 CLAHE (lines 257–270) | ✂ The asymmetry narrative (helps non-Bayesian, hurts partial) was never tested against noise; re-run under corrected inference (⏳ E3) and report the paired-bootstrap interval; withdraw the mechanistic story if (as expected) it does not survive (R1-2). The "CLAHE reduces prediction variance" claim rests on Table S1 from collapsed models — re-derive or drop. |
| §4.3 Limitations (lines 273+) | ✂ First limitation ("may reflect incomplete convergence") is now known to be false — replace with the measured mechanism. ✚ Add: GroupNorm control not run and why it is confounded (BN→GN costs 0.225 on mode 0 alone — O2); single pediatric single-centre dataset (St7); coverage varied by layer type, not depth (M9), unless E8 runs; mean-field VI only; MC sampling error not propagated into ECE/BALD intervals (St4); inference cost of the fix (one calibration pass per sample) with measured numbers (E1/St6). |

## 5 Conclusion (lines 296–311)

| where | change |
|---|---|
| lines 301–304: "partial-Bayesian models achieved superior performance compared to both non-Bayesian and fully Bayesian counterparts when trained under identical conditions" | ✖ Withdraw — both halves: the superiority claim (BatchNorm artifact) *and* "identical conditions" (per-mode BO with per-mode search seeds, different effective search dimensionality, different early-stop lengths — M10, C12, C17, St8). |
| lines 305–307: CLAHE "improved model performance in non-Bayesian models and prediction stability in Bayesian models" | ✖ **Strike regardless of E3.** This is Conclusion (c), and it **contradicts the paper's own Table 2** — CLAHE *degraded* the partial-Bayesian model (0.9473 → 0.9314) — and its own Discussion, which says so explicitly. A re-reviewer will catch it. It does not survive under any experimental outcome (M3). The stability half separately rests on Table S1 from collapsed models. |
| lines 308–311: "general framework … partial-Bayesian models as a practical and effective implementation" | ✂ Replace with the corrected contribution: the artifact/decomposition/fix, its architecture-generality (any BatchNorm backbone), and honest scope (single binary pediatric task). |
| whole section | ± If the Frontiers-formatted version says "interoperability", correct to "interpretability" (M4 — this preprint already reads "interpretability", line 300). |

## Figures, funding, back matter

| where | change |
|---|---|
| Figure 2 caption (line 1058) | ± "(b) Imaged processed by CLAHE" → "Image processed by CLAHE" (M7). |
| Figure 3 caption (line 1070) | ± "integreted" → "integrated" (M7). Re-generate from corrected models ⏳. |
| Figure 1 | ± Update to the final mode set (five levels; E8 variants if run). |
| Funding | ± The contradiction ("no external funding" **and** "financial support was received") is **not in this preprint** — it lives in the **Frontiers-formatted submission**, and must be reconciled there to a single accurate declaration (M6, R1-11). |
| Prose throughout | ± "full-Bayesian" → "fully Bayesian"; "publically" → "publicly"; "out-performs" → "outperforms"; Abstract "classification improve performance" → "classification **to** improve performance" (M8, R2-m2). |
| Back matter | ✚ **Code Availability** statement: https://github.com/wyc79/BayesianNeuralNetworkBenchmark (R1-12). |

---

## Cross-cutting: two things the paper promises and never delivers

| what | where | action |
|---|---|---|
| **Computational cost** | The Abstract poses the accuracy-vs-cost question, and **no cost is ever measured** — the code records training `seconds` and nothing else (no inference latency, FLOPs, or memory). | ✚ Measure inference cost, or drop the claim from the Abstract. **Measure it:** inference cost is the entire practical argument for partial over full Bayesianization (50 passes × ~4k sampled weights vs 50 × 23M, and the corrected procedure adds a calibration pass per sample for the latter) — and it is the one axis where mode 1 wins unambiguously *regardless of how accuracy shakes out* (St6). |
| **Operating-point selection** | §2/§4 promise operating characteristics under an asymmetric clinical loss; the code hardcoded `threshold=0.5`. | ✚ Report the threshold sweep. The promise as submitted was false (C16, R2-5). |

---

## Status of the code (as of 2026-07-11)

The defects below are **fixed and regression-tested** in `codes/model_fcns.py` — the paper text must now be
brought into line with the code, not the other way round. Tests: `codes/test_model_fcns.py`, 17/17 passing;
the six new tests were confirmed to fail against the pre-fix code.

| finding | fix | test |
|---|---|---|
| C1/C2 posterior σ never initialised (prior sweep was a no-op) | `set_posterior_sigma`, called last in `build_net`; `posterior_init_scale` / `bn_posterior_sigma` kwargs | `t_posterior_sigma_init` |
| C3/C4 KL was one layer, unnormalised (~4000× oversized) | full-network **mean** reduction | `t_kl_full_scope_mean` |
| C5 `kl_portion` inert for mode 0 | vacuous deterministic KL branch deleted; λ dropped from mode 0's search space | `t_mode0_loss_is_pure_nll` |
| ⭐ C6/C7 BatchNorm invalid under a weight posterior | per-sample BN in **both** `mc_predict` and `validate` (freeze draw → recalibrate → evaluate → restore) | `t_mc_predict_per_sample_bn`, `t_validate_per_sample_bn` |
| C10 BN `prior_mu = 1.25` unexplained | `bn_prior_mu` kwarg, **default 1.0** (γ initialises at 1.0); pass 1.25 to reproduce submitted runs | `t_bn_prior_mu` |
| C11 unseeded search splits | `seeded_split`, seeded per fold — every candidate scored on the same data | `t_seeded_split` |
| C12 per-mode search seed | one seed for all modes | — |
| C13 BO scored on the early-stopping split | `fold_split` — three disjoint parts per fold; the selected checkpoint is scored on a fold nothing optimised against | `t_fold_split_three_way` |
| C19 doc/code drift | README corrected (100 epochs not 50; Monte Carlo CV not k-fold) | — |

**Author decision on E2 (the BO re-run): matched hyperparameters.** Run BO **once** (modes 0 and 3), fix
optimizer / batch / learning rate across all modes, and sweep only `kl_portion` per mode (1-D, cheap).
This is cheaper than five searches, removes the search-luck confound entirely, and is **the only option
consistent with the manuscript's own claim** that "the degree of Bayesian parameterization was varied while
all other model components were held constant" — per-mode BO makes that sentence false (M10). §2.3.2 must
describe this protocol.

### ⚠️ NOT fixed in code — do not assume these are done

| finding | status | who owns it |
|---|---|---|
| ~~**C13** BO score on the same split used for early stopping~~ | ✅ **FIXED.** `fold_split` gives each fold three disjoint parts (train / early-stop / score); the selected checkpoint is scored on the fold nothing optimised against. Test: `t_fold_split_three_way`. | done |
| **C14** BALD ≡ 0 for mode 0 by construction, so epistemic-uncertainty comparisons against it are rigged | Behaviour is *correct* (a deterministic model has no epistemic uncertainty); the **analysis** must use max-probability confidence for mode 0's deferral curve | **Analysis — E7.** |
| **C15** checkpoint criterion ≠ evaluation criterion (`validate` averages per-pass NLL; the test computes NLL *of* the MC-averaged predictive — by Jensen the former is larger) | **OPEN.** We select checkpoints on a criterion we never report. | **Code or text — decide.** |
| **C16** `summarize_predictions(threshold=0.5)` while the paper promises operating-point selection | Parameterised, but nothing sweeps it | **Analysis — E7.** |
| **C17** "identical training budget" is false (plateau + divergence stops ⇒ different lengths; the divergence guard preferentially killed the fully Bayesian model) | **OPEN as a claim.** | **Text — strike the claim (§2.3, §3.1).** |
| **St2** no multiplicity control over 100+ intervals | **OPEN.** | **Analysis — pre-specify one primary endpoint.** |
| **St3–St6** ECE binning; MC error not propagated; no cheap-UQ baseline; cost never measured | **OPEN.** | **Analysis — E7 + a cost measurement.** |
| **Depth-ordered coverage variants** (R2-3's explicit ask) | **WILL NOT DO — author decision.** | **Text.** Handled as a stated limitation (§2.3, §4.3), not a defended equivalence. The disclosure is M9: by parameter count the ladder is two rungs (~4k vs ~23M ± <1%) and cannot answer "how much Bayesian coverage is needed" — but that is no longer the paper's question, since the decisive contrast for the BatchNorm finding is *stochastic backbone vs deterministic backbone*, which the layer-type axis captures exactly. |

---

## Writing order

1. **Now (no experiments needed):** Title · Related Work · §2.1 dataset scope · §2.2 augmentation ·
   §2.3 prior **and posterior** specification (incl. striking the false sentence and the 0.001591 error) ·
   §2.3.1 loss · §2.3.2 search protocol · **§2.4 the new inference subsection — this is the paper** ·
   §4.3 Limitations · Conclusion strikes · all typos, captions, funding, code availability.
2. **Email the editor.** Do not bury a withdrawal of the central claim inside a response letter.
3. **After E1–E4:** Abstract · Introduction contributions · §3 Results · Tables 1–2 · **the central
   figure** · §4.1–4.2 · the new Conclusion.
4. **After E5–E7:** seed SDs · calibration/UQ/clinical results · deferral curve · temperature-scaling column.

> **Nothing in step 3 or 4 may be drafted from the old numbers.** Every ⏳ in this document marks a place
> where writing ahead of the measurement is exactly what produced the paper we are now withdrawing.