# Manuscript 1876601 — Reviewer Traceability Matrix

> # ⛔ SUPERSEDED — do not draft from this file
>
> **This banner is itself one generation out of date, and so is much of the matrix below.** It names
> *posterior initialisation* as "the real mechanism." **It is not.** Posterior initialisation was a real
> defect, but the cause of the fully Bayesian collapse is **BatchNorm**: its running statistics are a
> function of the weights, and under a weight posterior no stored value is correct. Measured (mode 3, 3
> seeds, same weights): **0.500** stored / **0.863** batch / **0.800** per-sample.
>
> **Current sources of truth:**
> - **`05_FINDINGS_REGISTER.md`** — the canonical list of everything found.
> - **`01_Response_to_Reviewers.md`** — the point-by-point response (rewritten 2026-07-11).
> - **`06_Paper_Change_Map.md`** — where to change what in the manuscript.
>
> **Specific rows below that are FALSE and must not be used:**
> 1. **R1-8 / S-2: "the KL term pulled all ~23M pretrained weights toward zero."** Retracted —
>    `loss_fcn_train` used `last_layer_only=True`; the KL never touched those weights. It also cites the
>    conv weight sd as ≈0.0016, which is wrong by ~20× (the real value is ≈0.031).
> 2. **R2-1: "hyperparameter selection uses k-fold cross-validation."** False — `select_hyper` does
>    repeated random 90/10 subsampling (Monte Carlo CV).
> 3. **R2-3: "the collapse is attributable to the misspecified prior"** and the prior-σ sweep listed as
>    ✔ done. The sweep was a **no-op** (eight priors → one posterior), and the collapse is BatchNorm.
> 4. **R2-4 / Open decisions: the bootstrap-substitutes-for-seeds argument.** Withdrawn as unsound — the
>    bootstrap estimates test-set variance only, and the two components are orthogonal. **Multi-seed is
>    now committed.**
>
> The reviewer→section mapping is still useful; **every mechanism and status claim in it is not.**

**Paper:** Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing Accuracy and Uncertainty
**Journal:** Frontiers in Artificial Intelligence — Medicine and Public Health
**Decision:** Major Revision (both reviewers)
**Status of this matrix:** built 2026-07-11, prior to final results landing.

Every reviewer point is accounted for. Nothing is silently dropped. Status values are:

- **ADDRESSED** — the revised pipeline/text fully answers the point.
- **PARTIAL** — substantively improved, but the reviewer's literal ask is not fully met; the response letter must argue the gap.
- **DEFERRED** — explicitly acknowledged as a limitation and moved to Discussion/Future Work, with reasoning.
- **PENDING** — resolved in principle by the new pipeline, but requires the final numbers to state.

---

## Model naming change (affects every table and claim)

The revision replaces the three-model design with a five-level Bayesian integration ladder already implemented in `codes/model_fcns.py` (`build_net(bayesian=…)`):

| Mode | Bayesian components | Deterministic components | Old paper's name |
|---|---|---|---|
| 0 | none | everything | non-Bayesian |
| 1 | classifier head (final FC) | Conv, BatchNorm | partial-Bayesian |
| 2 | Conv layers | Linear, BatchNorm | *(new)* |
| 3 | Conv + Linear | BatchNorm | *(new)* |
| 4 | Conv + Linear + BatchNorm | — | full-Bayesian |

Each mode is run with and without CLAHE → a 5 × 2 grid, replacing the old 3 × 2 grid.

---

## Reviewer 1

| # | Comment (abridged) | Status | How it is addressed | Evidence source |
|---|---|---|---|---|
| **R1-1** | Novelty claim not new; differentiate from Prabhudesai et al. (2023) | **ADDRESSED** | New Related Work subsection. Prabhudesai studies *segmentation* (U-Net/BraTS), selects *one* layer by sensitivity analysis, and optimises *UQ fidelity to a full BNN*. They explicitly argue last-layer-only is **not** best. We study *classification*, sweep the *full depth of Bayesian coverage* (modes 0–4), and optimise *accuracy + calibration + cost*. The overlap is the slogan, not the question. | `revision/02_Revised_Sections.md` §Related Work |
| **R1-2** | Show *why* CLAHE helps non-Bayesian but not partial-Bayesian | **PENDING** | The original claim rests on an untested 0.9473 → 0.9314 difference. The new paired-bootstrap machinery (`paired_bootstrap_diff`) can test whether the CLAHE × mode interaction is real at all. **The honest likely answer is that it is not significant** and the original asymmetry was noise. Section rewritten to report the interaction with CIs rather than narrate it. | `summarize_predictions`, `test_res_uq.txt` |
| **R1-3** | One dataset + one architecture is not a "systematic" study | **DEFERRED + RESCOPED** | We do **not** add a dataset. Instead the gap statement is rewritten: "systematic" now means *systematic across Bayesian integration levels*, which is the axis we actually vary (5 levels × CLAHE × prior specification). The broad "biomedical image classification" claim is removed. Multi-dataset / multi-architecture validation moved to Future Work with explicit rationale. | §Introduction, §Discussion (Limitations) |
| **R1-4** | Single accuracy/F1 values, no uncertainty or variation | **ADDRESSED** | 2,000-resample percentile bootstrap 95% CIs on every metric (`bootstrap_ci`, n_boot=2000). | `test_res_uq.txt` |
| **R1-5** | No significance tests; is F1 0.9588 vs 0.9442 meaningful on 624 images? | **ADDRESSED** | Paired bootstrap on the difference between each mode and the frequentist baseline, with p-values (`paired_bootstrap_diff`). Paired design correctly conditions on the shared test set. | `test_res_uq.txt` |
| **R1-6** | "Better classification performance" stated as fact without a test | **ADDRESSED** | Every comparative claim is now gated on the paired-bootstrap interval. If the interval crosses zero, the text says so. | §Results, §Abstract |
| **R1-7** | KL loss defined differently for Bayesian vs non-Bayesian, yet both use the same combined loss — are they comparable? | **ADDRESSED (with pushback)** | **The reviewer is right that the two terms are different quantities — but the consequence is the opposite of a confound.** Verified numerically: for a one-hot target, `nn.KLDivLoss(log_softmax(pred), one_hot)` is *identical* to `nn.NLLLoss(pred, y)` (agreement to 1e-12). So the deterministic loss collapses to `(1−λ)·NLL + λ·NLL ≡ NLL`. All modes therefore minimise the **same** data-fit term; the Bayesian modes simply add a weight-space KL — i.e. the standard scaled ELBO. The comparison is fair. Equations rewritten to say this plainly. **Side effect to disclose: `kl_portion` is inert for mode 0**, so its BO search dimension was a no-op there. | `loss_fcn_train`, `codes/model_fcns.py`; §Methods (Loss) |
| **R1-8** | Justify the prior (μ = 0, σ = 0.1) | **ADDRESSED (major change)** | **We concede this and it turned out to matter enormously.** The original prior was `N(0, 0.1)` while the paper itself reports the pretrained conv weights have sd ≈ 0.0016 — a prior ~60× wider than the weight scale, centred at zero, applied to weights initialised from ImageNet. The KL term therefore pulled all ~23M pretrained weights toward zero. The revision replaces this with a **pretrained prior**: prior mean = the ImageNet weight itself (`set_pretrained_prior`), prior σ set **per layer** to the empirical std of that layer's pretrained weights (`set_empirical_prior_sigma`), with `fan_in` and fixed-σ alternatives swept as a sensitivity analysis. | `set_pretrained_prior`, `set_empirical_prior_sigma`, `set_fan_in_prior_sigma`; prior-σ sweep |
| **R1-9** | Justify augmentations; RandomPerspective is not clinically realistic for radiographs | **ADDRESSED** | **Concede and comply — RandomPerspective has been removed.** The revised pipeline (`make_transforms`) uses only augmentations with a radiographic rationale: RandomResizedCrop (scale 0.85–1.0) and RandomAffine (±15°, translate 0.1) for patient positioning/rotation variation; ColorJitter (brightness/contrast 0.2) for exposure and detector-gain variation; GaussianBlur (p=0.25, σ 0.1–0.5) for focal blur/patient motion; AddGaussianNoise (σ=0.03, p=0.3) for quantum/detector noise. Magnitudes were also reduced (affine ±30°→±15°, translate 0.25→0.1). | `make_transforms`, `codes/model_fcns.py`; §Methods |
| **R1-10** | Results thin; add statistical rigour | **ADDRESSED** | Results section expanded from two paragraphs to: performance + bootstrap CIs, paired-bootstrap differences, calibration (ECE/Brier/NLL + reliability diagrams), clinical metrics (confusion matrix, sens/spec/PPV/NPV, AUROC, AUPRC), uncertainty decomposition (predictive entropy / aleatoric / epistemic-BALD) stratified by correct vs incorrect, training curves, and two sensitivity sweeps. | `summarize_predictions` |
| **R1-11** | Typo "integreted" (Fig 3); funding section contradicts itself | **ADDRESSED** | "integreted" → "integrated". Funding statement reconciled to a single truthful statement. **Note:** the funding contradiction is not present in the preprint PDF supplied (which has only an Acknowledgments section) — it lives in the Frontiers-formatted submission. Author must apply the fix there. | §Front matter |
| **R1-12** | Reproducibility — no code shared | **ADDRESSED** | Public repository with Colab badges: `https://github.com/wyc79/BayesianNeuralNetworkBenchmark`. All model/training/eval logic in `model_fcns.py`; three notebooks (hyperparameter search, final training + evaluation, KL sensitivity); unit tests in `test_model_fcns.py`. Add a Code Availability statement. | Repository |

---

## Reviewer 2 — Major

| # | Comment (abridged) | Status | How it is addressed | Evidence source |
|---|---|---|---|---|
| **R2-1** | Validation set of 32 is too small for model selection; several models hit val acc = 1.0. Want sensitivity analysis / repeated splits / CV / bootstrap | **PARTIAL** | Improved on three fronts: (a) the original 16-image val set is returned to train and a **balanced 100-image validation set (50/class)** is resampled from train with a fixed seed, identical across all models; (b) hyperparameter selection uses **k-fold cross-validation** inside the Bayesian optimisation (`select_hyper`, 3–4 folds), not the tiny val set; (c) all *test*-set conclusions carry bootstrap CIs, so model *ranking* no longer rests on the validation set. **Gap to argue:** repeated train–validation splits are still not run. Response letter argues that the CV-based selection plus bootstrapped test inference make the validation set non-load-bearing. | `code_final.ipynb` (`VAL_PER_CLASS=50`), `select_hyper` |
| **R2-2** | UQ evaluated on only 2 images. Want full-test-set ECE, Brier, NLL, reliability diagrams, entropy/predictive variance, stratified correct-vs-incorrect | **ADDRESSED (fully)** | Replaced entirely. `mc_predict` runs 50 stochastic forward passes over **every** test image; `summarize_predictions` reports ECE (15-bin), Brier, NLL, reliability-diagram bins, and a full uncertainty decomposition — predictive entropy (total), expected entropy (aleatoric), mutual information / BALD (epistemic), positive-class variance — each reported **over all / correct / incorrect predictions**. Old Table 3 (two images) is deleted. | `mc_predict`, `summarize_predictions`; `preds_*.npz` |
| **R2-3** | Full BNN may be disadvantaged. Want convergence diagnostics, training/val curves, longer schedules, prior-σ sensitivity, KL annealing, intermediate architectures | **MOSTLY ADDRESSED — one real gap** | ✔ Training/validation curves per epoch (`history_{mode}_{clahe}.json`). ✔ Prior-σ sensitivity sweep (empirical / fan_in / fixed 0.1). ✔ `kl_portion` sensitivity sweep (`code_kl_sensitivity.ipynb`) showing posterior collapse at low KL and divergence at high KL. ✔ **And the mechanistic answer: the full-BNN's original collapse (val loss 69–87) is attributable to the misspecified prior — see R1-8.** ✖ **GAP:** the reviewer asked for *depth-ordered* intermediates ("Bayesian final block, final two blocks, head + penultimate"). Our modes 2/3 are **layer-type** intermediates (conv-only, conv+linear), not depth-ordered. This is a different axis. ✖ KL *annealing* (a schedule on λ) is not implemented — we sweep λ at fixed value instead. Both must be either implemented or explicitly conceded. **See Open Decisions below.** | `history_*.json`, prior-σ sweep, `code_kl_sensitivity.ipynb` |
| **R2-4** | Table 2 single values; no SE/CI/bootstrap/**multiple seeds**. Want mean ± SD across seeds, bootstrap CIs, paired bootstrap for differences | **PARTIAL (seeds DEFERRED)** | ✔ Bootstrap CIs for accuracy, F1, AUROC, AUPRC, sensitivity, specificity. ✔ **Paired** bootstrap intervals with p-values for between-model differences — the reviewer's "ideally" ask. ✖ **Multiple random seeds are DEFERRED.** Argument for the letter: the bootstrap quantifies *test-set sampling* uncertainty, which is the uncertainty that governs whether the reported difference generalises to new patients — the decision-relevant quantity. Seed variance quantifies *training-run* variability, a different question. We therefore (a) report paired bootstrap intervals, (b) **scope every comparative claim so that training-seed variance is not load-bearing** (no claim of the form "mode X beats mode Y" survives unless its paired interval excludes zero), and (c) name multi-seed replication explicitly as a limitation. | `bootstrap_ci`, `paired_bootstrap_diff`; §Discussion (Limitations) |
| **R2-5** | Accuracy + F1 insufficient for a medical task. Want confusion matrices, sensitivity, specificity, ROC-AUC, PR-AUC, PPV, NPV, threshold selection, triage workflow | **ADDRESSED (fully)** | All implemented: `m_sensitivity`, `m_specificity`, `m_ppv`, `m_npv`, `m_auroc`, `m_auprc`, confusion matrix at a configurable threshold. New Results subsection reports all of them with CIs. New Discussion subsection on **threshold selection and uncertainty-gated triage** — using the epistemic (BALD) score to escalate uncertain cases to a clinician — which is what connects the paper to the Medicine and Public Health section. | `summarize_predictions`; §Results, §Discussion |
| **R2-6** | One dataset, binary task; the "biomedical image classification" conclusion is too broad. Yu & Wang (2025) do multiclass | **DEFERRED + RESCOPED** | Same resolution as R1-3. The generalising claim is **struck**. The contribution is restated as a controlled study of the *Bayesian-depth axis* on one task, not a general claim about biomedical imaging. Yu & Wang (2025) cited; multiclass extension named as future work. | §Abstract, §Introduction, §Conclusion |
| **R2-7** | Cite last-layer Laplace approximation (Kristiadi, Hein & Hennig 2020; Daxberger et al. 2021) | **ADDRESSED** | Cited and positioned in Related Work. Our mode 1 is the **variational** analogue of last-layer Laplace; Kristiadi et al.'s "being Bayesian, even just a bit, fixes overconfidence" is in fact *supporting theory* for the partial-Bayesian thesis and strengthens the paper. A head-to-head VI-vs-Laplace comparison is named as future work. | §Related Work |

## Reviewer 2 — Minor

| # | Comment | Status | How it is addressed |
|---|---|---|---|
| **R2-m1** | Introduction has textbook-level Bayes' theorem material; shorten and refocus on the research gap | **ADDRESSED** | Bayes' theorem / prior-posterior exposition (Eqs. 1–2 and surrounding prose) cut to a short paragraph with citations. The Plaquenil-toxicity future-directions section — roughly a page of speculation in a 4,479-word paper — is cut to one short paragraph. Space reallocated to Related Work, calibration results, and limitations. |
| **R2-m2** | Typos and grammar; Fig 2(b) should read "Image processed by CLAHE" | **ADDRESSED** | Full pass. Known list: Fig 1(b) "Imaged processed by" → "Image processed by"; Fig 3 caption "integreted" → "integrated"; Conclusion "interoperability" → **"interpretability"**; keywords "medical M image classification" → "medical image classification"; "publically" → "publicly"; "full-bayesian" → "fully Bayesian"; "out-performs" → "outperforms"; Abstract "classification improve performance" → "classification to improve performance". |

---

## Self-inflicted issues neither reviewer caught (fix before resubmission)

| # | Issue | Why it matters |
|---|---|---|
| **S-1** | **Conclusion (c) contradicts the Results.** The Conclusion states CLAHE "can benefit both Bayesian and non-Bayesian models," but Table 2 shows CLAHE *degraded* the partial-Bayesian model (0.9473 → 0.9314), and the Discussion says so. | A re-reviewer will catch an internal contradiction, and it undermines trust in every other claim. Must be reconciled — most likely by reporting the CLAHE effect with CIs and concluding it is not significant for either mode. |
| **S-2** | **The full-Bayesian result may not survive the prior fix.** Validation loss of 69–87 is a diverged objective, not slow convergence. With the corrected pretrained/empirical prior the full model may perform far better, and "partial beats both" may weaken or invert. | The paper must be drafted **headline-agnostic**. If the finding inverts, that is a *stronger* paper (it directly answers R2-1/R2-3 about a disadvantaged full BNN) — but only if we do not pre-commit to the old story. |
| **S-3** | `kl_portion` is an inert search dimension for mode 0 (see R1-7). | Harmless to results, but must be disclosed rather than discovered by a reader of the released code. |

---

## Open decisions for the author

1. **R2-3 depth-ordered intermediates.** Our 5 modes vary Bayesian coverage by *layer type*, not by *depth*. R2 explicitly asked for "Bayesian final block / final two blocks / head + penultimate." Options:
   (a) Argue the layer-type ladder is the more principled decomposition and answers the spirit of the request — cheapest, but a determined reviewer can say we did not do what was asked.
   (b) Add a `to_bnn_last_k_blocks(net, k)` variant to `model_fcns.py` and run k ∈ {1, 2} — a modest code change, and it fully closes an explicit major-revision request.
   **Recommendation: (b).** It is the smallest amount of new compute that removes a named objection.
2. **KL annealing.** Not implemented; we sweep a fixed λ instead. Either implement a linear/cyclical λ schedule, or state plainly that the λ sweep + corrected prior together address the underlying concern (full-BNN optimisation) that annealing was suggested to fix.
3. **Multi-seed.** Confirmed deferred per author decision. Bootstrap-substitution argument is drafted in the response letter.
