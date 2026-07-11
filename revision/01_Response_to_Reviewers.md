# Response to Reviewers — Manuscript 1876601

**Title:** Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing Accuracy and Uncertainty
**Journal:** Frontiers in Artificial Intelligence — Medicine and Public Health

> # ⛔ DO NOT SEND — MECHANISM CORRECTED
>
> **This letter as originally drafted attributed the fully Bayesian model's failure to the KL term pulling 23M pretrained weights toward zero. That mechanism is FALSE.** `loss_fcn_train` computes the KL with `last_layer_only=True`, so the KL never touched the convolutional weights at all.
>
> The verified mechanism is **posterior initialisation**, not the prior: torchbnn's `reset_parameters` does `weight_log_sigma.fill_(prior_log_sigma)`, and `build_net` constructs every Bayesian layer with a placeholder σ = 0.1 that nothing ever overwrites. See **`03_CRITICAL_code_fix.md`**.
>
> **Every passage below marked ⚠️ contains the superseded mechanism and must be rewritten after the code is fixed and re-run.** Sending this letter as drafted would put a false mechanism in front of an editor next to public code that refutes it.

> **DRAFTING NOTES — REMOVE BEFORE SUBMISSION**
> - Text in `[[double brackets]]` is a placeholder awaiting the final results run.
> - Line/section references marked `§X` must be updated to the final page/line numbers.
> - Every "we now report" statement below must be checked against the final manuscript before submission. Do not submit this letter until the numbers are in.

---

## Cover note to the Editor

> ⚠️ **REWRITE REQUIRED — contains the superseded mechanism.** The concession below is directionally right (the specification was indefensible and the reviewers were right to press it) but the *stated cause* is wrong. Rewrite around the posterior-initialisation mechanism once the diagnostic in `03_CRITICAL_code_fix.md` confirms it. Do not concede a mechanism that has not been instrumented — that is precisely the error being corrected here.

We thank both reviewers for reviews that were unusually specific and, in two cases, more consequential than they may have realised. Acting on Reviewer 1's question about our prior specification (R1-8) and Reviewer 2's suspicion that our fully Bayesian model was disadvantaged (R2-1, R2-3), we re-examined the model and found that these two concerns are the same concern, and that the reviewers were right.

~~Our original prior was `N(0, 0.1)` applied to weights initialised from ImageNet… the KL term actively pulled every pretrained weight toward zero…~~ **[FALSE — struck. The KL was computed `last_layer_only=True` and never touched those weights.]**

**Replacement text, pending diagnostic confirmation:** Our original specification set both the prior *and*, through the library's default, the **initial variational posterior** to σ = 0.1, on backbone weights whose empirical scale is approximately 0.0016. Because `torchbnn` initialises `weight_log_sigma` to `prior_log_sigma`, every Bayesian layer began training sampling roughly sixty times more noise than signal — so the fully Bayesian model's forward pass was, at initialisation, essentially noise, and the transfer learning the model depended on was destroyed at the outset. The damage scales with the number of Bayesianized layers, which is precisely why only the fully Bayesian model collapsed (validation loss 69–87 in the original Table 2 — a diverged objective, not slow convergence, as we had wrongly speculated). We regard this as a general and largely unexamined confound in comparisons reporting that fully Bayesian networks underperform under transfer learning.

The revision therefore rests on a corrected specification: the prior mean for each layer is its pretrained ImageNet weight; the prior standard deviation is set per layer to the empirical standard deviation of that layer's pretrained weights; and — critically — **the variational posterior scale is initialised independently of the prior**, at the scale of each layer's own weights, so that the network begins near the transferred solution and learns how uncertain to be rather than starting from noise. We report a sensitivity sweep over both quantities.

This is a substantial change, and we want to be direct about its consequence: **it changes what the paper can claim.** `[[Insert the honest outcome once results land — whether the partial model remains the best, or whether a correctly specified fully Bayesian model closes the gap.]]` We have rewritten the manuscript so that the contribution is the controlled comparison across Bayesian integration levels and the diagnosis of why the naive fully Bayesian model fails, rather than a pre-committed claim about which level wins.

The revision also: replaces the three-model design with a five-level Bayesian integration ladder; replaces the two-image uncertainty demonstration with full-test-set calibration and uncertainty analysis; adds bootstrap and paired-bootstrap inference to every comparative claim; adds the full set of clinical metrics; and releases all code.

Two of Reviewer 2's requests — multi-seed replication and a second dataset — we have not met, and we say so plainly below rather than obscuring it.

---

# Reviewer 1

### R1-1. Novelty relative to Prabhudesai et al. (2023)

**Comment.** *The novelty claim, that partial-Bayesian models outperform both non-Bayesian and fully Bayesian counterparts may not entirely be new. Prabhudesai et al. (2023) explored similar ideas and reached similar conclusions. The authors should sufficiently differentiate their work from this prior work other than just applying the idea to a specific chest X-ray dataset.*

**Response.** We accept that our original framing did not distinguish the two papers, and we have added a Related Work subsection (§Related Work) that does so on the substance rather than on the dataset.

Prabhudesai et al. address a different question. Their task is brain-tumour **segmentation** with a 7.8M-parameter U-Net on BraTS MRI. Their contribution is a gradient-based sensitivity index that **selects which single layer to Bayesianize**, and their success criterion is **fidelity of the resulting uncertainty to a full BNN's**, measured by a normalised KL divergence on the posterior push-forward. They do not claim a partial model achieves better predictive accuracy than a full BNN; their target is cheap uncertainty approximation. Notably, they explicitly argue that last-layer-only Bayesianization "does not necessarily offer the best uncertainty representation."

Our question is orthogonal: holding architecture, data, and training budget fixed, **how does predictive performance, calibration, and cost vary as a function of how much of the network is made Bayesian?** They optimise *which one layer*; we characterise *how much*. Their objective is UQ fidelity; ours is the accuracy–calibration–cost trade-off. Neither paper answers the other's question, and their finding that last-layer is suboptimal *for UQ fidelity in segmentation* is not in tension with anything we report *for classification accuracy and calibration*.

We have strengthened this distinction structurally rather than only rhetorically: the revision replaces our original three-model design with a **five-level ladder of Bayesian coverage** (none → classifier head → convolutional layers → convolutional + linear → fully Bayesian, each with and without CLAHE). The "spectrum" is now something we measure, not something we assert.

We have also softened the claim itself in response to R1-3 and R2-6; see those items.

---

### R1-2. Why does CLAHE help non-Bayesian but not partial-Bayesian models?

**Comment.** *CLAHE is a widely used and well-established pre-processing technique. The authors should demonstrate why it helps non-Bayesian models but not partial-Bayesian ones.*

**Response.** This question exposed a weakness in our original reporting, and our answer is probably not the one the reviewer expected.

In the original manuscript we narrated an asymmetry (CLAHE improved the non-Bayesian model, 0.9279 → 0.9375; and degraded the partial-Bayesian model, 0.9473 → 0.9314) **without ever testing whether that asymmetry was distinguishable from noise on a 624-image test set.** We should not have offered a mechanism for an effect we had not established.

The revision reports the CLAHE × integration-level interaction with paired bootstrap confidence intervals across all five levels. `[[Report the outcome. If, as we expect, the intervals for the CLAHE effect overlap zero for most or all modes, state that the original asymmetry is not supported and withdraw the mechanistic story. If a real effect survives, then explain it.]]`

We also note that this correction propagates: Conclusion (c) of the original manuscript asserted that CLAHE "can benefit both Bayesian and non-Bayesian models," which contradicted our own Table 2. That conclusion has been struck and replaced by whatever the interval analysis supports.

---

### R1-3. One dataset and one architecture do not constitute a systematic study

**Comment.** *The authors identify a lack of systematic comparison across Bayesian integration levels, which is understandable, but employing one dataset with one architecture does not constitute a systematic study.*

**Response.** The reviewer is right, and we have chosen to fix the claim rather than to overstate what one more dataset would buy.

Our original text claimed a gap ("no systematic comparison across Bayesian integration levels") and then did not fill it: we ran two endpoints and one intermediate point and called it a spectrum. The revision fills the gap **along the axis we actually control**: five levels of Bayesian integration × CLAHE × prior specification, with every comparison carrying a paired bootstrap interval.

Correspondingly, we have narrowed the word "systematic" to what we can defend. It now means *systematic across Bayesian integration levels on a controlled task*, not *systematic across imaging domains*. The Abstract, Introduction, and Conclusion have been rewritten accordingly, and the generalising claim about "biomedical image classification" has been removed (see R2-6).

We have **not** added a second dataset or a second architecture. We considered it and decided against it for this revision, for a reason we state openly in the Limitations: a second dataset would broaden the claim but would not repair the more serious defect the reviewers identified — that our fully Bayesian baseline was misspecified and therefore that our central comparison was not a fair one (R1-8, R2-1, R2-3). Correcting the comparison on one dataset seemed to us more valuable than replicating a flawed comparison on two. External validation on an independent cohort (e.g. RSNA Pneumonia) and multiclass extension (e.g. OCT2017, per Yu & Wang 2025) are named as the specific next steps.

---

### R1-4, R1-5, R1-6, R1-10. Statistical reporting: no variation, no confidence intervals, no significance tests

**Comments.** *(R1-4)* No uncertainty or variation on accuracy and F1. *(R1-5)* No significance tests, no confidence intervals; is F1 = 0.9588 vs 0.9442 meaningful on 624 images? *(R1-6)* "Better classification performance" is stated as a factual finding without a test. *(R1-10)* Results are thin; add statistical rigour.

**Response.** Accepted in full. These four points identify the same defect, and it was the correct criticism to make: we asserted a ranking that our evidence could not support.

The revision reports, for every model and every metric:

- **Percentile bootstrap 95% confidence intervals** (2,000 resamples) on accuracy, F1, AUROC, AUPRC, sensitivity, and specificity.
- **Paired bootstrap intervals with p-values** on the *difference* between each Bayesian mode and the frequentist baseline. The paired design conditions on the shared test set and is the appropriate test for exactly the comparison the reviewer questions.

Most importantly, we have changed the standard of evidence in the text: **no comparative claim survives in the revision unless its paired bootstrap interval excludes zero.** Where a difference is not distinguishable from noise, the manuscript now says so. `[[This may well include the original headline difference of 0.9588 vs 0.9442, which on 624 images we would not expect to be significant. If it is not, the paper says it is not.]]`

The Results section has been expanded from two short paragraphs to report performance with intervals, paired differences, calibration, clinical metrics, uncertainty decomposition, training curves, and two sensitivity sweeps.

---

### R1-7. The KL loss is defined differently for Bayesian and non-Bayesian models, yet both use the same combined loss. Are these comparable?

**Comment.** *Explain why the KL loss definition differs between Bayesian and non-Bayesian models (Equations 5 and 6), yet both use the same combined loss formula (Equation 3). Are these loss functions truly comparable across models? The comparisons could be potentially misleading.*

**Response.** This is a sharp observation and we are grateful for it, because chasing it down produced a cleaner result than we expected. The reviewer is correct that the two terms are different quantities. But the consequence is not a confound — it is that the deterministic model's "KL term" is not doing anything at all, and the objectives are therefore *more* comparable than our own presentation suggested.

For the deterministic model we used `nn.KLDivLoss` between the predicted log-probabilities and a one-hot target. For a one-hot target this is **algebraically identical to the negative log-likelihood**:

  KL(y_true ‖ y_pred) = Σ_c y_true,c · (log y_true,c − log y_pred,c) = −log y_pred,y = NLL

(the terms with y_true,c = 0 contribute zero). We verified this numerically against our implementation; the two losses agree to within 1e-12. Therefore the deterministic training objective

  (1 − λ)·NLL + λ·KL(y_true ‖ y_pred) ≡ (1 − λ)·NLL + λ·NLL ≡ NLL

collapses to plain negative log-likelihood, and λ has **no effect whatsoever** on the deterministic model.

The Bayesian objective, by contrast, is

  (1 − λ)·NLL + λ·KL(q(w) ‖ p(w))

which is a scaled evidence lower bound: the same data-fit term, plus a weight-space regulariser that the deterministic model does not have because it has no weight posterior.

So all models minimise the **same** data-fit term, and Bayesianization adds a KL regulariser on the weights. That is the standard ELBO, and the comparison is fair on exactly the grounds the reviewer was probing. We have rewritten §Methods (Loss Function) to present it this way — a single unified objective whose KL term is vacuous in the deterministic limit — rather than as two differently-defined losses glued together.

> ⚠️ **NOT YET TRUE OF THE CODE.** The paragraph above describes the objective we *intend*. As currently implemented, `loss_fcn_train` computes the KL with `last_layer_only=True`, so the trained objective is `(1−λ)·NLL + λ·KL(one layer)` — **not** an ELBO, and λ does not mean the same thing across modes (which layer is "last" depends on module iteration order). **Do not make the ELBO claim until Fix 2 in `03_CRITICAL_code_fix.md` is applied and the models re-trained.** Making it now would be a false statement about code we are publishing.

**One disclosure.** Because λ is inert for the deterministic model, the "portion of KL loss" hyperparameter reported for the non-Bayesian model in our original Table 1 (0.4500) was a search over a dimension with no effect; the deterministic model was trained with plain negative log-likelihood regardless of its value. We flag this rather than leave it for a reader of our released code to find.

We should be careful about what follows from it. One of four search dimensions was dead **for the baseline model only**, so at a fixed optimisation budget the baseline's effective search over its three live dimensions was less efficient than the Bayesian models' search over four. The plausible consequence is a **slightly under-tuned frequentist baseline** — that is, a bias in favour of our own original conclusion. We have therefore re-run the baseline's hyperparameter search over the three live dimensions and report the result. `[[Report. If the baseline improves, say so plainly; it weakens our original headline and strengthens the paper's credibility.]]`

---

### R1-8. Justify the prior specification (prior μ = 0, prior σ = 0.1)

**Comment.** *Give a justification for the prior specification (prior mu = 0, prior sigma = 0.1). The choice of the prior may meaningfully affect Bayesian inference.*

> ⚠️ **REWRITE REQUIRED — the mechanism in the struck paragraph is false.** The concession (the prior was indefensible) stands. The *cause* was the posterior initialisation, not the KL. Confirm with the diagnostic in `03_CRITICAL_code_fix.md`, then rewrite.

**Response.** We cannot justify it. The reviewer's suspicion was correct, and pursuing it changed the paper — though not in the way we first thought, and the correction is worth stating precisely.

The original manuscript reported, in the same paragraph that set the prior, that the pretrained ResNet-50 convolutional weights have mean ≈ −0.019 and standard deviation ≈ 0.0016, and the linear-layer weights mean ≈ −0.00003 and standard deviation ≈ 0.0017. We then set the prior to `N(0, 0.1)` for every layer, and asserted — wrongly — that this "is consistent with the observed weight distributions of the corresponding pretrained layers." It is not: σ = 0.1 is roughly **sixty times** the weight scale we had just measured, two sentences earlier. We withdraw that sentence.

~~The consequence is that the KL term `KL(q(w) ‖ N(0, 0.1))` penalises the pretrained weights for being nonzero and drags them toward the origin… The penalty is summed over probabilistic parameters…~~ **[FALSE — struck. Our implementation computes the KL with `last_layer_only=True`, so it never acted on the convolutional weights.]**

**The actual mechanism.** `torchbnn` initialises the variational posterior scale *from the prior scale* (`weight_log_sigma.data.fill_(prior_log_sigma)` in `reset_parameters`). Setting the prior σ to 0.1 therefore also set the **initial posterior σ** to 0.1, on weights of scale 0.0016. Every Bayesian layer began training sampling roughly sixty times more noise than signal, so the forward pass of a heavily Bayesianized network was, at initialisation, essentially noise — and the effect compounds with the number of Bayesian layers. This predicts exactly the pattern in our original Table 2: the last-layer-only model (a single, freshly initialised head over a *deterministic* backbone) was barely affected, while the fully Bayesian model (≈23M sampled weights) recorded validation losses of **69.4 and 87.2**. We had attributed that to insufficient training epochs. That explanation was wrong. A loss of 69 is a diverged objective, and no epoch budget repairs it.

We think this is a trap of some generality: the coupling of posterior initialisation to prior scale is a library default, it is not visible in the model definition, and it damages precisely the fully Bayesian configuration — which means it can silently manufacture the finding that "fully Bayesian networks underperform." We now report it as such.

The revision replaces the prior with an **empirically grounded, pretrained prior**:

- **Prior mean.** For every backbone layer, the prior mean is that layer's pretrained ImageNet weight (`set_pretrained_prior`). The KL term now measures deviation *from the transferred solution* rather than from zero, which is what a transfer-learning prior should express. The freshly initialised two-class head, which has no pretrained counterpart, retains a zero-mean prior.
- **Prior scale.** The prior standard deviation is set **per layer**, not globally, to the empirical standard deviation of that layer's pretrained weights (`set_empirical_prior_sigma`), so the prior is on the scale of the quantity it describes. BatchNorm parameters use a separate, looser scale.
- **Sensitivity.** We report a sweep over the prior scale — empirical, He/fan-in (σ = √(2/fan_in)), and the original fixed σ = 0.1 — with hyperparameters held fixed so the comparison isolates the prior. This directly quantifies how much the prior mattered, and answers the reviewer's concern that it "may meaningfully affect Bayesian inference." `[[Report the sweep. We expect it to show that the original σ = 0.1 setting is responsible for most of the fully Bayesian model's failure.]]`

We think this is now among the paper's more useful contributions: a concrete demonstration that a naively specified prior can make full Bayesianization look far worse than it is, which is a trap other practitioners are likely to fall into. It also means our original comparison was not fair, and we say so — see the cover note and R2-3.

---

### R1-9. Justify the data augmentations; RandomPerspective may not be clinically realistic

**Comment.** *The data augmentation operations (GaussianBlur, RandomPerspective, RandomAffine) are listed without justification. Some augmentations, particularly RandomPerspective, may not be clinically realistic for radiographic images.*

**Response.** Agreed, and **RandomPerspective has been removed.** The reviewer's reasoning is correct: a projective warp implies a change of camera viewpoint, which has no physical analogue in a standardised PA chest radiograph and asks the model to be invariant to a transformation it will never encounter. We also judged our original magnitudes (RandomAffine ±30°, translate 0.25) to be implausibly large for a positioning protocol.

The revised augmentation pipeline retains only transformations with a physical justification in radiography, at reduced magnitudes. Each is now motivated in §Methods:

| Augmentation | Radiographic justification |
|---|---|
| RandomResizedCrop (scale 0.85–1.0, ratio 0.95–1.05) | Variation in patient–detector distance and field-of-view cropping |
| RandomAffine (±15°, translate 0.1) | Patient rotation and off-centre positioning within the protocol's tolerance |
| ColorJitter (brightness 0.2, contrast 0.2) | Exposure (kVp/mAs) and detector-gain variation across machines and sites |
| GaussianBlur (σ 0.1–0.5, p = 0.25) | Focal blur and patient motion during acquisition |
| Additive Gaussian noise (σ = 0.03, p = 0.3) | Quantum mottle and detector electronic noise, pronounced in low-dose acquisitions |

We removed RandomPerspective entirely rather than reducing its magnitude, because no magnitude of it corresponds to a real acquisition variation.

---

### R1-11. Typographical error in Figure 3's caption; contradiction in the funding statement

**Response.** Both corrected. "integreted" → "integrated" in the Figure 3 caption. The funding statement has been reconciled to a single accurate declaration; the contradictory sentences were an artefact of the submission template and we apologise for not catching them.

---

### R1-12. Reproducibility — no code is shared or linked

**Response.** Accepted without reservation. All code is now public:

**https://github.com/wyc79/BayesianNeuralNetworkBenchmark**

The repository contains all model construction, training, and evaluation logic in a single module (`codes/model_fcns.py`) with unit tests (`codes/test_model_fcns.py`), plus three notebooks, each runnable in Colab: hyperparameter search (`code_select_resnet.ipynb`), final training and full-test-set evaluation (`code_final.ipynb`), and the KL-portion sensitivity diagnostic (`code_kl_sensitivity.ipynb`). Selected hyperparameters are loaded programmatically from the saved optimiser results rather than transcribed by hand, and raw per-pass test predictions are cached so that every number in the paper can be re-derived without retraining. A Code Availability statement has been added.

---

# Reviewer 2 — Major

### R2-1. The validation set (32 images) is too small for model selection and hyperparameter tuning

**Comment.** *There are only 32 validation images… several models achieve validation accuracy of 1.0… Please consider a sensitivity analysis, repeated train–validation splits, cross-validation, or bootstrap-based uncertainty intervals on the test set.*

**Response.** Accepted. The reviewer's observation that several models reached a validation accuracy of exactly 1.0 is the tell: a set that can be saturated cannot discriminate. We have restructured so that the validation set is no longer load-bearing for any conclusion.

1. **Model selection no longer uses that set.** Hyperparameter selection is performed by Gaussian-process Bayesian optimisation over **repeated random 90/10 splits of the training data** (`select_hyper`), scoring on held-out F1 averaged across splits. The 32-image set played no role in it and does not now. `[[⚠️ DO NOT call this "k-fold cross-validation" or "out-of-fold" — the code does repeated random subsampling (Monte Carlo CV), not k-fold, and the released code shows it. Two further issues to fix before this claim is safe: (a) the splits are unseeded, so each BO candidate is scored on different data and the GP surrogate partly fits split noise; (b) the reported score is the F1 at the best-validation-loss epoch on the *same* split used for early stopping, which is optimistically biased. Seed the splits and score on a held-out fold not used for early stopping.]]`
2. **The validation set has been rebuilt and enlarged.** The original 16 held-out images are returned to the training pool, and a **balanced 100-image validation set (50 per class)** is resampled from the training data with a fixed seed, identical across every model, and used only for checkpoint selection (best validation loss).
3. **Test-set inference is bootstrapped.** Every reported metric carries a 2,000-resample bootstrap 95% CI, and every between-model comparison carries a paired bootstrap interval. Model *ranking* is therefore established on the test set with quantified uncertainty, not on a small validation set.

**What we have not done.** We have not run repeated train–validation splits. We chose the three measures above instead, and our argument is that they make the point moot: cross-validation removes the small-set dependence from *selection*, and bootstrapping removes it from *inference*. If the reviewer regards repeated splits as necessary notwithstanding, we will run them.

---

### R2-2. The uncertainty quantification analysis is insufficient (two images)

**Comment.** *The manuscript evaluates stochastic prediction variability using 1,000 forward passes on only one normal image and one pneumonia image. This is not sufficient… The authors should evaluate uncertainty across the full test set… expected calibration error, Brier score, negative log-likelihood, reliability diagrams, entropy or predictive variance summaries, and uncertainty stratified by correct versus incorrect predictions.*

**Response.** Accepted in full. This was the weakest part of the manuscript: the paper's central claim was about uncertainty, and its uncertainty evidence was an anecdote about two images. The original Table 3 has been **deleted**.

The revision performs Monte Carlo inference with 50 stochastic forward passes over **every one of the 624 test images**, for every model, and reports:

- **Calibration:** expected calibration error (15 bins), Brier score, negative log-likelihood, and **reliability diagrams** for each integration level.
- **Uncertainty decomposition:** predictive entropy (total), expected entropy (**aleatoric**), and mutual information / BALD (**epistemic**), plus positive-class predictive variance.
- **Stratification:** each of the above reported **over all predictions, over correct predictions, and over incorrect predictions** — which is the analysis that tests the claim the paper actually wants to make, namely that the model knows when it does not know.

We thank the reviewer for the pointer to Yu & Wang (2025), which we now cite and which shaped the metric set above.

---

### R2-3. The fully Bayesian model may be disadvantaged; add convergence diagnostics, sensitivity analyses, and intermediate architectures

**Comment.** *The fully Bayesian ResNet-50 contains a very large number of probabilistic parameters… report training and validation curves, examine longer training schedules, evaluate sensitivity to the prior standard deviation, and consider KL annealing… It would also be useful to compare intermediate architectures, such as Bayesian final block, Bayesian final two blocks, or Bayesian classifier head plus penultimate layer.*

**Response.** The reviewer's suspicion was correct, and it turned out to be the most consequential comment in either report. As set out under R1-8, our fully Bayesian model **was** disadvantaged — not by its training schedule, but by a **misspecified variational initialisation**. Because our library initialises the posterior scale from the prior scale, setting σ = 0.1 on backbone weights of scale ≈0.0016 meant the fully Bayesian network's forward pass began as noise, with roughly sixty times more sampling noise than signal, compounding across every Bayesianized layer. That is why that model and only that model recorded validation losses of 69–87. Our original speculation that it "may need more epochs" was wrong; no number of epochs repairs a forward pass that starts as noise.

Point by point:

- **Convergence diagnostics / training and validation curves.** Added. Per-epoch training and validation losses are recorded for every (mode × CLAHE) configuration (`history_{mode}_{clahe}.json`) and plotted. These make the divergence of the original configuration visible rather than inferred.
- **Sensitivity to the prior standard deviation.** Added, and now central to the paper. We sweep the prior scale (per-layer empirical, He/fan-in, and the original fixed σ = 0.1) with hyperparameters held fixed so the comparison isolates the prior. `[[Report.]]`
- **Intermediate architectures.** Added. The three-model design is replaced by a **five-level ladder**: none (0) → classifier head only (1) → convolutional layers (2) → convolutional + linear (3) → fully Bayesian, including BatchNorm (4). **We note honestly that this is not exactly what the reviewer asked for:** our ladder varies Bayesian coverage by *layer type*, whereas the reviewer proposed varying it by *depth* (final block, final two blocks, head + penultimate). `[[AUTHOR DECISION REQUIRED: either (a) add depth-ordered variants — a `to_bnn_last_k_blocks(net, k)` routine and runs at k ∈ {1,2} — and delete this caveat; or (b) keep the layer-type ladder and defend it here as the more principled decomposition. Option (a) is recommended: it is a small amount of additional compute and it closes an explicitly named request.]]`
- **KL annealing.** `[[AUTHOR DECISION REQUIRED: either implement a λ schedule, or state here that the λ sensitivity sweep (`code_kl_sensitivity.ipynb`, which sweeps the KL portion and shows posterior collapse at low λ and divergence at high λ) together with the corrected prior addresses the underlying optimisation problem that annealing was proposed to solve.]]`
- **Longer training schedules.** `[[State the final epoch budget and whether the corrected-prior fully Bayesian model is still improving at the end of training; if it is, say so.]]`

---

### R2-4. Table 2 reports single values; no standard errors, confidence intervals, bootstrap intervals, or repeated random seeds

**Comment.** *…This is a major limitation because the difference between the best partial-Bayesian model and the best non-Bayesian model is modest. The authors should repeat model training across multiple random seeds and report mean and standard deviation. They should also provide bootstrap confidence intervals for accuracy, F1, AUC, sensitivity, and specificity. Ideally, they should report paired bootstrap intervals for differences between models.*

**Response.** We have implemented the reviewer's second and third requests in full, and we have **not** implemented the first. We would rather be direct about that than bury it.

**Implemented.** Every metric — accuracy, F1, AUROC, AUPRC, sensitivity, specificity, and the calibration metrics — is reported with a **2,000-resample percentile bootstrap 95% confidence interval**. Every between-model comparison is reported as a **paired bootstrap interval on the difference, with a p-value**, which is the reviewer's "ideally" request and the correct instrument for the specific question raised (whether 0.9588 vs 0.9442 on 624 shared test images is real).

**Not implemented: multiple random seeds.** Our reasoning is as follows, and we accept that the reviewer may not find it sufficient.

The two procedures answer different questions. Seed replication estimates *training-run* variability: how much the fitted model would change if we re-ran optimisation. The bootstrap estimates *test-set sampling* variability: how much the measured difference would change on a different sample of patients from the same population. For the inference the manuscript actually makes — whether an observed performance difference would hold on new patients — the second is the decision-relevant quantity, and it is the one that governs whether a reader should believe the ranking generalises beyond these 624 images.

Accordingly, we have restructured the claims rather than the compute budget: **no comparative claim in the revised manuscript is stated unless its paired bootstrap interval excludes zero**, and no claim depends on the precise ordering of models whose intervals overlap. Where the original manuscript asserted a ranking, the revision reports an interval and, where appropriate, reports that the models are not distinguishable. This means training-seed variance is not load-bearing for anything we now claim.

We nonetheless agree that seed replication is the stronger design, and we name it as the first item of our Limitations section rather than as an afterthought. `[[If the editor or reviewer regards multi-seed replication as a condition of acceptance, we will run it — a 3-seed replication restricted to modes 0, 1, and 4 is within our compute budget and we are willing to commit to it.]]`

---

### R2-5. Accuracy and F1 are not sufficient for a medical imaging study

**Comment.** *The manuscript should report confusion matrices, sensitivity, specificity, ROC-AUC, PR-AUC, positive predictive value, and negative predictive value. The authors should also discuss threshold selection. A model intended for clinical decision support may require a threshold that prioritizes sensitivity or a triage workflow in which uncertain cases are escalated to clinicians.*

**Response.** Accepted in full, and this reframing improved the paper's connection to the section's remit.

All requested metrics are now reported, with bootstrap confidence intervals, for every model: **confusion matrix, sensitivity, specificity, PPV, NPV, ROC-AUC, and PR-AUC** (`summarize_predictions`). PR-AUC is reported alongside ROC-AUC because the test set is imbalanced (390 pneumonia / 234 normal), where ROC-AUC alone is optimistic.

On threshold selection and triage, we have added a Discussion subsection. Pneumonia screening is not a symmetric problem: a false negative discharges a patient with a treatable infection, while a false positive costs a review. We therefore report operating characteristics rather than a single 0.5-threshold number, and we make the point that the reviewer's triage suggestion is precisely where a Bayesian model earns its cost. Because the Bayesian variants decompose predictive uncertainty into aleatoric and **epistemic** components, the epistemic (BALD) score provides a principled criterion for escalation that a deterministic softmax confidence cannot supply: cases on which the *model itself* is uncertain — as opposed to cases that are intrinsically ambiguous — can be routed to a clinician. `[[Report the deferral analysis: accuracy on retained cases as a function of the fraction of highest-epistemic-uncertainty cases escalated. This is the operational argument for partial Bayesianization and it is the analysis that makes the paper a Medicine and Public Health paper rather than a methods note.]]`

---

### R2-6. One dataset and a binary task; the conclusion is too broad

**Comment.** *The conclusion states that partial-Bayesian models provide an effective approach for biomedical image classification more broadly. This claim is too broad for the evidence provided. Yu and Wang (2025) considers multiclass classification.*

**Response.** Accepted. The claim has been struck.

The revised Abstract, Introduction, and Conclusion scope the contribution to what the evidence supports: a controlled comparison of Bayesian integration levels on a single binary chest-radiograph task, with a diagnosis of why the naively specified fully Bayesian model fails. We make no claim about biomedical image classification in general. The word "systematic" now refers to the Bayesian-depth axis, which we do vary systematically, and not to imaging domains, which we do not.

Multiclass extension is named as a specific next step, with Yu & Wang (2025) cited as the natural point of comparison, and OCT2017 identified as the concrete candidate (it is drawn from the same source repository as our chest radiographs, which makes the pipeline transfer immediate).

---

### R2-7. Cite last-layer Laplace approximation

**Comment.** *Last-layer Bayesian neural network approach has been proposed. Please reference last-layer Laplace Approximation (Kristiadi, Hein, and Hennig 2020; Daxberger et al. 2021).*

**Response.** Both are now cited and positioned in Related Work. We should have engaged this literature from the start.

The connection is closer than a citation: our mode 1 (Bayesian classifier head, deterministic backbone) is the **variational analogue of last-layer Laplace**, and Kristiadi et al.'s central result — that being Bayesian about *just the last layer* is sufficient to fix the overconfidence of a ReLU network — is a theoretical result in support of the partial-Bayesian thesis this paper argues empirically. We now say so, which both places the work correctly and strengthens it.

We note that our contribution remains distinct from that line of work: Laplace approaches are **post-hoc** approximations around a MAP estimate at a *fixed* level (the last layer), whereas we train variational posteriors at *five* levels of coverage and compare them under a common budget. A head-to-head comparison of variational last-layer against post-hoc last-layer Laplace on the same backbone would be a natural and cheap follow-up, and we name it as such.

---

# Reviewer 2 — Minor

### R2-m1. The Introduction contains extensive textbook-level material on Bayes' theorem

**Response.** Agreed and cut. The exposition of Bayes' theorem and general Bayesian modelling (the original Equations 1–2 and the surrounding prose) is reduced to a short paragraph with citations to standard references. We have also cut the speculative "Future directions: Plaquenil toxicity" section — roughly a page of a 4,479-word manuscript devoted to a project not undertaken here — down to a brief mention in Future Work. The recovered space is used for the Related Work positioning (R1-1, R2-7), the calibration and clinical results (R2-2, R2-5), and a substantive Limitations section. The Introduction now moves directly to the research gap: the trade-off between deterministic, partially Bayesian, and fully Bayesian architectures in medical imaging, and the absence of a controlled study of the intermediate range.

### R2-m2. Typos and grammar

**Response.** The manuscript has had a full language pass. Specifically corrected: Figure 1(b) "Imaged processed by CLAHE" → "Image processed by CLAHE"; Figure 3 caption "integreted" → "integrated"; the Conclusion's "interoperability" → "**interpretability**" (a substantive error, not merely a typographical one); the keyword list "medical M image classification" → "medical image classification"; "publically" → "publicly"; "full-bayesian" → "fully Bayesian"; "out-performs" → "outperforms"; and the Abstract's "classification improve performance" → "classification to improve performance".

---

## Summary of changes

| Change | Driven by |
|---|---|
| Prior respecified: pretrained mean, per-layer empirical σ, + sensitivity sweep | R1-8, R2-1, R2-3 |
| Three models → five-level Bayesian integration ladder | R1-1, R1-3, R2-3, R2-6 |
| Two-image UQ demo → full-test-set calibration + uncertainty decomposition | R2-2 |
| Bootstrap + paired-bootstrap inference on every comparative claim | R1-4/5/6/10, R2-4 |
| Full clinical metric suite + threshold/triage discussion | R2-5 |
| Loss function reformulated as a unified ELBO; deterministic KL shown to be vacuous | R1-7 |
| RandomPerspective removed; all augmentations given radiographic justification | R1-9 |
| Claims rescoped to the Bayesian-depth axis; generalising claim struck | R1-3, R2-6 |
| Related Work added: Prabhudesai, last-layer Laplace, Yu & Wang | R1-1, R2-7 |
| Bayes' theorem exposition and Plaquenil section cut | R2-m1 |
| Code released; typos, figure captions, and funding statement fixed | R1-11, R1-12, R2-m2 |
| **Acknowledged and deferred:** multi-seed replication; second dataset; multiclass | R1-3, R2-4, R2-6 |
