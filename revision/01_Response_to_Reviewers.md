# Response to Reviewers — Manuscript 1876601

**Title:** Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing Accuracy and Uncertainty
**Journal:** Frontiers in Artificial Intelligence — Medicine and Public Health

> # ⛔ DO NOT SEND YET — but the mechanism is now MEASURED
>
> **Status: the cause of the fully Bayesian collapse has been found, and it is not what any earlier draft of this letter said.** Two mechanisms were proposed and both were killed by experiment (prior misspecification; posterior-noise destroying transfer learning). See `03_CRITICAL_code_fix.md` for the full record including the retractions.
>
> **The measured cause is BatchNorm.** Sampling convolutional weights invalidates BatchNorm's running statistics, which are a *function of the weights*. The model trains normally and then collapses at inference into a confident single-class predictor. Mode 1 (last-layer) is immune because its backbone stays deterministic.
>
> **Measured (mode 3, 3 seeds): same weights, BN=running → 0.500 (predicts one class); BN=batch → 0.863. Conditioning BN statistics per weight-sample → 0.800.**
>
> **This means "partial-Bayesian outperforms fully-Bayesian" — the paper's headline — is a BatchNorm artifact and must be withdrawn.**
>
> **Do not send this letter until the grid has been re-run with the inference path fixed.** The responses to R1-7, R1-8 and R2-3 below are rewritten from the measurements; the rest still needs its numbers.

> **DRAFTING NOTES — REMOVE BEFORE SUBMISSION**
> - Text in `[[double brackets]]` is a placeholder awaiting the final results run.
> - Line/section references marked `§X` must be updated to the final page/line numbers.
> - Every "we now report" statement below must be checked against the final manuscript before submission. Do not submit this letter until the numbers are in.

---

## Cover note to the Editor

Reviewer 2 asked whether our fully Bayesian model had been placed at a disadvantage (major points 1 and 3). Reviewer 1 asked us to justify our prior specification (point 8). We pursued both questions, and they led somewhere we did not expect: **to a defect that invalidates this paper's central claim.** We are writing to report it plainly rather than to defend the submission.

**The finding.** In a Bayesian convolutional layer the weights are resampled on every forward pass. BatchNorm's running statistics — the activation mean and variance it accumulates during training and applies at inference — are a *function of the weights*. When the weights are drawn from a posterior rather than fixed, there is no single correct value for those statistics, and the stored ones describe no network that actually exists. During training this is invisible, because BatchNorm renormalises using each batch's own statistics and so silently absorbs the weight noise. At inference, with the stored statistics in use, the model collapses.

**The measurement.** Taking a trained model and changing *only* the BatchNorm path, with the weights held fixed (three seeds):

| BatchNorm statistics | validation accuracy |
|---|---|
| stored running statistics (standard inference) | **0.500** — predicts one class for every image, at high confidence |
| computed from the current batch | **0.863** |
| recomputed per weight sample | **0.800** |

The model was not bad. Our inference procedure was.

**Why this overturns the paper's conclusion.** The effect requires a *stochastic backbone*. Our partial-Bayesian model — a Bayesian classifier head over a deterministic ResNet-50 backbone — is immune to it by construction: BatchNorm sees a stable activation distribution and its statistics remain valid. Our fully Bayesian model is not. **The ordering we reported (partial-Bayesian > non-Bayesian > fully Bayesian) is therefore an artefact of this defect, not a property of Bayesian inference, and we are withdrawing that claim.**

Reviewer 2's suspicion in major point 3 was correct, and more so than the manuscript could have revealed: the fully Bayesian model *was* disadvantaged, structurally, by our implementation. Our explanation at the time — that it "may need more epochs" — was wrong. No training budget repairs an invalid inference path.

**What we propose.** We believe the corrected paper is more useful than the one we submitted. The confound is not specific to us. It applies to any Bayesian treatment of convolutional layers in a BatchNorm architecture (ResNet, VGG-BN, EfficientNet); it is invisible in training curves; and it produces precisely the result most often reported in this literature — that fully Bayesian CNNs underperform. We therefore propose to restructure the paper around the diagnosis: characterise the mechanism; show that no *stored* statistic can repair it (recalibrating the running statistics under the posterior does not work, because the required statistics are sample-conditional); show that conditioning them on each weight sample restores performance; and re-run the full comparison under corrected inference. We make no prediction about which model will then win, and we will report whatever we find.

Two further implementation defects surfaced in the same audit and are reported under R1-7 and R1-8. Two of Reviewer 2's requests — multi-seed replication and a second dataset — we have not met, and we say so plainly under R2-4 and R2-6.

We recognise this is an unusual reply to a major-revision decision, and we are content for the editor to treat the resulting manuscript as a new submission if that is the appropriate course.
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

**Response.** We cannot justify it, and pursuing the reviewer's question uncovered a defect that the manuscript's own text should have caught.

The submitted manuscript states that the prior "is consistent with the observed weight distributions of the corresponding pretrained layers." That sentence is false, and we withdraw it. The pooled standard deviation of ResNet-50's pretrained convolutional weights is approximately **0.031**; we set σ = 0.1. (The figure of 0.0016 quoted in our own Methods appears itself to be in error and we are re-deriving it.)

**But the prior scale is not, in the end, what broke the model — and we want to be careful not to concede a mechanism we have not measured.** Two things follow from the audit, and we separate them:

**(a) An implementation defect, now fixed.** The library we use (`torchbnn`) initialises the *variational posterior* scale from the *prior* scale: `weight_log_sigma.data.fill_(prior_log_sigma)` in `reset_parameters`. Our model construction passed a placeholder `prior_sigma = 0.1` and then adjusted only the prior afterwards — so the **posterior standard deviation was left at 0.1 for every Bayesian layer, in every configuration, regardless of the prior we thought we had set.** We verified this directly: across four Bayesian modes and three prior settings, **eight distinct prior values produced exactly one distinct posterior value.** The prior sensitivity analysis we had planned would therefore have measured nothing, and we are grateful to have found this before reporting it. The revision initialises the posterior scale per layer from that layer's own weight scale, independently of the prior.

**(b) This defect degraded training but is not why the fully Bayesian model failed.** Correcting it raises the Bayesian-convolutional model from near-chance to a working classifier (validation accuracy 0.560 → 0.863 under corrected inference, three seeds). But the collapse reported in our Table 2 has a different and more consequential cause — BatchNorm — which we set out under R2-3 and in the cover note.

We note explicitly that the intuitive story here (that a too-wide prior drags the pretrained weights toward zero and destroys transfer learning) is **not** what happened, and we do not offer it: our KL term was computed over a single layer, so it never acted on the convolutional weights at all (see R1-7). We mention this because it is the explanation a reader would reach for, and it is wrong.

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

**Comment.** *The current experimental setup may place the fully Bayesian model at a disadvantage… report training and validation curves, examine longer training schedules, evaluate sensitivity to the prior standard deviation, and consider KL annealing… It would also be useful to compare intermediate architectures.*

**Response.** The reviewer was right, and this comment turned out to be the most important one in either report. The fully Bayesian model **was** disadvantaged — not by its training schedule, its prior, or its optimisation, but by our **inference procedure**, which was invalid for any model with a stochastic backbone.

**The mechanism.** In a Bayesian convolutional layer the weights are resampled on every forward pass. BatchNorm's running statistics are an estimate of the activation mean and variance *for a fixed network*. Under a weight posterior there is no fixed network, so the statistics accumulated during training describe nothing that exists at inference. Crucially, this is **invisible during training**: BatchNorm in training mode normalises using each batch's own statistics and therefore silently absorbs the weight noise. Only at inference, when the stored statistics are used, does the model collapse — into a confident single-class predictor.

**The measurement.** Taking a trained model and changing *only* the BatchNorm path, weights held fixed (mode 3, three seeds):

| BatchNorm statistics at inference | validation accuracy |
|---|---|
| stored running statistics (**what we did**) | **0.500** (predicts one class for every image; sensitivity 1.00 / specificity 0.00) |
| computed from the current batch | **0.863** |
| recomputed per weight sample | **0.800** |

**Why this is decisive for the paper.** The effect requires a stochastic backbone. Our partial-Bayesian model — a Bayesian head over a *deterministic* ResNet-50 — is immune by construction. Our fully Bayesian model is not. **The performance ordering in our Table 2 is therefore explained, in full, by this defect.** Our stated explanation at the time ("may need more epochs") was wrong: no training budget repairs an invalid inference path.

**No stored statistic can fix it.** We tried two natural repairs and both fail, and the reason they fail is the point:

- Pinning BatchNorm to its pretrained ImageNet statistics: **0.500** (no recovery).
- Re-estimating the running statistics after training, under sampled weights: **0.523** (no recovery).

Recalibration estimates 𝔼_w[activation] — the statistics *marginalised over the posterior*. But each Monte Carlo pass draws a specific **w**ₜ whose activations have their own mean and variance, and normalising that sample by the mixture's statistics is simply the wrong normaliser. **BatchNorm needs stats(w**ₜ**) — a function of the weight sample — and a single stored vector cannot be that, for any value of it.** Conditioning the statistics on each weight draw (freezing the sample, recalibrating for it, then evaluating) recovers **0.800**, closing 82% of the gap. That is the fix, and it is not free: it costs one calibration pass per Monte Carlo sample.

**On the specific items requested:**

- *Convergence diagnostics / training curves:* added. They are also part of the lesson — the training curves for the fully Bayesian model look **healthy**, which is exactly why the defect went undetected.
- *Prior-σ sensitivity:* the sweep we had built could not have worked (see R1-8: eight priors, one posterior). Rebuilt, and now varies the posterior initialisation as well.
- *Intermediate architectures:* the three-model design is replaced by a five-level coverage ladder. We note honestly that our ladder varies coverage by **layer type**, whereas the reviewer proposed varying it by **depth** (final block, final two blocks, head + penultimate). `[[AUTHOR DECISION: add `to_bnn_last_k_blocks(net, k)` for k ∈ {1,2} — recommended, as it closes an explicitly named request — or defend the layer-type axis here.]]`
- *KL annealing:* not implemented. We note that once the posterior initialisation is corrected, the KL weight has **no measurable effect on the posterior scale** (σ is invariant across `kl_portion` ∈ [1e-4, 0.1]), so we do not believe annealing addresses the failure the reviewer was probing. `[[Confirm against the corrected grid before asserting this.]]`
- *Longer training:* not the issue. `[[State the final epoch budget.]]`

**What we cannot yet tell the reviewer.** With inference corrected, the comparison between Bayesian integration levels must be re-run from scratch. We do not know which model will win, and we decline to guess. `[[Report the re-run.]]`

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
